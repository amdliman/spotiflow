"""The single fixed model input: a log-intensity window of one native ``dataMeas`` plane, cached per split.

``w = clip(log1p(I / o) / log1p(L / o), 0, 1)`` with the historical constants ``o = 7.55e-5`` and ``L = 2.02``
(17_DINOexplora ``preprocess``; same ``dataMeas`` units and the same training split). One channel, no RGB copies, no
ImageNet statistics, no upstream percentile normalization, no resizing, no padding (256 is divisible by 2^4).

The cache of a split is ``inputs/<split>.f32`` (``float32``, ``(N, 256, 256)``, C order) plus ``<split>.json`` with
the frame order digest, the window constants and clipping counts.

.. code-block:: python

    w = log_window(plane, 7.55e-5, 2.02)
    x = open_inputs(layout, "train")        # np.memmap (N, 256, 256)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from bragg_spotiflow.config import Layout, frame_table_sha256, read_json, write_json


def log_window(intensity: np.ndarray, offset: float, ceiling: float) -> np.ndarray:
    """The fixed window in float32 arithmetic (as the historical torch implementation).

    .. code-block:: python

        log_window(np.array([0.0, 2.02], np.float32), 7.55e-5, 2.02)   # [0., 1.]
    """
    x = np.asarray(intensity, dtype=np.float32)
    denom = np.float32(math.log1p(ceiling / offset))
    return np.clip(np.log1p(x / np.float32(offset)) / denom, 0.0, 1.0).astype(np.float32)


def read_planes(root: str | Path, rel_path: str, depths: np.ndarray, key: str = "dataMeas") -> np.ndarray:
    """``(len(depths), 256, 256)`` planes of one stack (``dataMeas[:, :, t]`` row = qx, col = qy, no transpose).

    .. code-block:: python

        meas = read_planes(cfg["paths"]["data_root"], rel_path, np.array([0, 4]))
    """
    with h5py.File(Path(root) / rel_path, "r") as f:
        stack = f[key][()]
    return np.ascontiguousarray(np.moveaxis(stack[:, :, np.asarray(depths)], 2, 0))


def frame_order_sha256(frames: pd.DataFrame) -> str:
    """Digest of the frame order a cache was written in.

    .. code-block:: python

        frame_order_sha256(manifest[manifest.split == "train"])
    """
    return frame_table_sha256(frames.reset_index(drop=True), ["frame_id"])


def build_input_cache(cfg: Mapping[str, Any], layout: Layout, manifest: pd.DataFrame, split: str,
                      workers: int = 8) -> dict[str, Any]:
    """Write the window cache of one split in manifest order and return its record (also saved as JSON).

    Raises
    ------
    PermissionError
        For ``withheld`` frames.

    .. code-block:: python

        rec = build_input_cache(cfg, layout, manifest, "validation", workers=16)
    """
    if split == "withheld":
        raise PermissionError("withheld families are never read")
    if split == "test" and not layout.lock_path.is_file():
        raise PermissionError("test inputs are opened only after the evaluation lock")
    frames = manifest[manifest["split"] == split].reset_index(drop=True)
    inp = cfg["inputs"]
    layout.inputs.mkdir(parents=True, exist_ok=True)
    path = layout.inputs / f"{split}.f32"
    tmp = path.with_suffix(".tmp")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(len(frames), 256, 256))
    stats = {"clipped_high_px": 0, "frames_with_clipping": 0, "max_intensity": 0.0, "min_intensity": np.inf}
    groups = list(frames.groupby("rel_path", sort=False).indices.items())

    def work(item: tuple[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float, float, int, int]:
        rel, idx = item
        planes = read_planes(cfg["paths"]["data_root"], rel, frames["depth_index"].to_numpy()[idx])
        clipped = planes > inp["log_ceiling"]
        return (idx, log_window(planes, inp["log_offset"], inp["log_ceiling"]), float(planes.max()),
                float(planes.min()), int(clipped.sum()), int(clipped.any(axis=(1, 2)).sum()))

    with ThreadPoolExecutor(workers) as pool:
        for idx, window, hi, lo, n_clip, f_clip in pool.map(work, groups):
            out[idx] = window
            stats["max_intensity"] = max(stats["max_intensity"], hi)
            stats["min_intensity"] = min(stats["min_intensity"], lo)
            stats["clipped_high_px"] += n_clip
            stats["frames_with_clipping"] += f_clip
    out.flush()
    del out
    tmp.replace(path)
    record = {"split": split, "frames": len(frames), "shape": [len(frames), 256, 256], "dtype": "float32",
              "format": "npy", "frame_order_sha256": frame_order_sha256(frames),
              "window": {"offset": inp["log_offset"], "ceiling": inp["log_ceiling"]}, **stats}
    write_json(layout.inputs / f"{split}.json", record)
    return record


def open_inputs(layout: Layout, split: str, frames: pd.DataFrame | None = None) -> np.ndarray:
    """Read-only memmap of a split's cached windows; checks the frame order when ``frames`` is given.

    Raises
    ------
    PermissionError
        For ``test`` before the evaluation lock.
    ValueError
        If the cached order differs from ``frames``.

    .. code-block:: python

        x = open_inputs(layout, "validation", manifest[manifest.split == "validation"])
    """
    if split == "test" and not layout.lock_path.is_file():
        raise PermissionError("test inputs are opened only after the evaluation lock")
    record = read_json(layout.inputs / f"{split}.json")
    if frames is not None and record["frame_order_sha256"] != frame_order_sha256(frames):
        raise ValueError(f"{split} input cache order differs from the manifest")
    return np.load(layout.inputs / f"{split}.f32", mmap_mode="r")
