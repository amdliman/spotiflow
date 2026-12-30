"""Synthetic Round 3 data: images with spots at known centers and a label cache in the A8 format.

.. code-block:: python

    s = tiny_settings(cfg, tmp_path)
    labels, inputs = write_split(s, "train", n=12, seed=0)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from round2_helpers import synthetic_split
from write_guard import fresh_folder

from bragg_spotiflow.a8.training_cache import ARRAYS, LabelCache
from bragg_spotiflow.config import PROJECT_ROOT, sha256_file, write_json
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.frames import Labels, cache_directory
from bragg_spotiflow.round3.settings import DEFAULT_ROUND3, Round3Layout, Settings

ANGLES = (1, 2, 4)


def tiny_settings(cfg: dict[str, Any], root: Path) -> Settings:
    """Round 3 settings writing below ``root`` with a 4-frame effective batch in two microbatches."""
    v2 = copy.deepcopy(cfg)
    v2["train"] |= {"effective_batch": 4, "microbatch": 2, "num_workers": 0, "validation_subset_per_angle": 1}
    r3 = yaml.safe_load(DEFAULT_ROUND3.read_text())
    r3["training"] |= {"checkpoint_every_updates": 2, "panel_batch": 2}
    r3["calibration"] |= {"timed_updates": 2, "warmup_updates": 1, "gradient_batches": 1, "gradient_updates": 2}
    v2["experiment_id"] = r3["source"]["streams"]
    layout = Round3Layout(Path(root) / "round3", PROJECT_ROOT, Path(root) / "v2")
    write_json(layout.root / "strength_scale.json", {"scale": 0.5})
    return Settings(v2, r3, layout, Path(root) / "a8", Path(root) / "package")


def write_split(s: Settings, split: str, n: int, seed: int, peaks: int = 14) -> tuple[Labels, np.ndarray]:
    """``n`` synthetic frames written as a new label cache; a few unresolved sites with their 2 px ignore mask.

    The folder must be temporary, whatever the settings say, and hold nothing from elsewhere
    (:func:`write_guard.fresh_folder`).
    """
    from bragg_spotiflow.round3.frames import load_labels

    data = synthetic_split(n, seed, peaks=peaks, prefix=split[0])
    frames = data.frames.assign(split=split)
    refs = data.references.sort_values(["frame_id", "I_G"], ascending=[True, False], kind="stable")
    out = fresh_folder(cache_directory(s, split))
    rng = np.random.default_rng(seed)
    peak_n, sites, bits = [], [], []
    grid = np.mgrid[:256, :256]
    for row in frames.itertuples():
        points = refs.loc[refs["frame_id"] == row.frame_id, ["row", "col"]].to_numpy()
        peak_n.append(len(points))
        free = np.argwhere(geometric_mask(float(row.alpha_mrad)))
        free = free[np.min(np.hypot(*(free[:, None] - points[None]).transpose(2, 0, 1)), axis=1) > 6]
        chosen = free[rng.choice(len(free), 5, replace=False)].astype(np.float32)
        sites.append(chosen)
        ignore = (np.hypot(grid[0][..., None] - chosen[:, 0], grid[1][..., None] - chosen[:, 1]) <= 2).any(axis=2)
        bits.append(np.packbits(ignore, axis=1))
    arrays = {"peak_offsets": np.r_[0, np.cumsum(peak_n)], "peak_rc": refs[["row", "col"]].to_numpy(np.float32),
              "peak_strength": refs["I_G"].to_numpy(np.float32), "peak_z": refs["z"].to_numpy(np.float32),
              "unresolved_offsets": np.arange(n + 1) * 5, "unresolved_rc": np.concatenate(sites),
              "unresolved_reason": np.tile(np.array([1, 2, 1, 1, 2], np.int8), n), "ignore_bits": np.stack(bits),
              "geometry_bits": np.stack([np.packbits(geometric_mask(a), axis=1) for a in ANGLES]),
              "angle_index": frames["alpha_mrad"].map({a: k for k, a in enumerate(ANGLES)}).to_numpy(np.int8),
              "has_labels": np.ones(n, bool)}
    for k in ARRAYS:
        np.save(out / f"{k}.npy", arrays[k])
    write_json(out / "cache.json", {"split": split, "frames": n, "frames_with_labels": n, "angles_mrad": list(ANGLES),
                                    "peaks": int(arrays["peak_offsets"][-1]), "unresolved": 5 * n,
                                    "label_sha256": s.r3["a8"]["label_sha256"],
                                    "labels_content_sha256": s.r3["a8"]["content_sha256"],
                                    "frame_order_sha256": frame_order_sha256(frames),
                                    "sha256": {k: sha256_file(out / f"{k}.npy") for k in ARRAYS}})
    labels = load_labels(s, split, frames)
    assert isinstance(labels.cache, LabelCache)
    return labels, np.asarray(data.inputs)
