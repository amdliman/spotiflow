"""Label-free proposals of both systems, written in bounded blocks, and dense maps of a few frames.

The deployed path is the one of Round 5: ``supervised=1``, the finest logits and the flow, every 8-connected maximum
inside the geometric mask, suppression below 2 px and the original refinement. Nothing is thresholded or capped. The
proposal table keeps the anchors, refined positions, logits, suppressors and the measured I and C at the anchors, so all
scoring variants run later without the network.

.. code-block:: python

    write_proposals(s, model, inputs, alphas, "cuda", pool, path)
    dense_maps(model, x, angle, grids, sides)["map_223"].shape
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import Executor, Future
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import concat_frames, spotiflow_maxima
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.predict import checkpoint, detector_model
from bragg_spotiflow.round6.grids import FINE, Grids
from bragg_spotiflow.round6.network import LEVELS, predict_grids
from bragg_spotiflow.round6.settings import Settings

BATCH = 32
PENDING = 6                       # batches whose maps wait for the decoder
BLOCK = 1024                      # frames per written block
_KERNELS: dict[str, Kernels] = {}


def load_model(path: Path, s: Settings, seed: int, device: str) -> torch.nn.Module:
    """A frozen detector in evaluation mode from a checkpoint file; the hash is the caller's to verify.

    .. code-block:: python

        load_model(checkpoint(s, "MS16", 0, 4), s, 0, "cuda")
    """
    model = detector_model(s, seed)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval().requires_grad_(False)


def _decode(job: tuple[Any, ...]) -> list[dict[str, np.ndarray]]:
    alphas, windows, logits, flows, sigma, max_offset, kernel_path = job
    if kernel_path not in _KERNELS:
        _KERNELS[kernel_path] = Kernels.load(Path(kernel_path))
    out = []
    for alpha, window, z, f in zip(alphas, windows, logits, flows, strict=True):
        table = spotiflow_maxima(z, f, np.zeros_like(z), geometric_mask(float(alpha)), (2.0,), sigma, max_offset)
        del table["u_hat"]
        value = _KERNELS[kernel_path].at(window, int(alpha), table["anchor_row"], table["anchor_col"])
        out.append(table | {k: value[k].astype(np.float32) for k in ("I", "C")}
                   | {k: value[k] for k in ("valid_I", "valid_C")})
    return out


@torch.no_grad()
def write_proposals(s: Settings, model: torch.nn.Module, inputs: np.ndarray, alphas: np.ndarray, device: str,
                    pool: Executor | None, path: Path, positions: np.ndarray | None = None) -> dict[str, Any]:
    """Write the proposals of ``positions`` of ``inputs`` (all by default); ``frame`` numbers follow that order.

    Maps leave the GPU batch by batch and finished blocks go to disk, so memory does not grow with the split. The file
    appears under its name only when it is complete. Returns the candidate statistics.

    .. code-block:: python

        write_proposals(s, model, x, alphas, "cuda", pool, path)["total"]
    """
    positions = np.arange(len(inputs)) if positions is None else np.asarray(positions, np.int64)
    settings = (float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"]),
                str(s.layout.measure / "kernels.npz"))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    writer: pq.ParquetWriter | None = None
    waiting: list[Any] = []
    tables: list[dict[str, np.ndarray]] = []
    counts: list[int] = []

    def flush() -> None:
        nonlocal writer, tables
        block = concat_frames(tables, range(len(counts), len(counts) + len(tables)))
        counts.extend(len(t["anchor_row"]) for t in tables)
        tables = []
        arrow = pa.Table.from_pandas(block, preserve_index=False)
        writer = writer or pq.ParquetWriter(partial, arrow.schema, compression="zstd")
        writer.write_table(arrow)

    def collect() -> None:
        job = waiting.pop(0)
        tables.extend(job.result() if isinstance(job, Future) else job)
        if len(tables) >= BLOCK:
            flush()

    was = model.training
    model.eval()
    try:
        for a in range(0, len(positions), BATCH):
            rows = positions[a:a + BATCH]
            windows = np.array(inputs[rows], np.float32)
            x = torch.from_numpy(windows)[:, None].to(device, non_blocking=True)
            angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
            out = model(x, angle, None, supervised=1)[0]
            job = (alphas[rows], windows, out["heatmaps"][0][:, 0].float().cpu().numpy(),
                   out["flow"].float().cpu().numpy(), *settings)
            waiting.append(pool.submit(_decode, job) if pool else _decode(job))
            while len(waiting) > PENDING:
                collect()
        while waiting:
            collect()
        if tables or writer is None:
            flush()
    finally:
        model.train(was)
        if writer is not None:
            writer.close()
    os.replace(partial, path)
    n = np.asarray(counts)
    return {"frames": len(n), "total": int(n.sum()), "median": float(np.median(n)), "max": int(n.max()),
            "empty_frames": int((n == 0).sum())}


@torch.no_grad()
def dense_maps(model: torch.nn.Module, x: np.ndarray, alphas: np.ndarray, grids: Grids, sides: Sequence[int],
               device: str) -> dict[str, np.ndarray]:
    """Logits of the native outputs, of the trained extra outputs ``sides`` and the flow of a few frames, float16.

    Only outputs that the system was trained on may be asked for: an interpolated map of MS4 is no prediction.

    .. code-block:: python

        dense_maps(model, x, alphas, grids, [], "cpu")["map_256"].shape        # (n, 256, 256)
    """
    parts: dict[str, list[np.ndarray]] = {}
    for a in range(0, len(x), 8):
        batch = torch.from_numpy(np.array(x[a:a + 8], np.float32))[:, None].to(device)
        angle = torch.as_tensor(np.asarray(alphas[a:a + 8], np.float32), device=device)
        out = predict_grids(model, batch, angle, grids, sides)
        maps = {f"map_{FINE >> k}": out["heatmaps"][k][:, 0] for k in range(LEVELS)}
        maps |= {f"map_{k}": v[:, 0] for k, v in out["extra"].items()} | {"flow": out["flow"]}
        for k, v in maps.items():
            parts.setdefault(k, []).append(v.float().cpu().numpy().astype(np.float16))
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_proposals(path: Path) -> pd.DataFrame:
    """A proposal table in the form that the Round 5 scorers read; Round 6 fits no lattice, so that column is empty.

    .. code-block:: python

        load_proposals(proposals_path(s, "MS4", 0, "validation"))[["frame", "site", "score"]]
    """
    return pd.read_parquet(path).assign(lattice_px=np.float32(np.nan))


__all__ = ["checkpoint", "dense_maps", "load_model", "load_proposals", "write_proposals"]
