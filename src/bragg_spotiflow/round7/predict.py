"""Every raw maximum of a trained detector on one part, with its flow vector and refined position.

The decoder is the one of Rounds 3 to 6: geometric mask, 8-connected maxima of the finest raw logit, suppression below
2 px between anchors, the stereographic flow correction with fallback to the anchor. Nothing is thresholded or capped.
``score`` is the raw logit; ``row`` and ``col`` are detector array indices. The maps travel to the decoder processes in
shared buffers, because copying them through pipes took longer than the network.

.. code-block:: python

    with decode_pool(8) as pool:
        write_proposals(s, model, part.windows, alphas, "cuda", pool, path)
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from bragg_spotiflow import a7
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import concat_frames, spotiflow_maxima
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.round7.settings import Settings

BATCH = 32
CHUNK = 4                          # frames per decoder job
SLOTS = 8                          # batches whose maps may wait for the decoder
BLOCK = 1024                       # frames per written block
MAPS = (4, *a7.SHAPE)              # the logit and the three flow channels z, y, x
_ATTACHED: dict[str, shared_memory.SharedMemory] = {}


def decode_frame(maps: np.ndarray, alpha: float, sigma: float, max_offset: float) -> dict[str, np.ndarray]:
    """All raw maxima of one frame in rank order, with the raw flow vector ``(z, y, x)`` at each anchor.

    ``status``: 0 refined, 1 correction longer than ``max_offset``, 2 nonfinite, 3 outside the grid; the last three
    keep the anchor. ``suppressor_2`` is the row of the survivor that removes a maximum, or -1.

    .. code-block:: python

        decode_frame(np.concatenate([logit[None], flow]), 2.0, 1.0, 2**0.5)["score"]
    """
    logit, flow = maps[0], maps[1:]
    table = spotiflow_maxima(logit, flow, np.zeros_like(logit), geometric_mask(float(alpha)), (2.0,), sigma, max_offset)
    del table["u_hat"]
    rows, cols = table["anchor_row"], table["anchor_col"]
    return table | {f"flow_{n}": flow[k, rows, cols].astype(np.float32) for k, n in enumerate("zyx")}


def _decode_shared(job: tuple[Any, ...]) -> list[dict[str, np.ndarray]]:
    name, first, alphas, sigma, max_offset = job
    if name not in _ATTACHED:
        if len(_ATTACHED) >= SLOTS:                    # buffers of an earlier call would keep their memory
            for block in _ATTACHED.values():
                block.close()
            _ATTACHED.clear()
        _ATTACHED[name] = shared_memory.SharedMemory(name)
    maps = np.ndarray((BATCH, *MAPS), np.float32, buffer=_ATTACHED[name].buf)
    return [decode_frame(maps[first + i], a, sigma, max_offset) for i, a in enumerate(alphas)]


class MapBuffers:
    """A fixed set of shared buffers, each for the maps of one batch.

    .. code-block:: python

        with MapBuffers(8) as buffers:
            slot = buffers.free.pop(); buffers.arrays[slot][:n] = maps
    """

    def __init__(self, slots: int) -> None:
        size = int(np.prod((BATCH, *MAPS))) * 4
        self.blocks = [shared_memory.SharedMemory(create=True, size=size) for _ in range(slots)]
        self.arrays = [np.ndarray((BATCH, *MAPS), np.float32, buffer=b.buf) for b in self.blocks]
        self.free = list(range(slots))

    def __enter__(self) -> MapBuffers:
        return self

    def __exit__(self, *_: object) -> None:
        self.arrays = []
        for b in self.blocks:
            b.close()
            b.unlink()


@torch.no_grad()
def write_proposals(s: Settings, model: torch.nn.Module, inputs: np.ndarray, alphas: np.ndarray, device: str,
                    pool: Executor | None, path: Path, positions: Sequence[int] | None = None) -> dict[str, Any]:
    """Write all proposals of ``positions`` of ``inputs`` (all by default); ``frame`` holds the position itself.

    The next batches are read ahead, the network runs, and the decoder works on finished batches in the background.
    The file gets its name only when it is complete.

    .. code-block:: python

        write_proposals(s, model, part.windows, alphas, "cuda", pool, path)["total"]
    """
    positions = np.arange(len(inputs)) if positions is None else np.asarray(positions, np.int64)
    sigma, limit = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    writer: pq.ParquetWriter | None = None
    tables: list[dict[str, np.ndarray]] = []
    counts: list[int] = []
    waiting: list[tuple[int, list[Any]]] = []
    batches = [positions[a:a + BATCH] for a in range(0, len(positions), BATCH)]

    def read(rows: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(inputs[rows], np.float32))[:, None]
        return x.pin_memory() if device.startswith("cuda") else x

    def flush() -> None:
        nonlocal writer, tables
        block = concat_frames(tables, positions[len(counts):len(counts) + len(tables)])
        counts.extend(len(t["anchor_row"]) for t in tables)
        tables = []
        arrow = pa.Table.from_pandas(block, preserve_index=False)
        writer = writer or pq.ParquetWriter(partial, arrow.schema, compression="zstd")
        writer.write_table(arrow)

    def collect(buffers: MapBuffers) -> None:
        slot, jobs = waiting.pop(0)
        for job in jobs:
            tables.extend(job.result() if isinstance(job, Future) else job)
        buffers.free.append(slot)
        if len(tables) >= BLOCK:
            flush()

    was = model.training
    model.eval()
    try:
        with MapBuffers(SLOTS if pool else 1) as buffers, ThreadPoolExecutor(2) as reader:
            ahead = [reader.submit(read, rows) for rows in batches[:3]]
            for k, rows in enumerate(batches):
                x = ahead.pop(0).result().to(device, non_blocking=True)
                if k + 3 < len(batches):
                    ahead.append(reader.submit(read, batches[k + 3]))
                angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
                out = model(x, angle, None, supervised=1)[0]
                maps = torch.cat([out["heatmaps"][0], out["flow"]], dim=1).float()
                while not buffers.free:
                    collect(buffers)
                slot = buffers.free.pop()
                torch.from_numpy(buffers.arrays[slot][:len(rows)]).copy_(maps)
                jobs = [(buffers.blocks[slot].name, a, alphas[rows[a:a + CHUNK]].tolist(), sigma, limit)
                        for a in range(0, len(rows), CHUNK)]
                waiting.append((slot, [pool.submit(_decode_shared, j) for j in jobs] if pool else [
                    [decode_frame(buffers.arrays[slot][j[1] + i], a, sigma, limit) for i, a in enumerate(j[2])]
                    for j in jobs]))
                while waiting and all(j.done() if isinstance(j, Future) else True for j in waiting[0][1]):
                    collect(buffers)
            while waiting:
                collect(buffers)
            if tables or writer is None:
                flush()
    finally:
        model.train(was)
        if writer is not None:
            writer.close()
    os.replace(partial, path)
    n = np.asarray(counts)
    return {"frames": len(n), "total": int(n.sum()), "median": float(np.median(n)) if len(n) else 0.0,
            "max": int(n.max(initial=0)), "empty_frames": int((n == 0).sum())}


def load_model(s: Settings, state: dict[str, Any], seed: int, device: str) -> torch.nn.Module:
    """A frozen detector in evaluation mode with verified weights (:func:`~bragg_spotiflow.round7.training.load_state`).

    .. code-block:: python

        load_model(s, load_state(s, "Mixed", 0), 0, "cuda")
    """
    model = detector_model(s, seed)
    model.load_state_dict(state["model"])
    return model.to(device).eval().requires_grad_(False)


def architecture(s: Settings, model: torch.nn.Module, device: str) -> dict[str, Any]:
    """Shapes, channels and parameter count from a real forward pass, for the protocol.

    .. code-block:: python

        architecture(s, model, "cuda")["heatmaps"]        # [[2, 1, 256, 256], ..., [2, 1, 32, 32]]
    """
    was = model.training
    model.eval()
    with torch.no_grad():
        x = torch.zeros((2, 1, *a7.SHAPE), device=device)
        out, features = model(x, torch.tensor([1.0, 4.0], device=device), None, supervised=4)
    model.train(was)
    return {"image": list(x.shape), "angle": [2], "heatmaps": [list(z.shape) for z in out["heatmaps"]],
            "flow": list(out["flow"].shape), "finest_features": list(features.shape), "supervised_levels": 4,
            "deployed_outputs": ["finest logits", "flow"], "parameters": sum(p.numel() for p in model.parameters()),
            "film": {k: list(m.state_dict()[next(iter(m.state_dict()))].shape) for k, m in model.films.items()}}


def proposals_path(s: Settings, arm: str, seed: int, part: str) -> Path:
    """Proposal table of a fit on a part (``primary``, ``additional`` or the ``training`` panel).

    .. code-block:: python

        proposals_path(s, "Mixed", 0, "primary").name        # 'Mixed-s0_primary.parquet'
    """
    return s.layout.proposals / f"{arm}-s{int(seed)}_{part}.parquet"


def deployed_list(table: pd.DataFrame, radius_px: float) -> pd.DataFrame:
    """The surviving detections of one frame as users read them: ``x`` is the column, ``y`` the row.

    ``confidence`` is the sigmoid of the raw logit. It ranks detections and is not a calibrated probability.

    .. code-block:: python

        deployed_list(table[table.frame == 0], 9.91)[["x", "y", "r_px", "logit", "confidence"]]
    """
    kept = table[table["suppressor_2"] < 0]
    logit = kept["score"].to_numpy(np.float64)
    return pd.DataFrame({"frame": kept["frame"].to_numpy(), "proposal": kept["site"].to_numpy(),
                         "x": kept["col"].to_numpy(), "y": kept["row"].to_numpy(), "r_px": radius_px, "logit": logit,
                         "confidence": 1.0 / (1.0 + np.exp(-logit)), "status": kept["status"].to_numpy()})


__all__ = ["BATCH", "MapBuffers", "architecture", "decode_frame", "deployed_list", "load_model", "proposals_path",
           "write_proposals"]
