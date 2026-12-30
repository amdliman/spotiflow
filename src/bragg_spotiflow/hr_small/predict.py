"""One prediction per validation frame and system: every heatmap maximum with its raw and its refined position.

The decoder is the one of the earlier rounds: 8-connected maxima of the finest raw logit, one suppression below 2 px
between raw positions, one reading of the flow at each maximum. Nothing is thresholded or capped, and suppressed maxima
stay in the table with the row of their suppressor. The batch size is free here; the Round 7 writer fixes it to 32.

Networks run in 32-bit floats, whatever precision they were trained in: a logit in bfloat16 has so few digits that many
pixels would tie.

.. code-block:: python

    model = load_model(s, "hrformer_s", "cuda")
    write_predictions(s, model, part, 16, "cuda", pool, table_path(s, "hrformer_s"))["frames"]
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import a7
from bragg_spotiflow.hr_small.models import build_model
from bragg_spotiflow.hr_small.settings import HRStudy
from bragg_spotiflow.hr_small.training import load_state
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.rotated.positions import map_table, statistics
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round7.arrays import Part

CHUNK = 4                                      # frames per decoder job
WAITING = 6                                    # batches whose maps may wait for the decoder
MAPS = (4, *a7.SHAPE)                          # the logit and the flow channels z, y, x


def sampled_layer(s: HRStudy) -> str:
    """The DCNv4 layer of the sampling figure: the last block on the full grid.

    .. code-block:: python

        sampled_layer(s)        # 'backbone.stages.2.1.branches.0.1.space.sample.offsets'
    """
    b = s.cfg["backbone"]
    return f"backbone.stages.2.{b['modules'][-1] - 1}.branches.0.{b['blocks'] - 1}.space.sample.offsets"


def table_path(s: HRStudy, system: str) -> Path:
    """The candidates of a system on the validation frames.

    .. code-block:: python

        table_path(s, "spotiflow").name        # 'spotiflow-s0_primary.parquet'
    """
    return s.layout.proposals / f"{system}-s{int(s.cfg['training']['seeds'][0])}_primary.parquet"


def load_model(s: HRStudy, system: str, device: str) -> torch.nn.Module:
    """A finished detector with its verified final weights, frozen and in evaluation mode.

    .. code-block:: python

        load_model(s, "hrvmamba_s", "cuda")
    """
    model = build_model(s, system)
    model.load_state_dict(load_state(s, system)["model"])
    return model.to(device).eval().requires_grad_(False)


def limits(s: HRStudy) -> tuple[float, float]:
    """Scale of the flow and the longest accepted correction, in pixels.

    .. code-block:: python

        limits(s)        # (1.0, 1.4142135623730951)
    """
    return float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])


def maps_of(model: torch.nn.Module, x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """The deployed forward pass: finest logit and flow ``(B, 4, H, W)``, without the three auxiliary heads.

    .. code-block:: python

        maps_of(model, x, angle)[:, 0]        # logits
    """
    with torch.inference_mode():
        out = model(x, angle, supervised=1)
        return torch.cat([out["heatmaps"][0], out["flow"]], dim=1)


# ---------------------------------------------------------------------------------------------------------------------
# Decoding beside the network
# ---------------------------------------------------------------------------------------------------------------------


def _decode(job: tuple[str, int, int, list[float], float, float]) -> list[dict[str, np.ndarray]]:
    """Decode some frames of a shared buffer that holds ``size`` maps (a pool task)."""
    name, size, first, alphas, sigma, limit = job
    block = shared_memory.SharedMemory(name)
    try:
        maps = np.ndarray((size, *MAPS), np.float32, buffer=block.buf)
        # Copies: no array may refer to the buffer after it is closed.
        own = np.array(maps[first:first + len(alphas)])
        del maps
    finally:
        block.close()
    return [map_table(m, a, sigma, limit) for m, a in zip(own, alphas, strict=True)]


@contextmanager
def _buffers(count: int, size: int) -> Iterator[list[tuple[shared_memory.SharedMemory, np.ndarray]]]:
    """Shared buffers for ``size`` maps each; they are removed in any case."""
    blocks = [shared_memory.SharedMemory(create=True, size=int(np.prod((size, *MAPS))) * 4) for _ in range(count)]
    try:
        yield [(b, np.ndarray((size, *MAPS), np.float32, buffer=b.buf)) for b in blocks]
    finally:
        for b in blocks:
            try:
                b.close()
            except BufferError:                # an exception still holds a view; the name is removed below anyway
                pass
            b.unlink()


def predict_tables(s: HRStudy, model: torch.nn.Module, windows: np.ndarray, alphas: np.ndarray, batch: int,
                   device: str, pool: Executor | None, positions: Sequence[int] | None = None,
                   shown: np.ndarray | None = None) -> pd.DataFrame:
    """The candidates of ``positions`` of ``windows`` (all by default); ``frame`` holds the position itself.

    ``shown`` replaces the angles that the network sees; masks and decoding always use the true ones.

    Raises
    ------
    RuntimeError
        If a frame is missing, repeated or out of order in the result.

    .. code-block:: python

        predict_tables(s, model, part.windows, alphas, 16, "cuda", pool)["frame"].nunique()
    """
    positions = np.arange(len(windows)) if positions is None else np.asarray(positions, np.int64)
    given = alphas if shown is None else shown
    batches, sigma_limit = [positions[a:a + batch] for a in range(0, len(positions), batch)], limits(s)
    tables: dict[int, dict[str, np.ndarray]] = {}
    waiting: list[tuple[int, list[tuple[np.ndarray, Any]]]] = []

    def read(rows: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(windows[rows], np.float32))[:, None]
        return x.pin_memory() if device.startswith("cuda") else x

    def collect() -> int:
        slot, jobs = waiting.pop(0)
        for rows, job in jobs:
            found = job.result() if isinstance(job, Future) else job
            for i, table in zip(rows.tolist(), found, strict=True):
                if i in tables:
                    raise RuntimeError(f"frame {i} was predicted twice")
                tables[i] = table
        return slot

    was = model.training
    model.eval()
    try:
        with _buffers(WAITING if pool else 1, batch) as buffers, ThreadPoolExecutor(2) as reader:
            free, ahead = list(range(len(buffers))), [reader.submit(read, rows) for rows in batches[:3]]
            for k, rows in enumerate(batches):
                x = ahead.pop(0).result().to(device, non_blocking=True)
                if k + 3 < len(batches):
                    ahead.append(reader.submit(read, batches[k + 3]))
                maps = maps_of(model, x, torch.as_tensor(given[rows].astype(np.float32), device=device))
                if not free:
                    free.append(collect())
                slot = free.pop()
                # The last batch may be smaller; only its own rows are written and read.
                torch.from_numpy(buffers[slot][1][:len(rows)]).copy_(maps)
                jobs = []
                for a in range(0, len(rows), CHUNK):
                    part = rows[a:a + CHUNK]
                    job = (buffers[slot][0].name, batch, a, alphas[part].tolist(), *sigma_limit)
                    jobs.append((part, pool.submit(_decode, job) if pool else _decode(job)))
                waiting.append((slot, jobs))
            while waiting:
                collect()
            buffers.clear()
    finally:
        model.train(was)
    if list(tables) != positions.tolist():
        raise RuntimeError("the predictions do not cover the requested frames once and in order")
    return concat_frames([tables[i] for i in positions.tolist()], positions.tolist())


def write_predictions(s: HRStudy, model: torch.nn.Module, part: Part, batch: int, device: str, pool: Executor | None,
                      path: Path) -> dict[str, Any]:
    """Write all candidates of a system on a part and return their counts.

    .. code-block:: python

        write_predictions(s, model, part, 16, "cuda", pool, path)["survivors"]
    """
    alphas = part.frames["alpha_mrad"].to_numpy(np.float64)
    table = predict_tables(s, model, part.windows, alphas, batch, device, pool, np.arange(len(alphas)))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_parquet(table, path)
    return {"frames": len(alphas), "kept_per_frame": float((table["suppressor_2"] < 0).sum() / len(alphas)),
            **statistics(table)}


def film_tables(s: HRStudy, model: torch.nn.Module, part: Part, positions: np.ndarray, batch: int, device: str,
                pool: Executor | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The angle diagnostic: the same frames with the true angle and with an exchanged one in the FiLM layers only.

    Images, masks, labels and decoding keep the true angle. The first table holds the candidates of both conditions
    (``shown_mrad`` tells them apart), the second the change of logits and flow direction of every frame.

    .. code-block:: python

        tables, changes = film_tables(s, model, part, positions, 16, "cuda", pool)
    """
    alphas = part.frames["alpha_mrad"].to_numpy(np.float64)
    swap = {float(k): float(v) for k, v in s.cfg["film_swap"].items()}
    shown = np.array([swap[a] for a in alphas])
    found = [predict_tables(s, model, part.windows, alphas, batch, device, pool, positions, angle).assign(
        shown_mrad=lambda t, a=angle: a[t["frame"]], exchanged=k == 1) for k, angle in enumerate((alphas, shown))]
    rows = []
    for a in range(0, len(positions), batch):
        own = positions[a:a + batch]
        x = torch.from_numpy(np.array(part.windows[own], np.float32))[:, None].to(device)
        true, other = (maps_of(model, x, torch.as_tensor(v[own].astype(np.float32), device=device)).cpu().numpy()
                       for v in (alphas, shown))
        for i, frame in enumerate(own):
            inside = geometric_mask(float(alphas[frame]))
            d = (other[i] - true[i])[:, inside]
            cosine = np.clip((other[i, 1:] * true[i, 1:]).sum(axis=0)[inside], -1.0, 1.0)
            rows.append({"frame": int(frame), "alpha_mrad": alphas[frame], "shown_mrad": shown[frame],
                         "logit_rms": float(np.sqrt(np.mean(d[0] ** 2))), "logit_mean": float(d[0].mean()),
                         "logit_max": float(np.abs(d[0]).max()),
                         "flow_degrees_mean": float(np.degrees(np.arccos(cosine)).mean())})
    return pd.concat(found, ignore_index=True), pd.DataFrame(rows)


def example_maps(s: HRStudy, model: torch.nn.Module, part: Part, positions: np.ndarray, device: str
                 ) -> dict[str, np.ndarray]:
    """All four heatmaps and the flow of the preselected example frames, for the figures only.

    A model with DCNv4 also gives the nine learned sampling positions ``points`` (row, column) and their ``weights``
    of every channel group, at one pixel per frame: that of its highest-ranked candidate. They come from the second
    block of the finest branch in the last fusion module (stage 4).

    .. code-block:: python

        example_maps(s, model, part, positions, "cuda")["level_0"].shape        # (7, 256, 256)
    """
    alphas, kept = part.frames["alpha_mrad"].to_numpy(np.float64), []
    layer = next((m for name, m in model.named_modules() if name == sampled_layer(s)), None)
    handle = None if layer is None else layer.register_forward_hook(lambda _, __, out: kept.append(out[0].cpu()))
    out: dict[str, list[np.ndarray]] = {}
    try:
        for i in positions.tolist():
            x = torch.from_numpy(np.array(part.windows[i:i + 1], np.float32))[:, None].to(device)
            with torch.inference_mode():
                found = model(x, torch.tensor([alphas[i]], dtype=torch.float32, device=device))
            row = {f"level_{k}": z[0, 0].cpu().numpy() for k, z in enumerate(found["heatmaps"])}
            row["flow"] = found["flow"][0].cpu().numpy()
            if layer is not None:
                table = map_table(np.concatenate([row["level_0"][None], row["flow"]]), float(alphas[i]), *limits(s))
                r, c = (int(table[k][0]) if len(table["score"]) else 128 for k in ("anchor_row", "anchor_col"))
                own = kept.pop()[r, c].numpy()
                groups = own[:len(own) // 27 * 27].reshape(-1, 27)
                k = np.arange(9)
                row |= {"pixel": np.array([r, c]), "weights": groups[:, 18:], "points": np.stack(
                    [r + k % 3 - 1 + groups[:, 1:18:2], c + k // 3 - 1 + groups[:, 0:18:2]], axis=-1)}
            for name, v in row.items():
                out.setdefault(name, []).append(v)
    finally:
        if handle is not None:
            handle.remove()
    return {"frames": np.asarray(positions)} | {k: np.stack(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Latency and agreement between batch sizes
# ---------------------------------------------------------------------------------------------------------------------


def latency_rows(s: HRStudy, model: torch.nn.Module, part: Part, positions: np.ndarray, batches: Sequence[int],
                 device: str, repeats: int = 30) -> list[dict[str, Any]]:
    """Milliseconds per frame from the measured plane in memory to the maps and to the ranked list, in one process.

    The network time includes the input window and both transfers and ends when the maps are in host memory. Decoding
    runs on one core. Every repeat takes the next frames of ``positions``; five repeats before them warm up.

    .. code-block:: python

        latency_rows(s, model, part, positions, [1, 16], "cuda")[0]["with_decoding_median_ms"]
    """
    c, cuda, alphas = s.v2["inputs"], device.startswith("cuda"), part.frames["alpha_mrad"].to_numpy(np.float64)
    # The window is inverted, so that making it is part of the measured time.
    raw = np.float32(c["log_offset"]) * np.expm1(np.array(part.windows[positions], np.float32)
                                                 * np.log1p(np.float32(c["log_ceiling"] / c["log_offset"])))
    rows = []
    for n in batches:
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        network, total = [], []
        for r in range(-5, repeats):
            own = np.arange(r * n, (r + 1) * n) % len(positions)
            plane, alpha = raw[own], alphas[positions[own]]
            start = time.perf_counter()
            x = torch.from_numpy(log_window(plane, c["log_offset"], c["log_ceiling"]))[:, None].to(device)
            maps = maps_of(model, x, torch.as_tensor(alpha.astype(np.float32), device=device)).cpu().numpy()
            middle = time.perf_counter()
            few = min(n, 2)                                        # decoding costs the GPU time of this job
            for i in range(few):
                map_table(maps[i], float(alpha[i]), *limits(s))
            end = time.perf_counter()
            if r >= 0:
                network.append(1e3 * (middle - start) / n)
                total.append(network[-1] + 1e3 * (end - middle) / few)
        rows.append({"batch": int(n), "repeats": repeats, "network_median_ms": float(np.median(network)),
                     "network_p90_ms": float(np.quantile(network, 0.9)),
                     "with_decoding_median_ms": float(np.median(total)),
                     "with_decoding_p90_ms": float(np.quantile(total, 0.9)),
                     "network_frames_per_second": float(1e3 / np.mean(network)),
                     "peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None})
    return rows


def batch_agreement(s: HRStudy, model: torch.nn.Module, windows: np.ndarray, alphas: np.ndarray, batch: int,
                    device: str) -> dict[str, float]:
    """Difference between maps made in batches of ``batch``, the last one incomplete, and one frame at a time.

    .. code-block:: python

        batch_agreement(s, model, windows[:35], alphas[:35], 16, "cuda")["logit_rms"]
    """
    def run(size: int) -> np.ndarray:
        out = []
        for a in range(0, len(windows), size):
            x = torch.from_numpy(np.array(windows[a:a + size], np.float32))[:, None].to(device)
            out.append(maps_of(model, x, torch.as_tensor(alphas[a:a + size].astype(np.float32), device=device))
                       .cpu().numpy())
        return np.concatenate(out)

    one, many = run(1), run(batch)
    d = many.astype(np.float64) - one
    where = [[{(int(r), int(c)) for r, c in zip(t["anchor_row"], t["anchor_col"], strict=True)}
              for t in (map_table(m[i], float(alphas[i]), *limits(s)) for m in (one, many))] for i in range(len(one))]
    shared, either = sum(len(a & b) for a, b in where), sum(len(a | b) for a, b in where)
    return {"frames": len(one), "logit_rms": float(np.sqrt(np.mean(d[:, 0] ** 2))),
            "logit_max": float(np.abs(d[:, 0]).max()), "flow_rms": float(np.sqrt(np.mean(d[:, 1:] ** 2))),
            "flow_max": float(np.abs(d[:, 1:]).max()), "same_maxima": shared / either if either else 1.0}


__all__ = ["batch_agreement", "example_maps", "film_tables", "latency_rows", "limits", "load_model",
           "maps_of", "predict_tables", "sampled_layer", "table_path", "write_predictions"]
