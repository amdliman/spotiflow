"""Predictions of the fitted systems on the scored frames, and what a prediction costs.

Every learned system gives one list of candidates with a raw and a refined position (:mod:`.positions`) and one 2 px
suppression from the raw positions. The maxima of Spotiflow come from the writer of Round 7, which also reads the flow
at each of them. Scores are raw logits. Nothing is thresholded.

.. code-block:: python

    arm = load_arm(s, "diffusion", 0, "cuda")
    write_predictions(s, arm, load_part(s, "primary"), "cuda", pool, path)["total"]
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.rotated.arms import CenterArm, make_arm
from bragg_spotiflow.rotated.positions import complete, map_table, query_table, query_tables, statistics
from bragg_spotiflow.rotated.settings import CENTERS, Study
from bragg_spotiflow.rotated.training import Arm, load_state, queries
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.predict import BATCH, proposals_path, write_proposals
from bragg_spotiflow.roundb.headpart import alphas_of


def load_arm(s: Study, system: str, seed: int, device: str) -> Arm:
    """A finished system with its verified final weights in evaluation mode; its optimizer is never used.

    .. code-block:: python

        load_arm(s, "ordinary", 1, "cuda").queries
    """
    state = load_state(s, system, seed)
    # Every weight is replaced at once, so the starting weights of the empty copy do not matter.
    first = load_state(s, "shared", seed)["model"] if system in CENTERS else state["model"]
    arm = make_arm(s, system, seed, 1, device, queries(s) if system in CENTERS else None, first)
    arm.model.load_state_dict(state["model"])
    arm.model.eval().requires_grad_(False)
    return arm


def write_predictions(s: Study, arm: Arm, part: Part, device: str, pool: Executor | None, path: Path
                      ) -> dict[str, Any]:
    """All candidates of a system on a part in ranked form; the diffusion detectors use start 0.

    The record counts the candidates, why the flow of some was not used, and candidates on the same pixel.

    .. code-block:: python

        write_predictions(s, arm, part, "cuda", pool, proposals_path(s, "ordinary", 0, "primary"))["survivors"]
    """
    limits, alphas = _limits(s), alphas_of(part)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(arm, CenterArm):
        table = concat_frames(_query_lists(arm, part, alphas, limits, device, pool), range(len(alphas)))
    else:
        native = path.with_name(f".{path.stem}.native.parquet")
        # A part cut to its first frames, as for the timing, still has the windows of all of them.
        write_proposals(s, arm.model, part.windows, alphas, device, pool, native, positions=np.arange(len(alphas)))
        table = complete(pd.read_parquet(native), alphas, *limits)
        native.unlink()
    atomic_parquet(table, path)
    return {"frames": len(alphas), "queries": getattr(arm, "queries", None),
            "kept_per_frame": float((table["suppressor_2"] < 0).sum() / len(alphas)), **statistics(table)}


def _limits(s: Study) -> tuple[float, float]:
    """Scale of the flow and the longest accepted offset, in pixels."""
    return float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])


def _query_lists(arm: CenterArm, part: Part, alphas: np.ndarray, limits: tuple[float, float], device: str,
                 pool: Executor | None) -> list[dict[str, np.ndarray]]:
    """The query tables of all frames; batches are read ahead and tables are made beside the network."""
    names, waiting = part.frames["frame_id"].to_numpy(object), []
    groups = [np.arange(a, min(a + BATCH, len(alphas))) for a in range(0, len(alphas), BATCH)]

    def read(rows: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(part.windows[rows], np.float32))[:, None]
        return x.pin_memory() if device.startswith("cuda") else x

    with ThreadPoolExecutor(2) as reader:
        ahead = [reader.submit(read, g) for g in groups[:3]]
        for k, rows in enumerate(groups):
            x = ahead.pop(0).result().to(device, non_blocking=True)
            if k + 3 < len(groups):
                ahead.append(reader.submit(read, groups[k + 3]))
            angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
            out = arm.predict(x, angle, names[rows].tolist())
            job = (*(v.float().cpu().numpy() for v in out), alphas[rows], *limits)
            waiting.append(pool.submit(query_tables, job) if pool else query_tables(job))
    return [t for w in waiting for t in (w.result() if isinstance(w, Future) else w)]


# ---------------------------------------------------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------------------------------------------------


def network_of(arm: Arm, names: Sequence[str]) -> Callable[[torch.Tensor, torch.Tensor], list[np.ndarray]]:
    """The deployed forward pass of a system, from input windows on the device to arrays in host memory.

    .. code-block:: python

        network_of(arm, ids)(x, angle)[0].shape
    """
    @torch.no_grad()
    def run(x: torch.Tensor, angle: torch.Tensor) -> list[np.ndarray]:
        if isinstance(arm, CenterArm):
            return [v.float().cpu().numpy() for v in arm.predict(x, angle, names[:len(x)])]
        out = arm.model(x, angle, None, supervised=1)[0]
        return [torch.cat([out["heatmaps"][0], out["flow"]], dim=1).float().cpu().numpy()]

    return run


def decode_one(s: Study, output: Sequence[np.ndarray], i: int, alpha: float) -> dict[str, np.ndarray]:
    """The final list of frame ``i`` of a network output, on one core.

    .. code-block:: python

        decode_one(s, output, 0, 4.0)["row"]
    """
    own = [v[i] for v in output]
    return (query_table if len(own) == 3 else map_table)(*own, alpha, *_limits(s))


def fitted_latency(s: Study, arm: Arm, part: Part, device: str, positions: np.ndarray, batches: Sequence[int],
                   rounds: int) -> list[dict[str, Any]]:
    """Milliseconds per frame from the measured plane in memory to the ranked list, in one process.

    The network time includes the input window and both transfers. Decoding runs on one core. The first round of each
    batch size warms up and is dropped; peak memory covers the network only.

    .. code-block:: python

        fitted_latency(s, arm, part, "cuda", np.arange(32), [1, 32], 5)[0]["network_ms"]
    """
    c, cuda = s.v2["inputs"], device.startswith("cuda")
    alphas = alphas_of(part)[positions]
    # The window is inverted, so that making it is part of the measured time.
    raw = np.float32(c["log_offset"]) * np.expm1(np.array(part.windows[positions], np.float32)
                                                 * np.log1p(np.float32(c["log_ceiling"] / c["log_offset"])))
    run, rows = network_of(arm, part.frames["frame_id"].to_numpy(object)[positions].tolist()), []
    for n in batches:
        n = min(int(n), len(positions))
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        network, decoder = [], []
        for r in range(rounds + 1):
            t0 = time.perf_counter()
            x = torch.from_numpy(log_window(raw[:n], c["log_offset"], c["log_ceiling"]))[:, None].to(device)
            out = run(x, torch.as_tensor(alphas[:n].astype(np.float32), device=device))
            t1 = time.perf_counter()
            few = min(n, 4)                                        # the decoder costs the GPU time of this job
            for i in range(few):
                decode_one(s, out, i, float(alphas[i]))
            if r:
                network.append((t1 - t0) / n)
                decoder.append((time.perf_counter() - t1) / few)
        rows.append({"batch": n, "network_ms": 1e3 * float(np.median(network)),
                     "decoder_ms": 1e3 * float(np.median(decoder)),
                     "peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None})
    return rows


__all__ = ["decode_one", "fitted_latency", "load_arm", "network_of", "proposals_path", "write_predictions"]
