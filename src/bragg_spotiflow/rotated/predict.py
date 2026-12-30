"""Predictions of the fitted systems on the scored frames, and what a prediction costs.

Spotiflow is decoded by :func:`bragg_spotiflow.round7.predict.write_proposals`, a center detector by the writer of
Round B; both tables have the same form and the same 2 px suppression. Scores are raw logits. Nothing is thresholded.

.. code-block:: python

    arm = load_arm(s, "diffusion", 0, "cuda")
    write_predictions(s, arm, load_part(s, "primary"), "cuda", pool, path)["total"]
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.rotated.arms import CenterArm, make_arm
from bragg_spotiflow.rotated.settings import CENTERS, Study
from bragg_spotiflow.rotated.training import Arm, load_state, queries
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.predict import decode_frame, proposals_path, write_proposals
from bragg_spotiflow.roundb.arms import center_table
from bragg_spotiflow.roundb.headpart import alphas_of
from bragg_spotiflow.roundb.infer import write_centers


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


@dataclass
class _Named:
    """A center detector that is asked by frame number, as the writer of Round B does, and answers by frame ID."""

    arm: CenterArm
    names: np.ndarray

    @property
    def queries(self) -> int:
        return self.arm.queries

    def predict(self, x: torch.Tensor, angle: torch.Tensor, rows: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.arm.predict(x, angle, self.names[rows].tolist())


def write_predictions(s: Study, arm: Arm, part: Part, device: str, pool: Executor | None, path: Path
                      ) -> dict[str, Any]:
    """All proposals of a system on a part in ranked form; the diffusion detectors use start 0.

    .. code-block:: python

        write_predictions(s, arm, part, "cuda", pool, proposals_path(s, "ordinary", 0, "primary"))["frames"]
    """
    if isinstance(arm, CenterArm):
        return write_centers(_Named(arm, part.frames["frame_id"].to_numpy(object)), part, device, pool, path)
    # A part cut to its first frames, as for the timing, still has the windows of all of them.
    return write_proposals(s, arm.model, part.windows, alphas_of(part), device, pool, path,
                           positions=np.arange(len(part.frames)))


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
    if len(output) == 2:
        return center_table(output[0][i], output[1][i], alpha)
    return decode_frame(output[0][i], alpha, float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"]))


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
