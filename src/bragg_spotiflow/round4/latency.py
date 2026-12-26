"""Inference time of the deployed path on one GPU: preprocessing, detector and end to end, at batch 1 and 32.

Every round runs all arms on the same raw frames, so drifts hit them alike; the first rounds are discarded and GPU work
is synchronized before each clock read. Preprocessing is the log window, the probe normalization and the transfer; the
detector is the forward pass with the strength readout; end to end adds the CPU decode of every raw maximum.

.. code-block:: python

    table = measure(s, {"M0": (model, head), "M5": (m5, h5)}, meas, probes, alphas, "cuda")
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import spotiflow_maxima
from bragg_spotiflow.round4.predict import NMS_RADII
from bragg_spotiflow.round4.settings import Settings


def _sync(device: str) -> float:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def _once(s: Settings, model: torch.nn.Module, head: torch.nn.Module, meas: np.ndarray, probes: np.ndarray,
          alphas: np.ndarray, device: str) -> tuple[float, float, float]:
    """Seconds of preprocessing, detector and the whole pass of one batch."""
    inp = s.v2["inputs"]
    start = _sync(device)
    window = log_window(meas, inp["log_offset"], inp["log_ceiling"])
    x = torch.from_numpy(window)[:, None].to(device)
    angle = torch.from_numpy(alphas.astype(np.float32)).to(device)
    probe = None
    if model.needs_probe:
        probe = torch.from_numpy(probes).to(device)[:, None]
        probe = probe / probe.amax(dim=(1, 2, 3), keepdim=True)
    ready = _sync(device)
    vector = model.embed_probe(probe) if probe is not None else None
    out, features = model(x, angle, vector, supervised=1)
    u = head(features)[:, 0]
    logits = out["heatmaps"][0][:, 0]
    done = _sync(device)
    z, flow, strength = logits.float().cpu().numpy(), out["flow"].float().cpu().numpy(), u.float().cpu().numpy()
    sigma, max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    for i, a in enumerate(alphas):
        spotiflow_maxima(z[i], flow[i], strength[i], geometric_mask(float(a)), NMS_RADII, sigma, max_offset)
    return ready - start, done - ready, time.perf_counter() - start


def measure(s: Settings, arms: Mapping[str, tuple[torch.nn.Module, torch.nn.Module]], meas: np.ndarray,
            probes: np.ndarray, alphas: np.ndarray, device: str) -> list[dict[str, Any]]:
    """Median milliseconds per frame of each arm; ``meas`` are raw linear frames, ``probes`` their vacuum probes.

    .. code-block:: python

        measure(s, arms, meas, probes, alphas, "cuda")[0]["batch1_detector_ms"]
    """
    cfg = s.r4["timing"]
    rounds, warmup, n = int(cfg["rounds"]), int(cfg["warmup_rounds"]), len(meas)
    for model, head in arms.values():
        model.eval()
        head.eval()
    single: dict[str, list[tuple[float, float, float]]] = {a: [] for a in arms}
    batch: dict[str, list[tuple[float, float, float]]] = {a: [] for a in arms}
    for r in range(warmup + rounds):
        for name, (model, head) in arms.items():
            times = [_once(s, model, head, meas[i:i + 1], probes[i:i + 1], alphas[i:i + 1], device) for i in range(n)]
            whole = _once(s, model, head, meas, probes, alphas, device)
            if r >= warmup:
                single[name] += times
                batch[name].append(tuple(t / n for t in whole))
    out = []
    for name in arms:
        row: dict[str, Any] = {"arm": name, "frames": n, "rounds": rounds, "warmup_rounds": warmup,
                               "device": torch.cuda.get_device_name() if device.startswith("cuda") else device}
        for label, values in (("batch1", single[name]), ("batch32", batch[name])):
            median = np.median(np.asarray(values), axis=0) * 1e3
            row |= {f"{label}_preprocess_ms": float(median[0]), f"{label}_detector_ms": float(median[1]),
                    f"{label}_end_to_end_ms": float(median[2])}
        out.append(row)
    return out
