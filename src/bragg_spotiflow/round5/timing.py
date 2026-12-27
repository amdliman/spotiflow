"""Inference time of each deployed path on fixed validation frames: detector, eight views and candidate heads.

.. code-block:: python

    latency(s, assets, model, {"R3": (head, stats)}, "cuda")
"""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import spotiflow_maxima
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.heads import Head, Standardizer, Tokens, score_tokens
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.predict import NMS_RADII, annotate
from bragg_spotiflow.round5.settings import Settings
from bragg_spotiflow.round5.tta import Views, averaged


def _clock(device: str) -> float:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def latency(s: Settings, assets: Assets, model: torch.nn.Module, heads: Mapping[str, tuple[Head, Standardizer]],
            device: str) -> pd.DataFrame:
    """Median milliseconds per frame, one frame at a time, of the network, the decoder and each head.

    ``decode`` is the single-process CPU decoder; ``annotate`` adds I, C and the diagnostic lattice fit.

    .. code-block:: python

        latency(s, assets, model, heads, "cuda").query("part == 'network'")
    """
    cfg = s.r5["timing"]
    frames = assets.frames("validation")
    positions = np.linspace(0, len(frames) - 1, min(int(cfg["frames"]), len(frames))).astype(int)
    kernels, views = Kernels.load(s.layout.measure / "kernels.npz"), Views(device)
    sigma, max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    times: dict[tuple[str, str], list[float]] = {}
    counts, peaks = [], {}

    def note(system: str, part: str, seconds: float, r: int) -> None:
        if r >= int(cfg["warmup_rounds"]):
            times.setdefault((system, part), []).append(1e3 * seconds)

    for r in range(int(cfg["warmup_rounds"]) + int(cfg["rounds"])):
        for p in positions:
            window = np.array(assets.inputs("validation")[p], np.float32)
            alpha = float(frames["alpha_mrad"].iloc[p])
            x = torch.from_numpy(window)[None, None].to(device)
            angle = torch.tensor([alpha], device=device)
            for system, views_n in (("B0", 1), ("B0.tta", 8)):
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                start = _clock(device)
                out = averaged(model, x, angle, views, float(s.r5["tta"]["min_flow_norm"]), views_n)
                note(system, "network", _clock(device) - start, r)
                if device.startswith("cuda"):
                    peaks[system] = max(peaks.get(system, 0), int(torch.cuda.max_memory_allocated()))
                start = time.perf_counter()
                z, flow = out["logits"][0].cpu().numpy(), out["flow"][0].cpu().numpy()
                table = spotiflow_maxima(z, flow, np.zeros_like(z), geometric_mask(alpha), NMS_RADII, sigma, max_offset)
                note(system, "decode", time.perf_counter() - start, r)
                if views_n == 1:
                    start = time.perf_counter()
                    own = annotate(table, window, int(alpha), kernels, s.r5["lattice"])
                    note("B0", "annotate", time.perf_counter() - start, r)
                    row, col = (torch.as_tensor(own[k].astype(np.int64), device=device)
                                for k in ("anchor_row", "anchor_col"))
                    vectors = out["features"][0][:, row, col].T.float().cpu().numpy()
                    frame = pd.DataFrame(own).assign(frame=0)
            counts.append(len(frame))
            tokens = Tokens.build(frame, vectors, np.array([alpha]), float(s.v2["inputs"]["log_offset"]))
            for name, (head, stats) in heads.items():
                start = _clock(device)
                score_tokens(s, head, tokens, stats, device)
                note(f"B0.{name}", "head", _clock(device) - start, r)
    return pd.DataFrame([{"system": system, "part": part, "median_ms_per_frame": float(np.median(v)),
                          "p95_ms_per_frame": float(np.percentile(v, 95)), "frames": len(positions), "samples": len(v),
                          "median_candidates": float(np.median(counts)), "max_candidates": int(np.max(counts)),
                          "peak_gpu_bytes": peaks.get(system),
                          "device": torch.cuda.get_device_name() if device.startswith("cuda") else device}
                         for (system, part), v in times.items()])
