"""Reference-free inference of both systems: every raw maximum of a split, once, for all later decoder settings.

Inputs are the measured frame and its convergence angle (which fixes the shared geometry), plus the vacuum probe for
FCU-Net. No label, count or other frame reaches a function of this module.

.. code-block:: python

    with decode_pool(16) as pool:
        table = spotiflow_table(s, model, head, open_inputs(s.layout, "validation"), alphas, "cuda", pool)
        table, spread = fcunet_table(s, net, frames, "cuda", pool, maps_path=None)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import build_model
from bragg_spotiflow.round2.network import forward_shared, strength_head
from bragg_spotiflow.round3.fcunet_port import FCUNet, average_passes
from bragg_spotiflow.round3.frames import read_raw
from bragg_spotiflow.round3.maxima import concat_frames, fcunet_maxima, spotiflow_maxima
from bragg_spotiflow.round3.settings import Settings

MAX_PENDING = 64             # decode jobs kept in memory at once


def _spotiflow_chunk(job: tuple[Any, ...]) -> list[dict[str, np.ndarray]]:
    alphas, logits, flows, us, radii, sigma, max_offset = job
    return [spotiflow_maxima(z, f, u, geometric_mask(float(a)), radii, sigma, max_offset)
            for a, z, f, u in zip(alphas, logits, flows, us, strict=True)]


def _fcunet_chunk(job: tuple[Any, ...]) -> list[dict[str, np.ndarray]]:
    alphas, maps, radii, contrast, factor = job
    return [fcunet_maxima(m, geometric_mask(float(a)), radii, contrast, factor)
            for a, m in zip(alphas, maps, strict=True)]


class _Queue:
    """Ordered results of decode jobs with a bounded number in flight; runs them at once without a pool."""

    def __init__(self, pool: Executor | None, work: Any) -> None:
        self.pool, self.work, self.pending, self.tables = pool, work, [], []

    def put(self, job: tuple[Any, ...]) -> None:
        if self.pool is None:
            self.tables += self.work(job)
            return
        self.pending.append(self.pool.submit(self.work, job))
        while len(self.pending) > MAX_PENDING:
            self.tables += self.pending.pop(0).result()

    def finish(self) -> list[dict[str, np.ndarray]]:
        futures: list[Future] = self.pending
        self.pending = []
        for f in futures:
            self.tables += f.result()
        return self.tables


def decoder(s: Settings) -> tuple[tuple[float, ...], float, float]:
    """NMS radii, flow scale and largest flow offset.

    .. code-block:: python

        decoder(s)   # ((2.0, 3.0), 1.0, 1.4142)
    """
    return (tuple(map(float, s.r3["decode"]["nms_px"])), float(s.v2["loss"]["sigma_px"]),
            float(s.v2["decode"]["max_offset_px"]))


def load_checkpoint(s: Settings, path: Path, device: str) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Detector and strength readout of a saved epoch, in evaluation mode.

    .. code-block:: python

        model, head = load_checkpoint(s, s.layout.fits / "E4-s0/epochs/e008.pt", "cuda")
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, _ = build_model(s.v2, "random", int(ck["seed"]))
    head = strength_head(int(model._backbone.out_channels_list[0]), int(s.r3["strength"]["hidden"]), 0)
    model.load_state_dict(ck["model"])
    head.load_state_dict(ck["head"])
    return model.to(device).eval(), head.to(device).eval()


@torch.no_grad()
def spotiflow_maps(model: torch.nn.Module, head: torch.nn.Module, windows: np.ndarray, device: str
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finest logits ``(n, H, W)``, flow ``(n, 3, H, W)`` and strength map ``u`` of preprocessed windows.

    .. code-block:: python

        logits, flow, u = spotiflow_maps(model, head, inputs[:8], "cuda")
    """
    x = torch.from_numpy(np.array(windows, dtype=np.float32, copy=True))[:, None].to(device)
    out, features = forward_shared(model, x)
    return (out["heatmaps"][0][:, 0].float().cpu().numpy(), out["flow"].float().cpu().numpy(),
            head(features)[:, 0].float().cpu().numpy())


def spotiflow_table(s: Settings, model: torch.nn.Module, head: torch.nn.Module, inputs: np.ndarray,
                    alphas: np.ndarray, device: str, pool: Executor | None, batch: int = 32) -> pd.DataFrame:
    """Raw maxima of every frame of ``inputs`` (the model returns to its previous mode afterwards).

    .. code-block:: python

        spotiflow_table(s, model, head, x, frames.alpha_mrad.to_numpy(), "cuda", pool)
    """
    modes = model.training, head.training
    model.eval()
    head.eval()
    queue = _Queue(pool, _spotiflow_chunk)
    for a in range(0, len(inputs), batch):
        queue.put((alphas[a:a + batch], *spotiflow_maps(model, head, inputs[a:a + batch], device), *decoder(s)))
    model.train(modes[0])
    head.train(modes[1])
    return concat_frames(queue.finish(), range(len(inputs)))


def fcunet_table(s: Settings, net: FCUNet, frames: pd.DataFrame, device: str, pool: Executor | None,
                 maps_path: Path | None) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Raw maxima of the five-pass average of every frame, the pass-to-pass spread per frame and the timing.

    Raw planes are read ahead in threads. The averaged maps are written to ``maps_path`` (float32, one per frame), so
    peak extraction and ranking can be repeated without the network.

    .. code-block:: python

        table, spread, seconds = fcunet_table(s, net, frames, "cuda", pool, folder / "validation_maps.npy")
    """
    f = s.r3["fcunet"]
    batch, ids, alphas = int(f["batch"]), frames["frame_id"].to_numpy(), frames["alpha_mrad"].to_numpy()
    # Whole files are read once: batches follow the file order, results are written at the frame's own position.
    order = np.argsort(frames["rel_path"].to_numpy(), kind="stable")
    store = np.empty((len(frames), 256, 256), np.float32) if maps_path is None else np.lib.format.open_memmap(
        maps_path.with_suffix(".tmp"), mode="w+", dtype=np.float32, shape=(len(frames), 256, 256))
    spread = np.empty((len(frames), 3))
    chunks = [order[a:a + batch] for a in range(0, len(order), batch)]
    seconds = {"network": 0.0, "wait_for_input": 0.0}
    start = time.time()
    with ThreadPoolExecutor(3) as readers:
        ahead: list[Future] = []
        todo = iter(chunks)
        for chunk in chunks:
            while len(ahead) < 4 and (nxt := next(todo, None)) is not None:
                ahead.append(readers.submit(read_raw, s, frames.iloc[nxt], ("dataMeas",), 8))
            t0 = time.time()
            raw = ahead.pop(0).result()
            t1 = time.time()
            mean, std = average_passes(net, torch.from_numpy(raw["dataMeas"]).to(device),
                                       torch.from_numpy(raw["dataProbe"]).to(device), ids[chunk], int(f["passes"]))
            mean, std = mean.cpu().numpy(), std.cpu().numpy()
            seconds["wait_for_input"] += t1 - t0
            seconds["network"] += time.time() - t1
            if not np.isfinite(mean).all():
                raise FloatingPointError("FCU-Net produced non-finite values")
            store[chunk] = mean
            rms = np.sqrt((mean.astype(np.float64) ** 2).mean(axis=(1, 2)))
            pass_rms = np.sqrt((std.astype(np.float64) ** 2).mean(axis=(1, 2)))
            spread[chunk] = np.column_stack([rms, pass_rms, mean.max(axis=(1, 2))])
    table = maxima_of_maps(s, store, alphas, pool)
    seconds["total"] = time.time() - start
    if maps_path is not None:
        store.flush()
        del store
        maps_path.with_suffix(".tmp").replace(maps_path)
    per_frame = pd.DataFrame(spread, columns=["map_rms", "pass_std_rms", "map_max"]).assign(frame_id=ids)
    return table, per_frame, seconds


def maxima_of_maps(s: Settings, maps: np.ndarray, alphas: Sequence[int], pool: Executor | None, chunk: int = 16
                   ) -> pd.DataFrame:
    """Uncapped maxima of averaged FCU-Net maps with native refinement and all ranking scores.

    .. code-block:: python

        maxima_of_maps(s, np.load("validation_maps.npy", mmap_mode="r"), alphas, pool)
    """
    f, radii = s.r3["fcunet"], decoder(s)[0]
    queue = _Queue(pool, _fcunet_chunk)
    for a in range(0, len(maps), chunk):
        queue.put((alphas[a:a + chunk], np.array(maps[a:a + chunk]), radii, f["contrast"], int(f["upsample_factor"])))
    return concat_frames(queue.finish(), range(len(maps)))
