"""Label-free inference: every raw maximum of the finest heatmap of measured frames, their probes and angles.

The decoder is Round 3's (:func:`bragg_spotiflow.round3.maxima.spotiflow_maxima`): logit maxima inside the frame's
geometry, flow refinement up to sqrt(2) px and a strict 2 px anchor suppression (which removes nothing). Nothing is
thresholded or capped, so every ranked quantity can be recomputed from the table.

.. code-block:: python

    table = predict_table(s, model, head, inputs, alphas, probe_ids, probes, "cuda", pool)
    one = detect(s, model, head, meas, probe, 2.0, threshold=0.3)     # one raw measured frame
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Executor, Future
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import concat_frames, spotiflow_maxima
from bragg_spotiflow.round4.settings import Settings

MAX_PENDING = 64          # decode jobs kept in memory at once
BATCH = 32
NMS_RADII = (2.0,)        # the strict 2 px anchor suppression of E4


def _chunk(job: tuple[Any, ...]) -> list[dict[str, np.ndarray]]:
    alphas, logits, flows, us, sigma, max_offset, min_score = job
    out = []
    for a, z, f, u in zip(alphas, logits, flows, us, strict=True):
        table = spotiflow_maxima(z, f, u, geometric_mask(float(a)), NMS_RADII, sigma, max_offset)
        if min_score is not None:
            keep = table["score"] >= min_score
            table = {k: v[keep] for k, v in table.items()}
        out.append(table)
    return out


def probe_vectors(model: torch.nn.Module, probes: torch.Tensor | None, ids: torch.Tensor) -> torch.Tensor | None:
    """Probe embedding of every example, encoding each distinct probe of the batch once.

    .. code-block:: python

        vectors = probe_vectors(model, bank, batch["probe_id"])      # (B, 32) or None
    """
    if not model.needs_probe:
        return None
    unique, inverse = torch.unique(ids, return_inverse=True)
    return model.embed_probe(probes[unique])[inverse]


@torch.no_grad()
def predict_table(s: Settings, model: torch.nn.Module, head: torch.nn.Module, inputs: np.ndarray, alphas: np.ndarray,
                  probe_ids: np.ndarray, probes: torch.Tensor | None, device: str, pool: Executor | None,
                  positions: np.ndarray | None = None, batch: int = BATCH, equal_gates: bool = False,
                  capture: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
                  min_score: float | None = None, geometry_alphas: np.ndarray | None = None) -> pd.DataFrame:
    """Raw maxima of the frames ``positions`` of ``inputs`` (all by default); ``frame`` numbers follow that order.

    ``min_score`` drops maxima below it (only for the teacher cache, which uses nothing below its cutoff).
    ``geometry_alphas`` sets the decoder's beam and border mask when it differs from the angle given to the model (only
    for the wrong-angle control).

    ``alphas`` and ``probe_ids`` cover all of ``inputs``; ``probes`` are the normalized distinct probes ``(K, 1, H,
    W)``. ``capture(frames, maps)`` receives the finest logits, gate weights and features of every batch.

    .. code-block:: python

        predict_table(s, model, head, x, alphas, bank.index, bank.normalized(), "cuda", pool)
    """
    positions = np.arange(len(inputs)) if positions is None else np.asarray(positions, np.int64)
    sigma, max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    modes = model.training, head.training
    model.eval()
    head.eval()
    bank = None if probes is None else probes.to(device)
    pending: list[Future] = []
    tables: list[dict[str, np.ndarray]] = []
    for a in range(0, len(positions), batch):
        rows = positions[a:a + batch]
        x = torch.from_numpy(np.array(inputs[rows], np.float32))[:, None].to(device, non_blocking=True)
        angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
        vector = None
        if model.needs_probe:
            vector = probe_vectors(model, bank, torch.as_tensor(probe_ids[rows], device=device))
        out, features = model(x, angle, vector, supervised=1, equal_gates=equal_gates)
        logits = out["heatmaps"][0][:, 0].float()
        u = head(features)[:, 0].float()
        if capture is not None:
            capture(np.arange(a, a + len(rows)), {"logits": logits, "features": features,
                                                  "gates": model.gate_weights})
        job = ((alphas if geometry_alphas is None else geometry_alphas)[rows], logits.cpu().numpy(),
               out["flow"].float().cpu().numpy(), u.cpu().numpy(), sigma,
               max_offset, min_score)
        if pool is None:
            tables += _chunk(job)
            continue
        pending.append(pool.submit(_chunk, job))
        while len(pending) > MAX_PENDING:
            tables += pending.pop(0).result()
    for future in pending:
        tables += future.result()
    model.train(modes[0])
    head.train(modes[1])
    return concat_frames(tables, range(len(positions)))


def detect(s: Settings, model: torch.nn.Module, head: torch.nn.Module, meas: np.ndarray, probe: np.ndarray | None,
           angle_mrad: float, threshold: float = -np.inf) -> pd.DataFrame:
    """Detections of one raw measured frame from the frame, its vacuum probe and its convergence semiangle in mrad.

    Nothing else enters: no labels, potentials, thickness, material or neighboring frames. The geometry that the
    decoder restricts to is the frozen beam and border mask of the frame's angle.

    .. code-block:: python

        detect(s, model, head, f["dataMeas"][:, :, t], f["dataProbe"][()], 2.0, threshold=0.0)
    """
    device = next(model.parameters()).device
    inp = s.v2["inputs"]
    window = log_window(np.asarray(meas, np.float32), inp["log_offset"], inp["log_ceiling"])[None]
    probes, ids = None, np.zeros(1, np.int64)
    if model.needs_probe:
        if probe is None:
            raise ValueError("this detector needs the measured vacuum probe")
        p = torch.from_numpy(np.array(probe, np.float32))
        probes = (p / p.max())[None, None]
    table = predict_table(s, model, head, window, np.array([angle_mrad], np.float64), ids, probes, str(device), None)
    return table[table["score"] >= threshold].reset_index(drop=True)
