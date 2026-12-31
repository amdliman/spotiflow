"""The statistics that batch normalization uses in the final predictions, estimated again on a fixed training panel.

During a fit the running statistics follow batches of the physical size, with weights that still move. After the last
update an isolated copy of the network gets new ones: all running means and variances, those of the flow head included,
start from nothing and are averaged over one ordered panel of training frames, in batches of the largest common size
that predicts safely and divides the panel. Views and angles are mixed in every batch. Weights, the statistics of the
training, the optimizer and all random states stay as they are. This changes predictions only. It cannot undo the noise
that a small physical batch brought into the gradients.

**Estimator.** PyTorch's cumulative average (``momentum=None``): after ``n`` equal batches a running mean is the mean of
the ``n`` batch means and a running variance the mean of the ``n`` unbiased batch variances. The spread between the
batch means is not part of the variance; it is small because every batch holds a similar mixture. Each layer sees inputs
that the layers before it normalized with the statistics of the same batch, as in training.

All final results use these statistics. There is no choice between the two versions, and a missing or damaged file is an
error. How the recall on the small validation panel differs between them is measured for the report only.

.. code-block:: python

    calibrate(s, "hrformer_s", part, policy, "cuda", progress)["change"]["val_all50"]
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.models import build_model
from bragg_spotiflow.hr_small.settings import HRStudy, finished, receipt, write_receipt
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.round2.training import _rng_state, _set_rng_state
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.settings import fit_name

ESTIMATOR = ("cumulative average over equal batches (momentum None): mean of the batch means, mean of the unbiased "
             "batch variances")


def unit(s: HRStudy, system: str) -> str:
    """Name of the receipt.

    .. code-block:: python

        unit(s, "spotiflow")        # 'normalization-spotiflow-s0'
    """
    return f"normalization-{fit_name(system, int(s.cfg['training']['seeds'][0]))}"


def tracked(model: nn.Module) -> dict[str, _BatchNorm]:
    """All batch normalizations with running statistics, by name.

    .. code-block:: python

        list(tracked(build_model(s, "hrformer_s")))[:2]        # ['net._flow.1', 'net._flow.4']
    """
    return {n: m for n, m in model.named_modules() if isinstance(m, _BatchNorm) and m.track_running_stats}


def statistics(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copies of all running means, variances and batch counts on the CPU, under their names in the state of the model.

    .. code-block:: python

        statistics(model)["net._flow.1.running_mean"].shape
    """
    return {f"{n}.{k}": v.detach().cpu().clone() for n, m in tracked(model).items() for k, v in
            m.named_buffers(recurse=False)}


# ---------------------------------------------------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------------------------------------------------


def panel_frames(s: HRStudy) -> np.ndarray:
    """The frozen training frames in their order, after a check against the digest of the preparation.

    Raises
    ------
    RuntimeError
        If the table changed.

    .. code-block:: python

        len(panel_frames(s))        # 480
    """
    record = finished(s, "normalization")["record"]
    table = pd.read_parquet(s.layout.manifest / "normalization.parquet")
    if json_sha256(table["frame_id"].tolist()) != record["sha256"] or not (table["part"] == "train").all():
        raise RuntimeError("the normalization panel differs from its record")
    return table["frame"].to_numpy(np.int64)


def panel_batch(s: HRStudy, safe: int, frames: int) -> int:
    """The largest prediction batch up to ``safe``, the one that all systems passed, that divides the panel.

    .. code-block:: python

        panel_batch(s, 32, 480)        # 32
    """
    return max(int(n) for n in s.cfg["training"]["prediction_batches"] if n <= safe and frames % n == 0)


# ---------------------------------------------------------------------------------------------------------------------
# The estimate
# ---------------------------------------------------------------------------------------------------------------------


def reestimate(model: nn.Module, windows: np.ndarray, alphas: np.ndarray, frames: np.ndarray, batch: int, device: str
               ) -> dict[str, torch.Tensor]:
    """Give a model new running statistics from ``frames`` in their order, and return them.

    Only batch normalization is in training mode. Dropout and drop path are off, no gradient exists, and the model
    ends in evaluation mode. The random states are those from before the call.

    Raises
    ------
    RuntimeError
        If the batches are unequal, a layer was not used once per batch, a value is not finite or a weight changed.

    .. code-block:: python

        reestimate(model, part.windows, alphas, panel_frames(s), 32, "cuda")
    """
    layers, before, rng = tracked(model), _weights(model), _rng_state()
    if len(frames) % batch or not len(frames) or not layers:
        raise RuntimeError(f"{len(frames)} frames in batches of {batch} for {len(layers)} normalizations")
    model.eval()
    momentum = {n: m.momentum for n, m in layers.items()}
    try:
        for m in layers.values():
            m.reset_running_stats()
            m.momentum = None                                             # the cumulative average of PyTorch
            m.train()
        with torch.no_grad():
            for a in range(0, len(frames), batch):
                own = frames[a:a + batch]
                x = torch.from_numpy(np.array(windows[own], np.float32))[:, None].to(device)
                model(x, torch.as_tensor(alphas[own].astype(np.float32), device=device))       # all heads
    finally:
        for n, m in layers.items():
            m.momentum = momentum[n]
        model.eval()
        _set_rng_state(rng)
    found, steps = statistics(model), len(frames) // batch
    wrong = [n for n, m in layers.items() if int(m.num_batches_tracked) != steps]
    wrong += [n for n, v in found.items() if not torch.isfinite(v).all()]
    if wrong or _weights(model) != before:
        raise RuntimeError(f"the statistics of {wrong[:3] or 'a model whose weights changed'} are not valid")
    return found


def _weights(model: nn.Module) -> str:
    return state_sha256({n: p for n, p in model.named_parameters()})


def provenance(s: HRStudy, system: str, batch: int, frames: int) -> dict[str, Any]:
    """What the saved statistics of a system must have been made from.

    .. code-block:: python

        provenance(s, "spotiflow", 32, 480)["checkpoint_sha256"]
    """
    done = read_json(s.layout.fit_dir(system, int(s.cfg["training"]["seeds"][0])) / "done.json")
    return {"system": system, "checkpoint_sha256": done["checkpoint"]["sha256"], "signature": done["signature"],
            "panel_sha256": finished(s, "normalization")["record"]["sha256"], "frames": int(frames),
            "batch": int(batch), "batches": int(frames) // int(batch), "precision": T.FP32, "estimator": ESTIMATOR}


def paths(s: HRStudy, system: str) -> tuple[Path, Path]:
    """The file of the statistics and that of the comparison, beside the final weights.

    .. code-block:: python

        paths(s, "spotiflow")[0].name        # 'normalization.pt'
    """
    folder = s.layout.fit_dir(system, int(s.cfg["training"]["seeds"][0]))
    return folder / "normalization.pt", folder / "normalization.json"


def calibrate(s: HRStudy, system: str, part: Part, policy: T.Policy, device: str, progress: T.Progress
              ) -> dict[str, Any]:
    """Estimate, compare, save and sign the statistics of a finished fit; the same call gives the same values again.

    ``progress`` is the small validation panel of the learning curves. Both versions are evaluated on it, and the
    difference is recorded. It decides nothing.

    .. code-block:: python

        calibrate(s, "spotiflow", load_part(s, "train", tables=False), policy, "cuda", progress)["batch"]        # 32
    """
    frames, state = panel_frames(s), T.load_state(s, system)
    batch = panel_batch(s, policy.predict, len(frames))
    alphas = part.frames["alpha_mrad"].to_numpy(np.float64)
    # An own copy: the checkpoint and everything in it stay as the fit left them.
    arm = T.Arm(s, system, 1, device, replace(policy, precision=T.FP32))
    arm.model.load_state_dict(state["model"])
    old = statistics(arm.model)
    progress.start(arm, {"statistics": "of the training"}, angles=True)
    new = reestimate(arm.model, part.windows, alphas, frames, batch, device)
    progress.start(arm, {"statistics": "recalibrated"}, angles=True)
    if state_sha256(statistics(arm.model)) != state_sha256(new):
        raise RuntimeError(f"{system}: the evaluation changed the new statistics")
    rows = progress.finish()
    path, table = paths(s, system)
    draft = path.with_suffix(".tmp")
    torch.save(new, draft)
    T.sync(draft)
    os.replace(draft, path)
    change = {k: rows[1][k] - rows[0][k] for k in rows[0] if k.startswith("val_") and "50" in k}
    record = provenance(s, system, batch, len(frames)) | {
        "layers": len(tracked(arm.model)), "statistics_sha256": state_sha256(new),
        "training_statistics_sha256": state_sha256(old), "largest_shift": largest_shift(old, new)}
    # A recall that has no value on this panel is written as null.
    write_json(table, record | json.loads(json.dumps({"panel": rows, "change": change}), parse_constant=lambda _: None))
    write_receipt(s, unit(s, system), "hr-inference", [path, table], record,
                  after=[f"fit-{fit_name(system, int(s.cfg['training']['seeds'][0]))}", "normalization"])
    return read_json(table)


def largest_shift(old: Mapping[str, torch.Tensor], new: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """The largest change of a running mean, in old standard deviations of its channel, and of a variance, as a factor.

    .. code-block:: python

        largest_shift(old, new)["mean_in_sd"]
    """
    mean, factor = (0.0, ""), (1.0, "")
    for name in (n.removesuffix(".running_mean") for n in old if n.endswith(".running_mean")):
        (a, va), (b, vb) = (tuple(x[f"{name}.running_{k}"].double() for k in ("mean", "var")) for x in (old, new))
        moved = float(((b - a).abs() / va.clamp(min=1e-12).sqrt()).max())
        ratio = float((vb.clamp(min=1e-12) / va.clamp(min=1e-12)).log().abs().max())
        mean, factor = max(mean, (moved, name)), max(factor, (math.exp(min(ratio, 700.0)), name))
    return {"mean_in_sd": mean[0], "mean_layer": mean[1], "variance_factor": factor[0], "variance_layer": factor[1]}


# ---------------------------------------------------------------------------------------------------------------------
# Use
# ---------------------------------------------------------------------------------------------------------------------


def apply(s: HRStudy, system: str, model: nn.Module) -> str:
    """Load the saved statistics into a model with the final weights and return their digest.

    Raises
    ------
    RuntimeError
        If they are missing, changed, incomplete or made from another checkpoint or panel. Nothing replaces them.

    .. code-block:: python

        apply(s, "hrvmamba_s", model)
    """
    name, (path, _) = unit(s, system), paths(s, system)
    done = receipt(s, name, hashes=True)
    if done is None:
        raise RuntimeError(f"{name} is missing or its files changed; no other statistics take its place")
    record, values = done["record"], torch.load(path, map_location="cpu", weights_only=True)
    if any(record.get(k) != v for k, v in provenance(s, system, record["batch"], record["frames"]).items()):
        raise RuntimeError(f"{name} belongs to another checkpoint, panel or estimator")
    own = statistics(model)
    if state_sha256(values) != record["statistics_sha256"] or {k: v.shape for k, v in values.items()} != {
            k: v.shape for k, v in own.items()}:
        raise RuntimeError(f"{name} does not hold the statistics of every normalization")
    model.load_state_dict(values, strict=False)
    if state_sha256(statistics(model)) != record["statistics_sha256"]:
        raise RuntimeError(f"{name} was not loaded completely")
    return record["statistics_sha256"]


def final_model(s: HRStudy, system: str, device: str) -> nn.Module:
    """The detector of all final results: verified final weights with the recalibrated statistics, frozen.

    .. code-block:: python

        final_model(s, "hrvmamba_s", "cuda")
    """
    model = build_model(s, system)
    model.load_state_dict(T.load_state(s, system)["model"])
    apply(s, system, model)
    return model.to(device).eval().requires_grad_(False)


__all__ = ["ESTIMATOR", "apply", "calibrate", "final_model", "largest_shift", "panel_batch",
           "panel_frames", "paths", "provenance", "reestimate", "statistics", "tracked",
           "unit"]
