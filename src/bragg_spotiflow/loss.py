"""Masked Spotiflow objective (pinned trainer's weighting and reductions) plus the optional Soft Dice term.

For valid sets ``V_l``:

``L_base = sum_l 4^-l mean_{V_l}[w_l BCEWithLogits(z_l, y_l)] + mean_{V_0, c}[w_0 |f_hat_c - f_c|]``

with ``w_0 = 1 + pos_weight * (y_0 >= 0.01 OR z_0 >= 0.01)`` where ``z_0`` is the **raw logit** (the pinned
``SpotiflowTrainingWrapper._loss_weight`` receives ``out["heatmaps"][0]`` before any sigmoid), and ``w_l = 1`` for
``l > 0``. Means run over valid entries of the whole effective batch, as upstream's ``.mean()`` over the batch tensor;
on an all-valid batch the two coincide.

``L = L_base + c * mean_frames[1 - (2 sum p y + eps) / (sum p + sum y + eps)]`` with ``p = sigmoid(z_0)`` over
``V_0`` per frame in float32, averaged over frames with a nonempty ``V_0`` (frames without centers included).

Gradient accumulation: pass ``denominators`` computed on the whole effective batch (:func:`denominators`), so the
sum of microbatch losses equals the full-batch loss.

.. code-block:: python

    den = denominators(batch, levels=4)
    parts = spotiflow_loss(out, batch, pos_weight=10.0, threshold=0.01, dice_coef=0.5, eps=1e-6, den=den)
    parts["loss"].backward()
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F


def denominators(batch: Mapping[str, torch.Tensor], levels: int) -> dict[str, float]:
    """Valid-entry counts per level, flow entries and Dice frames of an (effective) batch.

    .. code-block:: python

        den = denominators(batch, 4)   # {'lv0': ..., 'lv3': ..., 'flow': 3 * lv0, 'dice_frames': ...}
    """
    out = {f"lv{lv}": float(batch[f"valid_lv{lv}"].sum()) for lv in range(levels)}
    out["flow"] = 3.0 * out["lv0"]
    out["dice_frames"] = float((batch["valid_lv0"].flatten(1).sum(1) > 0).sum())
    return out


def merge_denominators(parts: list[Mapping[str, float]]) -> dict[str, float]:
    """Sum of microbatch denominators (the effective batch's).

    .. code-block:: python

        den = merge_denominators([denominators(mb, 4) for mb in microbatches])
    """
    return {k: float(sum(p[k] for p in parts)) for k in parts[0]}


def spotiflow_loss(out: Mapping[str, object], batch: Mapping[str, torch.Tensor], pos_weight: float, threshold: float,
                   dice_coef: float, eps: float, den: Mapping[str, float] | None = None) -> dict[str, torch.Tensor]:
    """Loss and its logged components for one (micro)batch.

    Returns
    -------
    dict[str, torch.Tensor]
        ``loss`` (to backpropagate), ``heatmap_lv{l}`` (each already scaled by ``4^-l``), ``heatmap``, ``flow``,
        ``base`` and ``dice`` (the unweighted Dice mean, logged for every arm). Empty valid sets give 0 terms.

    .. code-block:: python

        parts = spotiflow_loss(model(batch["img"]), batch, 10.0, 0.01, 0.0, 1e-6)
    """
    heatmaps = out["heatmaps"]
    # Supervised levels are those with targets (model.config.levels = 4); the extra coarsest output is unused,
    # as in the pinned trainer (``_loss_levels = model._levels``).
    levels = sum(1 for k in batch if k.startswith("valid_lv"))
    den = dict(den) if den is not None else denominators(batch, levels)
    parts: dict[str, torch.Tensor] = {}
    z0 = heatmaps[0]
    y0 = batch["heatmap_lv0"].to(z0.dtype)
    v0 = batch["valid_lv0"].to(z0.dtype)
    # Positive reweighting of the finest level from the target and the raw logit (pinned trainer semantics).
    weight0 = 1.0 + pos_weight * torch.maximum(y0 >= threshold, z0.detach() >= threshold).to(z0.dtype)
    total_hm = z0.new_zeros(())
    for lv in range(levels):
        z = heatmaps[lv]
        y = batch[f"heatmap_lv{lv}"].to(z.dtype)
        v = batch[f"valid_lv{lv}"].to(z.dtype)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none") / 4**lv
        if lv == 0:
            bce = bce * weight0
        term = (bce * v).sum() / den[f"lv{lv}"] if den[f"lv{lv}"] > 0 else z.sum() * 0.0
        parts[f"heatmap_lv{lv}"] = term
        total_hm = total_hm + term
    parts["heatmap"] = total_hm
    flow_hat = out["flow"]
    l1 = (flow_hat - batch["flow"].to(flow_hat.dtype)).abs() * (weight0 * v0)
    parts["flow"] = l1.sum() / den["flow"] if den["flow"] > 0 else flow_hat.sum() * 0.0
    parts["base"] = parts["heatmap"] + parts["flow"]
    # Soft Dice per frame in float32 on V_0, averaged over frames with a nonempty V_0.
    p = torch.sigmoid(z0.float()) * v0.float()
    yv = y0.float() * v0.float()
    inter, sp, sy = (p * yv).flatten(1).sum(1), p.flatten(1).sum(1), yv.flatten(1).sum(1)
    has = (v0.flatten(1).sum(1) > 0).float()
    dice_f = 1.0 - (2.0 * inter + eps) / (sp + sy + eps)
    parts["dice"] = (dice_f * has).sum() / den["dice_frames"] if den["dice_frames"] > 0 else z0.sum() * 0.0
    parts["loss"] = parts["base"] + dice_coef * parts["dice"]
    return parts
