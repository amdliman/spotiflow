"""The E2 objective: the unchanged C2 loss with weak-center weighting, hard-negative copies and a strength term.

``L_E2 = L_C2 - H_0 + H_0^weak + extra * M + coefficient * R`` with the v2 components from
:func:`bragg_spotiflow.loss.spotiflow_loss` and, on the finest level with ``D_0`` valid pixels in the effective batch:

- ``H_0^weak = (1/D_0) sum_f c_f sum_{V_0} b w_0 BCE``: ``b = boost`` on positive pixels (target >= threshold) within
  1 px of a weak center, else 1. ``c_f = sum w_0 / sum b w_0`` keeps each frame's total weight unchanged, so weight
  moves toward weak centers without inflating the term. Being per frame, it is the same for full and accumulated
  batches.
- ``M = (1/D_0) sum_{mined} w_0 BCE``: one more copy of the finest-level contribution at the mined pixels.
- ``R``: Smooth L1 between predicted and target ``u`` at accepted centers, averaged over the effective batch's centers.

With boost 1, no mining and coefficient 0 the result is the v2 loss exactly.

.. code-block:: python

    parts = round2_loss(out, u_map, batch, spec, lc, den)
    parts["loss"].backward()
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from bragg_spotiflow.loss import denominators, spotiflow_loss
from bragg_spotiflow.round2.network import sample_bilinear


@dataclass(frozen=True)
class ObjectiveSpec:
    """Switches of one arm's detector objective (parity with C2 when all are off).

    .. code-block:: python

        ObjectiveSpec(dice=0.5)                                              # C2 / E1
        ObjectiveSpec(0.5, 1.5, 1.0, 16, -2.0, 0.1, 1.0)                     # E2
    """

    dice: float
    weak_boost: float = 1.0
    extra_copies: float = 0.0
    max_negatives: int = 0
    min_logit: float = 0.0
    strength: float = 0.0
    beta: float = 1.0


def round2_denominators(batch: Mapping[str, torch.Tensor], levels: int) -> dict[str, float]:
    """v2 denominators plus the number of accepted centers.

    .. code-block:: python

        round2_denominators(batch, 4)["centers"]
    """
    return denominators(batch, levels) | {"centers": float(len(batch["center_u"]))}


def mine_negatives(logits: torch.Tensor, eligible: torch.Tensor, max_per_frame: int, min_logit: float
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Highest local maxima of the detached finest logits inside ``eligible``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Boolean ``(B, 1, H, W)`` selection and the per-frame count of eligible maxima above ``min_logit``.

    .. code-block:: python

        selected, n_eligible = mine_negatives(out["heatmaps"][0], batch["negative_ok"], 16, -2.0)
    """
    z = logits.detach()
    peak = (z == F.max_pool2d(z, 3, stride=1, padding=1)) & eligible.bool() & (z >= min_logit)
    flat = torch.where(peak, z, torch.full_like(z, -torch.inf)).flatten(1)
    count = peak.flatten(1).sum(1)
    selected = torch.zeros_like(flat, dtype=torch.bool)
    if max_per_frame > 0:
        top, where = flat.topk(min(max_per_frame, flat.shape[1]), dim=1)
        selected.scatter_(1, where, torch.isfinite(top))
    return selected.view_as(z), count


def strength_loss(u_map: torch.Tensor, batch: Mapping[str, torch.Tensor], beta: float, n_centers: float
                  ) -> torch.Tensor:
    """Smooth L1 of ``u`` at the accepted subpixel centers, summed here and divided by ``n_centers``.

    .. code-block:: python

        strength_loss(head(features), batch, 1.0, den["centers"])
    """
    if n_centers <= 0:
        return u_map.sum() * 0.0
    u = sample_bilinear(u_map.float(), batch["center_batch"], batch["center_rc"])
    return F.smooth_l1_loss(u, batch["center_u"], beta=beta, reduction="sum") / n_centers


def round2_loss(out: Mapping[str, object], u_map: torch.Tensor | None, batch: Mapping[str, torch.Tensor],
                spec: ObjectiveSpec, lc: Mapping[str, float], den: Mapping[str, float] | None = None,
                mining: bool = False) -> dict[str, torch.Tensor]:
    """Loss and logged components of one (micro)batch; ``lc`` is the v2 ``loss`` configuration block.

    Besides the v2 components: ``heatmap_weak`` (the reweighted finest term), ``mined``, ``strength``, and the counts
    ``n_eligible_negatives`` and ``n_mined``. ``base`` and ``dice`` stay the unmodified v2 values, comparable between
    the arms.

    .. code-block:: python

        parts = round2_loss(out, None, batch, ObjectiveSpec(dice=0.5), cfg["loss"])     # the C2 loss
    """
    levels = sum(1 for k in batch if k.startswith("valid_lv"))
    den = dict(den) if den is not None else round2_denominators(batch, levels)
    parts = spotiflow_loss(out, batch, lc["pos_weight"], lc["positive_threshold"], spec.dice, lc["dice_eps"], den)
    total = parts["loss"]
    if spec.weak_boost != 1.0 or (mining and spec.extra_copies > 0):
        z0 = out["heatmaps"][0]
        y0, v0 = batch["heatmap_lv0"].to(z0.dtype), batch["valid_lv0"].to(z0.dtype)
        threshold = lc["positive_threshold"]
        w0 = 1.0 + lc["pos_weight"] * torch.maximum(y0 >= threshold, z0.detach() >= threshold).to(z0.dtype)
        weighted = F.binary_cross_entropy_with_logits(z0, y0, reduction="none") * w0 * v0
        d0 = den["lv0"]
        if spec.weak_boost != 1.0 and d0 > 0:
            zone = batch["weak_zone"].bool() & (y0 >= threshold)
            boost = torch.where(zone, torch.full_like(z0, spec.weak_boost), torch.ones_like(z0))
            keep = (w0 * v0).flatten(1).sum(1) / (boost * w0 * v0).flatten(1).sum(1).clamp_min(1e-12)
            parts["heatmap_weak"] = ((weighted * boost).flatten(1).sum(1) * keep).sum() / d0
            total = total - parts["heatmap_lv0"] + parts["heatmap_weak"]
        if mining and spec.extra_copies > 0 and d0 > 0:
            selected, count = mine_negatives(z0, batch["negative_ok"], spec.max_negatives, spec.min_logit)
            parts["mined"] = (weighted * selected).sum() / d0
            parts["n_eligible_negatives"] = count.sum().to(z0.dtype)
            parts["n_mined"] = selected.sum().to(z0.dtype)
            total = total + spec.extra_copies * parts["mined"]
    if u_map is not None:
        parts["strength"] = strength_loss(u_map, batch, spec.beta, den["centers"])
        if spec.strength > 0:
            total = total + spec.strength * parts["strength"]
    parts["loss"] = total
    return parts
