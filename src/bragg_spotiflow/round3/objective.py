"""The detector loss of E4, E5 and E6: v2's weighted multiscale BCE plus masked flow L1, without Dice.

On the finest level, with v2's weights ``w = 1 + 10 (target >= 0.01 or raw logit >= 0.01)`` on valid pixels and the
arm's multiplier ``b``, each frame uses ``w_new = w b sum(w) / sum(w b)``. The total weight of a frame is unchanged:
weight only moves between its pixels. ``b`` depends on the strength rank ``p`` of the nearest accepted center:

- E4: 1 everywhere; the loss is v2's with Dice coefficient 0, bit for bit.
- E5: ``0.75 + 0.5 (1 - p)``.
- E6: 1.5 if ``p > 0.75``, else 1.

Background, pixels emphasized only by the raw logit, and frames with one or two centers have ``b = 1`` before the
normalization. The coarse levels and the flow term are not touched.

.. code-block:: python

    parts = round3_loss(out, batch, s.r3["arms"]["E6"], 0.75, s.v2["loss"], den)
    parts["loss"].backward()
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from bragg_spotiflow.loss import spotiflow_loss
from bragg_spotiflow.round2.objective import round2_denominators as round3_denominators

__all__ = ["base_weight", "multiplier", "normalized_weight", "round3_denominators", "round3_loss"]


def multiplier(percentile: torch.Tensor, rule: Mapping[str, Any], weak_pct: float) -> torch.Tensor | None:
    """``b(p)`` for a rank map (negative = no center); ``None`` for the unweighted arm.

    .. code-block:: python

        multiplier(torch.tensor([-1.0, 0.1, 0.9]), {"rule": "weak", "boost": 1.5}, 0.75)   # [1, 1, 1.5]
    """
    one = torch.ones_like(percentile)
    if rule["rule"] == "none":
        return None
    if rule["rule"] == "linear":
        return torch.where(percentile >= 0, rule["base"] + rule["slope"] * (1.0 - percentile), one)
    if rule["rule"] == "weak":
        return torch.where(percentile > weak_pct, rule["boost"] * one, one)
    raise ValueError(f"unknown weighting rule {rule['rule']!r}")


def base_weight(z0: torch.Tensor, batch: Mapping[str, torch.Tensor], lc: Mapping[str, float]) -> torch.Tensor:
    """v2's finest-level BCE weight times the valid mask.

    .. code-block:: python

        w = base_weight(out["heatmaps"][0], batch, s.v2["loss"])
    """
    y0, t = batch["heatmap_lv0"].to(z0.dtype), lc["positive_threshold"]
    positive = torch.maximum(y0 >= t, z0.detach() >= t).to(z0.dtype)
    return (1.0 + lc["pos_weight"] * positive) * batch["valid_lv0"].to(z0.dtype)


def normalized_weight(w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``w b sum(w) / sum(w b)`` per frame; a frame without valid pixels keeps zero weight.

    .. code-block:: python

        normalized_weight(w, b).flatten(1).sum(1)      # equals w.flatten(1).sum(1)
    """
    wb = w * b
    total, new = w.flatten(1).sum(1), wb.flatten(1).sum(1)
    keep = torch.where(new > 0, total / new.clamp_min(1e-12), torch.zeros_like(new))
    return wb * keep.view(-1, 1, 1, 1)


def round3_loss(out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], rule: Mapping[str, Any], weak_pct: float,
                lc: Mapping[str, float], den: Mapping[str, float] | None = None) -> dict[str, torch.Tensor]:
    """Loss and logged components of one (micro)batch.

    ``base`` is the unweighted v2 value and is comparable between the arms; ``heatmap_new`` is the reweighted finest
    term (present for E5 and E6 only). There is no Dice term.

    .. code-block:: python

        parts = round3_loss(out, batch, {"rule": "none"}, 0.75, cfg["loss"])
    """
    levels = sum(1 for k in batch if k.startswith("valid_lv"))
    den = dict(den) if den is not None else round3_denominators(batch, levels)
    parts = spotiflow_loss(out, batch, lc["pos_weight"], lc["positive_threshold"], 0.0, lc["dice_eps"], den)
    del parts["dice"]
    b = multiplier(batch["percentile_map"], rule, weak_pct)
    if b is None:
        parts["loss"] = parts["base"]
        return parts
    z0 = out["heatmaps"][0]
    w = normalized_weight(base_weight(z0, batch, lc), b.to(z0.dtype))
    bce = F.binary_cross_entropy_with_logits(z0, batch["heatmap_lv0"].to(z0.dtype), reduction="none")
    parts["heatmap_new"] = (bce * w).sum() / den["lv0"] if den["lv0"] > 0 else z0.sum() * 0.0
    coarse = sum(parts[f"heatmap_lv{lv}"] for lv in range(1, levels))
    parts["loss"] = parts["heatmap_new"] + coarse + parts["flow"]
    return parts
