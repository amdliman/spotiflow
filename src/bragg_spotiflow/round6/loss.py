"""The E4 objective on any set of output grids.

Every heatmap term is the sum of the masked cross-entropy over the valid pixels of the *whole effective batch*, divided
by their number and multiplied once by the coefficient of its grid. The finest term and the flow keep the pixel weight
``1 + 10 I[target >= 0.01 or raw logit >= 0.01]``. For MS4 this is ``round5.loss.detector_loss`` bit by bit: its factors
``4^-level`` are powers of two (tested).

.. code-block:: python

    den = denominators(batch, 4)
    grid_loss(out, batch, den, {}, coefficients(s.r6, "MS4"), 10.0, 0.01)["loss"].backward()
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from bragg_spotiflow.round6.grids import FINE

Targets = Mapping[int, tuple[torch.Tensor, torch.Tensor]]


def grid_loss(out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], den: Mapping[str, Any], extra: Targets,
              coefficients: Mapping[int, float], pos_weight: float, threshold: float) -> dict[str, torch.Tensor]:
    """Loss terms of one microbatch.

    Parameters
    ----------
    out : Mapping[str, Any]
        Output of :func:`~bragg_spotiflow.round6.network.predict_grids`.
    batch : Mapping[str, torch.Tensor]
        ``heatmap_lv*``, ``valid_lv*`` and ``flow`` of the native targets.
    den : Mapping[str, Any]
        Valid pixels of the effective batch: ``lv0`` to ``lv3`` and ``flow`` as numbers, ``n<side>`` of the extra
        outputs as numbers or tensors.
    extra : Mapping[int, tuple[torch.Tensor, torch.Tensor]]
        Target and mask of the extra outputs.
    coefficients : Mapping[int, float]
        Coefficient of every supervised output.

    Returns
    -------
    dict[str, torch.Tensor]
        ``loss`` (to backpropagate), ``flow``, ``heatmap`` (all weighted heatmap terms), ``auxiliary`` (without the
        finest), ``raw_<side>`` (without coefficient, with gradients) and ``reference``: the four-grid loss of MS4 on
        the native outputs, the common yardstick of both systems. Empty valid sets give differentiable zeros.

    .. code-block:: python

        parts = grid_loss(out, batch, den, extra, coefficients(s.r6, "MS16"), 10.0, 0.01)
    """
    z0 = out["heatmaps"][0]
    y0, v0 = batch["heatmap_lv0"].to(z0.dtype), batch["valid_lv0"].to(z0.dtype)
    weight0 = 1.0 + pos_weight * torch.maximum(y0 >= threshold, z0.detach() >= threshold).to(z0.dtype)
    parts: dict[str, torch.Tensor] = {}
    total = z0.new_zeros(())
    reference = z0.new_zeros(())
    for level, z in enumerate(out["heatmaps"]):
        side = FINE >> level
        bce = F.binary_cross_entropy_with_logits(z, batch[f"heatmap_lv{level}"].to(z.dtype), reduction="none")
        if level == 0:
            bce = bce * weight0
        n = den[f"lv{level}"]
        raw = (bce * batch[f"valid_lv{level}"].to(z.dtype)).sum() / n if n > 0 else z.sum() * 0.0
        parts[f"raw_{side}"] = raw
        reference = reference + raw.detach() / 4**level
        if side in coefficients:
            total = total + raw * coefficients[side]
    for side, z in out["extra"].items():
        y, valid = extra[side]
        bce = F.binary_cross_entropy_with_logits(z, y.to(z.dtype), reduction="none")
        # The sum over an empty mask is a zero with a gradient, so only the divisor needs protection.
        raw = (bce * valid.to(z.dtype)).sum() / torch.as_tensor(den[f"n{side}"], device=z.device).clamp(min=1)
        parts[f"raw_{side}"] = raw
        total = total + raw * coefficients[side]
    l1 = (out["flow"] - batch["flow"].to(z0.dtype)).abs() * (weight0 * v0)
    flow = l1.sum() / den["flow"] if den["flow"] > 0 else out["flow"].sum() * 0.0
    parts |= {"flow": flow, "heatmap": total, "auxiliary": (total - parts[f"raw_{FINE}"]).detach(),
              "reference": reference + flow.detach(), "loss": total + flow}
    return parts


__all__ = ["grid_loss"]
