"""The E4 objective with a replaceable finest target and an optional extra weight on mined negatives.

``L = sum_l 4^-l mean_valid[w_l BCE(s_l, y_l)] + mean_valid[w_0 |f - f_ref|]`` with
``w_0 = 1 + 10 I[y_ref >= 0.01 or s_0 >= 0.01]``. The finest BCE compares with ``fine`` where an arm has one; ``w_0``,
the coarse maps and the flow always use the reference targets. ``extra`` adds
``sum(extra * w_0 * BCE * valid) / valid count`` to the finest BCE only. Without either, the value and gradients equal
:func:`bragg_spotiflow.loss.spotiflow_loss`.

.. code-block:: python

    parts = detector_loss(out, batch, denominators(batch, 4), 10.0, 0.01)
    parts["loss"].backward()
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


def detector_loss(out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], den: Mapping[str, float],
                  pos_weight: float, threshold: float, extra: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Loss terms of one microbatch.

    Returns
    -------
    dict[str, torch.Tensor]
        ``loss`` (to backpropagate), ``base`` (without the extra weight), ``heatmap_lv*`` (scaled by ``4^-l``),
        ``heatmap``, ``flow``, ``increment`` (only with ``extra``) and ``reference``: the base loss with the reference
        target at the finest level, the same yardstick for every arm.

    .. code-block:: python

        detector_loss(out, batch, den, 10.0, 0.01, extra)["increment"]
    """
    heatmaps = out["heatmaps"]
    levels = sum(1 for k in batch if k.startswith("valid_lv"))
    z0 = heatmaps[0]
    y_ref = batch["heatmap_lv0"].to(z0.dtype)
    v0 = batch["valid_lv0"].to(z0.dtype)
    weight0 = 1.0 + pos_weight * torch.maximum(y_ref >= threshold, z0.detach() >= threshold).to(z0.dtype)
    parts: dict[str, torch.Tensor] = {}
    total = z0.new_zeros(())
    for lv in range(levels):
        z = heatmaps[lv]
        y = batch["fine" if lv == 0 and "fine" in batch else f"heatmap_lv{lv}"].to(z.dtype)
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none") / 4**lv
        if lv == 0:
            bce = bce * weight0
            fine_bce = bce
        n = den[f"lv{lv}"]
        term = (bce * batch[f"valid_lv{lv}"].to(z.dtype)).sum() / n if n > 0 else z.sum() * 0.0
        parts[f"heatmap_lv{lv}"] = term
        total = total + term
    parts["heatmap"] = total
    l1 = (out["flow"] - batch["flow"].to(z0.dtype)).abs() * (weight0 * v0)
    parts["flow"] = l1.sum() / den["flow"] if den["flow"] > 0 else out["flow"].sum() * 0.0
    parts["base"] = parts["heatmap"] + parts["flow"]
    parts["reference"] = parts["base"].detach()
    if "fine" in batch and den["lv0"] > 0:
        with torch.no_grad():
            reference = F.binary_cross_entropy_with_logits(z0, y_ref, reduction="none") * weight0
            parts["reference"] = parts["base"] - parts["heatmap_lv0"] + (reference * v0).sum() / den["lv0"]
    parts["loss"] = parts["base"]
    if extra is not None:
        parts["increment"] = (fine_bce * extra * v0).sum() / den["lv0"] if den["lv0"] > 0 else z0.sum() * 0.0
        parts["loss"] = parts["base"] + parts["increment"]
    return parts
