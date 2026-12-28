"""Predictions on all output grids from the unchanged Round 5 detector, and the comparison of two resizing paths.

An extra output applies the shared head of its source grid to the resized decoder features (``feature``). Resizing the
finished logits instead (``logit``) is cheaper and gives the same result only for a pointwise affine head. The heads of
this detector are three 3 x 3 convolutions with LeakyReLU before a 1 x 1 convolution, so the paths differ;
:func:`compare_paths` checks that on the real weights. No parameter, buffer or random number is added: the heads hold no
running statistics, and the U-Net and the flow branch, which do, run once.

.. code-block:: python

    out = predict_grids(model, x, angle, grids)
    out["heatmaps"][0], out["extra"][223], out["flow"]
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.round6.grids import FINE, Grids

LEVELS = 4                       # native outputs of the detector, as in Round 5


def predict_grids(model: nn.Module, x: torch.Tensor, angle: torch.Tensor, grids: Grids | None = None,
                  sides: Sequence[int] = (), path: str = "feature") -> dict[str, Any]:
    """Native heatmap logits and flow of a detector, and the logits of the extra outputs ``sides``.

    Without ``sides`` this is the training forward pass of Round 5: the same modules in the same order.

    .. code-block:: python

        predict_grids(model, x, angle, grids, [223, 97])["extra"][97].shape       # (B, 1, 97, 97)
    """
    cond = model.condition(angle, None)
    pyramid = model._unet(x, cond)
    heads = model.net._post

    def head(level: int, features: torch.Tensor) -> torch.Tensor:
        return heads.last_convs[level](heads.heads[level](features))

    heatmaps = [head(level, pyramid[level]) for level in range(LEVELS)]
    out: dict[str, Any] = {"heatmaps": heatmaps, "flow": F.normalize(model.net._flow(pyramid[0]), dim=1), "extra": {}}
    level_of = {r.side: r.level for r in grids.extra} if grids is not None else {}
    for side in sides:
        level = level_of[side]
        out["extra"][side] = (head(level, grids.resize(pyramid[level], side)) if path == "feature"
                              else grids.resize(heatmaps[level], side))
    return out


def describe_head(modules: nn.Module) -> dict[str, Any]:
    """What a head computes: convolution kernels, nonlinearities, normalization, mutable buffers.

    ``pointwise_affine`` is true only for 1 x 1 convolutions without nonlinearity, normalization or buffers.

    .. code-block:: python

        describe_head(nn.Sequential(nn.Conv2d(8, 1, 1)))["pointwise_affine"]       # True
    """
    leaves = [m for m in modules.modules() if not list(m.children()) and not isinstance(m, nn.Identity)]
    convolutions = [m for m in leaves if isinstance(m, nn.Conv2d)]
    normalization = [type(m).__name__ for m in leaves if "Norm" in type(m).__name__]
    other = [type(m).__name__ for m in leaves if m not in convolutions and "Norm" not in type(m).__name__]
    buffers = [n for n, _ in modules.named_buffers()]
    kernels = [list(m.kernel_size) for m in convolutions]
    return {"kernel_sizes": kernels, "nonlinearities": other, "normalization": normalization, "buffers": buffers,
            "pointwise_affine": bool(convolutions) and all(k == [1, 1] for k in kernels)
            and not other and not normalization and not buffers}


def compare_paths(head: nn.Module, features: torch.Tensor, grids: Grids, sides: Sequence[int], tolerance: float
                  ) -> tuple[pd.DataFrame, bool]:
    """Resize-then-predict against predict-then-resize on the same features: logits, loss and gradients.

    The head is cloned for each path. The loss is the mean cross-entropy against a fixed pattern of zeros and ones.
    Differences are relative to the largest value of the feature path; ``border`` looks at the outer two rows and
    columns only. The paths are equivalent only if the head is pointwise affine *and* every difference is within the
    tolerance.

    .. code-block:: python

        rows, equivalent = compare_paths(head, features, grids, [223, 194], 1e-4)
    """
    structure = describe_head(head)
    rows = []

    def relative(a: torch.Tensor, b: torch.Tensor) -> float:
        scale = float(a.abs().max())
        return float((a - b).abs().max()) / scale if scale > 0 else float((a - b).abs().max())

    for side in sides:
        results = []
        for path in ("feature", "logit"):
            own = copy.deepcopy(head)
            f = features.detach().clone().requires_grad_(True)
            z = own(grids.resize(f, side)) if path == "feature" else grids.resize(own(f), side)
            index = torch.arange(side, device=z.device)
            pattern = ((index[:, None] + 2 * index[None]) % 5 == 0).to(z.dtype).expand_as(z)
            loss = F.binary_cross_entropy_with_logits(z, pattern)
            loss.backward()
            results.append((z.detach(), loss.detach(), f.grad, torch.cat([p.grad.flatten() for p in own.parameters()])))
        (za, la, fa, pa), (zb, lb, fb, pb) = results
        edge = torch.ones_like(za, dtype=torch.bool)
        edge[..., 2:-2, 2:-2] = False
        rows.append({"side": side, "logit_difference": relative(za, zb),
                     "logit_difference_border": relative(za[edge], zb[edge]), "loss_feature": float(la),
                     "loss_logit": float(lb), "loss_difference": abs(float(la - lb)) / max(abs(float(la)), 1e-30),
                     "feature_gradient_difference": relative(fa, fb), "head_gradient_difference": relative(pa, pb),
                     "head_gradient_cosine": float(F.cosine_similarity(pa, pb, dim=0))})
    table = pd.DataFrame(rows)
    numeric = table[["logit_difference", "logit_difference_border", "loss_difference", "feature_gradient_difference",
                     "head_gradient_difference"]].to_numpy()
    return table, bool(structure["pointwise_affine"] and (numeric <= tolerance).all())


def head_diagnostic(model: nn.Module, x: torch.Tensor, angle: torch.Tensor, grids: Grids, tolerance: float
                    ) -> dict[str, Any]:
    """The resizing comparison for every source grid of a detector, with the path that training must use.

    ``logit`` is returned only if every head is equivalent; anything else keeps ``feature``.

    .. code-block:: python

        head_diagnostic(model, x, angle, grids, 1e-4)["path"]        # 'feature'
    """
    was = model.training
    model.eval()
    with torch.no_grad():
        pyramid = model._unet(x, model.condition(angle, None))
    parts, structure, equal = [], {}, []
    for level in sorted({r.level for r in grids.extra}):
        head = nn.Sequential(model.net._post.heads[level], model.net._post.last_convs[level])
        sides = [r.side for r in grids.extra if r.level == level]
        table, same = compare_paths(head, pyramid[level], grids, sides, tolerance)
        parts.append(table.assign(source=FINE >> level))
        structure[str(FINE >> level)] = describe_head(head)
        equal.append(same)
    model.train(was)
    return {"path": "logit" if all(equal) else "feature", "equivalent": all(equal), "structure": structure,
            "tolerance": tolerance, "table": pd.concat(parts, ignore_index=True)}


def source_modules(model: nn.Module) -> Mapping[str, nn.Module]:
    """The decoder modules that all outputs share: up-convolutions, decoder blocks and their angle modulation.

    .. code-block:: python

        sorted(source_modules(model))
    """
    backbone = model.net._backbone
    return {"upsamples": backbone.upsamples, "up_blocks": backbone.up_blocks, "film": model.films["decoder"]}


__all__ = ["LEVELS", "compare_paths", "describe_head", "head_diagnostic", "predict_grids", "source_modules"]
