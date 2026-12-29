"""Assignment and loss of the movable centers.

The assignment of a frame minimizes ``class * (-p) + center * |c - g| / unit`` over one-to-one pairs of queries and
accepted sites (Hungarian method). It only serves the training; results are always matched by the evaluation of Round 7.

- Confidence: binary cross-entropy of every valid query, divided by their number. Matched queries have target 1. The
  others have target 0, duplicates included, if the pixel of their center is supervised. In the beam, the border, or
  next to an unresolved site they do not count. An accepted site stays valid there (accepted precedence).
- Center: Smooth L1 in units of ``unit`` pixels on matched queries only, divided by their number.

Both sums run over the effective batch. An empty set gives a zero with a gradient.

.. code-block:: python

    pairs = finish_assignment(start_assignment(logit, center, sites, cfg, pool), logit.device)
    set_loss(logit, center, sites, valid_map, pairs, cfg)["loss"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, Future
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

Pairs = list[tuple[torch.Tensor, torch.Tensor]]


Waiting = list[tuple[np.ndarray, np.ndarray] | Future]


@torch.no_grad()
def start_assignment(logit: torch.Tensor, center: torch.Tensor, sites: Sequence[torch.Tensor], cfg: Mapping[str, Any],
                     pool: Executor | None = None) -> Waiting:
    """Send the costs of a batch to the CPU in one transfer and start solving them; :func:`finish_assignment` waits.

    SciPy releases the interpreter lock, so threads run in parallel with each other and with the next evaluation on
    the GPU. With more sites than queries every query is matched and the rest is overflow.

    Raises
    ------
    FloatingPointError
        If a cost is not finite.

    .. code-block:: python

        pairs = finish_assignment(start_assignment(logit, center, sites, cfg, pool), "cuda")
    """
    w, counts, queries = cfg["cost"], [len(g) for g in sites], logit.shape[1]
    costs = [(float(w["center"]) / float(cfg["unit_px"]) * torch.linalg.vector_norm(c[:, None] - g[None], dim=-1)
              - float(w["class"]) * z.sigmoid()[:, None]).flatten()
             for z, c, g in zip(logit.float(), center.float(), sites, strict=True)]
    flat = torch.cat(costs).cpu().numpy()
    if not np.isfinite(flat).all():
        raise FloatingPointError("a matching cost is not finite")
    ends = np.cumsum([queries * n for n in counts])
    tables = [flat[e - queries * n:e].reshape(queries, n) for e, n in zip(ends, counts, strict=True)]
    return [pool.submit(linear_sum_assignment, t) if pool else linear_sum_assignment(t) for t in tables]


def finish_assignment(waiting: Waiting, device: torch.device | str) -> Pairs:
    """Matched ``(query, site)`` indices of every frame on the device.

    .. code-block:: python

        query, site = finish_assignment(waiting, "cpu")[0]
    """
    found = [w.result() if isinstance(w, Future) else w for w in waiting]
    return [tuple(torch.as_tensor(v, dtype=torch.long, device=device) for v in pair) for pair in found]


def valid_queries(center: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Whether the pixel nearest to each center is supervised; ``valid`` is the finest mask ``(B, 1, H, W)``.

    .. code-block:: python

        valid_queries(center, batch["valid_lv0"]).float().mean()
    """
    size, _, h, w = valid.shape
    pixel = center.detach().round().long()
    inside = ((pixel >= 0) & (pixel < torch.tensor([h, w], device=center.device))).all(dim=-1)
    pixel = torch.minimum(pixel.clamp(min=0), torch.tensor([h - 1, w - 1], device=center.device))
    frame = torch.arange(size, device=center.device)[:, None]
    return inside & valid[frame, 0, pixel[..., 0], pixel[..., 1]].bool()


def set_loss(logit: torch.Tensor, center: torch.Tensor, sites: Sequence[torch.Tensor], valid: torch.Tensor,
             pairs: Pairs, cfg: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Loss terms of one decoder evaluation and counts for the log.

    .. code-block:: python

        set_loss(logit, center, sites, batch["valid_lv0"], pairs, cfg)["center"]
    """
    target = torch.zeros_like(logit)
    use = valid_queries(center, valid)
    frame = torch.cat([torch.full_like(q, i) for i, (q, _) in enumerate(pairs)])
    query = torch.cat([q for q, _ in pairs])
    target[frame, query] = 1.0
    use[frame, query] = True
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    count = use.sum()
    confidence = (bce * use).sum() / count.clamp(min=1)
    goal = torch.cat([g[s] for g, (_, s) in zip(sites, pairs, strict=True)]).to(center.dtype)
    unit, beta = float(cfg["unit_px"]), float(cfg["smooth_l1_beta"])
    shift = (center[frame, query] - goal) / unit
    place = F.smooth_l1_loss(shift, torch.zeros_like(shift), beta=beta, reduction="sum") / max(len(query), 1)
    total = sum(len(g) for g in sites)
    w = cfg["loss"]
    return {"loss": float(w["class"]) * confidence + float(w["center"]) * place, "confidence": confidence,
            "center": place, "valid": count.to(logit.dtype), "matched": logit.new_tensor(float(len(query))),
            "overflow": logit.new_tensor(float(total - len(query)))}


__all__ = ["Pairs", "finish_assignment", "set_loss", "start_assignment", "valid_queries"]
