"""Stage 7: a small network that corrects the center of a frozen detection from high-resolution features around it.

Four refiners share everything but their last layer and loss:

===============  ==========================================  ================================================
arm              output                                      loss
===============  ==========================================  ================================================
offset           correction ``(dy, dx)`` in pixels           Smooth L1 per coordinate
flow_l1          unit vector ``(z, y, x)``                   sum of the three absolute differences
flow_chord       unit vector                                 chord ``|u - t| = 2 sin(angle / 2)``
flow_geodesic    unit vector                                 angle ``atan2(|u x t|, u . t)``
===============  ==========================================  ================================================

The vector of a correction ``d`` with ``r = |d| / sigma`` is ``(1 - r^2, 2 dy / sigma, 2 dx / sigma) / (1 + r^2)``;
its inverse is ``sigma (y, x) / (1 + z)``. The angle to the pole ``(1, 0, 0)`` is ``2 atan(r)``. One pixel is worth
``2 / (1 + r^2)`` radians, so all three losses on the sphere weigh large corrections less than an error in pixels.

.. code-block:: python

    refiners = {k: Refiner(k, 34, cfg, seed_text, seed) for k in cfg["arms"]}
    loss = refine_loss("flow_chord", refiners["flow_chord"](patches), target_px, cfg)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.roundb.diffusion import LAST
from bragg_spotiflow.roundb.setmodel import sample

EPSILON = 1e-6                                 # radians: far below any error of interest, keeps gradients finite
REFINED, TOO_LONG, NOT_FINITE, OUTSIDE = 0, 1, 2, 3          # status codes of the Round 7 decoder


def to_sphere(offset: torch.Tensor, sigma: float) -> torch.Tensor:
    """Unit vectors ``(z, y, x)`` of corrections ``(dy, dx)`` in pixels.

    .. code-block:: python

        to_sphere(torch.zeros(1, 2), 1.0)        # [[1, 0, 0]]
    """
    d = offset / sigma
    r2 = (d**2).sum(dim=-1, keepdim=True)
    return torch.cat([1 - r2, 2 * d], dim=-1) / (1 + r2)


def from_sphere(vector: torch.Tensor, sigma: float) -> torch.Tensor:
    """Corrections of unit vectors; next to the opposite pole they are infinite and fall back later.

    .. code-block:: python

        from_sphere(to_sphere(d, 1.0), 1.0)        # d
    """
    return sigma * vector[..., 1:] / (1 + vector[..., :1])


def unit(vector: torch.Tensor) -> torch.Tensor:
    """Normalized vectors; a zero vector stays zero, which reads as a zero correction, and has finite gradients.

    .. code-block:: python

        unit(torch.tensor([[2.0, 0.0, 0.0]]))        # [[1, 0, 0]]
    """
    return vector / vector.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def length(vector: torch.Tensor) -> torch.Tensor:
    """Euclidean length with a zero gradient at zero instead of an undefined one.

    .. code-block:: python

        length(torch.zeros(2, 3))        # [0, 0]
    """
    return torch.sqrt((vector**2).sum(dim=-1) + EPSILON**2) - EPSILON


def angle_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle of two unit vectors, stable for nearly parallel and nearly opposite ones.

    .. code-block:: python

        angle_between(to_sphere(d, 1.0), torch.tensor([[1.0, 0.0, 0.0]]))        # 2 atan(|d|)
    """
    return torch.atan2(length(torch.linalg.cross(a, b, dim=-1)), (a * b).sum(dim=-1))


class Refiner(nn.Module):
    """Two small convolutions over the patch and one linear layer for the correction; starts at no correction.

    .. code-block:: python

        Refiner("offset", 34, b.cfg["refine"], "sf-bragg-roundb", 0)(patches).shape        # (n, 2)
    """

    def __init__(self, kind: str, channels: int, cfg: Mapping[str, Any], text: str, seed: int) -> None:
        super().__init__()
        self.kind, width, side = kind, int(cfg["width"]), int(cfg["patch_px"])
        with torch.random.fork_rng(devices=[]):                  # the shared layers of all arms start equal
            torch.manual_seed(stream_seed(text, seed, "refiner") % 2**63)
            self.trunk = nn.Sequential(nn.Conv2d(channels, width, 1), nn.GELU(), nn.Conv2d(width, width, 3), nn.GELU(),
                                       nn.Conv2d(width, width, 3), nn.GELU(), nn.Flatten(),
                                       nn.Linear(width * (side - 4)**2, width), nn.GELU())
        self.leave = nn.Linear(width, 2 if kind == "offset" else 3)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        if kind != "offset":
            with torch.no_grad():
                self.leave.bias[0] = 1.0                         # the pole: no correction

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Corrections in pixels for ``offset``, else unit vectors."""
        out = self.leave(self.trunk(patches))
        return out if self.kind == "offset" else unit(out)


def patch_points(center: torch.Tensor, side: int) -> torch.Tensor:
    """Sampling positions ``(n, side * side, 2)`` one pixel apart around real-valued centers ``(n, 2)``.

    .. code-block:: python

        patch_points(torch.tensor([[10.3, 20.7]]), 9)[0, 40]        # [10.3, 20.7]
    """
    axis = torch.arange(side, device=center.device, dtype=center.dtype) - (side - 1) / 2
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    return center[:, None] + grid


def cut_patches(maps: torch.Tensor, owner: torch.Tensor, center: torch.Tensor, side: int) -> torch.Tensor:
    """Patches ``(n, C, side, side)`` of ``(B, C, 256, 256)`` maps around predicted centers of the frames ``owner``.

    ``owner`` is sorted. The patch is centered on the prediction itself, never on a pixel or a reference.

    .. code-block:: python

        cut_patches(maps, owner, center, 9).shape
    """
    counts = torch.bincount(owner, minlength=len(maps)).tolist()
    out, start = [], 0
    for m, n in zip(maps, counts, strict=True):
        if n:
            values = sample(m[None], patch_points(center[start:start + n], side)[None], 1)[0]
            out.append(values.transpose(1, 2).reshape(n, -1, side, side))
        start += n
    return torch.cat(out) if out else maps.new_zeros((0, maps.shape[1], side, side))


def refine_loss(kind: str, output: torch.Tensor, target: torch.Tensor, cfg: Mapping[str, Any]) -> torch.Tensor:
    """Mean loss over matched detections; ``target`` holds the true corrections in pixels. Zero without any.

    .. code-block:: python

        refine_loss("offset", torch.zeros(4, 2), target, cfg)
    """
    if not len(target):
        return output.sum() * 0.0
    if kind == "offset":
        return F.smooth_l1_loss(output, target, beta=float(cfg["smooth_l1_beta"]), reduction="none").sum(dim=1).mean()
    goal = to_sphere(target, float(cfg["sigma_px"]))
    if kind == "flow_l1":
        return (output - goal).abs().sum(dim=1).mean()
    if kind == "flow_chord":
        return length(output - goal).mean()
    if kind == "flow_geodesic":
        return angle_between(output, goal).mean()
    raise ValueError(f"unknown refiner {kind!r}")


@torch.no_grad()
def corrected(kind: str, output: torch.Tensor, center: torch.Tensor, cfg: Mapping[str, Any]
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Final centers and status codes; an unusable correction leaves the frozen center as it was.

    .. code-block:: python

        center, status = corrected("flow_l1", refiner(patches), frozen, cfg)
    """
    shift = output if kind == "offset" else from_sphere(output, float(cfg["sigma_px"]))
    size = torch.linalg.vector_norm(shift, dim=-1)
    moved = center + shift
    status = torch.full_like(size, REFINED, dtype=torch.long)
    status[((moved < 0) | (moved > LAST)).any(dim=-1)] = OUTSIDE
    status[size > float(cfg["max_offset_px"])] = TOO_LONG
    status[~torch.isfinite(size)] = NOT_FINITE
    return torch.where((status == REFINED)[:, None], moved, center), status


def learning_rate(cfg: Mapping[str, Any], update: int, total: int) -> float:
    """Cosine decay from ``lr`` to ``min_lr``, as for the candidate scorers.

    .. code-block:: python

        learning_rate(cfg, 0, 100) == cfg["lr"]
    """
    low, high = float(cfg["min_lr"]), float(cfg["lr"])
    return low + 0.5 * (high - low) * (1 + math.cos(math.pi * update / max(1, total - 1)))


__all__ = ["NOT_FINITE", "OUTSIDE", "REFINED", "TOO_LONG", "Refiner", "angle_between", "corrected", "cut_patches",
           "from_sphere", "learning_rate", "length", "patch_points", "refine_loss", "to_sphere", "unit"]
