"""Strength readout on the finest shared features, its transform and bilinear sampling.

Coordinates are ``(row, col)`` in pixels with integer values at pixel centers, as everywhere in this project; the
reciprocal coordinates are ``qx = (row - 128) * 0.02`` and ``qy = (col - 128) * 0.02`` in 1/Å.

.. code-block:: python

    head = strength_head(32, 32, seed=7)
    out, features = forward_shared(model, x)          # out equals model(x)
    u = head(features)                                # (B, 1, 256, 256), nonnegative
    strength = strength_from_u(sample_bilinear(u, b, rc), scale)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow import a7


def u_from_strength(strength: np.ndarray, scale: float, power: float = 0.25) -> np.ndarray:
    """``(I_G / s) ** power`` in float64; zero stays zero.

    .. code-block:: python

        u_from_strength(np.array([0.0, 16.0]), 1.0)   # [0., 2.]
    """
    x = np.asarray(strength, dtype=np.float64)
    if (x < 0).any() or not np.isfinite(x).all():
        raise ValueError("strengths must be finite and nonnegative")
    if not scale > 0:
        raise ValueError("the strength scale must be positive")
    return (x / scale) ** power


def strength_from_u(u: np.ndarray, scale: float, power: float = 0.25) -> np.ndarray:
    """Inverse of :func:`u_from_strength`: ``s * u ** (1 / power)``.

    .. code-block:: python

        strength_from_u(np.array([2.0]), 1.0)   # [16.]
    """
    return scale * np.asarray(u, dtype=np.float64) ** (1.0 / power)


def pixel_to_q(rc: np.ndarray) -> np.ndarray:
    """``(row, col)`` pixels to ``(qx, qy)`` in 1/Å.

    .. code-block:: python

        pixel_to_q(np.array([[128.0, 130.5]]))   # [[0., 0.05]]
    """
    return (np.asarray(rc, dtype=np.float64) - np.asarray(a7.CENTER, dtype=np.float64)) * a7.DQ


def q_to_pixel(q: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pixel_to_q`.

    .. code-block:: python

        q_to_pixel(np.array([[0.0, 0.05]]))   # [[128., 130.5]]
    """
    return np.asarray(q, dtype=np.float64) / a7.DQ + np.asarray(a7.CENTER, dtype=np.float64)


class StrengthHead(nn.Module):
    """3x3 convolution, ReLU, 1x1 convolution, softplus; starts near ``u = 1`` (the training median).

    .. code-block:: python

        StrengthHead(32, 32)(torch.zeros(1, 32, 8, 8)).shape   # (1, 1, 8, 8)
    """

    def __init__(self, in_channels: int, hidden: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_channels, hidden, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(hidden, 1, 1))
        nn.init.constant_(self.body[-1].bias, math.log(math.e - 1.0))      # softplus(bias) = 1

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.body(features))


def strength_head(in_channels: int, hidden: int, seed: int) -> StrengthHead:
    """Head initialized from its own random stream; the global torch RNG is left untouched.

    .. code-block:: python

        a, b = strength_head(32, 32, 1), strength_head(32, 32, 1)      # identical weights
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) % (2**63))
        return StrengthHead(in_channels, hidden)


def forward_shared(model: nn.Module, x: torch.Tensor) -> tuple[dict[str, object], torch.Tensor]:
    """The unchanged ``model(x)`` plus the finest backbone features that feed the heatmap and flow heads.

    .. code-block:: python

        out, features = forward_shared(model, x)
    """
    kept: list[torch.Tensor] = []
    handle = model._backbone.register_forward_hook(lambda _m, _i, o: kept.append(o[0]))
    try:
        out = model(x)
    finally:
        handle.remove()
    return out, kept[0]


def sample_bilinear(maps: torch.Tensor, batch: torch.Tensor, rc: torch.Tensor) -> torch.Tensor:
    """Bilinear values of ``(B, 1, H, W)`` maps at ``(row, col)`` points of frames ``batch`` (clamped to the grid).

    Written with plain indexing: its backward pass is deterministic on the GPU, unlike ``grid_sample``'s.

    .. code-block:: python

        sample_bilinear(u, torch.tensor([0]), torch.tensor([[10.5, 20.0]]))
    """
    h, w = maps.shape[-2:]
    r, c = rc[:, 0].clamp(0, h - 1), rc[:, 1].clamp(0, w - 1)
    r0, c0 = r.floor().clamp(max=h - 2).long(), c.floor().clamp(max=w - 2).long()
    fr, fc = (r - r0).to(maps.dtype), (c - c0).to(maps.dtype)
    flat = maps[:, 0].reshape(-1)
    base = (batch * h + r0) * w + c0
    return (flat[base] * (1 - fr) * (1 - fc) + flat[base + w] * fr * (1 - fc)
            + flat[base + 1] * (1 - fr) * fc + flat[base + w + 1] * fr * fc)
