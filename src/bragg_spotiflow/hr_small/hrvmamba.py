"""The dynamic visual state-space block (DVSS) of HRVMamba-Small.

Reference: zhanghao5201/HRVMamba at 7222bc4, ``pose_estimation/mmpose/models/backbones/hrvmamba.py``. The published
Small configuration has neither the LPU nor the squeeze-and-excitation variant. A block holds, each with a residual:

1. local features: depthwise convolutions of 3, 5, 7 and 9 pixels on four channel groups, shuffled;
2. a state-space layer: DCNv4 on twice the channels, SiLU, then one selective scan along the rows, the columns and both
   reversed orders, summed on the grid;
3. a feed-forward part per pixel.

The reference hands DCNv4 a grid, although the operator shipped with it expects a flat sequence and derives a square
from its length. Here :func:`bragg_spotiflow.hr_small.operators.deform` receives the true height and width.

.. code-block:: python

    StateSpaceBlock(32, cfg["hrvmamba_s"], rate=0.0)(torch.randn(1, 32, 16, 24)).shape
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small.layers import DropPath

KERNELS = (3, 5, 7, 9)
DIRECTIONS = 4


def cross_scan(x: torch.Tensor) -> torch.Tensor:
    """``(B, D, H, W)`` read along rows, along columns and both backwards: ``(B, 4, D, H W)``.

    .. code-block:: python

        cross_scan(torch.arange(6.0).reshape(1, 1, 2, 3))[0, 1, 0]        # 0, 3, 1, 4, 2, 5
    """
    O.CALLS["cross_scan:pytorch"] += 1
    rows, columns = x.flatten(2), x.transpose(2, 3).flatten(2)
    return torch.stack([rows, columns, rows.flip(-1), columns.flip(-1)], dim=1)


def cross_merge(y: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Put the four sequences back on the grid and add them; four times the input for an unchanged scan.

    .. code-block:: python

        torch.equal(cross_merge(cross_scan(x), 2, 3), 4 * x)        # True
    """
    O.CALLS["cross_merge:pytorch"] += 1
    b, _, d, _ = y.shape
    rows = (y[:, 0] + y[:, 2].flip(-1)).reshape(b, d, height, width)
    columns = (y[:, 1] + y[:, 3].flip(-1)).reshape(b, d, width, height)
    return rows + columns.transpose(2, 3)


class LocalFeatures(nn.Module):
    """Normalize every pixel, filter four channel groups with four kernel sizes, shuffle, GELU, add the input.

    .. code-block:: python

        LocalFeatures(32)(torch.randn(1, 32, 16, 16)).shape
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        own = channels // len(KERNELS)
        self.norm = nn.LayerNorm(channels, eps=1e-5)
        self.filters = nn.ModuleList(nn.Conv2d(own, own, k, padding=k // 2, groups=own) for k in KERNELS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        parts = [f(p) for f, p in zip(self.filters, h.chunk(len(KERNELS), dim=1), strict=True)]
        # Channel j of group g becomes channel 4 j + g.
        mixed = torch.stack(parts, dim=2).flatten(1, 2)
        return x + F.gelu(mixed)


class DeformableConv(nn.Module):
    """DCNv4 with 3 x 3 samples: every pixel predicts offsets and weights for each group of channels.

    ``offsets`` starts at zero, so the layer gives only its output bias (zero) until the first update.

    .. code-block:: python

        DeformableConv(64, groups=2)(torch.randn(1, 16, 24, 64)).shape
    """

    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.groups = groups
        # Nine samples with two offsets and one weight, rounded up to a multiple of eight.
        self.offsets = nn.Linear(channels, math.ceil(27 * groups / 8) * 8)
        self.value, self.project = nn.Linear(channels, channels), nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.offsets.bias)
        nn.init.xavier_uniform_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        nn.init.xavier_uniform_(self.project.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):         # an offset needs more digits than bfloat16 has
            packed = self.offsets(x.float())
        return self.project(O.deform(self.value(x), packed, self.groups))


class StateSpace(nn.Module):
    """The state-space layer of the block ("v05_noz"): DCNv4, SiLU, four selective scans, their sum, normalization.

    .. code-block:: python

        StateSpace(32, cfg["hrvmamba_s"])(torch.randn(1, 16, 24, 32)).shape
    """

    def __init__(self, channels: int, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        inner, states, k = int(cfg["ssm_ratio"]) * channels, int(cfg["state"]), DIRECTIONS
        rank = math.ceil(channels / int(cfg["group_width"]))         # also the number of DCNv4 groups
        self.inner, self.states, self.rank = inner, states, rank
        self.enter = nn.Linear(channels, inner, bias=False)
        self.sample = DeformableConv(inner, rank)
        self.parameters_of = nn.Parameter(torch.stack(
            [nn.Linear(inner, rank + 2 * states, bias=False).weight.detach() for _ in range(k)]))
        self.step_weight = nn.Parameter(torch.empty(k, inner, rank).uniform_(-rank**-0.5, rank**-0.5))
        low, high = math.log(float(cfg["dt_min"])), math.log(float(cfg["dt_max"]))
        step = torch.exp(torch.rand(k, inner) * (high - low) + low).clamp(min=float(cfg["dt_floor"]))
        self.step_bias = nn.Parameter(step + torch.log(-torch.expm1(-step)))       # softplus of this is `step`
        self.decay = nn.Parameter(torch.log(torch.arange(1, states + 1).float()).repeat(k * inner, 1))
        self.skip = nn.Parameter(torch.ones(k * inner))
        self.norm = nn.LayerNorm(inner, eps=1e-5)
        self.leave = nn.Linear(inner, channels, bias=False)
        self.drop = nn.Dropout(float(cfg["dropout"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, _ = x.shape
        k, d, n = DIRECTIONS, self.inner, self.states
        x = F.silu(self.sample(self.enter(x)))
        # The parameters of the recurrence and the recurrence itself always use 32-bit floats.
        with torch.autocast(x.device.type, enabled=False):
            u = cross_scan(x.float().permute(0, 3, 1, 2)).flatten(1, 2)
            # Step size, input and output weights of every position, from its own features.
            found = F.conv1d(u, self.parameters_of.reshape(-1, d, 1), groups=k).reshape(b, k, -1, h * w)
            step, into, out = found.split([self.rank, n, n], dim=2)
            step = F.conv1d(step.reshape(b, -1, h * w), self.step_weight.reshape(k * d, self.rank, 1), groups=k)
            y = O.scan(u, step, -torch.exp(self.decay), into, out, self.skip, self.step_bias.flatten())
            y = self.norm(cross_merge(y.reshape(b, k, d, h * w), h, w).permute(0, 2, 3, 1))
        return self.drop(self.leave(y))


class FeedForward(nn.Sequential):
    """Two linear layers per pixel with GELU and dropout.

    .. code-block:: python

        FeedForward(32, 2, 0.1)(torch.randn(1, 16, 24, 32)).shape
    """

    def __init__(self, channels: int, ratio: int, dropout: float) -> None:
        super().__init__(nn.Linear(channels, ratio * channels), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(ratio * channels, channels), nn.Dropout(dropout))


class StateSpaceBlock(nn.Module):
    """Local features, state-space layer and feed-forward part, each with a residual.

    .. code-block:: python

        StateSpaceBlock(256, cfg["hrvmamba_s"], rate=0.1)
    """

    def __init__(self, channels: int, cfg: Mapping[str, Any], rate: float) -> None:
        super().__init__()
        self.local = LocalFeatures(channels)
        self.norm1, self.norm2 = nn.LayerNorm(channels, eps=1e-5), nn.LayerNorm(channels, eps=1e-5)
        self.space = StateSpace(channels, cfg)
        self.feed = FeedForward(channels, int(cfg["mlp_ratio"]), float(cfg["dropout"]))
        self.drop = DropPath(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.local(x).permute(0, 2, 3, 1)
        h = h + self.drop(self.space(self.norm1(h)))
        h = h + self.drop(self.feed(self.norm2(h)))
        return h.permute(0, 3, 1, 2)


__all__ = ["DIRECTIONS", "KERNELS", "DeformableConv", "FeedForward", "LocalFeatures", "StateSpace",
           "StateSpaceBlock", "cross_merge", "cross_scan"]
