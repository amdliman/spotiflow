"""The transformer block of HRFormer-Small: attention in 7 x 7 windows and a convolutional feed-forward part.

Reference: HRNet/HRFormer at 1245b88, ``pose/mmpose/models/backbones/modules``. Two deliberate differences: the padded
pixels of border windows are excluded from the attention (published: attended as zeros), and the relative position bias
is added to the scores. The pose code computes this bias, but its addition is commented out there; the paper and the
classification and segmentation code of the same repository add it.

Windows do not overlap and are not shifted. Information crosses their borders in the 3 x 3 depthwise convolution of the
feed-forward part, which runs on the reassembled grid, and in the fusions.

.. code-block:: python

    TransformerBlock(32, heads=1, window=7, ratio=4, rate=0.0)(torch.randn(2, 32, 64, 64)).shape
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.hr_small.layers import BatchNorm, DropPath


def padding(size: int, window: int) -> tuple[int, int]:
    """Pixels to add before and after one axis; the smaller half comes first.

    .. code-block:: python

        padding(256, 7), padding(128, 7)        # ((1, 2), (2, 3))
    """
    total = -size % window
    return total // 2, total - total // 2


def partition(x: torch.Tensor, window: int) -> torch.Tensor:
    """``(B, H, W, C)`` to ``(B, windows, window**2, C)``, windows and pixels in row-major order.

    .. code-block:: python

        partition(torch.randn(2, 14, 21, 8), 7).shape        # (2, 6, 49, 8)
    """
    b, h, w, c = x.shape
    x = x.reshape(b, h // window, window, w // window, window, c).transpose(2, 3)
    return x.reshape(b, -1, window * window, c)


def merge(x: torch.Tensor, window: int, height: int, width: int) -> torch.Tensor:
    """The inverse of :func:`partition` for a grid of ``height`` x ``width`` pixels.

    .. code-block:: python

        merge(partition(x, 7), 7, 14, 21)
    """
    b, _, _, c = x.shape
    x = x.reshape(b, height // window, width // window, window, window, c).transpose(2, 3)
    return x.reshape(b, height, width, c)


@functools.lru_cache(maxsize=32)
def _excluded(height: int, width: int, window: int, device: torch.device) -> torch.Tensor:
    """``(windows, 1, 1, window**2)`` with minus infinity for padded pixels and 0 for real ones."""
    with torch.inference_mode(False):
        real = torch.ones(1, height, width, 1, device=device)
        real = F.pad(real, (0, 0, *padding(width, window), *padding(height, window)))
        keys = partition(real, window)[0, :, :, 0]
        return torch.zeros_like(keys).masked_fill(keys == 0, -torch.inf)[:, None, None, :]


def relative_index(window: int) -> torch.Tensor:
    """Row of the bias table for every (query, key) pair of a window: ``(dy + w - 1) (2 w - 1) + dx + w - 1``.

    .. code-block:: python

        relative_index(7).shape        # (49, 49)
    """
    y, x = (v.flatten() for v in torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij"))
    dy, dx = y[:, None] - y[None, :], x[:, None] - x[None, :]
    return (dy + window - 1) * (2 * window - 1) + dx + window - 1


class WindowAttention(nn.Module):
    """Multi-head self-attention within non-overlapping windows of a channel-last grid.

    .. code-block:: python

        WindowAttention(64, heads=2, window=7)(torch.randn(1, 32, 32, 64)).shape
    """

    def __init__(self, channels: int, heads: int, window: int) -> None:
        super().__init__()
        self.heads, self.window = heads, window
        self.query, self.key, self.value = (nn.Linear(channels, channels) for _ in range(3))
        self.project = nn.Linear(channels, channels)
        self.bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.bias, std=0.02)
        self.register_buffer("index", relative_index(window), persistent=False)

    def scores_bias(self, height: int, width: int) -> torch.Tensor:
        """Position bias plus exclusion of padded keys, ``(windows, heads, window**2, window**2)``.

        .. code-block:: python

            attention.scores_bias(32, 32)
        """
        position = self.bias[self.index].permute(2, 0, 1)
        return position[None] + _excluded(height, width, self.window, position.device).to(position.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        size = self.window
        (top, bottom), (left, right) = padding(h, size), padding(w, size)
        padded = F.pad(x, (0, 0, left, right, top, bottom))
        height, width = padded.shape[1:3]
        tokens = partition(padded, size)
        windows = tokens.shape[1]
        # All windows of an image sit in the axis of the heads, so one bias serves every image of the batch.
        q, k, v = (layer(tokens).reshape(b, windows, size * size, self.heads, -1).transpose(2, 3)
                   .reshape(b, windows * self.heads, size * size, -1) for layer in (self.query, self.key, self.value))
        bias = self.scores_bias(h, w).reshape(1, windows * self.heads, size * size, size * size)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        out = out.reshape(b, windows, self.heads, size * size, -1).transpose(2, 3).reshape(b, windows, size * size, c)
        grid = merge(self.project(out), size, height, width)
        return grid[:, top:top + h, left:left + w]


class ConvFeedForward(nn.Module):
    """1 x 1, depthwise 3 x 3 and 1 x 1 convolutions, each with batch normalization and GELU (``MlpDWBN``).

    .. code-block:: python

        ConvFeedForward(32, 4)(torch.randn(2, 32, 64, 64)).shape
    """

    def __init__(self, channels: int, ratio: int) -> None:
        super().__init__()
        wide = ratio * channels
        self.body = nn.Sequential(nn.Conv2d(channels, wide, 1), BatchNorm(wide), nn.GELU(),
                                  nn.Conv2d(wide, wide, 3, padding=1, groups=wide), BatchNorm(wide), nn.GELU(),
                                  nn.Conv2d(wide, channels, 1), BatchNorm(channels), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class TransformerBlock(nn.Module):
    """``x + attention(norm(x))``, then ``x + feed_forward(norm(x))``; layer norms with eps 1e-6.

    .. code-block:: python

        TransformerBlock(256, heads=8, window=7, ratio=4, rate=0.1)
    """

    def __init__(self, channels: int, heads: int, window: int, ratio: int, rate: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(channels, eps=1e-6), nn.LayerNorm(channels, eps=1e-6)
        self.attention = WindowAttention(channels, heads, window)
        self.feed = ConvFeedForward(channels, ratio)
        self.drop = DropPath(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.permute(0, 2, 3, 1)
        h = h + self.drop(self.attention(self.norm1(h)))
        f = self.norm2(h).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return h.permute(0, 3, 1, 2) + self.drop(self.feed(f))


__all__ = ["ConvFeedForward", "TransformerBlock", "WindowAttention", "merge", "padding", "partition",
           "relative_index"]
