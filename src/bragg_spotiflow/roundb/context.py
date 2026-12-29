"""Stage 4: one block at the 32 x 32 level, either global self-attention or a parameter-matched convolution.

H2-DETR (arXiv 2612.14489) keeps convolutions at the finest stage and standard global self-attention at the coarser
ones. Here one such attention block follows the encoder features of the 32 x 32 level, before the pooling, so the skip
connection and the bottleneck both see it. The control replaces only the attention by two 3 x 3 convolutions with the
same number of parameters; the feed-forward part is shared by design. Both blocks return their input unchanged at
initialization, so a new arm starts as exactly the function of the reference arm with the same seed.

.. code-block:: python

    model = context_model(b, 0, "attention")
    out, _ = model(x, angle, None, supervised=4)
"""

from __future__ import annotations

import math

import torch
from torch import nn

from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.roundb.settings import RoundB


def sine_position(side: int, channels: int, longest: float) -> torch.Tensor:
    """Fixed code ``(side * side, channels)`` of the token centers relative to the beam center.

    Sines and cosines of row and column at periods from two tokens to ``longest`` tokens, the usual code of image
    transformers. It only tells the attention where a token lies. It holds no spacing, lattice or symmetry of a pattern;
    which relations between positions matter has to be learned from the frames.

    .. code-block:: python

        sine_position(32, 256, 64.0).shape        # (1024, 256)
    """
    if channels % 4:
        raise ValueError("the position code needs a multiple of four channels")
    axis = torch.arange(side, dtype=torch.float64) - (side - 1) / 2
    period = torch.logspace(math.log2(2.0), math.log2(longest), channels // 4, base=2, dtype=torch.float64)
    phase = 2 * math.pi * axis[:, None] / period
    row, col = phase[:, None].expand(-1, side, -1), phase[None].expand(side, -1, -1)
    return torch.cat([row.sin(), row.cos(), col.sin(), col.cos()], dim=-1).reshape(side * side, channels).float()


class GlobalAttention(nn.Module):
    """Multi-head self-attention over all tokens; position enters queries and keys only.

    Written out, because the fused kernels of PyTorch have no deterministic backward pass under the ``warn_only``
    setting that all fits of this project use.

    .. code-block:: python

        GlobalAttention(256, 8, 32, 64.0)(tokens).shape        # (B, 1024, 256)
    """

    def __init__(self, channels: int, heads: int, side: int, longest: float) -> None:
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.output = (nn.Linear(channels, channels) for _ in range(4))
        self.register_buffer("position", sine_position(side, channels, longest), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size, n, c = x.shape
        located = x + self.position
        q, k, v = (f(z).view(size, n, self.heads, c // self.heads).transpose(1, 2)
                   for f, z in ((self.query, located), (self.key, located), (self.value, x)))
        weight = (q @ k.transpose(2, 3) / math.sqrt(c // self.heads)).softmax(dim=-1)
        return self.output((weight @ v).transpose(1, 2).reshape(size, n, c))


class LocalMixing(nn.Module):
    """Two 3 x 3 convolutions with the parameter count of :class:`GlobalAttention`; each token sees 5 x 5 neighbors.

    .. code-block:: python

        LocalMixing(256, 32)(tokens).shape        # (B, 1024, 256)
    """

    def __init__(self, channels: int, side: int) -> None:
        super().__init__()
        # 18 c h + h + c weights and biases against 4 (c^2 + c) of the attention.
        hidden = round((4 * channels**2 + 3 * channels) / (18 * channels + 1))
        self.side = side
        self.enter = nn.Conv2d(channels, hidden, 3, padding=1)
        self.output = nn.Conv2d(hidden, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size, _, c = x.shape
        grid = x.transpose(1, 2).reshape(size, c, self.side, self.side)
        return self.output(nn.functional.gelu(self.enter(grid))).flatten(2).transpose(1, 2)


class ContextBlock(nn.Module):
    """Pre-normalized mixing and feed-forward parts with residual connections; the identity at initialization.

    .. code-block:: python

        block = ContextBlock("attention", 256, 32, 8, 2, 64.0)
        torch.equal(block(x), x)        # True before any update
    """

    def __init__(self, kind: str, channels: int, side: int, heads: int, ratio: int, longest: float) -> None:
        super().__init__()
        if kind not in ("attention", "conv"):
            raise ValueError(f"unknown context block {kind!r}")
        self.norms = nn.ModuleList([nn.LayerNorm(channels), nn.LayerNorm(channels)])
        self.mix = GlobalAttention(channels, heads, side, longest) if kind == "attention" else LocalMixing(channels,
                                                                                                          side)
        self.enter, self.leave = nn.Linear(channels, ratio * channels), nn.Linear(ratio * channels, channels)
        for last in (self.mix.output, self.leave):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self.mix(self.norms[0](tokens))
        tokens = tokens + self.leave(nn.functional.gelu(self.enter(self.norms[1](tokens))))
        return tokens.transpose(1, 2).reshape(size, c, h, w)


def context_model(b: RoundB, seed: int, kind: str) -> nn.Module:
    """The Round A detector of a seed with one more block after its 32 x 32 encoder level.

    All weights shared with the reference arm have the same initial values. The feed-forward part exists in both kinds
    of block and starts from the same values too; only the mixing part has a random stream per kind.

    .. code-block:: python

        context_model(b, 0, "conv")
    """
    c = b.cfg["context"]
    model = detector_model(b.a, seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stream_seed(b.cfg["experiment_id"], seed, "context", kind) % 2**63)
        block = ContextBlock(kind, int(c["channels"]), int(c["side"]), int(c["heads"]), int(c["mlp_ratio"]),
                             float(c["longest_period_px"]) * int(c["side"]) / 256)
        torch.manual_seed(stream_seed(b.cfg["experiment_id"], seed, "context", "feed-forward") % 2**63)
        block.enter.reset_parameters()                                # the other half, `leave`, starts at zero
    level = model.net._backbone.down_blocks[int(c["level"])]
    if not isinstance(level, nn.Sequential):
        raise TypeError("the encoder level is not a sequence of blocks any more")
    level.append(block)
    return model


__all__ = ["ContextBlock", "GlobalAttention", "LocalMixing", "context_model", "sine_position"]
