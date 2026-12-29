"""Stage 6: one image encoder and one list of movable centers, for D0 to D3.

The image encoder is the U-Net of the reference detector without its heatmap and flow heads. The decoder maps noisy or
present centers and a time to a confidence logit and a new center per query. It has no memory between its evaluations
and no identity per slot, so ordinary refinement and denoising use exactly the same function with the same weights and
differ only in which centers it is given. Image features are computed once per frame and reused.

=====  ==========================  =====================================
arm    centers given to decoder    mixing between queries
=====  ==========================  =====================================
D0     its own previous output     none; matched feed-forward layer
D1     its own previous output     self-attention
D2     noisy centers               none; matched feed-forward layer
D3     noisy centers               self-attention
=====  ==========================  =====================================

.. code-block:: python

    model = SetDetector(b, "D1", 0, encoder_state)
    logit, center = model.decode(model.features(x, angle), centers, times)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.roundb.diffusion import LAST, MIDDLE
from bragg_spotiflow.roundb.settings import RoundB

STRIDES = (1, 2, 4, 8)                       # feature levels given to the decoder: 256, 128, 64 and 32 pixels
CHANNELS = (32, 32, 64, 128)


def sample(features: torch.Tensor, points: torch.Tensor, stride: int) -> torch.Tensor:
    """Bilinear values ``(B, ..., C)`` of ``(B, C, H, W)`` features at detector positions ``(B, ..., 2)``.

    A feature pixel of a level covers ``stride`` detector pixels and stands for the middle of them. Outside the grid
    the edge value counts. Written with a flat index, whose backward pass is deterministic on a GPU; that of
    ``grid_sample`` is not.

    .. code-block:: python

        sample(torch.rand(1, 8, 128, 128), torch.tensor([[[10.0, 20.0]]]), 2).shape        # (1, 1, 8)
    """
    size, c, h, w = features.shape
    flat = features.permute(0, 2, 3, 1).reshape(-1, c)
    shape = points.shape[:-1]
    p = points.reshape(size, -1, 2)
    p = (p - (stride - 1) / 2) / stride
    row, col = p[..., 0].clamp(0, h - 1), p[..., 1].clamp(0, w - 1)
    r0, c0 = (v.detach().floor().clamp(max=n - 2) for v, n in ((row, h), (col, w)))
    fr, fc = (row - r0)[..., None], (col - c0)[..., None]
    base = torch.arange(size, device=p.device)[:, None] * h * w + r0.long() * w + c0.long()

    def at(shift: int) -> torch.Tensor:
        return flat.index_select(0, (base + shift).reshape(-1)).view(size, -1, c)

    top = at(0) * (1 - fc) + at(1) * fc
    low = at(w) * (1 - fc) + at(w + 1) * fc
    return (top * (1 - fr) + low * fr).reshape(*shape, c)


def sine_code(values: torch.Tensor, width: int, shortest: float, longest: float) -> torch.Tensor:
    """Sines and cosines of ``values`` ``(..., k)`` at ``width / (2 k)`` periods each, concatenated.

    .. code-block:: python

        sine_code(torch.zeros(4, 2), 128, 4.0, 512.0).shape        # (4, 128)
    """
    count = width // (2 * values.shape[-1])
    period = torch.logspace(math.log2(shortest), math.log2(longest), count, base=2, device=values.device)
    phase = 2 * math.pi * values[..., None] / period
    return torch.cat([phase.sin(), phase.cos()], dim=-1).flatten(-2)


class QueryAttention(nn.Module):
    """Self-attention between the queries of a frame, with their positions in queries and keys.

    .. code-block:: python

        QueryAttention(128, 4)(h, position).shape
    """

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.output = (nn.Linear(width, width) for _ in range(4))

    def forward(self, h: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        size, n, c = h.shape
        q, k, v = (f(z).view(size, n, self.heads, c // self.heads).transpose(1, 2)
                   for f, z in ((self.query, h + position), (self.key, h + position), (self.value, h)))
        weight = (q @ k.transpose(2, 3) / math.sqrt(c // self.heads)).softmax(dim=-1)
        return self.output((weight @ v).transpose(1, 2).reshape(size, n, c))


class QueryFeedForward(nn.Module):
    """The control without communication: a feed-forward layer of the same parameter count that sees the same inputs.

    .. code-block:: python

        QueryFeedForward(128)(h, position).shape
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        hidden = round((4 * width**2 + 3 * width) / (2 * width + 1))
        self.enter, self.output = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, h: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        return self.output(F.gelu(self.enter(h + position)))


class ImageSampling(nn.Module):
    """Multi-scale deformable attention: every query reads a few learned positions around its center on every level.

    Offsets are in pixels of the level. They start on rings around the center, with equal weights. Every head reads its
    own group of the entered channels: a value projection of the whole 256 x 256 map in every layer and evaluation
    would cost more than the rest of the decoder and repeats what the entry convolution does once.

    .. code-block:: python

        ImageSampling(128, 4, 4)(h, centers, features).shape
    """

    def __init__(self, width: int, heads: int, points: int) -> None:
        super().__init__()
        self.shape = (heads, len(STRIDES), points)
        self.offsets, self.weights = (nn.Linear(width, k * math.prod(self.shape)) for k in (2, 1))
        self.output = nn.Linear(width, width)
        turn = 2 * math.pi * torch.arange(heads) / heads
        ring = torch.stack([turn.sin(), turn.cos()], dim=-1)[:, None, None] * torch.arange(points)[None, None, :, None]
        with torch.no_grad():
            for layer in (self.offsets, self.weights):
                layer.weight.zero_()
                layer.bias.zero_()
            self.offsets.bias.copy_(ring.expand(*self.shape, 2).reshape(-1))

    def forward(self, h: torch.Tensor, centers: torch.Tensor, features: Sequence[torch.Tensor]) -> torch.Tensor:
        size, n, width = h.shape
        heads, levels, points = self.shape
        # Heads become frames of their own, so that one call reads all of them.
        offset = self.offsets(h).view(size, n, heads, levels, points, 2).transpose(1, 2)
        weight = self.weights(h).view(size, n, heads, levels * points).softmax(dim=-1)
        weight = weight.view(size, n, heads, levels, points, 1).transpose(1, 2)
        total = h.new_zeros(size, heads, n, width // heads)
        for k, (stride, f) in enumerate(zip(STRIDES, features, strict=True)):
            where = centers[:, None, :, None] + offset[:, :, :, k] * stride
            own = sample(f.reshape(size * heads, width // heads, *f.shape[2:]), where.flatten(0, 1), stride)
            total = total + (own.view(size, heads, n, points, -1) * weight[:, :, :, k]).sum(dim=3)
        return self.output(total.transpose(1, 2).reshape(size, n, width))


class DecoderLayer(nn.Module):
    """Query mixing, scale and shift by the time, image sampling and feed-forward, each pre-normalized and residual.

    .. code-block:: python

        DecoderLayer(128, 4, 4, 256, attention=True)(h, position, time, centers, features).shape
    """

    def __init__(self, width: int, heads: int, points: int, hidden: int, attention: bool) -> None:
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.mix = QueryAttention(width, heads) if attention else QueryFeedForward(width)
        self.time = nn.Linear(width, 2 * width)
        nn.init.zeros_(self.time.weight)
        nn.init.zeros_(self.time.bias)
        self.image = ImageSampling(width, heads, points)
        self.last = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, h: torch.Tensor, position: torch.Tensor, time: torch.Tensor, centers: torch.Tensor,
                features: Sequence[torch.Tensor]) -> torch.Tensor:
        h = h + self.mix(self.norms[0](h), position)
        # The time follows the query mixing, as in DiffuDETR.
        scale, shift = self.time(time)[:, None].chunk(2, dim=-1)
        h = h * (1 + scale) + shift
        h = h + self.image(self.norms[1](h), centers, features)
        return h + self.last(self.norms[2](h))


class SetDetector(nn.Module):
    """Image encoder and center decoder of one arm.

    ``encoder_state`` are the weights of the trained reference detector. The image encoder is its whole U-Net with the
    angle conditioning; it stays trainable. Everything else is new and starts from random values. All arms of a seed
    share the encoder state and, where the shapes agree, the initial decoder weights.

    .. code-block:: python

        SetDetector(b, "D3", 0, load_state(b.a, "Original", 0)["model"])
    """

    def __init__(self, b: RoundB, arm: str, seed: int, encoder_state: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        c = b.cfg["set"]
        self.spec, self.width = dict(c["arms"][arm]), int(c["width"])
        image = detector_model(b.a, seed)
        image.load_state_dict(encoder_state)
        del image.net._post, image.net._flow                       # no second detector beside the queries
        self.image = image

        def seeded(name: str, factory: Any) -> nn.Module:
            """Every part has a random stream of its own, so that another mixing layer changes nothing else."""
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(stream_seed(b.cfg["experiment_id"], seed, "set", name) % 2**63)
                return factory()

        width, heads = self.width, int(c["heads"])
        self.enter = seeded("enter", lambda: nn.ModuleList(
            nn.Sequential(nn.Conv2d(k, width, 1), nn.GroupNorm(8, width)) for k in CHANNELS))
        self.layers = nn.ModuleList(seeded(f"layer{i}", lambda: DecoderLayer(
            width, heads, int(c["points"]), int(c["feed_forward"]), True)) for i in range(int(c["layers"])))
        if not self.spec["attention"]:
            for i, layer in enumerate(self.layers):
                layer.mix = seeded(f"control{i}", lambda: QueryFeedForward(width))
        self.content = seeded("content", lambda: nn.Linear(width, width))
        self.place = seeded("place", lambda: nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)))
        self.clock = seeded("clock", lambda: nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)))
        self.norm = nn.LayerNorm(width)
        self.confidence, self.move = nn.Linear(width, 1), nn.Linear(width, 2)
        for last in (self.confidence, self.move):                  # start: logit 0 and every center where it was given
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def features(self, x: torch.Tensor, angle: torch.Tensor) -> list[torch.Tensor]:
        """Decoder features of the four levels, once per frame."""
        pyramid = self.image._unet(x, self.image.condition(angle, None))
        return [enter(f) for enter, f in zip(self.enter, pyramid, strict=False)]

    def decode(self, features: Sequence[torch.Tensor], centers: torch.Tensor, times: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits ``(B, Q)`` and new centers ``(B, Q, 2)`` in pixels from given centers and one time per frame.

        The new center is the given one plus a predicted shift in units of 4 px. It may lie outside the detector;
        :func:`~bragg_spotiflow.roundb.setloss.valid_queries` and the decoder leave such queries out.
        """
        position = self.place(sine_code(centers - MIDDLE, self.width, 4.0, 4 * LAST))
        time = self.clock(sine_code(times[:, None] * 100, self.width, 2.0, 400.0))
        # What a query knows at first is the finest feature at its center; no slot has an identity of its own.
        h = self.content(sample(features[0], centers, 1))
        for layer in self.layers:
            h = layer(h, position, time, centers, features)
        h = self.norm(h)
        return self.confidence(h)[..., 0], centers + 4.0 * self.move(h)


__all__ = ["CHANNELS", "STRIDES", "DecoderLayer", "ImageSampling", "QueryAttention", "QueryFeedForward", "SetDetector",
           "sample", "sine_code"]
