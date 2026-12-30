"""The geometry that HRFormer-Small and HRVMamba-Small share: a network whose finest branch keeps all 256 x 256 pixels.

Two convolutions and two bottlenecks at full resolution, then stages with two, three and four parallel branches of 32,
64, 128 and 256 channels at 1, 1/2, 1/4 and 1/8 of the resolution. After every two blocks per branch all branches are
fused. The block of the branches is what distinguishes the two networks; it is passed in as a factory.

Differences from the published pose networks, all required by the brief: one input channel, both stem convolutions with
stride 1 (published: 2, which would give up the native grid), all four branches returned after the last fusion
(published pose code: only the finest), one adapter per branch, and angle FiLM at three places.

.. code-block:: python

    net = HRBackbone(cfg["backbone"], lambda level, rate: TransformerBlock(32 * 2**level, 2**level, 7, 4, rate))
    [f.shape for f in net(image, films, condition)]
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

BlockFactory = Callable[[int, float], nn.Module]
_recomputing = False


@contextlib.contextmanager
def recomputing() -> Iterator[None]:
    """Mark the second forward pass of activation checkpointing, in which running statistics must not move again.

    .. code-block:: python

        with recomputing(): block(x)
    """
    global _recomputing
    before, _recomputing = _recomputing, True
    try:
        yield
    finally:
        _recomputing = before


class BatchNorm(nn.BatchNorm2d):
    """Batch normalization (eps 1e-5, momentum 0.1) that updates its running statistics once per batch.

    While a checkpointed block is recomputed, the output is again calculated from the batch, but the buffers stay.

    .. code-block:: python

        BatchNorm(32)(torch.randn(4, 32, 8, 8)).shape
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and _recomputing:
            # Copies take the update: a call without statistics would save fewer tensors than the first pass did.
            return F.batch_norm(x, self.running_mean.clone(), self.running_var.clone(), self.weight, self.bias, True,
                                self.momentum, self.eps)
        return super().forward(x)


class DropPath(nn.Module):
    """Drop a residual branch per image with probability ``rate`` and scale the others by ``1 / (1 - rate)``.

    .. code-block:: python

        DropPath(0.1).eval()(x) is x        # True
    """

    def __init__(self, rate: float) -> None:
        super().__init__()
        self.rate = float(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.rate == 0.0:
            return x
        keep = 1.0 - self.rate
        return x * x.new_empty(len(x), *(1,) * (x.dim() - 1)).bernoulli_(keep).div_(keep)

    def extra_repr(self) -> str:
        return f"rate={self.rate:.4f}"


def conv(inputs: int, outputs: int, kernel: int, stride: int = 1, groups: int = 1) -> nn.Conv2d:
    """A padded convolution without bias, as everywhere in front of a batch normalization.

    .. code-block:: python

        conv(64, 64, 3, stride=2)
    """
    return nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False)


class ConvNorm(nn.Module):
    """Convolution, batch normalization, optional FiLM, ReLU.

    .. code-block:: python

        ConvNorm(256, 32, 3)(x, film, condition)
    """

    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int = 1) -> None:
        super().__init__()
        self.conv, self.norm = conv(inputs, outputs, kernel, stride), BatchNorm(outputs)

    def forward(self, x: torch.Tensor, film: nn.Module | None = None, condition: torch.Tensor | None = None
                ) -> torch.Tensor:
        h = self.norm(self.conv(x))
        return F.relu(h if film is None else film(h, condition))


class Bottleneck(nn.Module):
    """1 x 1, 3 x 3 and 1 x 1 convolutions with batch normalization and a residual, as in stage 1 of HRNet.

    .. code-block:: python

        Bottleneck(64, 64, 256)(x).shape[1]        # 256
    """

    def __init__(self, inputs: int, inner: int, outputs: int) -> None:
        super().__init__()
        self.body = nn.Sequential(conv(inputs, inner, 1), BatchNorm(inner), nn.ReLU(),
                                  conv(inner, inner, 3), BatchNorm(inner), nn.ReLU(),
                                  conv(inner, outputs, 1), BatchNorm(outputs))
        self.skip = (nn.Identity() if inputs == outputs else
                     nn.Sequential(conv(inputs, outputs, 1), BatchNorm(outputs)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.body(x) + self.skip(x))


# ---------------------------------------------------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _interpolation(size: int, target: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Weights ``(target, size)`` of linear interpolation between pixel centers (``align_corners=False``)."""
    with torch.inference_mode(False):
        unit = torch.eye(size, dtype=torch.float64)[None]
        return F.interpolate(unit, size=target, mode="linear", align_corners=False)[0].T.to(device, dtype)


def upsample(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Bilinear resizing to ``size`` in one step, equal to ``F.interpolate(..., align_corners=False)``.

    Written as two matrix products, because the backward pass of the built-in function on a GPU is either not
    deterministic or falls back to a much slower one.

    .. code-block:: python

        upsample(torch.randn(1, 8, 32, 32), (256, 256)).shape
    """
    rows, columns = (_interpolation(n, int(m), x.device, x.dtype) for n, m in zip(x.shape[-2:], size, strict=True))
    out = rows @ (x.contiguous() @ columns.T)
    return out.contiguous(memory_format=torch.channels_last)


class Fuse(nn.Module):
    """Every branch receives the sum of all branches, brought to its grid and width, followed by ReLU.

    Coarse to fine: 1 x 1 convolution, batch normalization, bilinear resizing. Fine to coarse: depthwise 3 x 3 with
    stride 2 and 1 x 1 convolution per halving, both normalized, with ReLU after all but the last one.

    .. code-block:: python

        Fuse([32, 64])([fine, half])
    """

    def __init__(self, widths: Sequence[int]) -> None:
        super().__init__()
        self.paths = nn.ModuleList(nn.ModuleList(self._path(widths, j, i) for j in range(len(widths)))
                                   for i in range(len(widths)))

    @staticmethod
    def _path(widths: Sequence[int], source: int, target: int) -> nn.Module:
        a, b = widths[source], widths[target]
        if source == target:
            return nn.Identity()
        if source > target:
            return nn.Sequential(conv(a, b, 1), BatchNorm(b))
        steps: list[nn.Module] = []
        for k in range(target - source):
            last = k == target - source - 1
            steps += [conv(a, a, 3, stride=2, groups=a), BatchNorm(a), conv(a, b if last else a, 1),
                      BatchNorm(b if last else a), *(() if last else (nn.ReLU(),))]
        return nn.Sequential(*steps)

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for i, paths in enumerate(self.paths):
            size = features[i].shape[-2:]
            parts = [path(x) if j <= i else upsample(path(x), size)
                     for j, (path, x) in enumerate(zip(paths, features, strict=True))]
            out.append(F.relu(sum(parts[1:], parts[0])))
        return out


class Module(nn.Module):
    """Two blocks on every branch, then a fusion of all branches.

    .. code-block:: python

        Module([32, 64], block, rates=[0.0, 0.01])([fine, half])
    """

    def __init__(self, widths: Sequence[int], block: BlockFactory, rates: Sequence[float]) -> None:
        super().__init__()
        self.branches = nn.ModuleList(nn.ModuleList(block(level, r) for r in rates) for level in range(len(widths)))
        self.fuse = Fuse(widths)

    def forward(self, features: Sequence[torch.Tensor], save_memory: bool = False) -> list[torch.Tensor]:
        out = []
        for x, blocks in zip(features, self.branches, strict=True):
            for block in blocks:
                if save_memory and torch.is_grad_enabled():
                    x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=True,
                                   context_fn=lambda: (contextlib.nullcontext(), recomputing()))
                else:
                    x = block(x)
            out.append(x)
        return self.fuse(out)


# ---------------------------------------------------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------------------------------------------------


class HRBackbone(nn.Module):
    """Image ``(B, 1, H, W)`` to four features at 1, 1/2, 1/4 and 1/8 of its resolution; ``adapters`` are their widths.

    ``save_memory`` recomputes the blocks in the backward pass. It changes neither results nor running statistics.

    .. code-block:: python

        backbone(image, films, condition)[3].shape        # (B, 128, 32, 32) for 256 x 256 pixels
    """

    def __init__(self, cfg: Mapping[str, Any], block: BlockFactory) -> None:
        super().__init__()
        stem, widths, modules, blocks = int(cfg["stem"]), list(cfg["widths"]), list(cfg["modules"]), int(cfg["blocks"])
        inner, outer = int(cfg["bottleneck"]["inner"]), int(cfg["bottleneck"]["outer"])
        self.save_memory = False
        self.stem = nn.Sequential(conv(1, stem, 3), BatchNorm(stem), nn.ReLU(),
                                  conv(stem, stem, 3), BatchNorm(stem), nn.ReLU())
        self.stage1 = nn.Sequential(*(Bottleneck(stem if k == 0 else outer, inner, outer)
                                      for k in range(int(cfg["bottleneck"]["blocks"]))))
        self.enter = nn.ModuleList([ConvNorm(outer, widths[0], 3), ConvNorm(outer, widths[1], 3, stride=2)])
        # A new branch starts from the coarsest branch of the stage before.
        self.deepen = nn.ModuleList(ConvNorm(widths[k - 1], widths[k], 3, stride=2) for k in range(2, len(widths)))
        rates = torch.linspace(0.0, float(cfg["drop_path"]), sum(modules) * blocks, dtype=torch.float64).tolist()
        self.stages = nn.ModuleList()
        for k, count in enumerate(modules):
            self.stages.append(nn.ModuleList(
                Module(widths[:k + 2], block, [rates.pop(0) for _ in range(blocks)]) for _ in range(count)))
        self.adapters = nn.ModuleList(ConvNorm(a, b, 1) for a, b in zip(widths, cfg["adapters"], strict=True))

    def forward(self, image: torch.Tensor, films: Mapping[str, nn.Module], condition: torch.Tensor
                ) -> list[torch.Tensor]:
        x = self.stage1(self.stem(image.contiguous(memory_format=torch.channels_last)))
        features = [self.enter[0](x, films["encoder0"], condition), self.enter[1](x, films["encoder1"], condition)]
        for k, stage in enumerate(self.stages):
            if k:
                features.append(self.deepen[k - 1](features[-1]))
            for module in stage:
                features = module(features, self.save_memory)
        return [adapter(x, films["decoder"] if k == 0 else None, condition)
                for k, (adapter, x) in enumerate(zip(self.adapters, features, strict=True))]


def initialize(backbone: nn.Module) -> None:
    """The initialization of both published networks: small normal weights for convolutions, nothing else touched.

    Linear layers, position tables and the operators of the state-space blocks keep their own initial values.

    .. code-block:: python

        initialize(backbone)
    """
    for m in backbone.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, std=0.001)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


__all__ = ["BatchNorm", "Bottleneck", "ConvNorm", "DropPath", "Fuse", "HRBackbone", "Module", "conv", "initialize",
           "recomputing", "upsample"]
