"""PyTorch runtime of the released FCU-Net, with its weights, its float16 inputs and its Monte Carlo dropout.

This is a runtime, not a new model: every tensor of the pinned SavedModel is copied, and dropout with rate 0.3 stays
active in all 34 places, as the release hard-codes it. It exists because the released TensorFlow 2.4 environment has no
GPU support here. The port may be used only after the checks of :mod:`bragg_spotiflow.round3.fcunet_checks` against the
released model on the CPU.

Precision is part of the release: its layers compute in float16 with float32 statistics. Float32 convolutions raise the
dropout-free maps by about 2% and the averaged maps by about 4%, so the GPU passes use float16 as well. Parity of the
weights and the graph is tested in float32, where both runtimes agree to 1e-5.

Dropout is copied to the bit: the saved graph draws its noise in float16, so it lies on a grid of 1/1024, and compares
it with 0.3 rounded to float16. A unit is therefore kept with probability 716/1024 = 0.6992, not 0.7, and scaled by
1.4287109. The loss of 0.1% per layer compounds over 34 layers: ideal dropout would make the averaged maps too
high. TF32 convolutions are switched off on the GPU, because they alone exceed the float32 parity tolerance.

Network (crystal4D 0.1.7 ``complexUnet(1, 256, 16, 2, 0.3)``): the L2-normalized cross-spectrum of pattern and probe,
a U-Net of complex convolutions over ``[Re | Im]`` channels, an inverse FFT, two real convolutions, one output map in
the units of the training potentials. A complex convolution is an ordinary one with the kernel
``[[K_re, -K_im], [K_im, K_re]]``.

.. code-block:: python

    net = FCUNet.from_weights("weights.npz").to("cuda")
    mean, std = average_passes(net, meas, probe, frame_ids, passes=5)
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SIZE, FILTERS, STAGES, BN_EPS = 256, 16, 7, 1e-3
# Constants of the 170 saved dropout operations (float16): noise k/1024, kept if >= 0.300048828125, scaled.
NOISE_STEPS, FIRST_KEPT, SCALE = 1024, 308, 1.4287109375


def pass_seed(frame_id: str, repeat: int, k: int) -> int:
    """Seed of one stochastic pass, from the frame, the repeat and the pass number only.

    .. code-block:: python

        pass_seed("uuid/sim/t04", 0, 3)
    """
    digest = hashlib.sha256(f"round3-fcunet:{frame_id}:{repeat}:{k}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


class Dropout(nn.Module):
    """The release's dropout driven by one random generator per frame; inactive while ``generators`` is ``None``.

    .. code-block:: python

        layer = Dropout(); layer.generators = [torch.Generator().manual_seed(0)]
        layer(torch.ones(1, 4, 8, 8))
    """

    def __init__(self) -> None:
        super().__init__()
        self.generators: list[torch.Generator] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.generators is None:
            return x
        # A frame's masks come from its own generator, so they do not depend on the batch it is in.
        noise = torch.stack([torch.randint(NOISE_STEPS, x.shape[1:], generator=g, device=x.device, dtype=torch.int16)
                             for g in self.generators])
        return x * (noise >= FIRST_KEPT) * SCALE


class Block(nn.Module):
    """Batch norm, then twice: convolution, batch norm, ReLU, dropout.

    .. code-block:: python

        Block(2, 32, dropout)(torch.zeros(1, 2, 256, 256)).shape   # (1, 32, 256, 256)
    """

    def __init__(self, channels: int, out: int, dropout: Dropout) -> None:
        super().__init__()
        self.norm0 = nn.BatchNorm2d(channels, eps=BN_EPS)
        self.conv1, self.norm1 = nn.Conv2d(channels, out, 3, padding=1), nn.BatchNorm2d(out, eps=BN_EPS)
        self.conv2, self.norm2 = nn.Conv2d(out, out, 3, padding=1), nn.BatchNorm2d(out, eps=BN_EPS)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(F.relu(self.norm1(self.conv1(self.norm0(x)))))
        return self.dropout(F.relu(self.norm2(self.conv2(x))))


def input_spectrum(meas: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    """The saved input layer: inputs rounded to float16, centered cross-spectrum, unit L2 norm, ``[Re | Im]``.

    .. code-block:: python

        input_spectrum(torch.rand(1, 256, 256), torch.rand(1, 256, 256)).shape   # (1, 2, 256, 256)
    """
    x, p = (torch.fft.ifftshift(v.half().float(), dim=(-2, -1)) for v in (meas, probe))
    cross = torch.fft.fftshift(torch.fft.fft2(x) * torch.fft.fft2(p).conj(), dim=(-2, -1))
    cross = cross / torch.linalg.vector_norm(cross, dim=(-2, -1), keepdim=True)
    return torch.stack([cross.real, cross.imag], dim=1)


class FCUNet(nn.Module):
    """The released network; always in evaluation mode, with dropout controlled by :attr:`dropout` alone.

    .. code-block:: python

        net = FCUNet.from_weights("weights.npz")
        net(meas, probe)          # dropout off: only for parity checks
    """

    def __init__(self) -> None:
        super().__init__()
        self.dropout = Dropout()
        self.dtype = torch.float32          # compute type of the layers; the release's is float16
        width = [min(FILTERS * 2**k, 256) for k in range(STAGES + 1)]
        self.first = Block(2, 2 * FILTERS, self.dropout)
        self.down = nn.ModuleList()
        channels = 2 * FILTERS
        for k in range(STAGES):
            self.down.append(Block(channels, 2 * width[k], self.dropout))
            channels = 2 * width[k]
        self.up = nn.ModuleList()
        for k in reversed(range(STAGES)):
            self.up.append(Block(channels, 2 * width[k + 1], self.dropout))
            channels = 2 * width[k + 1] + 2 * width[k]
        self.last = Block(channels, 2 * FILTERS, self.dropout)
        self.real = Block(FILTERS, FILTERS, self.dropout)
        self.out = nn.Conv2d(FILTERS, 1, 3, padding=1)

    def blocks(self) -> list[Block]:
        """All blocks in the build order of the release."""
        return [self.first, *self.down, *self.up, self.last, self.real]

    def forward(self, meas: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
        half = torch.autocast(meas.device.type, torch.float16, enabled=self.dtype == torch.float16)
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False), half:
            return self._predict(meas, probe).float()

    def _predict(self, meas: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
        x = self.first(input_spectrum(meas, probe).to(self.dtype))
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        for block in self.up:
            x = F.interpolate(block(x), scale_factor=2, mode="nearest")
            x = torch.cat([skips.pop(), x], dim=1)
        x = self.last(x)
        half = x.shape[1] // 2
        spectrum = torch.fft.fftshift(torch.complex(x[:, :half].float(), x[:, half:].float()), dim=(-2, -1))
        image = torch.fft.ifftshift(torch.fft.ifft2(spectrum), dim=(-2, -1)).real
        return self.out(self.real(image.to(self.dtype)))[:, 0]

    def train(self, mode: bool = True) -> FCUNet:
        """Batch statistics are frozen: the network never enters training mode."""
        return super().train(False)

    @classmethod
    def from_weights(cls, path: str | Path) -> FCUNet:
        """Copy every tensor written by ``fcunet_tf.py weights``; any missing, extra or misshapen tensor is an error.

        .. code-block:: python

            net = FCUNet.from_weights("weights.npz")
        """
        net = cls()
        with np.load(path, allow_pickle=False) as z:
            left = {k: z[k] for k in z.files}

        def name(kind: str, index: int) -> str:
            return kind if index == 0 else f"{kind}_{index}"

        def fill(target: torch.Tensor, key: str, value: np.ndarray) -> None:
            if tuple(target.shape) != value.shape:
                raise ValueError(f"{key}: shape {value.shape}, expected {tuple(target.shape)}")
            with torch.no_grad():
                target.copy_(torch.from_numpy(np.ascontiguousarray(value)))

        def load_conv(conv: nn.Conv2d, layer: str, is_complex: bool) -> None:
            kernel = left.pop(f"{layer}/kernel")                 # (3, 3, in, out)
            if is_complex:
                re, im = np.split(kernel, 2, axis=3)
                kernel = np.concatenate([np.concatenate([re, -im], axis=2), np.concatenate([im, re], axis=2)], axis=3)
            fill(conv.weight, layer, kernel.transpose(3, 2, 0, 1))
            fill(conv.bias, layer, left.pop(f"{layer}/bias"))

        norms = convs = 0
        for block in net.blocks():
            is_complex = block is not net.real
            for conv in (block.conv1, block.conv2):
                kind = "conv_complex2d" if is_complex else "conv2d"
                load_conv(conv, name(kind, convs if is_complex else convs - 2 * (len(net.blocks()) - 1)), is_complex)
                convs += 1
            for norm in (block.norm0, block.norm1, block.norm2):
                layer = name("batch_normalization", norms)
                for attribute, key in (("weight", "gamma"), ("bias", "beta"), ("running_mean", "moving_mean"),
                                       ("running_var", "moving_variance")):
                    fill(getattr(norm, attribute), layer, left.pop(f"{layer}/{key}"))
                norms += 1
        load_conv(net.out, "conv2d_2", False)
        if left:
            raise ValueError(f"unused released tensors: {sorted(left)[:5]}")
        for p in net.parameters():
            p.requires_grad_(False)
        return net.eval()


@torch.no_grad()
def plain_maps(net: FCUNet, meas: np.ndarray, probe: np.ndarray, device: str, batch: int = 8) -> np.ndarray:
    """Float32 maps with dropout off (parity of weights and graph only, never the benchmark).

    .. code-block:: python

        plain_maps(net, meas, probe, "cpu").shape   # (n, 256, 256)
    """
    net.dropout.generators, net.dtype = None, torch.float32
    parts = [net(torch.from_numpy(meas[a:a + batch]).to(device), torch.from_numpy(probe[a:a + batch]).to(device))
             .float().cpu().numpy() for a in range(0, len(meas), batch)]
    return np.concatenate(parts)


@torch.no_grad()
def average_passes(net: FCUNet, meas: torch.Tensor, probe: torch.Tensor, frame_ids: Sequence[str], passes: int,
                   repeat: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and pass-to-pass standard deviation of the float16 map over independently seeded stochastic passes.

    .. code-block:: python

        mean, std = average_passes(net, meas, probe, ids, passes=5)
    """
    total = torch.zeros(len(frame_ids), SIZE, SIZE, dtype=torch.float64, device=meas.device)
    square = torch.zeros_like(total)
    net.dtype = torch.float16
    try:
        for k in range(passes):
            net.dropout.generators = [torch.Generator(meas.device).manual_seed(pass_seed(f, repeat, k))
                                      for f in frame_ids]
            y = net(meas, probe).double()
            total += y
            square += y * y
    finally:
        net.dropout.generators, net.dtype = None, torch.float32
    mean = total / passes
    std = ((square - passes * mean**2).clamp_min(0) / max(1, passes - 1)).sqrt()
    return mean.float(), std.float()
