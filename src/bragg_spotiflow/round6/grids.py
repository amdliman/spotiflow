"""The sixteen output grids: routing, loss coefficients, resampling, targets and masks.

A side ``R`` divides the 256 fine pixels of an axis into bins. Bin ``j`` covers the fine pixels
``floor(j 256 / R) .. ceil((j + 1) 256 / R) - 1``; for sides that do not divide 256 neighboring bins share a pixel. A
fine coordinate ``x`` lies at ``(x + 0.5) R / 256 - 0.5`` on the grid.

**Targets of the extra grids.** Each is made directly from the full-resolution target: adaptive maximum over the bins,
then Gaussian smoothing on the output grid, then clipping to ``[0, 1]``. The pinned ``multiscale_decimate`` leaves
factor 1 alone and smooths factors 2, 4 and 8 with ``sigma = 1`` output pixel and the gain ``2 pi sigma^2``, which keeps
a single unit pixel at height 1. The frozen extension is ``sigma = min(1, log2(256 / R))`` with the gain that keeps a
unit pixel at height 1. From factor 2 on it is the native operation (gain ``2 pi``); between factors 1 and 2, where the
native code defines nothing, it goes from no smoothing to the native smoothing in equal steps per octave.

**Masks.** A bin is supervised if all its fine pixels are valid or if an accepted A8 anchor lies in it, as in the native
masks. One anchor can open two neighboring bins per axis because bins overlap; diagnostics therefore count sites by
one-to-one assignment, never by bins.

.. code-block:: python

    g = Grids.build(s.r6["grids"], "cuda")
    targets = g.targets(batch["heatmap_lv0"], batch["valid_lv0"], batch["anchors"])      # {223: (y, valid), ...}
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

FINE = 256


@dataclass(frozen=True)
class Route:
    """One output: its side, the pyramid level its prediction comes from, and whether it is a native output.

    .. code-block:: python

        Route(223, 0, False)
    """

    side: int
    level: int
    native: bool


def routes(cfg: Mapping[str, Any]) -> list[Route]:
    """All outputs of the configuration, finest first.

    Raises
    ------
    ValueError
        If a native side is not ``256 / 2^level`` or an extra side does not lie between its source and the next
        native side.

    .. code-block:: python

        [r.side for r in routes(s.r6["grids"])][:3]       # [256, 223, 194]
    """
    native = {int(side): int(level) for side, level in cfg["native"].items()}
    if any(side * 2**level != FINE for side, level in native.items()) or sorted(native.values()) != list(
            range(len(native))):
        raise ValueError(f"native sides must be 256 / 2^level: {native}")
    out = [Route(side, level, True) for side, level in native.items()]
    for source, sides in cfg["extra"].items():
        if int(source) not in native:
            raise ValueError(f"{source} is no native grid")
        for side in map(int, sides):
            if not int(source) / 2 < side < int(source):
                raise ValueError(f"side {side} does not lie between {int(source) // 2} and its source {source}")
            out.append(Route(side, native[int(source)], False))
    if len({r.side for r in out}) != len(out):
        raise ValueError("a side occurs twice")
    return sorted(out, key=lambda r: -r.side)


def coefficients(r6: Mapping[str, Any], system: str) -> dict[int, float]:
    """Loss coefficient of every supervised output of a system, finest first.

    Raises
    ------
    ValueError
        If an output is unknown, the finest coefficient is not 1 or the auxiliary ones do not add up to
        ``auxiliary_sum``.

    .. code-block:: python

        sum(coefficients(s.r6, "MS16").values())        # 1.328125
    """
    known = {r.side for r in routes(r6["grids"])}
    out = {int(k): float(v) for k, v in sorted(r6["systems"][system].items(), reverse=True)}
    if not set(out) <= known or not all(math.isfinite(v) and v > 0 for v in out.values()):
        raise ValueError(f"{system}: unknown outputs or invalid coefficients")
    if out.get(FINE) != 1.0:
        raise ValueError(f"{system}: the finest heatmap must have coefficient 1")
    total = math.fsum(v for k, v in out.items() if k != FINE)
    if abs(total - float(r6["auxiliary_sum"])) > 1e-12:
        raise ValueError(f"{system}: auxiliary coefficients add up to {total}, not {r6['auxiliary_sum']}")
    return out


def group_of(side: int, native: Sequence[int] = (256, 128, 64, 32)) -> int:
    """The native output that closes the loss group of a side: 223 to 128 belong to 128, 111 to 64 to 64.

    .. code-block:: python

        group_of(223), group_of(64)      # (128, 64)
    """
    return max(n for n in native if n <= side)


def project(x: np.ndarray, side: int) -> np.ndarray:
    """Position of a full-resolution coordinate on the grid of a side.

    .. code-block:: python

        project(np.array([127.5]), 223)       # the middle of the frame: [111.0]
    """
    return (np.asarray(x, np.float64) + 0.5) * side / FINE - 0.5


def unproject(x: np.ndarray, side: int) -> np.ndarray:
    """Inverse of :func:`project`.

    .. code-block:: python

        unproject(project(x, 97), 97) - x      # 0
    """
    return (np.asarray(x, np.float64) + 0.5) * FINE / side - 0.5


def footprint(side: int) -> np.ndarray:
    """First and past-the-end fine pixel of every bin, ``(side, 2)``.

    .. code-block:: python

        footprint(223)[0]       # [0, 2]
    """
    j = np.arange(side)
    return np.column_stack([j * FINE // side, -(-(j + 1) * FINE // side)])


def resize_matrix(source: int, side: int) -> np.ndarray:
    """Bilinear interpolation weights ``(side, source)`` with registered pixel centers (``align_corners=False``).

    The two-dimensional resize is ``W x W^T``. It equals ``torch.nn.functional.interpolate`` and, unlike its CUDA
    backward pass, a matrix product is deterministic.

    .. code-block:: python

        resize_matrix(256, 223).sum(axis=1)        # all 1
    """
    position = np.clip((np.arange(side) + 0.5) * source / side - 0.5, 0.0, source - 1.0)
    low = np.floor(position).astype(np.int64)
    high, share = np.minimum(low + 1, source - 1), position - low
    out = np.zeros((side, source))
    np.add.at(out, (np.arange(side), low), 1.0 - share)
    np.add.at(out, (np.arange(side), high), share)
    return out


def smoothing_sigma(side: int, rule: str = "octave") -> float:
    """Smoothing width of a target in output pixels; ``native`` is the unchanged native width for every factor.

    .. code-block:: python

        smoothing_sigma(223), smoothing_sigma(97)       # (0.199, 1.0)
    """
    if rule not in ("octave", "native"):
        raise ValueError(f"unknown smoothing rule {rule!r}")
    return 1.0 if rule == "native" else min(1.0, math.log2(FINE / side))


def smoothing_matrix(side: int, rule: str = "octave") -> np.ndarray:
    """One axis of the smoothing including its gain; the smoothed target is ``clip(G y G^T, 0, 1)``.

    The weights are those of ``scipy.ndimage.gaussian_filter`` with its default mirrored border.

    .. code-block:: python

        smoothing_matrix(64)[30, 30] ** 2       # 1.0: a unit pixel keeps its height
    """
    sigma = smoothing_sigma(side, rule)
    if sigma <= 0:
        return np.eye(side)
    kernel = gaussian_filter1d(np.eye(side), sigma, axis=0, mode="reflect")
    middle = kernel[side // 2, side // 2]
    # The native gain is 2 pi sigma^2 for both axes; below sigma = 1 the pixel sum differs from that integral.
    return kernel * (math.sqrt(2.0 * math.pi) if sigma == 1.0 else 1.0 / middle)


@dataclass
class Grids:
    """Routing and the fixed matrices of the extra outputs on one device.

    .. code-block:: python

        g = Grids.build(s.r6["grids"], "cpu")
        g.resize(features, 223).shape[-1]       # 223
    """

    routes: list[Route]
    interpolation: dict[int, torch.Tensor]
    smoothing: dict[int, torch.Tensor]

    @classmethod
    def build(cls, cfg: Mapping[str, Any], device: str | torch.device, rule: str | None = None) -> Grids:
        """Matrices for every extra output of the configuration, in single precision."""
        listed = routes(cfg)

        def tensor(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a, dtype=torch.float32, device=device)

        extra = [r for r in listed if not r.native]
        return cls(listed, {r.side: tensor(resize_matrix(FINE >> r.level, r.side)) for r in extra},
                   {r.side: tensor(smoothing_matrix(r.side, rule or cfg["smoothing"])) for r in extra})

    @property
    def extra(self) -> list[Route]:
        return [r for r in self.routes if not r.native]

    def resize(self, x: torch.Tensor, side: int) -> torch.Tensor:
        """Bilinear resize of ``(..., S, S)`` maps to an extra side."""
        w = self.interpolation[side].to(x.dtype)
        return torch.matmul(torch.matmul(w, x), w.T)

    @torch.no_grad()
    def targets(self, y: torch.Tensor, valid: torch.Tensor, anchors: torch.Tensor, sides: Sequence[int] | None = None
                ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Target and mask of every extra output from the full-resolution target, mask and anchor bitmap.

        Parameters
        ----------
        y, valid, anchors : torch.Tensor
            ``(B, 1, 256, 256)``: the fine target, its supervision mask and the pixels of the accepted centers.
        sides : Sequence[int], optional
            Restrict the outputs (all extra ones by default).

        .. code-block:: python

            g.targets(y, valid, anchors)[97][0].shape        # (B, 1, 97, 97)
        """
        blocked, hit = (~valid.bool()).float(), anchors.float()
        out = {}
        for side in (r.side for r in self.extra) if sides is None else sides:
            g = self.smoothing[side]
            pooled = torch.matmul(torch.matmul(g, F.adaptive_max_pool2d(y.float(), side)), g.T).clamp_(0.0, 1.0)
            whole = F.adaptive_max_pool2d(blocked, side) == 0
            out[side] = pooled, whole | (F.adaptive_max_pool2d(hit, side) > 0)
        return out


def anchor_bitmap(points: np.ndarray) -> np.ndarray:
    """Fine pixels that hold an accepted center, with the rounding of the native masks.

    .. code-block:: python

        anchor_bitmap(np.array([[60.4, 70.6]]))[60, 71]       # True
    """
    out = np.zeros((FINE, FINE), bool)
    if len(points):
        a = np.clip(np.rint(np.asarray(points, dtype=np.float64)).astype(np.int64), 0, FINE - 1)
        out[a[:, 0], a[:, 1]] = True
    return out


__all__ = ["FINE", "Grids", "Route", "anchor_bitmap", "coefficients", "footprint", "group_of", "project",
           "resize_matrix", "routes", "smoothing_matrix", "smoothing_sigma", "unproject"]
