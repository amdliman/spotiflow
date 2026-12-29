"""Forward noise, three reverse steps and starting points of the movable centers.

Centers are detector pixels ``(row, column)`` in ``[0, 255]``. A time ``t`` in ``[0, 1]`` gives a contraction ``a`` and
a noise ``sigma`` in pixels, ``x_t = m + a (x_0 - m) + sigma e`` with the detector middle ``m`` and standard normal
``e``. Two schedules:

- ``cosine``: a variance-preserving process in coordinates scaled to ``[-scale, scale]``: ``a = cos(pi t / 2)``,
  ``sigma = sin(pi t / 2) 127.5 / scale``, with a normal start. At ``t = 1/3``, the input of the last of three even
  steps, ``sigma / a`` is 37 px for scale 2, five times the median spacing of Bragg disks.
- ``pixel``: ``a = 1`` and ``sigma`` geometric between two pixel values. Training draws from the whole range, 1 to 64 px
  by default. The three inference inputs have the levels of the configured times, by default 64, 16 and 4 px, and the
  last evaluation returns the predicted clean centers. A level is the nominal noise of an input, not the error left.

Both are inspired by DiffuDETR and DiffusionDet. Neither reproduces them: network, loss, number of queries, prediction
target and schedule differ.

The network predicts clean centers. A reverse step keeps the direction of the noise (DDIM with eta = 0).

.. code-block:: python

    p = Process.build(b.cfg["set"]["diffusion"])
    x = p.noisy(clean, t, noise); x = p.step(x, predicted, 1.0, 0.667)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.model import stream_seed

LAST = 255.0                                      # largest pixel coordinate
MIDDLE = LAST / 2


def reflect(x: torch.Tensor) -> torch.Tensor:
    """Fold coordinates back into ``[0, 255]`` at the detector edges.

    .. code-block:: python

        reflect(torch.tensor([-3.0, 256.0, 520.0]))        # [3, 254, 10]
    """
    folded = torch.remainder(x, 2 * LAST)
    return torch.where(folded > LAST, 2 * LAST - folded, folded)


@dataclass(frozen=True)
class Process:
    """One noise schedule with its boundary rule: ``pixel`` folds at the edges, ``cosine`` clamps as published.

    .. code-block:: python

        Process("pixel", (1.0, 64.0), 2.0).level(torch.tensor(1.0))        # (1, 64)
    """

    schedule: str
    sigma_px: tuple[float, float]
    signal_scale: float

    @classmethod
    def build(cls, cfg: Mapping[str, Any]) -> Process:
        if cfg["schedule"] not in ("pixel", "cosine"):
            raise ValueError(f"unknown schedule {cfg['schedule']!r}")
        low, high = map(float, cfg["sigma_px"])
        if not 0 < low < high:
            raise ValueError("sigma_px must be two increasing positive numbers")
        return cls(cfg["schedule"], (low, high), float(cfg["signal_scale"]))

    def level(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Contraction and noise in pixels at the times ``t``."""
        if self.schedule == "pixel":
            low, high = self.sigma_px
            return torch.ones_like(t), low * (high / low) ** t
        angle = math.pi * t / 2
        # cos(pi / 2) is not exactly zero in floating point; the clean signal must vanish at t = 1.
        return torch.where(t >= 1, 0.0, torch.cos(angle)), torch.sin(angle) * MIDDLE / self.signal_scale

    def inside(self, x: torch.Tensor) -> torch.Tensor:
        """The boundary rule."""
        return reflect(x) if self.schedule == "pixel" else x.clamp(0.0, LAST)

    def noisy(self, clean: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Noisy centers ``(B, Q, 2)`` at one time per frame.

        .. code-block:: python

            p.noisy(clean, torch.full((2,), 0.5), torch.randn_like(clean))
        """
        a, sigma = (v[:, None, None] for v in self.level(t))
        return self.inside(MIDDLE + a * (clean - MIDDLE) + sigma * noise)

    def step(self, x: torch.Tensor, clean: torch.Tensor, now: float, then: float) -> torch.Tensor:
        """From time ``now`` to the earlier time ``then`` with the predicted clean centers.

        .. code-block:: python

            p.step(x, clean, 1.0, 2 / 3)
        """
        (a0, s0), (a1, s1) = (self.level(torch.tensor(v, dtype=x.dtype, device=x.device)) for v in (now, then))
        direction = (x - MIDDLE - a0 * (clean - MIDDLE)) / s0
        return self.inside(MIDDLE + a1 * (clean - MIDDLE) + s1 * direction)


def padded_slots(sites: Sequence[torch.Tensor], queries: int, generator: torch.Generator) -> torch.Tensor:
    """Clean centers of all query slots, ``(B, Q, 2)``: the sites and uniform random points, in random order.

    A frame with more sites than slots keeps a random subset. The order carries no information about which slot is real.

    .. code-block:: python

        padded_slots([torch.rand(5, 2) * 255], 8, torch.Generator().manual_seed(0)).shape        # (1, 8, 2)
    """
    out = []
    for own in sites:
        kept = own[torch.randperm(len(own), generator=generator)[:queries]].float()
        fill = torch.rand((queries - len(kept), 2), generator=generator) * LAST
        out.append(torch.cat([kept, fill])[torch.randperm(queries, generator=generator)])
    return torch.stack(out)


def training_times(batch: int, evaluations: int, generator: torch.Generator) -> torch.Tensor:
    """One time per frame and decoder evaluation ``(evaluations, B)``, each uniform in its own equal part of [0, 1].

    .. code-block:: python

        training_times(16, 3, generator)[0].max()        # below 1 / 3
    """
    part = torch.arange(evaluations)[:, None]
    return (part + torch.rand((evaluations, batch), generator=generator)) / evaluations


def even_centers(queries: int) -> torch.Tensor:
    """``(Q, 2)`` low-discrepancy starting centers of ordinary refinement, the same for all frames.

    .. code-block:: python

        even_centers(1500).min()        # above 0
    """
    ratio = 1.324717957244746                    # plastic number: the two-dimensional golden-ratio sequence
    k = torch.arange(1, queries + 1, dtype=torch.float64)[:, None]
    return (torch.remainder(0.5 + k * torch.tensor([1 / ratio, 1 / ratio**2], dtype=torch.float64), 1.0) * LAST).float()


def start_centers(p: Process, queries: int, frames: Sequence[int], text: str, seed: int, draw: int = 0) -> torch.Tensor:
    """Random starting centers of the reverse process; every frame, seed and draw has a stream of its own.

    Normal around the middle for ``cosine``, the exact marginal at ``t = 1``. Uniform for ``pixel``, which is an
    assumption: folded noise of 64 px keeps a trace of the center (a center at 32 px falls below 64 px in 62% of the
    draws, not in 25%). Over whole frames, uniform padding included, the training inputs at ``t = 1`` differ little from
    uniform (``reports/sf-bragg-roundb/evidence/start_distribution.txt``). No label is read here. Batch order and batch
    size have no influence.

    .. code-block:: python

        start_centers(p, 1500, [0, 1], "sf-bragg-roundb", 0).shape        # (2, 1500, 2)
    """
    out = []
    for frame in frames:
        g = torch.Generator().manual_seed(stream_seed(text, seed, "start-centers", int(frame), draw) % 2**63)
        if p.schedule == "pixel":
            out.append(torch.rand((queries, 2), generator=g) * LAST)
        else:
            out.append(p.inside(MIDDLE + MIDDLE / p.signal_scale * torch.randn((queries, 2), generator=g)))
    return torch.stack(out)


def identity_kept(points: Sequence[np.ndarray], p: Process, times: Sequence[float], seed: int = 0
                  ) -> dict[float, float]:
    """Share of noisy sites that are still closest to their own site: how much a noisy center says about its origin.

    .. code-block:: python

        identity_kept(frames, p, [1.0, 2 / 3, 1 / 3])
    """
    from scipy.spatial import cKDTree

    g, out = torch.Generator().manual_seed(seed), {}
    for t in times:
        a = float(p.level(torch.tensor(float(t), dtype=torch.float64))[0])
        hits = []
        for own in (np.asarray(x, np.float64) for x in points if len(x) > 1):
            clean = torch.from_numpy(own)[None]
            x = p.noisy(clean, torch.tensor([float(t)], dtype=torch.float64),
                        torch.randn(clean.shape, generator=g, dtype=torch.float64))[0].numpy()
            # The contraction is known and can be undone; what is left is the noise.
            back = MIDDLE + (x - MIDDLE) / a if a > 0 else x
            hits.append(cKDTree(own).query(back)[1] == np.arange(len(own)))
        out[float(t)] = float(np.concatenate(hits).mean()) if hits else math.nan
    return out


__all__ = ["LAST", "MIDDLE", "Process", "even_centers", "identity_kept", "padded_slots", "reflect", "start_centers",
           "training_times"]
