"""Training batches from the A8 cache: official targets, masks, strength targets and the strength rank of each pixel.

The network input stays the ``dataMeas`` window. Reference strengths enter only as targets of the detached readout and
through the rank map, from which the E5 and E6 multipliers are computed (:mod:`bragg_spotiflow.round3.objective`).

.. code-block:: python

    ds = Round3Dataset(inputs, labels, r3=s.r3, v2=s.v2, scale=0.02)
    batch = collate_round3([ds[0], ds[1]])
    batch["percentile_map"], batch["center_rc"], batch["center_u"]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.round2.batches import collate_round2 as collate_round3
from bragg_spotiflow.round2.network import u_from_strength
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.targets import SHAPE, build_targets

__all__ = ["NO_WEIGHT", "Round3Dataset", "collate_round3", "nearest_center", "strength_percentile"]
NO_WEIGHT = -1.0             # rank map value of background pixels and of frames with too few centers
_REACH = 4                   # px; a target of 0.01 or more lies within 3.04 px of its center


def strength_percentile(strength: np.ndarray) -> np.ndarray:
    """``(rank + 0.5) / n`` by descending strength, equal strengths by ordinal (the array order).

    .. code-block:: python

        strength_percentile(np.array([1.0, 4.0, 1.0, 2.0]))   # [0.625, 0.125, 0.875, 0.375]
    """
    n = len(strength)
    rank = np.empty(n, np.int64)
    rank[np.argsort(-np.asarray(strength, np.float64), kind="stable")] = np.arange(n)
    return (rank + 0.5) / max(1, n)


def nearest_center(points: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Ordinal of the nearest refined center for every positive pixel (-1 elsewhere); ties go to the lower ordinal.

    .. code-block:: python

        owner = nearest_center(points, heatmap >= 0.01)
    """
    owner = np.full(SHAPE, -1, np.int64)
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if not len(pts):
        return owner
    dr, dc = (g.ravel() for g in np.mgrid[-_REACH:_REACH + 1, -_REACH:_REACH + 1])
    base = np.rint(pts).astype(np.int64)
    rr, cc = base[:, :1] + dr, base[:, 1:] + dc
    inside = (rr >= 0) & (rr < SHAPE[0]) & (cc >= 0) & (cc < SHAPE[1])
    pixel = (rr * SHAPE[1] + cc)[inside]
    d2 = ((rr - pts[:, :1]) ** 2 + (cc - pts[:, 1:]) ** 2)[inside]
    ordinal = np.broadcast_to(np.arange(len(pts))[:, None], rr.shape)[inside]
    best = np.full(SHAPE[0] * SHAPE[1], np.inf)
    np.minimum.at(best, pixel, d2)
    # Written from the last ordinal to the first, so the lowest ordinal among equal distances remains.
    win = np.flatnonzero(d2 == best[pixel])[::-1]
    owner.reshape(-1)[pixel[win]] = ordinal[win]
    owner[~positive] = -1
    return owner


class Round3Dataset(torch.utils.data.Dataset):
    """Inputs and A8 targets of one split, or of the frames ``positions`` of it.

    Every item holds the v2 targets and masks, ``percentile_map`` (strength rank of the nearest accepted center at
    every pixel with a target of at least the positive threshold, :data:`NO_WEIGHT` elsewhere) and the centers with
    their ``u = (I_G / scale)^power``.

    .. code-block:: python

        item = Round3Dataset(inputs, labels, s.r3, s.v2, scale)[0]
    """

    def __init__(self, inputs: np.ndarray, labels: Labels, r3: Mapping[str, Any], v2: Mapping[str, Any], scale: float,
                 positions: np.ndarray | None = None, levels: int = 4) -> None:
        if len(inputs) != len(labels.cache):
            raise ValueError("input cache and label cache have different lengths")
        self.inputs, self.cache = inputs, labels.cache
        self.positions = np.arange(len(inputs)) if positions is None else np.asarray(positions, np.int64)
        self.alpha = np.asarray(labels.cache.array("angle_index"))
        self.angles = labels.cache.record["angles_mrad"]
        self.levels, self.sigma = int(levels), float(v2["loss"]["sigma_px"])
        self.threshold = float(v2["loss"]["positive_threshold"])
        self.min_centers = int(r3["min_centers_for_weighting"])
        self.power, self.scale = float(r3["strength"]["power"]), float(scale)

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        i = int(self.positions[k])
        points, strength, ignored = self.cache.frame(i)
        item = {name: torch.from_numpy(v) for name, v in build_targets(
            points, self.angles[self.alpha[i]], ignored, self.levels, self.sigma).items()}
        ranks = np.full(SHAPE, NO_WEIGHT, np.float32)
        if len(points) >= self.min_centers:
            owner = nearest_center(points, item["heatmap_lv0"].numpy()[0] >= self.threshold)
            where = owner >= 0
            ranks[where] = strength_percentile(strength)[owner[where]]
        item["percentile_map"] = torch.from_numpy(ranks[None])
        item["img"] = torch.from_numpy(np.array(self.inputs[i], dtype=np.float32, copy=True))[None]
        item["index"] = torch.tensor(i, dtype=torch.int64)
        item["center_rc"] = torch.from_numpy(points.reshape(-1, 2))
        item["center_u"] = torch.from_numpy(u_from_strength(strength, self.scale, self.power).astype(np.float32))
        return item
