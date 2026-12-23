"""Training batches with weak-center zones, hard-negative eligibility and strength targets.

Reference strengths enter only here, as training targets and loss masks; the network input stays the ``dataMeas``
window.

.. code-block:: python

    ds = Round2Dataset(train, levels=4, sigma=1.0, r2=s.r2, scale=0.02, weak_pct=0.75, threshold=0.01)
    batch = collate_round2([ds[0], ds[1]])
    batch["weak_zone"], batch["negative_ok"], batch["center_rc"], batch["center_u"]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.labels import frame_positions
from bragg_spotiflow.round2.network import u_from_strength
from bragg_spotiflow.targets import SHAPE, FrameDataset
from bragg_spotiflow.train import SplitData

CENTER_KEYS = ("center_rc", "center_u")


def weak_flags(strength: np.ndarray, frame: np.ndarray, ordinal: np.ndarray, weak_pct: float) -> np.ndarray:
    """v2's weak rule: within-frame rank by descending ``I_G`` (ties by A7 ordinal), ``(rank + 0.5) / n > weak_pct``.

    .. code-block:: python

        weak_flags(np.array([4., 3., 2., 1.]), np.zeros(4, int), np.arange(4), 0.75)   # [F, F, F, T]
    """
    order = np.lexsort((ordinal, -strength, frame))
    counts = np.bincount(frame) if len(frame) else np.zeros(1, np.int64)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.empty(len(frame), np.int64)
    rank[order] = np.arange(len(frame)) - starts[frame[order]]
    return (rank + 0.5) / counts[frame] > weak_pct if len(frame) else np.zeros(0, bool)


def near_mask(points: np.ndarray, radius: float) -> np.ndarray:
    """Pixels whose center lies within ``radius`` (inclusive) of any ``(row, col)`` point; overlaps count once.

    .. code-block:: python

        near_mask(np.array([[10.0, 10.0]]), 1.0).sum()   # 5
    """
    mask = np.zeros(SHAPE, bool)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(pts):
        return mask
    k = int(np.ceil(radius)) + 1
    dr, dc = (g.ravel() for g in np.mgrid[-k:k + 1, -k:k + 1])
    base = np.rint(pts).astype(np.int64)
    rr, cc = base[:, :1] + dr, base[:, 1:] + dc
    hit = (rr - pts[:, :1]) ** 2 + (cc - pts[:, 1:]) ** 2 <= radius**2 + 1e-9
    hit &= (rr >= 0) & (rr < SHAPE[0]) & (cc >= 0) & (cc < SHAPE[1])
    mask[rr[hit], cc[hit]] = True
    return mask


class Round2Dataset(torch.utils.data.Dataset):
    """v2 inputs and targets plus the Round 2 masks and per-center strength targets.

    .. code-block:: python

        item = Round2Dataset(train, 4, 1.0, s.r2, scale, 0.75, 0.01)[0]
    """

    def __init__(self, data: SplitData, levels: int, sigma: float, r2: Mapping[str, Any], scale: float,
                 weak_pct: float, threshold: float) -> None:
        self.base = FrameDataset(data.inputs, data.frames, data.references, data.ignore, levels, sigma)
        refs = data.references
        index = pd.Series(np.arange(len(self.base.frames)), index=self.base.frames["frame_id"].to_numpy())
        frame = frame_positions(refs["frame_id"], index)
        if np.any(np.diff(frame) < 0):
            raise ValueError("references must be sorted by frame")
        strength = refs["I_G"].to_numpy(np.float64)
        self.center_u = u_from_strength(strength, scale, float(r2["strength"]["power"])).astype(np.float32)
        self.weak = weak_flags(strength, frame, refs["ordinal"].to_numpy(np.int64), weak_pct)
        self.bounds = np.searchsorted(frame, np.arange(len(self.base.frames) + 1))
        self.boost_radius = float(r2["weak"]["boost_radius_px"])
        self.accepted_px = float(r2["mining"]["accepted_exclusion_px"])
        self.rejected_px = float(r2["mining"]["rejected_exclusion_px"])
        self.threshold = float(threshold)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.base[i]
        points = self.base.points[i]
        a, b = self.bounds[i], self.bounds[i + 1]
        y0, v0 = item["heatmap_lv0"].numpy()[0], item["valid_lv0"].numpy()[0]
        item["weak_zone"] = torch.from_numpy(near_mask(points[self.weak[a:b]], self.boost_radius)[None])
        # Hard negatives may come only from supervised background, away from accepted and from rejected A7 candidates
        # (rejected sites are stored as their nearest pixel).
        ok = v0 & (y0 < self.threshold) & ~near_mask(points, self.accepted_px)
        ok &= ~near_mask(self.base.ignore[i], self.rejected_px)
        item["negative_ok"] = torch.from_numpy(ok[None])
        item["center_rc"] = torch.from_numpy(np.array(points, dtype=np.float32, copy=True).reshape(-1, 2))
        item["center_u"] = torch.from_numpy(self.center_u[a:b].copy())
        return item


def collate_round2(batch: list[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack image-shaped fields; concatenate centers with their frame number in ``center_batch``.

    .. code-block:: python

        DataLoader(ds, batch_size=16, collate_fn=collate_round2)
    """
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k not in CENTER_KEYS}
    for k in CENTER_KEYS:
        out[k] = torch.cat([b[k] for b in batch])
    out["center_batch"] = torch.repeat_interleave(torch.arange(len(batch)),
                                                  torch.tensor([len(b["center_u"]) for b in batch]))
    return out
