"""Official Spotiflow targets with supervision masks at every scale, and the training/evaluation dataset.

Targets come from the pinned upstream builders (``spotiflow.utils.points_to_prob``, ``points_to_flow`` and
``multiscale_decimate``), exactly as ``spotiflow.data.SpotsDataset`` builds them, with the same sigma (1 px) for every
arm. The narrow center target does not depend on disk radius.

Supervision masks:

- level 0: ``V0 = (geometric_mask(alpha) & ~ignore) | anchors``. The geometric mask removes the direct beam and the
  2-px border; ``ignore`` holds the nearest pixels of rejected A7 candidates; ``anchors`` (nearest pixels of accepted
  centers) are always kept so a valid center target is never removed.
- level l > 0 (block ``2**l``): a coarse pixel is supervised if all its fine pixels are, or if it contains an anchor.

.. code-block:: python

    t = build_targets(points, alpha_mrad=2.0, ignore_rc=ignore, levels=4, sigma=1.0)
    t["heatmap_lv0"].shape, t["valid_lv3"].shape   # (1, 256, 256), (1, 32, 32)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
from spotiflow.utils import multiscale_decimate, points_to_flow, points_to_prob

from bragg_spotiflow.labels import frame_positions, geometric_mask

SHAPE = (256, 256)


def _block(mask: np.ndarray, factor: int, reduce: str) -> np.ndarray:
    h, w = mask.shape
    b = mask.reshape(h // factor, factor, w // factor, factor)
    return b.all(axis=(1, 3)) if reduce == "all" else b.any(axis=(1, 3))


def valid_masks(alpha_mrad: float, ignore_rc: np.ndarray, points: np.ndarray, levels: int) -> list[np.ndarray]:
    """Boolean supervision masks for levels ``0 .. levels-1`` (see the module docstring).

    .. code-block:: python

        masks = valid_masks(2.0, np.empty((0, 2), int), np.array([[60.2, 70.7]]), 4)
        [m.shape for m in masks]   # [(256, 256), (128, 128), (64, 64), (32, 32)]
    """
    v0 = geometric_mask(float(alpha_mrad)).copy()
    ignore_rc = np.asarray(ignore_rc, dtype=np.int64).reshape(-1, 2)
    v0[ignore_rc[:, 0], ignore_rc[:, 1]] = False
    anchors = np.zeros(SHAPE, bool)
    if len(points):
        a = np.clip(np.rint(np.asarray(points, dtype=np.float64)).astype(np.int64), 0, SHAPE[0] - 1)
        anchors[a[:, 0], a[:, 1]] = True
    v0 |= anchors
    out = [v0]
    for lv in range(1, levels):
        f = 2**lv
        out.append(_block(v0, f, "all") | _block(anchors, f, "any"))
    return out


def build_targets(points: np.ndarray, alpha_mrad: float, ignore_rc: np.ndarray, levels: int, sigma: float
                  ) -> dict[str, np.ndarray]:
    """Heatmaps (levels), stereographic flow and masks for one frame, as upstream ``SpotsDataset.__getitem__``.

    Parameters
    ----------
    points : np.ndarray
        ``(n, 2)`` float ``(row, col)`` accepted centers (may be empty).
    alpha_mrad : float
        Nominal convergence semiangle (geometry only).
    ignore_rc : np.ndarray
        ``(k, 2)`` integer ignored pixels.
    levels : int
        Number of heatmap levels of the model (4).
    sigma : float
        Center-target and flow scale in pixels (1).

    .. code-block:: python

        t = build_targets(np.array([[100.3, 50.6]]), 2.0, np.empty((0, 2)), 4, 1.0)
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    hm0 = points_to_prob(pts, SHAPE, mode="max", sigma=sigma)[None, ...].astype(np.float32)
    flow = points_to_flow(pts, SHAPE, sigma=sigma).transpose((2, 0, 1)).astype(np.float32)
    out = {"flow": np.ascontiguousarray(flow)}
    for lv in range(levels):
        f = 2**lv
        out[f"heatmap_lv{lv}"] = np.ascontiguousarray(multiscale_decimate(hm0, (f, f)).astype(np.float32))
    for lv, m in enumerate(valid_masks(alpha_mrad, ignore_rc, pts, levels)):
        out[f"valid_lv{lv}"] = m[None, ...]
    return out


class FrameDataset(torch.utils.data.Dataset):
    """Cached input windows plus on-the-fly targets for the frames of one split (no augmentation, no crops).

    Parameters
    ----------
    inputs : np.ndarray
        ``(N, 256, 256)`` float32 window cache (memmap) in ``frames`` order.
    frames : pd.DataFrame
        Manifest rows of the split, in cache order (``frame_id``, ``alpha_mrad``).
    references, ignore : pd.DataFrame
        Split label tables keyed by ``frame_id`` (see :func:`bragg_spotiflow.labels.split_labels`).
    levels, sigma : int, float
        Model levels and target sigma.

    .. code-block:: python

        ds = FrameDataset(x, frames, refs, ignore, levels=4, sigma=1.0)
        item = ds[0]   # img (1,256,256), heatmap_lv0.., flow, valid_lv0.., index
    """

    def __init__(self, inputs: np.ndarray, frames: pd.DataFrame, references: pd.DataFrame, ignore: pd.DataFrame,
                 levels: int, sigma: float) -> None:
        self.inputs = inputs
        self.frames = frames.reset_index(drop=True)
        self.alpha = self.frames["alpha_mrad"].to_numpy(np.float64)
        index = pd.Series(np.arange(len(self.frames)), index=self.frames["frame_id"].to_numpy())
        self.points = _group(references, index, ["row", "col"], np.float32, len(self.frames))
        self.ignore = _group(ignore, index, ["row", "col"], np.int16, len(self.frames))
        self.levels, self.sigma = int(levels), float(sigma)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = build_targets(self.points[i], self.alpha[i], self.ignore[i], self.levels, self.sigma)
        out = {k: torch.from_numpy(v) for k, v in item.items()}
        out["img"] = torch.from_numpy(np.array(self.inputs[i], dtype=np.float32, copy=True))[None]
        out["index"] = torch.tensor(i, dtype=torch.int64)
        return out


def _group(table: pd.DataFrame, index: pd.Series, columns: list[str], dtype: Any, n: int) -> list[np.ndarray]:
    groups: list[np.ndarray] = [np.empty((0, len(columns)), dtype) for _ in range(n)]
    if len(table):
        pos = frame_positions(table["frame_id"], index)
        if (pos < 0).any():
            raise ValueError("label rows for frames outside the split")
        values = table[columns].to_numpy(dtype)
        if np.any(np.diff(pos) < 0):
            order = np.argsort(pos, kind="stable")
            pos, values = pos[order], values[order]
        bounds = np.searchsorted(pos, np.arange(n + 1))
        for i in range(n):
            groups[i] = values[bounds[i]:bounds[i + 1]]
    return groups


def collate(batch: list[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack every field of a list of dataset items.

    .. code-block:: python

        loader = DataLoader(ds, batch_size=16, collate_fn=collate)
    """
    return {k: torch.stack([b[k] for b in batch], dim=0) for k in batch[0]}
