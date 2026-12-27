"""Extra weight on measured-bright false detections, mined from the current prediction (B1) and its control (Bperm).

An eligible anchor is a local maximum of the raw logit (>= ``min_logit``) with valid I and C, a reference target below
0.01, anchor and refined position more than 3.035 px from every protected accepted center and more than 2 px from every
protected unresolved one, and no higher-ranked detection within 1 px. No A8 site can match such a detection, so it is a
false positive relative to A8. Its extra weight is ``b(q_I) (0.5 + 0.5 q_C)`` with the frozen percentile ranks.

Selection is detached. The GPU finds the maxima with a 3 x 3 maximum filter and hands them over once per batch; the
rules run on the CPU, frame by frame. A frame with equal neighboring logits at a candidate falls back to the exact
decoder, so the result always equals it.

.. code-block:: python

    extra, stats = Miner(s, kernels, "cuda").weights(logits, flow, batch, seed=0, epoch=3, update=9000)
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from bragg_spotiflow.decode import local_maxima_sites
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round5.measure import SQUARE, Kernels
from bragg_spotiflow.round5.settings import Settings

STAT_KEYS = ("eligible", "bright", "added_weight", "nonzero", "fallback_frames")


def accepted_margin(target_max: float) -> float:
    """Distance at which the reference target falls to ``target_max``: 3.035 px for 0.01.

    .. code-block:: python

        accepted_margin(0.01)       # 3.0349
    """
    return math.sqrt(-2.0 * math.log(target_max))


def extra_weight(rank_i: np.ndarray, rank_c: np.ndarray, steps: Sequence[Sequence[float]]) -> np.ndarray:
    """``b(q_I) * (0.5 + 0.5 q_C)``; ranks at a step belong to it.

    .. code-block:: python

        extra_weight(np.array([0.74, 0.75, 0.99]), np.ones(3), [[0.75, 1], [0.9, 2], [0.99, 4]])     # [0, 1, 4]
    """
    base = np.zeros(len(rank_i))
    for level, value in steps:
        base = np.where(np.asarray(rank_i) >= level, float(value), base)
    return base * (0.5 + 0.5 * np.asarray(rank_c))


def permuted(values: np.ndarray, seed: int, epoch: int, frame: int, update: int, experiment: str) -> np.ndarray:
    """The same extras in a random order of their own stream; fewer than two values stay as they are.

    .. code-block:: python

        sorted(permuted(v, 0, 3, 17, 9000, "sf-bragg-round5")) == sorted(v)
    """
    if len(values) < 2:
        return values
    rng = np.random.default_rng(stream_seed(experiment, seed, "penalty-permutation", epoch, frame, update))
    return values[rng.permutation(len(values))]


class Miner:
    """Eligible anchors and their extra weights of a training batch.

    .. code-block:: python

        rows = Miner(s, kernels, "cpu").eligible(logits, flow, batch)      # one dict of arrays per frame
    """

    def __init__(self, s: Settings, kernels: Kernels, device: str) -> None:
        self.s, self.kernels, self.device = s, kernels, device
        self.cfg = s.r5["penalty"]
        self.margin = accepted_margin(float(self.cfg["target_max"]))
        self.sigma, self.max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
        self.near = float(s.r4["evaluation"]["near_duplicate_px"])
        self.geometry = {a: torch.from_numpy(geometric_mask(float(a)).copy()).to(device) for a in s.r5["angles"]}
        self.valid = {}
        for a in s.r5["angles"]:
            support = kernels.supports(a)
            self.valid[a] = support["valid_I"] & support["valid_C"]
        # The frames of a batch are independent and the heavy parts release the interpreter lock.
        self.threads = ThreadPoolExecutor(8)

    def maxima(self, logits: torch.Tensor, flow: torch.Tensor, angles: Sequence[int]
               ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
        """Local maxima of every frame in rank order: rows, columns, raw flow vectors, and whether the decoder was used.

        .. code-block:: python

            rows, cols, vectors, fallback = next(miner.maxima(logits, flow, [2]))
        """
        z, least = logits.detach().float(), float(self.cfg["min_logit"])
        geometry = torch.stack([self.geometry[a] for a in angles])
        field = torch.where(geometry, z, torch.full_like(z, -torch.inf))
        padded = F.pad(field[:, None], (1, 1, 1, 1), value=-torch.inf)
        top = F.max_pool2d(padded, 3, stride=1)[:, 0]
        frame, row, col = torch.nonzero((field == top) & (field >= least), as_tuple=True)
        value = field[frame, row, col]
        # Equal neighbors form a plateau, which the maximum filter alone cannot judge.
        around = torch.stack([padded[frame, 0, row + 1 + dr, col + 1 + dc] for dr, dc in SQUARE.tolist()], dim=1)
        tie = (around == value[:, None]).sum(dim=1) > 1
        # One transfer for the whole batch: every further one would stall the GPU.
        table = torch.cat([torch.stack([frame, row, col, value, tie], dim=1).double(),
                           flow.detach()[frame, :, row, col].double()], dim=1).cpu().numpy()
        for i, angle in enumerate(angles):
            part = table[table[:, 0] == i]
            r, c, vector = part[:, 1].astype(np.int64), part[:, 2].astype(np.int64), part[:, 5:]
            fallback = bool(part[:, 4].any())
            score = part[:, 3]
            if fallback:
                r, c, score = local_maxima_sites(z[i].cpu().numpy(), geometric_mask(float(angle)))
                r, c, score = (v[score >= least] for v in (r, c, score))
                vector = flow[i].detach().double().cpu().numpy()[:, r, c].T
            order = np.lexsort((c, r, -score))
            yield r[order], c[order], vector[order], fallback

    @torch.no_grad()
    def eligible(self, logits: torch.Tensor, flow: torch.Tensor, batch: Mapping[str, torch.Tensor]
                 ) -> list[dict[str, np.ndarray]]:
        """Eligible anchors of every frame: ``row, col, rank_I, rank_C, extra, fallback``; ``batch`` is on the CPU."""
        angles = [round(float(a)) for a in batch["angle"].tolist()]
        found = self.maxima(logits, flow, angles)
        return list(self.threads.map(lambda job: self._frame(batch, *job), zip(range(len(angles)), angles, found,
                                                                                     strict=True)))

    def _frame(self, batch: Mapping[str, torch.Tensor], i: int, angle: int,
               found: tuple[np.ndarray, np.ndarray, np.ndarray, bool]) -> dict[str, np.ndarray]:
        r, c, vector, fallback = found
        anchor = np.stack([r, c], axis=1).astype(np.float64)
        offset = self.sigma / (1.0 + vector[:, :1] + 1e-20) * vector[:, 1:]
        size = np.sqrt((offset ** 2).sum(axis=1))
        refined = anchor + np.where((np.isfinite(size) & (size <= self.max_offset))[:, None], offset, 0.0)
        outside = ((refined < 0) | (refined > 255)).any(axis=1)
        refined[outside] = anchor[outside]
        keep = self.valid[angle][r, c] & (batch["heatmap_lv0"][i, 0].numpy()[r, c] < float(self.cfg["target_max"]))
        if len(anchor):
            # A detection within 1 px of a higher-ranked one is a near duplicate.
            keep[cKDTree(refined).query_pairs(self.near, output_type="ndarray")[:, 1]] = False
        r, c, anchor, refined = r[keep], c[keep], anchor[keep], refined[keep]
        far = np.ones(len(r), bool)
        for name, margin in (("accepted", self.margin), ("unresolved", float(self.cfg["unresolved_px"]))):
            a, b = batch[f"{name}_offsets"][i:i + 2].tolist()
            if b > a:
                tree = cKDTree(batch[name][a:b].numpy())
                far &= (tree.query(anchor)[0] > margin) & (tree.query(refined)[0] > margin)
        r, c = r[far], c[far]
        value = self.kernels.at(batch["img"][i, 0].numpy(), angle, r, c)
        rank_i, rank_c = (self.kernels.rank(k, angle, value[k]) for k in ("I", "C"))
        return {"row": r, "col": c, "rank_I": rank_i, "rank_C": rank_c,
                "extra": extra_weight(rank_i, rank_c, self.cfg["steps"]), "fallback": np.array(fallback)}

    def weights(self, logits: torch.Tensor, flow: torch.Tensor, batch: Mapping[str, torch.Tensor], *, seed: int,
                epoch: int, update: int, permute: bool) -> tuple[torch.Tensor, dict[str, float]]:
        """The extra weight map ``(B, 1, 256, 256)`` and the batch counts :data:`STAT_KEYS`.

        .. code-block:: python

            extra, stats = miner.weights(z, flow, batch, seed=0, epoch=2, update=5896, permute=True)
        """
        extra = np.zeros((len(logits), 1, *logits.shape[1:]), np.float32)
        stats = dict.fromkeys(STAT_KEYS, 0.0)
        bright = float(self.s.r5["measurement"]["bright"])
        for i, found in enumerate(self.eligible(logits, flow, batch)):
            values = found["extra"]
            if permute:
                values = permuted(values, seed, epoch, int(batch["index"][i]), update, self.s.r5["experiment_id"])
            extra[i, 0, found["row"], found["col"]] = values
            stats["eligible"] += len(values)
            stats["bright"] += float((found["rank_I"] >= bright).sum())
            stats["added_weight"] += 11.0 * float(values.sum())
            stats["nonzero"] += float((values > 0).sum())
            stats["fallback_frames"] += float(found["fallback"])
        return torch.from_numpy(extra).to(self.device), stats
