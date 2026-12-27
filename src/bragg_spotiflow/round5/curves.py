"""Exact ranked curves of many groups at once: recall of site groups, close pairs and measured-bright false positives.

Every quantity is a set of ranks (positions in the pooled ranking) per family. Its value at a score prefix is the
weighted number of those ranks inside the prefix over a weighted total, for any family multiplicity.

- At a budget ``x`` of counted FP per frame the largest value at each distinct ``x`` counts and is interpolated
  linearly between the two bracketing ``x`` (the Round 4 rule for every group).
- At a target recall the *first* complete block of each distinct recall counts, so FP are minimal on a plateau, and
  rates are interpolated linearly between the two bracketing recalls.
- A pair is credited at the rank of its later member; both must lie within ``min(match, d / 2)``.

Nothing is extrapolated: unsupported values are NaN.

.. code-block:: python

    c = Curves.build(events, refs, pairs, frames, n_families, settings)
    c.at_budget(multiplicity, 50.0)["pair_primary"], c.at_recall(multiplicity, 0.31)["bright_fp"]
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.round4.froc import FP, IGNORED, TP, Ranking, _per_family

SITE_GROUPS = ("weak", "strong_quarter", "strong_decile", "visible", "visible_weak", "bright_ref")
FP_GROUPS = ("bright_fp", "brightest_fp", "bright_C_fp")


def pair_groups(edges: Sequence[float], primary: Sequence[float]) -> dict[str, tuple[float, float]]:
    """Name and half-open range of every separation group; the last bin and ``pair_all`` include their upper end.

    .. code-block:: python

        pair_groups([0, 2, 2.5, 3, 4, 5], [2.5, 4])["pair_primary"]        # (2.5, 4.0)
    """
    top = np.nextafter(float(edges[-1]), np.inf)
    out = {f"pair_{a:g}_{b:g}": (float(a), top if b == edges[-1] else float(b)) for a, b in itertools.pairwise(edges)}
    return out | {"pair_all": (float(edges[0]), top), "pair_primary": (float(primary[0]), float(primary[1]))}


@dataclass
class Curves(Ranking):
    """A pooled ranking with the ranks and totals of every group.

    .. code-block:: python

        c.names()       # all groups, 'all' (recall) and 'fp' included
    """

    groups: dict[str, list[np.ndarray]] = field(default_factory=dict)
    totals: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def build(cls, ev: pd.DataFrame, refs: pd.DataFrame, pairs: pd.DataFrame, frames: pd.DataFrame, n_families: int,
              evaluation: Mapping[str, Any], angle: int | np.ndarray | None = None) -> Curves:
        """Curves of all frames, of the frames of one angle or of a mask of frames, with their own denominators.

        ``ev`` needs ``frame, logit, status, ref, dist, bright, brightest, bright_C``; ``refs`` the boolean columns of
        :data:`SITE_GROUPS` and ``frame``; ``pairs`` ``a, b, separation_px, frame``.

        .. code-block:: python

            Curves.build(ev, refs, pairs, frames, 82, s.r5["evaluation"], angle=4)
        """
        family = frames["family"].to_numpy()
        if isinstance(angle, np.ndarray):
            use = angle.astype(bool)
        else:
            use = np.ones(len(frames), bool) if angle is None else frames["alpha_mrad"].to_numpy() == angle
        status = ev["status"].to_numpy()
        frame = ev["frame"].to_numpy()
        keep = np.flatnonzero((status != IGNORED) & use[frame])
        score = ev["logit"].to_numpy(np.float64)[keep]
        if not np.isfinite(score).all():
            raise ValueError("non-finite ranking scores")
        # Nothing is read inside a block of equal scores, so any order there gives the same curve.
        keep = keep[np.argsort(-score, kind="stable")]
        score, status, frame = ev["logit"].to_numpy(np.float64)[keep], status[keep], frame[keep]
        owner = family[frame]
        ref = np.where(status == TP, ev["ref"].to_numpy()[keep], 0)
        ends = np.flatnonzero(np.r_[score[1:] != score[:-1], True]) + 1 if len(score) else np.empty(0, np.int64)
        rank = np.arange(len(score))
        ref_frame = refs["frame"].to_numpy()
        ref_use, ref_family = use[ref_frame], family[ref_frame]

        def ranks(mask: np.ndarray) -> list[np.ndarray]:
            return _per_family(rank[mask], owner, n_families)

        def per_family(owners: np.ndarray, mask: np.ndarray) -> np.ndarray:
            return np.bincount(owners[mask], minlength=n_families)

        frames_n = per_family(family, use)
        groups, totals = {"fp": ranks(status == FP), "all": ranks(status == TP)}, {
            "fp": frames_n, "all": per_family(ref_family, ref_use)}
        for name in SITE_GROUPS:
            member = refs[name].to_numpy(bool)
            groups[name] = ranks((status == TP) & member[ref]) if len(member) else ranks(np.zeros(len(rank), bool))
            totals[name] = per_family(ref_family, ref_use & member)
        for name in FP_GROUPS:
            groups[name] = ranks((status == FP) & ev[name.removesuffix("_fp")].to_numpy(bool)[keep])
            totals[name] = frames_n
        # The rank and distance at which every reference is matched.
        found, distance = np.full(len(refs), len(rank), np.int64), np.full(len(refs), np.inf)
        hit = status == TP
        found[ref[hit]], distance[ref[hit]] = rank[hit], ev["dist"].to_numpy()[keep][hit]
        a, b, d = pairs["a"].to_numpy(), pairs["b"].to_numpy(), pairs["separation_px"].to_numpy()
        limit = np.minimum(float(evaluation["match_radius_px"]), d / 2)
        both = (distance[a] <= limit) & (distance[b] <= limit)
        later = np.maximum(found[a], found[b])
        pair_family, pair_use = family[pairs["frame"].to_numpy()], use[pairs["frame"].to_numpy()]
        for name, (low, high) in pair_groups(evaluation["pair_edges_px"], evaluation["pair_primary_px"]).items():
            member = pair_use & (d >= low) & (d < high)
            chosen = np.flatnonzero(member & both)
            order = chosen[np.lexsort((later[chosen], pair_family[chosen]))]
            cuts = np.searchsorted(pair_family[order], np.arange(n_families + 1))
            groups[name] = [later[order[i:j]] for i, j in itertools.pairwise(cuts)]
            totals[name] = per_family(pair_family, member)
        return cls(score[ends - 1] if len(ends) else score, ends, groups["fp"], groups["all"], groups["weak"],
                   _per_family(rank, owner, n_families), frames_n, totals["weak"], totals["all"], groups, totals)

    def names(self) -> list[str]:
        return list(self.groups)

    # -----------------------------------------------------------------------------------------------------------------

    def _total(self, m: np.ndarray, name: str) -> np.ndarray:
        return m @ self.totals[name]

    def _values(self, m: np.ndarray, k: np.ndarray, names: Sequence[str]) -> dict[str, np.ndarray]:
        """Value of every group after ``k`` blocks; NaN where its total is zero."""
        out = {}
        for name in names:
            total = self._total(m, name)
            out[name] = np.divide(self._at(m, k, self.groups[name]), total, out=np.full(len(m), np.nan),
                                  where=total > 0)
        return out

    def _first_block(self, m: np.ndarray, target: np.ndarray, ranks: list[np.ndarray]) -> np.ndarray:
        """Smallest block count whose weighted count reaches ``target`` (``len(ends) + 1`` if none does)."""
        low, high = np.zeros(len(m), np.int64), np.full(len(m), len(self.ends) + 1, np.int64)
        while (low < high).any():
            middle = (low + high) // 2
            good = (middle > len(self.ends)) | (self._at(m, np.minimum(middle, len(self.ends)), ranks) >= target)
            high = np.where(good, middle, high)
            low = np.where(good, low, middle + 1)
        return low

    def at_budget(self, multiplicity: np.ndarray, budget: float, names: Sequence[str] | None = None
                  ) -> dict[str, np.ndarray]:
        """Value of every group at ``budget`` counted FP per frame, and the bracketing blocks.

        .. code-block:: python

            c.at_budget(np.ones((1, F)), 50.0)["weak"][0]
        """
        m = np.atleast_2d(np.asarray(multiplicity)).astype(np.int64)
        names = [n for n in (names or self.names()) if n != "fp"]
        base = self.froc(m, budget)
        frames = m @ self.frames
        reached = (self._at(m, np.full(len(m), len(self.ends)), self.fp) >= budget * frames) & (frames > 0)
        x_low, x_high = base["x_low"], base["x_high"]
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where((base["k_high"] > base["k_low"]) & (x_high > x_low), (budget - x_low) / (x_high - x_low),
                             0.0)
        low, high = (self._values(m, base[f"k_{side}"], names) for side in ("low", "high"))
        out = {n: np.where(reached, low[n] + share * (high[n] - low[n]), np.nan) for n in names}
        return out | {"supported": reached, "k_low": base["k_low"], "k_high": base["k_high"], "x_low": x_low,
                      "x_high": x_high}

    def at_recall(self, multiplicity: np.ndarray, target: float, names: Sequence[str] | None = None
                  ) -> dict[str, np.ndarray]:
        """Value of every group where the pooled recall of all sites equals ``target``; NaN if it is never reached.

        .. code-block:: python

            c.at_recall(np.ones((1, F)), 0.31)["bright_fp"][0]
        """
        m = np.atleast_2d(np.asarray(multiplicity)).astype(np.int64)
        names = [n for n in (names or self.names()) if n != "all"]
        total = self._total(m, "all")
        wanted = target * total
        k_high = self._first_block(m, wanted - 1e-9, self.tp)
        reached = (k_high <= len(self.ends)) & (total > 0)
        k_high = np.minimum(k_high, len(self.ends))
        tp_high = self._at(m, k_high, self.tp)
        tp_before = self._at(m, np.maximum(k_high - 1, 0), self.tp)
        k_low = self._first_block(m, tp_before, self.tp)
        exact = np.abs(tp_high - wanted) < 1e-6
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(exact | (tp_high == tp_before), 1.0, (wanted - tp_before) / (tp_high - tp_before))
        low, high = self._values(m, k_low, names), self._values(m, k_high, names)
        out = {n: np.where(reached, low[n] + share * (high[n] - low[n]), np.nan) for n in names}
        return out | {"supported": reached, "k_low": k_low, "k_high": k_high}

    def at_threshold(self, multiplicity: np.ndarray, cutoff: float, names: Sequence[str] | None = None
                     ) -> dict[str, np.ndarray]:
        """Value of every group for all detections with ``score >= cutoff``.

        .. code-block:: python

            c.at_threshold(np.ones((1, F)), -0.2)["fp"][0]          # counted FP per frame
        """
        m = np.atleast_2d(np.asarray(multiplicity)).astype(np.int64)
        k = int(np.searchsorted(-self.scores, -float(cutoff), side="right"))
        names = list(names or self.names())
        out = self._values(m, np.full(len(m), k), names)
        tp, fp = (self._at(m, np.full(len(m), k), self.groups[g]) for g in ("all", "fp"))
        return out | {"precision": np.divide(tp, tp + fp, out=np.full(len(m), np.nan), where=tp + fp > 0)}

    def recall_cutoff(self, target: float) -> float:
        """Score of the first complete block whose recall reaches ``target`` (``-inf`` if none does).

        .. code-block:: python

            c.recall_cutoff(0.31)
        """
        one = np.ones((1, len(self.frames)), np.int64)
        k = int(self._first_block(one, target * self._total(one, "all") - 1e-9, self.tp)[0])
        if k > len(self.ends):
            return -np.inf
        return float(self.scores[k - 1]) if k else np.inf

    def family_counts(self, budget: float) -> pd.DataFrame:
        """Interpolated counts and totals of every group in every family at the pooled budget point.

        .. code-block:: python

            c.family_counts(50.0)[["family", "weak", "weak_total"]]
        """
        one = np.ones((1, len(self.frames)), np.int64)
        point = self.at_budget(one, budget, ["all"])
        x_low, x_high = point["x_low"][0], point["x_high"][0]
        between = point["k_high"][0] > point["k_low"][0] and x_high > x_low
        share = (budget - x_low) / (x_high - x_low) if between else 0.0
        ends = [int(self.ends[k - 1]) if k else 0 for k in (point["k_low"][0], point["k_high"][0])]
        out = {"family": np.arange(len(self.frames)), "frames": self.frames}
        for name, ranks in self.groups.items():
            low, high = (np.array([np.searchsorted(r, e) for r in ranks], np.float64) for e in ends)
            out[name] = low + share * (high - low) if point["supported"][0] else np.full(len(low), np.nan)
            if name not in ("fp", *FP_GROUPS):
                out[f"{name}_total"] = self.totals[name]
        return pd.DataFrame(out)
