"""Weak recall at a fixed FP rate (FROC), count AP and their paired whole-family bootstrap, plus the decision rules.

For every descending whole-score block, ``x`` is the counted FP per frame and ``y`` the found weak sites over all weak
sites; the empty list is the first point. At equal ``x`` the largest ``y`` is kept and the value at a budget is linear
between the two adjacent distinct ``x``. There is no extrapolation: a ranking that never reaches the budget is
unsupported there. Ignored detections are removed before any of this.

Family multiplicities weight frames, FP, TP and sites alike. FROC draws are exact (a binary search over the score
blocks with per-family cumulative counts), and so is AP (every block that adds a true positive).

.. code-block:: python

    curve = Ranking.from_events(logit, status, weak, family, n_families, frames_per_family, weak_per_family,
                                refs_per_family)
    curve.froc(multiplicity, 50.0)["y"], curve.ap(multiplicity)
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

FP, TP, IGNORED = 0, 1, 2


def _per_family(positions: np.ndarray, family: np.ndarray, n_families: int) -> list[np.ndarray]:
    """Sorted rank positions of each family."""
    order = np.argsort(family[positions], kind="stable")
    cuts = np.searchsorted(family[positions][order], np.arange(n_families + 1))
    return [positions[order[a:b]] for a, b in itertools.pairwise(cuts)]


@dataclass
class Ranking:
    """A pooled ranking compressed to what the two estimands need.

    ``ends[k]`` is the number of ranked events in the first ``k + 1`` score blocks; ``fp``, ``tp`` and ``weak`` hold,
    per family, the sorted ranks (0 = best) of those events; ``seen`` of all counted events.

    .. code-block:: python

        r = Ranking.from_events(...)
        r.point(50.0)["y"]
    """

    scores: np.ndarray
    ends: np.ndarray
    fp: list[np.ndarray]
    tp: list[np.ndarray]
    weak: list[np.ndarray]
    seen: list[np.ndarray]
    frames: np.ndarray
    weak_total: np.ndarray
    ref_total: np.ndarray

    @classmethod
    def from_events(cls, score: np.ndarray, status: np.ndarray, weak: np.ndarray, family: np.ndarray,
                    frames_per_family: np.ndarray, weak_per_family: np.ndarray, refs_per_family: np.ndarray
                    ) -> Ranking:
        """``weak[i]`` says whether event ``i`` is a true positive on a weak site.

        .. code-block:: python

            Ranking.from_events(ev.logit, ev.status, is_weak_tp, frame_family, nframes, nweak, nrefs)
        """
        status = np.asarray(status)
        keep = status != IGNORED
        score = np.asarray(score, np.float64)[keep]
        if not np.isfinite(score).all():
            raise ValueError("non-finite ranking scores")
        status, weak = status[keep], np.asarray(weak, bool)[keep]
        family = np.asarray(family, np.int64)[keep]
        # Any order inside a block is fine: nothing is read between block ends.
        order = np.argsort(-score, kind="stable")
        score, status, weak, family = score[order], status[order], weak[order], family[order]
        ends = np.flatnonzero(np.r_[score[1:] != score[:-1], True]) + 1 if len(score) else np.empty(0, np.int64)
        n = len(np.asarray(frames_per_family))
        rank = np.arange(len(score))
        return cls(score[ends - 1] if len(ends) else score, ends,
                   _per_family(rank[status == FP], family, n), _per_family(rank[status == TP], family, n),
                   _per_family(rank[(status == TP) & weak], family, n), _per_family(rank, family, n),
                   np.asarray(frames_per_family, np.int64), np.asarray(weak_per_family, np.int64),
                   np.asarray(refs_per_family, np.int64))

    # -----------------------------------------------------------------------------------------------------------------

    def _weighted(self, ranks: list[np.ndarray], end: np.ndarray, m: np.ndarray) -> np.ndarray:
        """``sum_f m[d, f] * |{ranks of f below end[d]}|`` for every draw ``d`` (integers)."""
        out = np.zeros(len(end), np.int64)
        for f, positions in enumerate(ranks):
            if len(positions):
                out += m[:, f] * np.searchsorted(positions, end, side="left")
        return out

    def _last_block(self, m: np.ndarray, limit: np.ndarray) -> np.ndarray:
        """Largest block count ``k`` (0 = empty list) whose weighted FP count is at most ``limit``."""
        low, high = np.zeros(len(m), np.int64), np.full(len(m), len(self.ends), np.int64)
        while (low < high).any():
            middle = (low + high + 1) // 2
            end = np.where(middle > 0, self.ends[np.maximum(middle - 1, 0)], 0)
            good = self._weighted(self.fp, end, m) <= limit
            low = np.where(good, middle, low)
            high = np.where(good, high, middle - 1)
        return low

    def _at(self, m: np.ndarray, k: np.ndarray, ranks: list[np.ndarray]) -> np.ndarray:
        end = np.where(k > 0, self.ends[np.maximum(k - 1, 0)], 0) if len(self.ends) else np.zeros(len(k), np.int64)
        return self._weighted(ranks, end, m)

    def froc(self, multiplicity: np.ndarray, budget: float, ranks: str = "weak") -> dict[str, np.ndarray]:
        """Value at ``budget`` FP per frame for every row of multiplicities, with both bracketing points.

        Returns ``y`` (NaN if unsupported or undefined), ``supported``, the bracketing ``x_low, y_low, x_high, y_high``
        and their block numbers ``k_low, k_high``; ``x_max`` and ``y_max`` give the attainable end point.

        .. code-block:: python

            r.froc(bootstrap_multiplicity(161, 2000, 0), 50.0)["y"]
        """
        m = np.atleast_2d(np.asarray(multiplicity)).astype(np.int64)
        frames = m @ self.frames
        total = m @ (self.weak_total if ranks == "weak" else self.ref_total)
        found = self.weak if ranks == "weak" else self.tp
        limit = np.floor(budget * frames + 1e-9).astype(np.int64)
        exact = np.abs(budget * frames - limit) < 1e-9
        blocks = len(self.ends)
        everything = np.full(len(m), blocks, np.int64)
        fp_all = self._at(m, everything, self.fp)
        supported = (fp_all >= budget * frames) & (frames > 0)
        k_low = self._last_block(m, limit) if blocks else np.zeros(len(m), np.int64)
        fp_low = self._at(m, k_low, self.fp)
        # The next distinct x and, at that x, the last block (largest y).
        following = np.minimum(k_low + 1, blocks)
        k_high = self._last_block(m, self._at(m, following, self.fp)) if blocks else k_low
        fp_high = self._at(m, k_high, self.fp)
        on_point = exact & (fp_low == limit)
        with np.errstate(invalid="ignore", divide="ignore"):
            x_low, x_high = fp_low / frames, fp_high / frames
            y_low = self._at(m, k_low, found) / total
            y_high = self._at(m, k_high, found) / total
            share = np.where(x_high > x_low, (budget - x_low) / (x_high - x_low), 0.0)
            y = np.where(on_point, y_low, y_low + share * (y_high - y_low))
            x_max = fp_all / frames
            y_max = self._at(m, everything, found) / total
        y = np.where(supported & (total > 0), y, np.nan)
        return {"y": y, "supported": supported & (total > 0), "x_low": x_low, "y_low": y_low, "x_high": x_high,
                "y_high": y_high, "k_low": k_low, "k_high": np.where(on_point, k_low, k_high), "x_max": x_max,
                "y_max": y_max}

    def point(self, budget: float, ranks: str = "weak") -> dict[str, float]:
        """The unweighted value with its bracketing points and their score thresholds (``inf`` = empty list).

        .. code-block:: python

            r.point(50.0)
        """
        out = self.froc(np.ones((1, len(self.frames))), budget, ranks)
        result = {k: (bool(v[0]) if k == "supported" else float(v[0])) for k, v in out.items()}
        for side in ("low", "high"):
            k = int(out[f"k_{side}"][0])
            result[f"threshold_{side}"] = float(self.scores[k - 1]) if k > 0 else float("inf")
        return result

    def curve(self) -> dict[str, np.ndarray]:
        """Every block of the unweighted curve, the empty list first.

        .. code-block:: python

            c = r.curve()
            c["x"], c["y_weak"], c["precision"]
        """
        ends = np.r_[0, self.ends]
        frames, weak, refs = self.frames.sum(), self.weak_total.sum(), self.ref_total.sum()

        def count(ranks: list[np.ndarray]) -> np.ndarray:
            flat = np.sort(np.concatenate(ranks)) if ranks else np.empty(0, np.int64)
            return np.searchsorted(flat, ends, side="left")

        fp, tp, weak_tp = count(self.fp), count(self.tp), count(self.weak)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"x": fp / frames, "y_weak": weak_tp / weak, "y_all": tp / refs,
                    "precision": np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan),
                    "threshold": np.r_[np.inf, self.scores]}

    def thresholds(self, budgets: Sequence[float]) -> dict[str, dict[str, float]]:
        """Frozen operating cutoffs: the least restrictive complete score block with FP per frame <= budget.

        ``inf`` is the empty prediction, chosen when even the best block exceeds the budget.

        .. code-block:: python

            r.thresholds([50])["50"]["threshold"]
        """
        fp = np.sort(np.concatenate(self.fp)) if self.fp else np.empty(0, np.int64)
        at_end = np.searchsorted(fp, self.ends, side="left")
        frames = self.frames.sum()
        out = {}
        for budget in budgets:
            k = int(np.searchsorted(at_end, budget * frames, side="right"))
            out[f"{budget:g}"] = {"threshold": float(self.scores[k - 1]) if k else float("inf"),
                                  "fp_per_frame": float(at_end[k - 1] / frames) if k else 0.0}
        return out

    # -----------------------------------------------------------------------------------------------------------------

    def ap(self, multiplicity: np.ndarray) -> np.ndarray:
        """Count AP (all-points interpolation at TP blocks) of every multiplicity row, computed exactly.

        .. code-block:: python

            r.ap(np.ones((1, F)))[0]
        """
        return self._ap(np.atleast_2d(multiplicity), self.ends)

    def _ap(self, m: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """``sum (delta TP at each end) * precision at that end / weighted site count``."""
        # Only blocks that add a TP change recall; the others add nothing to the sum.
        every = np.sort(np.concatenate(self.tp)) if self.tp else np.empty(0, np.int64)
        ends = ends[np.diff(np.searchsorted(every, ends, side="left"), prepend=0) > 0]
        m = np.asarray(m, np.float64)
        total = m @ self.ref_total.astype(np.float64)
        out = np.zeros(len(m))
        previous = np.zeros(len(m))
        step = max(1, int(4e7 // max(1, len(self.frames) * len(m))))
        for a in range(0, len(ends), step):
            part = ends[a:a + step]
            tp = np.stack([np.searchsorted(r, part, side="left") for r in self.tp]).astype(np.float64)
            seen = np.stack([np.searchsorted(r, part, side="left") for r in self.seen]).astype(np.float64)
            ctp, cseen = m @ tp, m @ seen
            delta = np.diff(np.concatenate([previous[:, None], ctp], axis=1), axis=1)
            out += (delta * np.divide(ctp, cseen, out=np.zeros_like(ctp), where=cseen > 0)).sum(axis=1)
            previous = ctp[:, -1]
        return np.divide(out, total, out=np.full(len(m), np.nan), where=total > 0)


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts and decisions
# ---------------------------------------------------------------------------------------------------------------------


def interval(draws: np.ndarray) -> dict[str, Any]:
    """2.5th and 97.5th percentiles of the usable draws and how many were unusable.

    .. code-block:: python

        interval(np.array([0.1, 0.2, np.nan]))
    """
    d = np.asarray(draws, np.float64)
    ok = d[np.isfinite(d)]
    if not len(ok):
        return {"low": float("nan"), "high": float("nan"), "valid": 0, "draws": len(d)}
    return {"low": float(np.percentile(ok, 2.5)), "high": float(np.percentile(ok, 97.5)), "valid": len(ok),
            "draws": len(d)}


def contrast(point_a: Mapping[str, Sequence[float]], point_b: Mapping[str, Sequence[float]],
             draws_a: Mapping[str, np.ndarray], draws_b: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Paired ``a - b``: seed effects, their mean and percentile intervals of the seed-mean difference.

    ``point_*[m]`` lists the seed values of metric ``m``; ``draws_*[m]`` is ``(seeds, draws)``.

    .. code-block:: python

        contrast(points["M3"], points["M2"], draws["M3"], draws["M2"])["weak50"]["delta"]
    """
    out = {}
    for metric in point_a:
        seeds = [float(x - y) for x, y in zip(point_a[metric], point_b[metric], strict=True)]
        paired = np.mean(draws_a[metric], axis=0) - np.mean(draws_b[metric], axis=0)
        out[metric] = {"delta": float(np.mean(seeds)), "seeds": seeds} | interval(paired)
    return out


def decide(weak: Mapping[str, Any], ap: Mapping[str, Any], rules: Mapping[str, Any], min_valid: float,
           failures: Sequence[str] = ()) -> dict[str, str]:
    """The mechanical decision on the primary contrast, applied in table order without rounding.

    .. code-block:: python

        decide(c["weak50"], c["ap"], s.r4["decision"], 0.99)["decision"]
    """
    problems = list(failures)
    for name, c in (("weak50", weak), ("ap", ap)):
        values = [c["delta"], c["low"], c["high"], *c["seeds"]]
        if not all(np.isfinite(values)):
            problems.append(f"{name} endpoint undefined or unsupported")
        elif c["valid"] < min_valid * c["draws"]:
            problems.append(f"{name}: {c['valid']} of {c['draws']} bootstrap draws usable")
    if problems:
        return {"decision": "Unavailable", "reason": "; ".join(problems)}
    gain = float(rules["min_gain"])
    margin = float(rules["ap_margin"])
    reached = weak["delta"] >= gain and weak["low"] > 0
    if reached and all(x > 0 for x in weak["seeds"]) and ap["low"] >= -margin:
        return {"decision": "Ranking gain supported",
                "reason": f"gain {weak['delta']:.4f} >= {gain}, lower bound > 0, both seeds positive, AP preserved"}
    if weak["high"] < gain:
        return {"decision": "Useful gain ruled out", "reason": f"upper bound {weak['high']:.4f} < {gain}"}
    if reached and ap["high"] < -margin:
        return {"decision": "Material AP trade-off",
                "reason": f"weak recall gain supported but AP upper bound {ap['high']:.4f} < {-margin}"}
    return {"decision": "Inconclusive",
            "reason": "no rule above applies: gain, AP preservation or seeds are unresolved"}


def alert_4mrad(weak4: Mapping[str, Any], rules: Mapping[str, Any]) -> bool:
    """Whether the 4 mrad weak recall fell by more than the margin or its upper bound is below zero.

    .. code-block:: python

        alert_4mrad(c4["weak50"], s.r4["decision"])
    """
    return bool(weak4["delta"] < float(rules["alert_4mrad"]) or weak4["high"] < 0)


def deployment(challenger: Mapping[str, Sequence[float]], reference: Mapping[str, Sequence[float]],
               rules: Mapping[str, Any]) -> dict[str, Any]:
    """Threshold transfer (seed-mean test FP rate inside the band) and the frozen-cutoff comparison with M0.

    ``challenger`` and ``reference`` hold seed lists ``fp`` and ``weakFrozen``.

    .. code-block:: python

        deployment({"fp": [49, 51], "weakFrozen": [0.3, 0.31]}, {...}, s.r4["decision"])
    """
    low, high = map(float, rules["fp_band"])
    fp, fp0 = float(np.mean(challenger["fp"])), float(np.mean(reference["fp"]))
    weak, weak0 = float(np.mean(challenger["weakFrozen"])), float(np.mean(reference["weakFrozen"]))
    transfer = low <= fp <= high
    matched = (fp == 0) if fp0 == 0 else abs(fp - fp0) <= float(rules["fp_relative"]) * fp0
    better = weak > weak0 and (matched or fp < fp0)
    return {"transfer": bool(transfer), "fp_mean": fp, "fp_mean_reference": fp0,
            "seeds_outside_band": [int(i) for i, v in enumerate(challenger["fp"]) if not low <= v <= high],
            "frozen_improvement": bool(better), "rates_matched": bool(matched),
            "dominance": bool(weak > weak0 and fp < fp0 and not matched),
            "weak_frozen": weak, "weak_frozen_reference": weak0}
