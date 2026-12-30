"""Scoring of one ranked list on the zone and free frames: events, counts at every operating point, AP and IR-AP.

Matching, ties and matched rates are those of Rounds 3 to 5. Each view, and each view and angle, is a scope of its own
with its own false-positive denominator and its own strength weights. No strength is ever predicted or compared: the
A8 strength weighs the found *references* only, and measured brightness only sorts detections and sites into groups.

.. code-block:: python

    t = load_tables(s)
    ev = match_list(s, t, table, 2.0, pool)
    r = Ranked.build(s, t, ev, scopes(t)["Z"])
    r.at_budget(np.ones((1, t.ctx.n_families)), 50.0)["strength"]
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.rotated.arrays import load_part
from bragg_spotiflow.rotated.positions import STATUS
from bragg_spotiflow.rotated.settings import KINDS, Study
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round5.curves import FP_GROUPS, Curves
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.scoring import SplitTables
from bragg_spotiflow.round7 import scoring as S7
from bragg_spotiflow.round7.arrays import Part

RATES = ("fp", "undefined_fp", *FP_GROUPS)                        # per frame; every other group is a share of sites
SITES = ("all", "weak", "strong_quarter", "quarter_2", "quarter_3", "strong_decile", "visible", "visible_weak",
         "below_cutoff_weak", "undefined_weak", "bright_ref")
MEASURED = ["I", "C", "valid_I", "valid_C", "lattice_px"]            # the columns that `measured` adds
_OPEN: dict[str, tuple[Part, Kernels]] = {}


# ---------------------------------------------------------------------------------------------------------------------
# References and detections
# ---------------------------------------------------------------------------------------------------------------------


def load_tables(s: Study) -> SplitTables:
    """The frozen reference tables of the scored frames, with all four strength quarters.

    .. code-block:: python

        load_tables(s).ctx.refs[["weak", "quarter_2", "I_G"]].head()
    """
    folder = s.layout.references
    frames, refs, unresolved = (pd.read_parquet(folder / f"primary_{k}.parquet") for k in ("frames", "sites",
                                                                                          "unresolved"))
    p = refs["percentile"].to_numpy()
    refs = refs.assign(quarter_2=(p > 0.25) & (p <= 0.5), quarter_3=(p > 0.5) & (p <= 0.75))
    ctx = SC4.Context("primary", Labels("primary", frames, refs, unresolved, None), frames, refs,
                      pd.read_parquet(s.layout.pairs / "primary.parquet"), int(frames["family"].max()) + 1)
    return SplitTables(ctx, frames["alpha_mrad"].to_numpy(np.float64), None)


def scopes(t: SplitTables) -> dict[str, np.ndarray]:
    """Frame masks of each view, and of each view and angle: ``Z``, ``F``, ``Z_1`` to ``F_4``.

    .. code-block:: python

        list(scopes(t))        # ['Z', 'Z_1', 'Z_2', 'Z_4', 'F', 'F_1', 'F_2', 'F_4']
    """
    return {k: v for k, v in S7.scopes(t).items() if k != "pooled"}


def _measure_chunk(job: tuple[Study, list[tuple[int, int, np.ndarray, np.ndarray]]]) -> list[dict[str, np.ndarray]]:
    s, items = job
    key = str(s.layout.root)
    if key not in _OPEN:
        _OPEN[key] = load_part(s, "primary", tables=False), Kernels.load(s.layout.measure / "kernels.npz")
    part, kernels = _OPEN[key]
    return [kernels.at(part.window(i), a, rows, cols) for i, a, rows, cols in items]


def measured(s: Study, t: SplitTables, table: pd.DataFrame, pool: Executor | None) -> pd.DataFrame:
    """The list with the measured intensity ``I`` and contrast ``C`` at the integer anchor of every detection.

    .. code-block:: python

        measured(s, t, table, pool)[["I", "C", "valid_I", "valid_C"]]
    """
    n = len(t.ctx.frames)
    bounds = np.searchsorted(table["frame"].to_numpy(), np.arange(n + 1))
    rows, cols = (table[f"anchor_{k}"].to_numpy(np.int64) for k in ("row", "col"))
    items = [(i, int(t.alphas[i]), rows[a:b], cols[a:b]) for i, (a, b) in enumerate(itertools.pairwise(bounds))]
    jobs = [(s, items[k:k + 50]) for k in range(0, n, 50)]
    parts = [r for chunk in (pool.map if pool else map)(_measure_chunk, jobs) for r in chunk]
    value = {k: np.concatenate([p[k] for p in parts]) for k in ("I", "C", "valid_I", "valid_C")}
    return table.assign(I=value["I"].astype(np.float32), C=value["C"].astype(np.float32),
                        valid_I=value["valid_I"].astype(bool), valid_C=value["valid_C"].astype(bool),
                        lattice_px=np.float32(np.nan))


def recipe_table(maxima: pd.DataFrame, score: str, radius: int) -> pd.DataFrame:
    """FCU-Net maxima ranked by one of their scores and suppressed once at 2 or 3 px, in the form of all other lists.

    .. code-block:: python

        recipe_table(maxima, "height", 3)["suppressor_2"]        # holds the suppressor at 3 px
    """
    return maxima.assign(score=maxima[score].to_numpy(np.float64), suppressor_2=maxima[f"suppressor_{radius:g}"])


def match_list(s: Study, t: SplitTables, table: pd.DataFrame, radius: float, pool: Executor | None = None
               ) -> pd.DataFrame:
    """Ranked outcome of every surviving detection. Unresolved sites absorb within 2 px, whatever ``radius`` is.

    .. code-block:: python

        match_list(s, t, table, 1.0)["status"].value_counts()
    """
    ev = S7.match_fit(s, t, table, radius, pool)
    S7.check_events(t, ev)
    return ev


# ---------------------------------------------------------------------------------------------------------------------
# Curves with strength
# ---------------------------------------------------------------------------------------------------------------------


def strength_weights(t: SplitTables, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weight of every reference in the strength recall of the frames in ``use``, and the eligible families.

    A frame's weights add up to one over its family's number of frames with positive strength; so frames count equally
    within a family and families count equally. A frame without strength has no weight.

    .. code-block:: python

        weight, eligible = strength_weights(t, scopes(t)["Z_4"])
    """
    refs, family = t.ctx.refs, t.ctx.frames["family"].to_numpy()
    frame, strength = refs["frame"].to_numpy(), refs["I_G"].to_numpy(np.float64)
    if not np.isfinite(strength).all() or (strength < 0).any():
        raise ValueError("reference strengths must be finite and not negative")
    total = np.bincount(frame, weights=strength, minlength=len(family)) * use
    positive = total > 0
    count = np.bincount(family[positive], minlength=t.ctx.n_families)
    scale = np.zeros(len(family))
    scale[positive] = 1.0 / (total[positive] * count[family[positive]])
    return strength * scale[frame], (count > 0).astype(np.int64)


@dataclass
class Ranked:
    """The curves of one list in one scope together with its strength recall.

    ``gain[f]`` accumulates the strength weights of the true positives of family ``f`` in rank order, from zero.

    .. code-block:: python

        r.at_cutoff(m, 0.3)["f1"], r.areas(m)[1]
    """

    c: Curves
    gain: list[np.ndarray]
    eligible: np.ndarray

    @classmethod
    def build(cls, s: Study, t: SplitTables, ev: pd.DataFrame, use: np.ndarray, radius: float = 2.0,
              strata: bool = False) -> Ranked:
        """Curves of the frames in ``use``; ``strata`` adds thickness, crowding and crystal system.

        .. code-block:: python

            Ranked.build(s, t, ev, scopes(t)["F"]).c.names()
        """
        refs = t.ctx.refs
        groups = {k: refs[k].to_numpy(bool) for k in SITES if k not in ("all", "weak")} | (
            S7.strata(t) if strata else {})
        c = S7.kind_curves(s, t, ev, use, radius, groups)
        weight, eligible = strength_weights(t, use)
        status, frame = ev["status"].to_numpy(), ev["frame"].to_numpy()
        keep = np.flatnonzero((status != IGNORED) & use[frame])
        keep = keep[np.argsort(-ev["logit"].to_numpy(np.float64)[keep], kind="stable")]      # the order of the curves
        ref = ev["ref"].to_numpy()[keep]
        return cls(c, [np.r_[0.0, np.cumsum(weight[ref[ranks]])] for ranks in c.tp], eligible)

    def _strength(self, m: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Strength recall after ``k`` score blocks."""
        ends = np.r_[0, self.c.ends][k]
        found = sum(m[:, f] * g[np.searchsorted(self.c.tp[f], ends)] for f, g in enumerate(self.gain))
        mass = m @ self.eligible
        return np.divide(found, mass, out=np.full(len(m), np.nan), where=mass > 0)

    def at_budget(self, m: np.ndarray, budget: float, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Every group, strength recall and precision at ``budget`` counted false positives per frame.

        .. code-block:: python

            r.at_budget(m, 25.0)["precision"]
        """
        m = np.atleast_2d(np.asarray(m)).astype(np.int64)
        names = [n for n in (names or self.c.names()) if n != "fp"]
        p = self.c.at_budget(m, budget, list(dict.fromkeys(["all", *names])))
        gap = p["x_high"] - p["x_low"]
        share = np.where((p["k_high"] > p["k_low"]) & (gap > 0), (budget - p["x_low"]) / np.where(gap > 0, gap, 1), 0)
        low, high = (self._strength(m, p[f"k_{side}"]) for side in ("low", "high"))
        found, errors = p["all"] * (m @ self.c.totals["all"]), budget * (m @ self.c.frames)
        return {k: p[k] for k in names} | {
            "strength": np.where(p["supported"], low + share * (high - low), np.nan),
            "precision": np.divide(found, found + errors, out=np.full(len(m), np.nan),
                                   where=np.isfinite(found) & (errors > 0)),
            "fp": np.where(p["supported"], float(budget), np.nan)}

    def at_recall(self, m: np.ndarray, target: float, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """Every group where the recall of all sites equals ``target``; NaN where it is never reached.

        .. code-block:: python

            r.at_recall(m, 0.41, ["fp", "bright_fp"])["bright_fp"]
        """
        m = np.atleast_2d(np.asarray(m)).astype(np.int64)
        names = [n for n in (names or self.c.names()) if n != "all"]
        p = self.c.at_recall(m, target, names)
        return {k: p[k] for k in names}

    def at_cutoff(self, m: np.ndarray, cutoff: float) -> dict[str, np.ndarray]:
        """Every group, precision, F1 and strength recall of the real list ``score >= cutoff``.

        .. code-block:: python

            r.at_cutoff(m, 0.3)["fp"]        # false positives per frame
        """
        m = np.atleast_2d(np.asarray(m)).astype(np.int64)
        out, sites = self.c.at_threshold(m, cutoff), m @ self.c.totals["all"]
        k = int(np.searchsorted(-self.c.scores, -float(cutoff), side="right"))
        tp, fp = out["all"] * sites, out["fp"] * (m @ self.c.frames)
        both = tp + fp + sites                                   # 2 TP + FP + FN
        return out | {"f1": np.divide(2 * tp, both, out=np.full(len(m), np.nan), where=both > 0),
                      "strength": self._strength(m, np.full(len(m), k))}

    def areas(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Count AP and IR-AP: over complete score blocks, precision times the step of count or strength recall.

        .. code-block:: python

            ap, irap = r.areas(np.ones((1, 37)))
        """
        c, m = self.c, np.atleast_2d(np.asarray(m, np.float64))
        every = np.sort(np.concatenate(c.tp))
        # Recall changes only at blocks that hold a true positive.
        ends = c.ends[np.diff(np.searchsorted(every, c.ends), prepend=0) > 0]
        out, last = np.zeros((2, len(m))), np.zeros((2, len(m)))
        step = max(1, int(4e7 // (len(c.frames) * len(m))))
        for a in range(0, len(ends), step):
            part = ends[a:a + step]
            at = [np.searchsorted(r, part) for r in c.tp]
            seen = m @ np.stack([np.searchsorted(r, part) for r in c.seen]).astype(np.float64)
            counts = m @ np.stack(at).astype(np.float64), m @ np.stack([g[i] for g, i in zip(self.gain, at,
                                                                                         strict=True)])
            precision = np.divide(counts[0], seen, out=np.zeros_like(seen), where=seen > 0)
            for i, x in enumerate(counts):
                out[i] += (np.diff(x, axis=1, prepend=last[i][:, None]) * precision).sum(axis=1)
                last[i] = x[:, -1]
        totals = m @ c.totals["all"], m @ self.eligible
        return tuple(np.divide(x, n, out=np.full(len(m), np.nan), where=n > 0) for x, n in zip(out, totals,
                                                                                               strict=True))

    def real_cutoff(self, budget: float) -> dict[str, float]:
        """The real list with the best recall of all sites at no more than ``budget`` false positives per frame.

        Of equal recalls the one with fewer false positives counts, then the higher score. ``inf`` is the empty list.

        .. code-block:: python

            r.real_cutoff(50.0)["cutoff"]
        """
        c = self.c
        fp, tp = (np.r_[0, np.searchsorted(np.sort(np.concatenate(x)), c.ends)] for x in (c.fp, c.tp))
        allowed = np.flatnonzero(fp <= budget * c.frames.sum())
        # Both counts only grow along the list, so the first list with the best allowed recall is the one.
        k = int(np.flatnonzero(tp == tp[allowed[-1]])[0])
        return {"cutoff": float(c.scores[k - 1]) if k else math.inf, "fp_per_frame": float(fp[k] / c.frames.sum()),
                "recall": float(tp[k] / max(c.totals["all"].sum(), 1))}


# ---------------------------------------------------------------------------------------------------------------------
# Rows of the published tables
# ---------------------------------------------------------------------------------------------------------------------


def ranked_rows(r: Ranked, marks: Sequence[float], target: float | None, rules: Mapping[str, Any],
                names: Sequence[str] | None = None, **labels: Any) -> list[dict[str, Any]]:
    """Value and support of every group at matched rates and at the common recall, and both areas.

    With ``names`` only these groups at the matched rates, as for the stricter matching radii.

    ``sparse`` marks a group with too few sites or families for a statement, by the limits of Round 7.

    .. code-block:: python

        ranked_rows(r, [10, 25, 50], 0.41, s.r7["evaluation"], system="ordinary", seed=0, scope="Z")
    """
    one, rows, c = np.ones((1, len(r.c.frames)), np.int64), [], r.c
    limit_sites, limit_families = int(rules["family_support_sites"]), int(rules["family_support_families"])

    def add(point: str, values: Mapping[str, np.ndarray]) -> None:
        for name, v in values.items():
            owner = "all" if name in ("precision", "strength", "ap", "irap") else name
            total = c.totals[owner]
            families = int((total > 0).sum()) if name != "strength" else int(r.eligible.sum())
            enough = name in RATES or int((total >= limit_sites).sum()) >= limit_families
            rows.append({**labels, "point": point, "group": name, "value": float(v[0]), "total": int(total.sum()),
                         "families": families, "supported": bool(np.isfinite(v[0])), "sparse": not enough})

    for mark in marks:
        values = r.at_budget(one, float(mark), names)
        add(f"{mark:g}", values if names is None else {k: values[k] for k in names})
    if names is not None:
        return rows
    if target is not None:
        add("recall", r.at_recall(one, target))
    add("list", dict(zip(("ap", "irap"), r.areas(one), strict=True)))
    return rows


def count_rows(t: SplitTables, ev: pd.DataFrame, r: Ranked, use: np.ndarray, cutoff: float, band: Sequence[float],
               **labels: Any) -> dict[str, Any]:
    """Integer counts and rates of the real list ``score >= cutoff`` on the frames in ``use``.

    .. code-block:: python

        count_rows(t, ev, r, scopes(t)["Z"], 0.3, (45, 55), system="ordinary")["fp_per_frame"]
    """
    own = ev[(ev["logit"].to_numpy(np.float64) >= cutoff) & use[ev["frame"].to_numpy()]]
    status, refs = own["status"].to_numpy(), t.ctx.refs
    found = np.zeros(len(refs), bool)
    found[own["ref"].to_numpy()[status == TP]] = True
    here, n = use[refs["frame"].to_numpy()], int(use.sum())
    tp, fp, ignored = (int((status == k).sum()) for k in (TP, FP, IGNORED))
    sites = int(here.sum())
    rate = fp / n if n else math.nan
    out = {**labels, "cutoff": float(cutoff), "frames": n, "sites": sites, "detections": len(own), "tp": tp, "fp": fp,
           "fn": sites - tp, "ignored": ignored, "duplicates": int(own["duplicate"].to_numpy(bool).sum()),
           "precision": tp / (tp + fp) if tp + fp else math.nan, "recall": tp / sites if sites else math.nan,
           "f1": 2 * tp / (tp + fp + sites) if tp + fp + sites else math.nan,
           "strength": float(r.at_cutoff(np.ones((1, len(r.c.frames))), cutoff)["strength"][0])}
    out |= {f"{k}_per_frame": out[k] / n if n else math.nan for k in ("tp", "fp", "fn", "ignored", "duplicates")}
    out |= {"rate_in_band": bool(band[0] <= rate <= band[1])}
    for flag, name in (("bright", "bright_fp"), ("brightest", "brightest_fp"), ("bright_C", "bright_C_fp")):
        out[f"{name}_per_frame"] = int((own[flag].to_numpy(bool) & (status == FP)).sum()) / n if n else math.nan
    out["undefined_fp"] = int((~own["valid_I"].to_numpy(bool) & (status == FP)).sum())
    for name in SITES[1:]:
        member = here & refs[name].to_numpy(bool)
        out |= {f"{name}_eligible": int(member.sum()), f"{name}_found": int((member & found).sum())}
    return out


def error_rows(distance: np.ndarray, use: np.ndarray, **labels: Any) -> dict[str, Any]:
    """Center error of the matched sites in ``use``: mean, root mean square, median and 90th percentile in pixels.

    .. code-block:: python

        error_rows(sites["distance"].to_numpy(), mask, system="ordinary")["mae_px"]
    """
    d = distance[use & np.isfinite(distance)]
    empty = {"mae_px": math.nan, "rmse_px": math.nan, "median_px": math.nan, "p90_px": math.nan}
    return {**labels, "matched": len(d), **(empty if not len(d) else {
        "mae_px": float(d.mean()), "rmse_px": float(np.sqrt((d**2).mean())), "median_px": float(np.median(d)),
        "p90_px": float(np.quantile(d, 0.9))})}


def site_table(t: SplitTables, ev: pd.DataFrame, cutoffs: Mapping[str, float], radius: float = 2.0) -> pd.DataFrame:
    """For every reference: matched at the cutoff of its view, its center error, and any candidate within ``radius``.

    ``candidate`` looks at the whole list before thresholding, so it separates a missing candidate from a low rank.

    .. code-block:: python

        site_table(t, ev, {"Z": 0.3, "F": 0.2})[["found", "distance", "candidate"]].mean()
    """
    refs, kind = t.ctx.refs, t.ctx.frames["kind"].to_numpy()
    limit = np.array([cutoffs[k] for k in kind])[ev["frame"].to_numpy()]
    hit = (ev["status"].to_numpy() == TP) & (ev["logit"].to_numpy(np.float64) >= limit)
    distance = np.full(len(refs), np.nan)
    distance[ev["ref"].to_numpy()[hit]] = ev["dist"].to_numpy()[hit]
    candidate = np.zeros(len(refs), bool)
    points, sites = (x[["row", "col"]].to_numpy(np.float64) for x in (ev, refs))
    lists = ev.groupby("frame", sort=False).indices
    for frame, own in refs.groupby("frame", sort=False).indices.items():
        if frame in lists:
            candidate[own] = cKDTree(points[lists[frame]]).query(sites[own])[0] <= radius
    return pd.DataFrame({"found": np.isfinite(distance), "distance": distance, "candidate": candidate})


# ---------------------------------------------------------------------------------------------------------------------
# What the flow changes
# ---------------------------------------------------------------------------------------------------------------------


def pair_found(t: SplitTables, distance: np.ndarray, radius: float) -> np.ndarray:
    """Close pairs of which both sites were found within the smaller of ``radius`` and half their separation.

    ``distance`` is the center error of every reference, NaN where it was not found.

    .. code-block:: python

        pair_found(t, sites["distance"].to_numpy(), 2.0).mean()
    """
    p = t.ctx.pairs
    reach = np.minimum(radius, p["separation_px"].to_numpy() / 2)
    d = np.where(np.isfinite(distance), distance, np.inf)
    return (d[p["a"].to_numpy()] <= reach) & (d[p["b"].to_numpy()] <= reach)


def flow_rows(t: SplitTables, raw: pd.DataFrame, refined: pd.DataFrame, cutoffs: Mapping[str, float], radius: float,
              pair_px: Sequence[float], **labels: Any) -> list[dict[str, Any]]:
    """Before and after the flow at the same real cutoffs, for every view and view and angle.

    ``gained``, ``lost`` and ``retained`` count sites. A retained site can be found by the same or by another
    candidate; ``switched`` counts candidates that moved to another site. Changes of the center error cover only sites
    that the same candidate finds before and after, so lost sites cannot look like better positions: their number and
    the number of eligible sites stand beside them. Fallbacks are candidates of the list that kept the raw position.

    Raises
    ------
    RuntimeError
        If the two lists do not hold the same candidates with the same scores.

    .. code-block:: python

        flow_rows(t, raw_events, refined_events, {"Z": 0.3, "F": 0.2}, 1.0, (2.5, 4.0), system="ordinary")[0]["gained"]
    """
    kind, refs, p = t.ctx.frames["kind"].to_numpy(), t.ctx.refs, t.ctx.pairs
    limit = np.array([cutoffs[k] for k in kind])
    lists = []
    for ev in (raw, refined):
        own = ev[ev["logit"].to_numpy(np.float64) >= limit[ev["frame"].to_numpy()]]
        lists.append(own.sort_values(["frame", "site"], kind="stable"))
    before, after = lists
    if any(not np.array_equal(before[k].to_numpy(), after[k].to_numpy()) for k in ("frame", "site", "logit")):
        raise RuntimeError("the raw and the refined list hold different candidates")
    frame, status = after["frame"].to_numpy(), after["refinement"].to_numpy()
    site, error, by = [], [], []
    for own in lists:
        hit = own["status"].to_numpy() == TP
        site.append(np.where(hit, own["ref"].to_numpy(), -1))
        distance, candidate = np.full(len(refs), np.nan), np.full(len(refs), -1)
        distance[site[-1][hit]], candidate[site[-1][hit]] = own["dist"].to_numpy()[hit], np.flatnonzero(hit)
        error.append(distance)
        by.append(candidate)
    found, same = [np.isfinite(d) for d in error], (by[0] == by[1]) & (by[0] >= 0)
    change, pairs = error[1] - error[0], [pair_found(t, d, radius) for d in error]
    close = (p["separation_px"].to_numpy() >= pair_px[0]) & (p["separation_px"].to_numpy() < pair_px[1])
    switched, rows = (site[0] >= 0) & (site[1] >= 0) & (site[0] != site[1]), []
    for scope, use in scopes(t).items():
        here, own, near = use[refs["frame"].to_numpy()], use[frame], use[p["frame"].to_numpy()] & close
        kept, moved = here & found[0] & found[1], change[here & same]
        row = {**labels, "scope": scope, "radius_px": float(radius), "eligible": int(here.sum()),
               "found_raw": int((here & found[0]).sum()), "found_refined": int((here & found[1]).sum()),
               "gained": int((here & ~found[0] & found[1]).sum()), "lost": int((here & found[0] & ~found[1]).sum()),
               "retained": int(kept.sum()), "retained_same_candidate": int((kept & same).sum()),
               "candidates": int(own.sum()), "switched": int((own & switched).sum()),
               **{f"fallback_{name}": int((own & (status == k)).sum()) for k, name in STATUS.items() if k},
               "pairs": int(near.sum()), "pairs_raw": int((near & pairs[0]).sum()),
               "pairs_refined": int((near & pairs[1]).sum()),
               "pairs_gained": int((near & ~pairs[0] & pairs[1]).sum()),
               "pairs_lost": int((near & pairs[0] & ~pairs[1]).sum()), "same_matches": len(moved)}
        shown = {"raw_mae_px": error[0][here & same], "refined_mae_px": error[1][here & same], "mean_change_px": moved,
                 "nearer_fraction": moved < 0}
        row |= {k: float(np.mean(v)) if len(moved) else math.nan for k, v in shown.items()}
        row |= {f"{k}_change_px": float(np.quantile(moved, q)) if len(moved) else math.nan
                for k, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))}
        rows.append(row)
    return rows


__all__ = ["KINDS", "RATES", "SITES", "Ranked", "count_rows", "error_rows", "flow_rows", "load_tables", "match_list",
           "measured", "pair_found", "ranked_rows", "recipe_table", "scopes", "site_table", "strength_weights"]
