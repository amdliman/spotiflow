"""Scoring of one system on one split: Round 5's matching and curves with the site and pair groups of Round 6.

Matching, ties, budgets and pair credit are Round 5's. Added here are groups of sites and pairs (angle, thickness,
density, strength quarter, nearest neighbor, overlap) read at the *pooled* operating point, the stage at which close
pairs are lost, and the localization before and after the flow refinement.

.. code-block:: python

    t = context(s, "validation")
    ev = events(s, t, "MS16", 0)
    c = grid_curves(s, t, ev)
    c.at_budget(np.ones((1, t.ctx.n_families)), 50)["pair_primary"]
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.config import write_json
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.diagnosis import two_raw_maxima
from bragg_spotiflow.round3.scoring import frame_bounds, matched_references, pair_outcomes
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round4.froc import FP, IGNORED, TP, _per_family
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.curves import Curves
from bragg_spotiflow.round6.predict import load_proposals
from bragg_spotiflow.round6.settings import Settings, fit_name

PAIR_STAGES = ("recovered", "no_raw_maximum", "suppressed", "refined_away", "not_associated", "ranked_too_low")
LOCALIZATION = ("mean_px", "median_px", "rmse_px", "p90_px", "p95_px")


def proposals_path(s: Settings, system: str, seed: int, split: str) -> Path:
    """Proposal table of a fit on a split."""
    return s.layout.proposals / f"{fit_name(system, seed)}_{split}.parquet"


def result_folder(s: Settings, system: str, seed: int, split: str) -> Path:
    """Scoring results of a fit on a split."""
    return s.layout.evaluation / split / fit_name(system, seed)


def disk_diameter_px(alpha: np.ndarray) -> np.ndarray:
    """Nominal diameter of a diffraction disk, ``2 alpha / (lambda dq)``, in detector pixels.

    .. code-block:: python

        disk_diameter_px(np.array([1, 2, 4]))       # [5.08, 10.16, 20.32]
    """
    alpha = np.asarray(alpha, np.float64)
    known = {a: 2.0 * disk_radius_px(a) for a in np.unique(alpha)}
    return np.array([known[a] for a in alpha], np.float64)


def neighbor_pairs(refs: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    """Every site with its nearest neighbor, each unordered pair once, at any separation.

    .. code-block:: python

        neighbor_pairs(refs, n)["separation_px"].median()
    """
    rc = refs[["row", "col"]].to_numpy(np.float64)
    parts = []
    for f, (a, b) in enumerate(frame_bounds(refs["frame"].to_numpy(), n_frames)):
        if b - a > 1:
            near = cKDTree(rc[a:b]).query(rc[a:b], k=2)[1]
            # With coincident sites the first neighbor may be the site itself or its twin.
            own = np.arange(b - a)
            other = np.where(near[:, 0] == own, near[:, 1], near[:, 0])
            both = np.unique(np.sort(np.column_stack([own, other]), axis=1), axis=0) + a
            parts.append(np.column_stack([np.full(len(both), f), both]))
    rows = np.vstack(parts) if parts else np.empty((0, 3), np.int64)
    d = np.hypot(*(rc[rows[:, 1]] - rc[rows[:, 2]]).T) if len(rows) else np.empty(0)
    return pd.DataFrame({"frame": rows[:, 0], "a": rows[:, 1], "b": rows[:, 2], "separation_px": d})


def bins(values: np.ndarray, edges: Sequence[float], unit: str = "") -> tuple[np.ndarray, list[str]]:
    """Index and names of half-open bins ``[a, b)``, the last one open upwards.

    .. code-block:: python

        bins(np.array([2.0, 12.0]), [0, 2, 3, 5, 10])[1]      # ['<2', '[2,3)', '[3,5)', '[5,10)', '>=10']
    """
    names = [f"<{edges[1]:g}{unit}", *(f"[{a:g},{b:g}){unit}" for a, b in itertools.pairwise(edges[1:])),
             f">={edges[-1]:g}{unit}"]
    return np.clip(np.searchsorted(np.asarray(edges, np.float64), values, side="right") - 1, 0, None), names


# ---------------------------------------------------------------------------------------------------------------------
# References and groups
# ---------------------------------------------------------------------------------------------------------------------


def density_level(counts: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """``low``, ``middle`` or ``high`` density by the frozen edges in accepted sites per frame.

    .. code-block:: python

        density_level(np.array([100, 500, 900]), [0, 425, 710])        # ['low', 'middle', 'high']
    """
    names = np.array(["low", "middle", "high"], object)
    return names[np.searchsorted(np.asarray(edges, np.float64), counts, side="right") - 1]


def context(s: Settings, split: str, pool: Executor | None = None, positions: np.ndarray | None = None
            ) -> SC.SplitTables:
    """The Round 5 tables of a split with the density and thickness of every frame.

    .. code-block:: python

        context(s, "validation").ctx.frames["density"].value_counts()
    """
    t = SC.split_context(s, split, positions, pool)
    frames, e = t.ctx.frames, s.r5["evaluation"]
    counts = np.bincount(t.ctx.refs["frame"].to_numpy(), minlength=len(frames))
    t.ctx.frames = frames.assign(
        accepted_sites=counts, density=density_level(counts, e["density_edges"]),
        thickness_band=SC4.thickness_band(frames["thickness_A"].to_numpy(), e["thickness_bands_A"]))
    return t


def site_groups(s: Settings, t: SC.SplitTables) -> dict[str, np.ndarray]:
    """Boolean masks of the reference sites of every stratum, ``division=level``.

    Strength quarters rank the sites within their frame (``Q1`` strongest, ``Q4`` = weak). A site is ``isolated`` if
    it is the only accepted one of its frame.

    .. code-block:: python

        site_groups(s, t)["neighbor=<2"].sum()
    """
    refs, frames, e = t.ctx.refs, t.ctx.frames, s.r5["evaluation"]
    frame = refs["frame"].to_numpy()
    weak, near = refs["weak"].to_numpy(bool), refs["separation_px"].to_numpy(np.float64)
    out: dict[str, np.ndarray] = {}
    for name, values in (("angle", t.alphas.astype(int)), ("thickness", frames["thickness_band"].to_numpy()),
                         ("density", frames["density"].to_numpy())):
        for level in pd.unique(pd.Series(values).sort_values()):
            out[f"{name}={level}"] = mask = (values == level)[frame]
            out[f"weak_{name}={level}"] = mask & weak
    percentile = refs["percentile"].to_numpy()
    quarter = np.clip(np.ceil(percentile * 4), 1, 4).astype(int)
    out |= {f"strength=Q{q}": quarter == q for q in range(1, 5)}
    index, names = bins(near, e["neighbor_edges_px"])
    alone = ~np.isfinite(near)
    out |= {f"neighbor={n}": (index == k) & ~alone for k, n in enumerate(names)} | {"neighbor=isolated": alone}
    ratio = near / disk_diameter_px(t.alphas)[frame]
    index, names = bins(ratio, e["overlap_edges"])
    out |= {f"site_overlap={n}": (index == k) & ~alone for k, n in enumerate(names)}
    return out


def pair_groups(s: Settings, t: SC.SplitTables, pairs: pd.DataFrame, prefix: str, primary: bool
                ) -> dict[str, np.ndarray]:
    """Boolean masks of pairs by angle, thickness, density, weak members and separation over disk diameter.

    ``primary`` restricts all groups to the primary separations, except those by overlap (``close_overlap=...``).

    .. code-block:: python

        pair_groups(s, t, t.ctx.pairs, "primary", True)["primary_angle=4"]
    """
    refs, frames, e = t.ctx.refs, t.ctx.frames, s.r5["evaluation"]
    frame, d = pairs["frame"].to_numpy(), pairs["separation_px"].to_numpy()
    low, high = e["pair_primary_px"]
    use = (d >= low) & (d < high) if primary else np.ones(len(d), bool)
    out: dict[str, np.ndarray] = {}
    if primary:
        weak = refs["weak"].to_numpy(bool)
        members = weak[pairs["a"].to_numpy()].astype(int) + weak[pairs["b"].to_numpy()]
        out |= {f"{prefix}_weak_members={k}": use & (members == k) for k in range(3)}
        for name, values in (("angle", t.alphas.astype(int)), ("thickness", frames["thickness_band"].to_numpy()),
                             ("density", frames["density"].to_numpy())):
            out |= {f"{prefix}_{name}={v}": use & (values == v)[frame]
                    for v in pd.unique(pd.Series(values).sort_values())}
    index, names = bins(d / disk_diameter_px(t.alphas)[frame], e["overlap_edges"])
    # Every pair up to 5 px counts here, so these groups are not named primary.
    return out | {f"{'close' if primary else prefix}_overlap={n}": index == k for k, n in enumerate(names)}


def events(s: Settings, t: SC.SplitTables, table: pd.DataFrame, radius: float | None = None,
           pool: Executor | None = None) -> pd.DataFrame:
    """Matched and ranked events of a proposal table with the measured classes of every detection.

    .. code-block:: python

        events(s, t, load_proposals(proposals_path(s, "MS4", 0, "validation")))
    """
    return SC.event_table(s, t, table, radius, pool)


def grid_curves(s: Settings, t: SC.SplitTables, ev: pd.DataFrame, near: pd.DataFrame | None = None) -> Curves:
    """Pooled curves of a split with every group of this module added to those of Round 5.

    ``near`` is the table of :func:`neighbor_pairs`; its pairs are grouped by overlap as ``nearest_overlap=...``.

    .. code-block:: python

        grid_curves(s, t, ev).names()
    """
    c = SC.curves_of(s, t, ev)
    refs, frames, n = t.ctx.refs, t.ctx.frames, t.ctx.n_families
    family = frames["family"].to_numpy()
    status = ev["status"].to_numpy()
    keep = np.flatnonzero(status != IGNORED)
    keep = keep[np.argsort(-ev["logit"].to_numpy(np.float64)[keep], kind="stable")]     # the order of Curves.build
    status = status[keep]
    owner = family[ev["frame"].to_numpy()[keep]]
    hit = np.flatnonzero(status == TP)
    ref = ev["ref"].to_numpy()[keep][hit]
    ref_family = family[refs["frame"].to_numpy()]
    for name, mask in site_groups(s, t).items():
        c.groups[name] = _per_family(hit[mask[ref]], owner, n)
        c.totals[name] = np.bincount(ref_family[mask], minlength=n)
    unsupported = (status == FP) & ~ev["valid_I"].to_numpy(bool)[keep]
    c.groups["unsupported_fp"], c.totals["unsupported_fp"] = _per_family(np.flatnonzero(unsupported), owner,
                                                                          n), c.frames
    found, distance = np.full(len(refs), len(keep), np.int64), np.full(len(refs), np.inf)
    found[ref], distance[ref] = hit, ev["dist"].to_numpy()[keep][hit]
    near = neighbor_pairs(refs, len(frames)) if near is None else near
    for pairs, prefix, primary in ((t.ctx.pairs, "primary", True), (near, "nearest", False)):
        a, b, d = pairs["a"].to_numpy(), pairs["b"].to_numpy(), pairs["separation_px"].to_numpy()
        limit = np.minimum(float(s.r5["evaluation"]["match_radius_px"]), d / 2)
        both = (distance[a] <= limit) & (distance[b] <= limit)
        later = np.maximum(found[a], found[b])
        pair_family = family[pairs["frame"].to_numpy()]
        for name, mask in pair_groups(s, t, pairs, prefix, primary).items():
            chosen = np.flatnonzero(mask & both)
            order = chosen[np.lexsort((later[chosen], pair_family[chosen]))]
            cuts = np.searchsorted(pair_family[order], np.arange(n + 1))
            c.groups[name] = [later[order[i:j]] for i, j in itertools.pairwise(cuts)]
            c.totals[name] = np.bincount(pair_family[mask], minlength=n)
    return c


# ---------------------------------------------------------------------------------------------------------------------
# Stages of a pair and localization
# ---------------------------------------------------------------------------------------------------------------------


def _reachable(refs: np.ndarray, points: np.ndarray, pairs: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Whether both members of every pair have a point of their own within the pair's limit."""
    if not len(points) or not len(pairs):
        return np.zeros(len(pairs), bool)
    tree = cKDTree(points)
    # The two circles touch at most in one point because the limit is at most half the separation.
    da, ia = tree.query(refs[pairs[:, 0]])
    db, ib = tree.query(refs[pairs[:, 1]])
    return (da <= limit) & (db <= limit) & (ia != ib)


def pair_stages(s: Settings, t: SC.SplitTables, table: pd.DataFrame, ev: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Where every close pair is lost, one row per pair of ``t.ctx.pairs``.

    ``raw``: the raw maxima of the frame give both members one of their own within 2 px. ``survive``: the same with
    the maxima left by the suppression. ``refined``: both members have an own survivor whose *refined* position lies
    within ``min(2, d/2)``. ``associated``: the ranked one-to-one matching gives both members such a detection.
    ``ranked``: both of them score at least ``cutoff``. ``stage`` is the first condition that fails, or ``recovered``.

    .. code-block:: python

        pair_stages(s, t, table, ev, cutoff)["stage"].value_counts()
    """
    pairs, refs, n = t.ctx.pairs, t.ctx.refs, len(t.ctx.frames)
    match = float(s.r5["evaluation"]["match_radius_px"])
    kept = table[table["suppressor_2"].to_numpy() < 0]
    out = {"raw": two_raw_maxima(pairs, table, refs, n, match), "survive": two_raw_maxima(pairs, kept, refs, n, match)}
    limit = np.minimum(match, pairs["separation_px"].to_numpy() / 2)
    rc, refined = (v[["row", "col"]].to_numpy(np.float64) for v in (refs, kept))
    members, reach = pairs[["a", "b"]].to_numpy(np.int64), np.zeros(len(pairs), bool)
    for (a, b), (c, d) in zip(frame_bounds(pairs["frame"].to_numpy(), n), frame_bounds(kept["frame"].to_numpy(), n),
                              strict=True):
        reach[a:b] = _reachable(rc, refined[c:d], members[a:b], limit[a:b])
    out["refined"] = reach
    for name, low in (("associated", -np.inf), ("ranked", cutoff)):
        out[name] = pair_outcomes(pairs, matched_references(ev, len(refs), low), match)["both"].to_numpy()
    flags = np.column_stack([out[k] for k in ("raw", "survive", "refined", "associated", "ranked")])
    # A pair can be recovered although an earlier condition fails, e.g. if a neighbor claims the raw maximum.
    first = np.where(out["ranked"], 0, np.argmin(flags, axis=1) + 1)
    return pairs.assign(**out, stage=np.array(PAIR_STAGES, object)[first])


def stage_counts(s: Settings, t: SC.SplitTables, stages: pd.DataFrame) -> pd.DataFrame:
    """Pairs per separation bin and angle in every stage, with the counts of each single condition.

    .. code-block:: python

        stage_counts(s, t, stages).query("alpha == 4")
    """
    edges = s.r5["evaluation"]["pair_edges_px"]
    names = np.array([f"[{a:g},{b:g}{']' if b == edges[-1] else ')'}" for a, b in itertools.pairwise(edges)], object)
    conditions = ["raw", "survive", "refined", "associated", "ranked"]
    base = stages[conditions].astype(np.int64).assign(
        alpha=t.alphas[stages["frame"].to_numpy()].astype(int), separation_bin_px=names[stages["bin"].to_numpy()],
        pairs=1, **{f"stage_{k}": (stages["stage"] == k).astype(np.int64) for k in PAIR_STAGES})
    parts = base.groupby(["alpha", "separation_bin_px"], as_index=False).sum()
    low, high = s.r5["evaluation"]["pair_primary_px"]
    d = stages["separation_px"].to_numpy()
    primary = base[(d >= low) & (d < high)].drop(columns="separation_bin_px").groupby("alpha", as_index=False).sum()
    return pd.concat([parts, primary.assign(separation_bin_px="primary")], ignore_index=True)


def distance_summary(d: np.ndarray, within: Sequence[float]) -> dict[str, float | int | None]:
    """Mean, median, RMSE, 90th and 95th percentile and the fractions within some distances.

    .. code-block:: python

        distance_summary(np.array([0.2, 0.9]), [0.5, 1, 2])["within_0.5px"]       # 0.5
    """
    if not len(d):
        return {"matches": 0} | dict.fromkeys((*LOCALIZATION, *(f"within_{r:g}px" for r in within)))
    p50, p90, p95 = np.percentile(d, [50, 90, 95])
    return {"matches": len(d), "mean_px": float(d.mean()), "median_px": float(p50),
            "rmse_px": float(np.sqrt((d**2).mean())), "p90_px": float(p90), "p95_px": float(p95),
            **{f"within_{r:g}px": float((d <= r).mean()) for r in within}}


def site_distances(t: SC.SplitTables, ev: pd.DataFrame) -> pd.DataFrame:
    """Per matched site: distance after the flow refinement, distance of the anchor pixel before it, and the score.

    .. code-block:: python

        site_distances(t, ev)[["before", "after"]].mean()
    """
    hit = ev[ev["status"].to_numpy() == TP]
    ref = hit["ref"].to_numpy()
    rc = t.ctx.refs[["row", "col"]].to_numpy(np.float64)[ref]
    before = np.hypot(*(hit[["anchor_row", "anchor_col"]].to_numpy(np.float64) - rc).T)
    return pd.DataFrame({"ref": ref, "before": before, "after": hit["dist"].to_numpy(np.float64),
                         "logit": hit["logit"].to_numpy(np.float64), "alpha": t.alphas[hit["frame"].to_numpy()]
                         .astype(int)})


def localization(s: Settings, t: SC.SplitTables, ev: pd.DataFrame, cutoffs: Mapping[str, float]) -> pd.DataFrame:
    """Localization of all matches above each cutoff, before and after the flow refinement, pooled and per angle.

    .. code-block:: python

        localization(s, t, ev, {"50 FP/frame": -0.2})
    """
    d, within, rows = site_distances(t, ev), s.r5["evaluation"]["localization_px"], []
    for name, cutoff in cutoffs.items():
        for angle in ("all", *s.r5["angles"]):
            use = d[(d["logit"] >= cutoff) & ((d["alpha"] == angle) if angle != "all" else True)]
            rows += [{"threshold": name, "scope": str(angle), "position": when,
                      **distance_summary(use[when].to_numpy(), within)} for when in ("before", "after")]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# One system on one split
# ---------------------------------------------------------------------------------------------------------------------


def score_events(s: Settings, system: str, seed: int, t: SC.SplitTables, pool: Executor | None = None
                 ) -> dict[str, Any]:
    """Match a fit on a split; writes ``events.parquet`` and ``points.json`` (ranked points and frozen cutoffs).

    This is all that the lock needs from validation.

    .. code-block:: python

        score_events(s, "MS4", 0, context(s, "validation"))["scopes"]["all"]["budget"]["50"]["all"]
    """
    e, split = s.r5["evaluation"], t.ctx.split
    folder = result_folder(s, system, seed, split)
    folder.mkdir(parents=True, exist_ok=True)
    table = load_proposals(proposals_path(s, system, seed, split))
    ev = events(s, t, table, pool=pool)
    scopes = {}
    for angle in (None, *s.r5["angles"]):
        curves = SC.curves_of(s, t, ev, angle)
        scopes["all" if angle is None else str(angle)] = SC.scope_points(curves, e["fp_marks"])[0]
        if angle is None:
            cutoffs = curves.thresholds(e["transfer_marks"])
    record = {"system": system, "seed": int(seed), "split": split, "scopes": scopes, "cutoffs": cutoffs,
              "candidates": len(table), "events": len(ev), "frames": len(t.ctx.frames), "sites": len(t.ctx.refs),
              "status_counts": {k: int((ev["status"] == v).sum()) for k, v in (("tp", TP), ("fp", FP),
                                                                              ("ignored", IGNORED))}}
    # The lattice column only exists for the Round 5 reader.
    atomic_parquet(ev.drop(columns="lattice_px"), folder / "events.parquet")
    write_json(folder / "points.json", record)
    return record


SKIP = ("supported", "k_low", "k_high", "x_low", "x_high")


def draws(s: Settings, t: SC.SplitTables, ev: pd.DataFrame, c: Curves, target: float, cutoff: float
          ) -> dict[str, np.ndarray]:
    """The point estimate (row 0) and every family draw of all bootstrapped quantities of one fit.

    ``<group>@50`` at the ranked budget over all frames, ``<group>@50_<angle>`` with the budget counted on the frames
    of one angle, ``<group>@recall`` at the common recall, ``<group>@cut`` at the frozen validation cutoff, ``ap``.

    .. code-block:: python

        draws(s, t, ev, c, 0.35, -0.2)["pair_primary@50"][1:].std()
    """
    e, n = s.r5["evaluation"], t.ctx.n_families
    b = e["bootstrap"]
    m = np.vstack([np.ones((1, n)), bootstrap_multiplicity(n, int(b["draws"]), int(b["seed"]))]).astype(np.int64)
    budget = float(e["budget"])
    out = {f"{k}@50": v for k, v in c.at_budget(m, budget).items() if k not in SKIP} | {"ap": c.ap(m)}
    main = [k for k in c.names() if "=" not in k or k.startswith("site_overlap")]
    out |= {f"{k}@recall": v for k, v in c.at_recall(m, target, main).items() if k not in SKIP}
    out |= {f"{k}@cut": v for k, v in c.at_threshold(m, cutoff, main).items()}
    for angle in s.r5["angles"]:
        own = SC.curves_of(s, t, ev, angle)
        out |= {f"{k}@50_{angle}": v for k, v in own.at_budget(m, budget).items() if k not in SKIP}
        out[f"ap_{angle}"] = own.ap(m)
    return out


def group_table(c: Curves, marks: Sequence[float], cutoff: float, target: float) -> pd.DataFrame:
    """Value, denominator and support of every group at every FP mark, the frozen cutoff and the common recall.

    .. code-block:: python

        group_table(c, [50], -0.2, 0.35).query("group == 'pair_primary'")
    """
    one = np.ones((1, len(c.frames)), np.int64)
    rows = []

    def add(kind: str, mark: float, values: Mapping[str, np.ndarray], supported: bool) -> None:
        for name in c.names():
            if name in values:
                total = int(c.totals[name].sum())
                value = float(values[name][0])
                rows.append({"threshold_type": kind, "mark": float(mark), "group": name, "value": value,
                             "denominator": total, "denominator_unit": "frames" if name.endswith("fp") else
                             "pairs" if name.startswith(("pair_", "primary_", "close_", "nearest_")) else "sites",
                             "count": value * total if np.isfinite(value) else np.nan, "supported": supported})

    for mark in marks:
        v = c.at_budget(one, float(mark))
        add("equal_fp_per_frame", mark, v | {"fp": np.array([float(mark)])}, bool(v["supported"][0]))
    add("frozen_validation_cutoff", cutoff, c.at_threshold(one, cutoff), True)
    v = c.at_recall(one, target)
    add("common_recall", target, v | {"all": np.array([target])}, bool(v["supported"][0]))
    return pd.DataFrame(rows)


def score_details(s: Settings, system: str, seed: int, t: SC.SplitTables, cutoffs: Mapping[str, float], target: float
                  ) -> dict[str, Any]:
    """Everything else about a scored fit, from its saved events; nothing is selected here.

    Files beside the events: ``summary.json``, ``groups.csv``, ``pair_stages.csv``, ``pairs.parquet``,
    ``site_stages.csv``, ``localization.csv``, ``brightness.csv``, ``strata.csv``, ``curve.csv``, ``frames.csv``,
    ``families.csv``, ``distances.parquet`` and ``draws.npz``.

    .. code-block:: python

        score_details(s, "MS4", 0, t, {"50": -0.2}, 0.35)["frozen"]["50"]["precision"]
    """
    e, folder = s.r5["evaluation"], result_folder(s, system, seed, t.ctx.split)
    main, budget = f"{e['budget']:g}", float(e["budget"])
    table = load_proposals(proposals_path(s, system, seed, t.ctx.split))
    ev = pd.read_parquet(folder / "events.parquet")
    c = grid_curves(s, t, ev)
    one = np.ones((1, t.ctx.n_families), np.int64)
    # The largest complete ranked list with at most 50 counted FP per frame on this split.
    equal = c.thresholds([budget])[main]
    frozen = {}
    for mark, cutoff in cutoffs.items():
        op = SC4.operating_metrics(s, t.ctx, ev, table, float(cutoff), None)
        frozen[mark] = {"cutoff": float(cutoff), "summary": op["summary"], "angles": op["angles"]}
        if mark == main:
            op["stages"].to_csv(folder / "site_stages.csv", index=False)
            op["strata"].to_csv(folder / "strata.csv", index=False)
            op["frames"].to_csv(folder / "frames.csv", index=False)
    strict = SC.curves_of(s, t, events(s, t, table, float(e["sensitivity_match_px"])))
    marks = c.at_budget(one, budget)
    record = {"system": system, "seed": int(seed), "split": t.ctx.split, "ranked": SC4.ranked_metrics(s, t.ctx, ev),
              "equal_fp_cutoff": equal, "match_1px": SC.scope_points(strict, [budget])[0],
              "frozen": frozen, "common_recall": {"target": float(target), **{
                  k: float(v[0]) for k, v in c.at_recall(one, target).items() if not k.startswith(("k_", "x_"))}},
              "bracket": {k: float(marks[k][0]) for k in ("x_low", "x_high")}}
    stages = pair_stages(s, t, table, ev, equal["threshold"])
    atomic_parquet(stages, folder / "pairs.parquet")
    stage_counts(s, t, stages).to_csv(folder / "pair_stages.csv", index=False)
    group_table(c, e["fp_marks"], float(cutoffs[main]), target).to_csv(folder / "groups.csv", index=False)
    localization(s, t, ev, {"equal FP": equal["threshold"], "frozen cutoff": float(cutoffs[main]),
                            "all candidates": -np.inf}).to_csv(folder / "localization.csv", index=False)
    pd.concat([SC.brightness_table(t, ev, cut).assign(threshold=name) for name, cut in (
        ("equal FP", equal["threshold"]), ("frozen cutoff", float(cutoffs[main])))]).to_csv(
        folder / "brightness.csv", index=False)
    SC.display_curve(c, e["fp_marks"]).to_csv(folder / "curve.csv", index=False)
    c.family_counts(budget).to_csv(folder / "families.csv", index=False)
    atomic_parquet(site_distances(t, ev), folder / "distances.parquet")
    values = draws(s, t, ev, c, target, float(cutoffs[main]))
    tmp = folder / "draws.tmp.npz"
    np.savez(tmp, **values)
    tmp.replace(folder / "draws.npz")
    write_json(folder / "summary.json", record)
    return record


__all__ = ["context", "density_level", "disk_diameter_px", "draws", "events", "grid_curves", "neighbor_pairs",
           "pair_stages", "proposals_path", "result_folder", "score_details", "score_events"]
