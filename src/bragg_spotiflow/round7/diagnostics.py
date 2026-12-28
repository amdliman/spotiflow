"""Where a site is lost, which close disks are separable, and what the flow correction buys (no detector is fitted).

Every fit is examined on the same primary frames at two operating points: ``prefix``, the longest complete score list
of its own kind of view with at most 50 counted false positives per frame, and ``pooled``, the frozen cutoff over all
kinds. Both are real lists of detections, unlike the interpolated values of the curves. A third point, ``recall``, is
the first complete block that reaches the frozen all-site recall of its kind; bright detections are compared there.
Tables with one row per site or pair use the row numbers of ``references/primary_sites`` and ``pairs/primary``.

.. code-block:: python

    v = load_scored(s, "Mixed", 0, pool)
    site_outcomes(v, pool)["stage_prefix"].value_counts()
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
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from bragg_spotiflow.config import read_json
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round3 import scoring as SC3
from bragg_spotiflow.round3.diagnosis import STAGES, ideal_maxima, loss_stages, two_raw_maxima
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round4.froc import FP, TP
from bragg_spotiflow.round5.scoring import SplitTables
from bragg_spotiflow.round6.scoring import PAIR_STAGES, neighbor_pairs, pair_stages
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7.settings import KINDS, Settings

POINTS = ("prefix", "pooled")
GROUPS = ("all", "weak", "visible_weak")
COVERAGE = ("any", "distinct", "any_weak", "distinct_weak_only", "weak_in_full_assignment")
PAIR_OUTCOMES = ("recovered", "below the cutoff", "no peak", "one merged peak", "peaks compete or lie off center")


# ---------------------------------------------------------------------------------------------------------------------
# A scored fit
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Scored:
    """Raw maxima and matched detections of a fit with their score above the cutoff of each operating point.

    ``table`` and ``ev`` carry ``above_<point>``: score minus cutoff, so zero or more is selected.

    .. code-block:: python

        (v.ev["above_prefix"] >= 0).sum()
    """

    s: Settings
    arm: str
    seed: int
    t: SplitTables
    table: pd.DataFrame
    ev: pd.DataFrame
    cutoffs: dict[str, dict[str, float]]


def prefix_cutoffs(points: pd.DataFrame, budget: float, radius: float) -> dict[str, float]:
    """Score of the last complete block with at most ``budget`` false positives per frame, for every kind of view.

    .. code-block:: python

        prefix_cutoffs(points, 50.0, 2.0)["Z"]
    """
    p = points[(points["group"] == "all") & (points["angle"] == "all") & (points["fp_per_frame"] == budget)
               & (points["radius_px"] == radius)].set_index("kind")["score_low"]
    return {k: float(p[k]) for k in KINDS if k in p}


def recall_cutoffs(ev: pd.DataFrame, sites: Mapping[str, int], kind: np.ndarray, targets: Mapping[str, float]
                   ) -> dict[str, float]:
    """Score of the first complete block that reaches the target recall of each kind, ``-inf`` if none does.

    .. code-block:: python

        recall_cutoffs(ev, {"Z": 5000}, frames["kind"].to_numpy(), {"Z": 0.41})
    """
    found = ev["status"].to_numpy() == TP
    score, own, out = ev["logit"].to_numpy(np.float64)[found], kind[ev["frame"].to_numpy()[found]], {}
    for k, n in sites.items():
        # The site that completes the target brings its whole block of equal scores with it.
        need = math.ceil(targets[k] * n - 1e-9) if math.isfinite(targets[k]) else math.inf
        best = np.sort(score[own == k])
        out[k] = math.inf if need <= 0 else float(best[len(best) - need]) if need <= len(best) else -math.inf
    return out


def load_scored(s: Settings, arm: str, seed: int, pool: Executor | None = None) -> Scored:
    """All saved results of a fit on the primary part, with I and C of every raw maximum; needs the sealed targets.

    .. code-block:: python

        load_scored(s, "Original", 0).cutoffs["prefix"]
    """
    e, t = s.r5["evaluation"], S.load_context(s, "primary")
    table, ev = S.load_proposals(s, t, arm, seed, pool), S.load_events(s, arm, seed, "primary")
    paths = S.result_paths(s, arm, seed, "primary")
    counts = pd.read_parquet(paths["counts"])
    pooled = float(counts.loc[counts["cutoff_from"] == "pooled", "cutoff"].iloc[0])
    cutoffs = {"prefix": prefix_cutoffs(pd.read_parquet(paths["points"]), float(e["budget"]), float(
        e["match_radius_px"])), "pooled": dict.fromkeys(KINDS, pooled)}
    kind = t.ctx.frames["kind"].to_numpy()
    sites = pd.Series(kind[t.ctx.refs["frame"].to_numpy()]).value_counts()
    cutoffs["recall"] = recall_cutoffs(ev, sites.to_dict(), kind, S.seal_record(s)["recall_targets"])
    for name, own in cutoffs.items():
        limit = np.array([own.get(k, math.inf) for k in kind])
        table[f"above_{name}"] = table["score"].to_numpy(np.float64) - limit[table["frame"].to_numpy()]
        ev[f"above_{name}"] = ev["logit"].to_numpy(np.float64) - limit[ev["frame"].to_numpy()]
    return Scored(s, arm, seed, t, table, ev, cutoffs)


def by_frame(columns: Sequence[np.ndarray], frame: np.ndarray, n: int) -> list[tuple[np.ndarray, ...]]:
    """Slices of several columns for every frame of a table sorted by frame.

    .. code-block:: python

        by_frame([rc, weak], refs["frame"].to_numpy(), n_frames)[0]
    """
    return [tuple(c[a:b] for c in columns) for a, b in SC3.frame_bounds(frame, n)]


def chunked(pool: Executor | None, function: Any, jobs: Sequence[Any], size: int = 50, **constant: Any) -> list[Any]:
    """Apply ``function(list of jobs, **constant)`` to pieces of ``jobs`` in the pool and join the results.

    .. code-block:: python

        chunked(pool, _coverage_chunk, jobs, radii=(1.0, 2.0))
    """
    pieces = [jobs[k:k + size] for k in range(0, len(jobs), size)]
    if pool is None:
        return [r for p in pieces for r in function(p, **constant)]
    waiting = [pool.submit(function, p, **constant) for p in pieces]
    return [r for f in waiting for r in f.result()]


# ---------------------------------------------------------------------------------------------------------------------
# From ideal centers to the final list
# ---------------------------------------------------------------------------------------------------------------------


def _ideal_chunk(jobs: list[tuple[np.ndarray, float]], sigma: float, max_offset: float) -> list[Any]:
    return [ideal_maxima(rc, alpha, (2.0,), sigma, max_offset) for rc, alpha in jobs]


def ideal_table(s: Settings, t: SplitTables, pool: Executor | None = None) -> pd.DataFrame:
    """Raw maxima of the perfect prediction of every frame: its own training target, decoded as a network output.

    .. code-block:: python

        ideal_table(s, t, pool)[["frame", "anchor_row", "row"]]
    """
    n = len(t.ctx.frames)
    rc = t.ctx.refs[["row", "col"]].to_numpy(np.float64)
    jobs = [(x, float(a)) for (x,), a in zip(by_frame([rc], t.ctx.refs["frame"].to_numpy(), n), t.alphas, strict=True)]
    return concat_frames(chunked(pool, _ideal_chunk, jobs, 20, sigma=float(s.v2["loss"]["sigma_px"]),
                                 max_offset=float(s.v2["decode"]["max_offset_px"])), range(n))


def site_outcomes(v: Scored, pool: Executor | None = None) -> pd.DataFrame:
    """One row per site: its outcome at both operating points and what lies in reach.

    ``stage_*`` is a code of :data:`~bragg_spotiflow.round3.diagnosis.STAGES`. ``moved_in``: only the refined
    position of a surviving maximum is within 2 px, not its anchor. ``choices``: selected detections within 2 px.

    .. code-block:: python

        site_outcomes(v)["stage_pooled"].to_numpy()
    """
    refs, n = v.t.ctx.refs, len(v.t.ctx.frames)
    out = pd.DataFrame(index=refs.index)
    for name in POINTS:
        above = f"above_{name}"
        out[f"stage_{name}"] = loss_stages(v.table, v.ev.assign(logit=v.ev[above]), refs, n, 2.0, 0.0, above,
                                           float(v.s.r5["evaluation"]["match_radius_px"]), pool)
    kept = v.table[v.table["suppressor_2"].to_numpy() < 0]
    rc = refs[["row", "col"]].to_numpy(np.float64)
    refined, anchor = (kept[list(k)].to_numpy(np.float64) for k in (("row", "col"), ("anchor_row", "anchor_col")))
    near, near_anchor, choices = np.full(len(refs), np.inf), np.full(len(refs), np.inf), np.zeros(len(refs), np.int32)
    selected = kept["above_prefix"].to_numpy() >= 0
    for (a, b), (c, d) in zip(SC3.frame_bounds(refs["frame"].to_numpy(), n),
                              SC3.frame_bounds(kept["frame"].to_numpy(), n), strict=True):
        if b > a and d > c:
            near[a:b] = cKDTree(refined[c:d]).query(rc[a:b])[0]
            near_anchor[a:b] = cKDTree(anchor[c:d]).query(rc[a:b])[0]
            chosen = refined[c:d][selected[c:d]]
            if len(chosen):
                choices[a:b] = cKDTree(chosen).query_ball_point(rc[a:b], 2.0, return_length=True)
    return out.assign(nearest_refined_px=near, nearest_anchor_px=near_anchor, choices=choices,
                      moved_in=(near <= 2.0) & (near_anchor > 2.0))


def outcome_table(v: Scored, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Sites per outcome, kind, angle and group at both operating points; every row adds up to its sites.

    .. code-block:: python

        outcome_table(v, outcomes).query("group == 'weak' and point == 'prefix'")
    """
    refs, frames = v.t.ctx.refs, v.t.ctx.frames
    base = pd.DataFrame({"kind": frames["kind"].to_numpy()[refs["frame"].to_numpy()],
                         "alpha_mrad": refs["alpha_mrad"].to_numpy(), "sites": 1,
                         "moved_in": outcomes["moved_in"].to_numpy(),
                         "several_choices": outcomes["choices"].to_numpy() > 1})
    rows = []
    for name, group in itertools.product(POINTS, GROUPS):
        member = np.ones(len(refs), bool) if group == "all" else refs[group].to_numpy(bool)
        code = outcomes[f"stage_{name}"].to_numpy()
        part = base.assign(**{stage: code == i for i, stage in enumerate(STAGES)})[member]
        rows.append(part.groupby(["kind", "alpha_mrad"], as_index=False).sum().assign(point=name, group=group))
    out = pd.concat(rows, ignore_index=True)
    if (out[list(STAGES)].sum(axis=1) != out["sites"]).any():
        raise RuntimeError("the outcomes do not add up to the sites")
    return out


def detection_table(v: Scored) -> pd.DataFrame:
    """Detections per frame at both operating points: true, false, duplicates, ignored, fallbacks and choices.

    ``ambiguous``: a selected detection within 2 px of more than one accepted site.

    .. code-block:: python

        detection_table(v)[["kind", "maxima", "suppressed", "duplicates"]]
    """
    refs, frames, n = v.t.ctx.refs, v.t.ctx.frames, len(v.t.ctx.frames)
    points, rc = v.ev[["row", "col"]].to_numpy(np.float64), refs[["row", "col"]].to_numpy(np.float64)
    several = np.zeros(len(v.ev), bool)
    for (a, b), (c, d) in zip(SC3.frame_bounds(v.ev["frame"].to_numpy(), n),
                              SC3.frame_bounds(refs["frame"].to_numpy(), n), strict=True):
        if b > a and d > c:
            several[a:b] = cKDTree(rc[c:d]).query_ball_point(points[a:b], 2.0, return_length=True) > 1
    status = v.ev["status"].to_numpy()
    keys = pd.DataFrame({"kind": frames["kind"].to_numpy(), "alpha_mrad": frames["alpha_mrad"].to_numpy()})
    raw = np.bincount(v.table["frame"].to_numpy(), minlength=n)
    gone = np.bincount(v.table["frame"].to_numpy()[v.table["suppressor_2"].to_numpy() >= 0], minlength=n)
    rows = []
    for name in POINTS:
        on = v.ev[f"above_{name}"].to_numpy() >= 0
        per = {"detections": on, "true": on & (status == TP), "false": on & (status == FP),
               "ignored": on & (status == 2), "duplicates": on & v.ev["duplicate"].to_numpy(bool),
               "near_duplicates": on & v.ev["near_duplicate"].to_numpy(bool),
               "fallbacks": on & (v.ev["refinement"].to_numpy() > 0), "ambiguous": on & several}
        counts = {k: np.bincount(v.ev["frame"].to_numpy()[m], minlength=n) for k, m in per.items()}
        part = keys.assign(frames=1, maxima=raw, suppressed=gone, **counts)
        rows.append(part.groupby(["kind", "alpha_mrad"], as_index=False).sum().assign(point=name))
    return pd.concat(rows, ignore_index=True)


def cover(refs: np.ndarray, points: np.ndarray, weak: np.ndarray, radii: Sequence[float]) -> np.ndarray:
    """Sites in reach of some point and the largest one-to-one assignment, for every tolerance: ``(radii, 5)``.

    Columns are :data:`COVERAGE`. ``distinct_weak_only`` lets weak sites use every point and ignores strong sites, so it
    is an optimistic bound. ``weak_in_full_assignment`` counts the weak sites in the assignment of all sites (Hopcroft
    and Karp, sites in label order, points in rank order).

    .. code-block:: python

        cover(np.zeros((2, 2)), np.zeros((1, 2)), np.array([True, False]), [2.0])       # [[2, 1, 1, 1, 1]]
    """
    out = np.zeros((len(radii), len(COVERAGE)), np.int64)
    if not len(refs) or not len(points):
        return out
    near = cKDTree(refs).sparse_distance_matrix(cKDTree(points), max(radii), output_type="ndarray")
    for k, radius in enumerate(radii):
        hit = near[near["v"] <= radius]
        links = csr_matrix((np.ones(len(hit), np.int8), (hit["i"], hit["j"])), shape=(len(refs), len(points)))
        some = np.diff(links.indptr) > 0
        full = maximum_bipartite_matching(links, perm_type="column") >= 0
        only = maximum_bipartite_matching(links[np.flatnonzero(weak)], perm_type="column") >= 0
        out[k] = some.sum(), full.sum(), (some & weak).sum(), only.sum(), (full & weak).sum()
    return out


def _coverage_chunk(jobs: list[tuple[Any, ...]], radii: Sequence[float]) -> list[np.ndarray]:
    return [np.stack([cover(refs, points, weak, radii) for points in sets]) for refs, weak, sets in jobs]


def stage_points(v: Scored) -> dict[str, list[np.ndarray]]:
    """The points of every decoding stage, frame by frame in rank order.

    .. code-block:: python

        stage_points(v)["refined, above cutoff"][0].shape
    """
    n, kept = len(v.t.ctx.frames), v.table[v.table["suppressor_2"].to_numpy() < 0]
    chosen = kept[kept["above_prefix"].to_numpy() >= 0]

    def sets(d: pd.DataFrame, names: Sequence[str]) -> list[np.ndarray]:
        return [x for (x,) in by_frame([d[list(names)].to_numpy(np.float64)], d["frame"].to_numpy(), n)]

    return {"raw anchors": sets(v.table, ("anchor_row", "anchor_col")),
            "surviving anchors": sets(kept, ("anchor_row", "anchor_col")),
            "refined": sets(kept, ("row", "col")), "refined, above cutoff": sets(chosen, ("row", "col"))}


def coverage_table(t: SplitTables, stages: Mapping[str, Sequence[np.ndarray]], radii: Sequence[float],
                   pool: Executor | None = None) -> pd.DataFrame:
    """Coverage of the sites at every stage, summed by kind and angle.

    .. code-block:: python

        coverage_table(t, stage_points(v), [1.0, 2.0], pool).query("radius_px == 2")
    """
    refs, n = t.ctx.refs, len(t.ctx.frames)
    own = by_frame([refs[["row", "col"]].to_numpy(np.float64), refs["weak"].to_numpy(bool)], refs["frame"].to_numpy(),
                   n)
    jobs = [(rc, weak, [stages[k][i] for k in stages]) for i, (rc, weak) in enumerate(own)]
    counts = np.stack(chunked(pool, _coverage_chunk, jobs, radii=tuple(radii)))         # frame, stage, radius, column
    sites, weak = (np.array([len(rc) if k == 0 else int(w.sum()) for rc, w in own]) for k in (0, 1))
    keys = pd.DataFrame({"kind": t.ctx.frames["kind"].to_numpy(), "alpha_mrad": t.ctx.frames["alpha_mrad"].to_numpy()})
    rows = []
    for (i, stage), (k, radius) in itertools.product(enumerate(stages), enumerate(radii)):
        part = keys.assign(frames=1, points=[len(p) for p in stages[stage]], sites=sites, weak_sites=weak,
                           **{c: counts[:, i, k, j] for j, c in enumerate(COVERAGE)})
        rows.append(part.groupby(["kind", "alpha_mrad"], as_index=False).sum().assign(stage=stage, radius_px=radius))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Chance
# ---------------------------------------------------------------------------------------------------------------------


def random_points(rng: np.random.Generator, pixels: np.ndarray, count: int, spaced: bool) -> np.ndarray:
    """``count`` distinct random pixels of the valid mask; ``spaced`` keeps them at least 2 px apart, as maxima are.

    .. code-block:: python

        random_points(rng, np.argwhere(geometric_mask(1.0)), 900, spaced=True)
    """
    if not spaced:
        return pixels[rng.choice(len(pixels), count, replace=False)].astype(np.float64)
    taken, chosen = np.zeros((258, 258), bool), []
    for r, c in pixels[rng.permutation(len(pixels))].tolist():
        if not taken[r:r + 3, c:c + 3].any():                    # the padded 3 x 3 neighborhood of (r, c)
            taken[r + 1, c + 1] = True
            chosen.append((r, c))
            if len(chosen) == count:
                break
    return np.asarray(chosen, np.float64).reshape(-1, 2)


def _null_chunk(jobs: list[tuple[Any, ...]], radii: Sequence[float], draws: int, experiment: str) -> list[np.ndarray]:
    """Coverage by random points with the observed counts: ``(null, draw, radius, column)`` per frame."""
    out = []
    for name, alpha, refs, weak, raw, survivors, offsets, selected in jobs:
        pixels = np.argwhere(geometric_mask(float(alpha)))
        result = np.zeros((4, draws, len(radii), len(COVERAGE)), np.int64)
        for d in range(draws):
            rng = np.random.default_rng(stream_seed(experiment, d, "null", name))
            plain = random_points(rng, pixels, survivors, False)
            # The observed corrections move to random anchors; one that leaves the frame is dropped, as in decoding.
            moved = plain + offsets[rng.permutation(len(offsets))]
            outside = ((moved < 0) | (moved > 255)).any(axis=1)
            moved[outside] = plain[outside]
            sets = (random_points(rng, pixels, raw, False), random_points(rng, pixels, survivors, True), moved,
                    moved[:selected])
            for k, points in enumerate(sets):
                result[k, d] = cover(refs, points, weak, radii)
        out.append(result)
    return out


NULLS = {"raw anchors": "raw anchors", "surviving anchors, 2 px spacing": "surviving anchors", "refined": "refined",
         "refined, above cutoff": "refined, above cutoff"}


def chance_table(v: Scored, positions: np.ndarray, radii: Sequence[float], pool: Executor | None = None
                 ) -> pd.DataFrame:
    """Observed coverage on the diagnostic panel against random points of the same number in the same valid mask.

    ``null_mean`` and ``null_sd`` describe the pooled coverage over the draws, ``excess`` is observed minus mean.

    .. code-block:: python

        chance_table(v, panel, [1.0, 2.0], pool).query("null == 'refined' and radius_px == 2")
    """
    s, draws = v.s, int(v.s.r7["diagnostics"]["null_draws"])
    t, stages = v.t, stage_points(v)
    refs, n = t.ctx.refs, len(t.ctx.frames)
    own = by_frame([refs[["row", "col"]].to_numpy(np.float64), refs["weak"].to_numpy(bool)], refs["frame"].to_numpy(),
                   n)
    jobs = [(t.ctx.frames["frame_id"].iloc[i], t.alphas[i], *own[i], len(stages["raw anchors"][i]),
             len(stages["refined"][i]), stages["refined"][i] - stages["surviving anchors"][i],
             len(stages["refined, above cutoff"][i])) for i in positions]
    null = np.stack(chunked(pool, _null_chunk, jobs, 4, radii=tuple(radii), draws=draws,
                            experiment=s.r7["experiment_id"]))                       # frame, null, draw, radius, column
    seen = np.stack(chunked(pool, _coverage_chunk, [(*own[i], [stages[k][i] for k in NULLS.values()])
                                                    for i in positions], 10, radii=tuple(radii)))
    kind, angle = t.ctx.frames["kind"].to_numpy()[positions], t.alphas[positions].astype(int)
    sites = np.array([[len(own[i][0]), int(own[i][1].sum())] for i in positions])
    rows = []
    for k, a in [(k, a) for k in KINDS for a in ("all", *sorted(np.unique(angle).tolist()))]:
        use = (kind == k) & ((angle == a) if a != "all" else True)
        if not use.any():
            continue
        for (i, name), (r, radius), (j, column) in itertools.product(enumerate(NULLS), enumerate(radii),
                                                                     enumerate(COVERAGE)):
            total = int(sites[use, 0 if column in ("any", "distinct") else 1].sum())
            draw = null[use, i, :, r, j].sum(axis=0) / max(total, 1)
            observed = seen[use, i, r, j].sum() / max(total, 1)
            rows.append({"kind": k, "alpha_mrad": str(a), "stage": name, "radius_px": radius, "coverage": column,
                         "frames": int(use.sum()), "sites": total, "observed": float(observed),
                         "null_mean": float(draw.mean()), "null_sd": float(draw.std(ddof=1)) if draws > 1 else np.nan,
                         "excess": float(observed - draw.mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Close pairs
# ---------------------------------------------------------------------------------------------------------------------


def calibrated_radii(s: Settings) -> dict[int, float]:
    """Disk radius per angle from the frozen probe calibration, in detector pixels.

    .. code-block:: python

        calibrated_radii(s)[4]
    """
    angles = read_json(s.layout.measure / "calibration.json")["angles"]
    return {int(a): float(v["radius_px"]) for a, v in angles.items()}


def pair_facts(s: Settings, t: SplitTables, ideal: pd.DataFrame) -> pd.DataFrame:
    """What does not depend on a fit: separation, overlap, strength, crowding, and what the ideal target separates.

    .. code-block:: python

        pair_facts(s, t, ideal)[["fine_bin_px", "separation_over_diameter", "ideal_two_peaks"]]
    """
    pairs, refs, n = t.ctx.pairs, t.ctx.refs, len(t.ctx.frames)
    a, b, frame = (pairs[k].to_numpy() for k in ("a", "b", "frame"))
    d, width, weak = pairs["separation_px"].to_numpy(), float(s.r7["diagnostics"]["fine_pair_bin_px"]), refs[
        "weak"].to_numpy(bool)
    diameter = np.array([2 * calibrated_radii(s)[int(x)] for x in t.alphas])
    low, high = s.r5["evaluation"]["pair_primary_px"]
    near = neighbor_pairs(refs, n)
    keys = set(zip(near["a"].tolist(), near["b"].tolist(), strict=True))
    empty = pd.DataFrame({"frame": [0], "rank": [0], "site": [0], "logit": [0.0], "status": [FP], "ref": [-1],
                          "dist": [np.nan]})
    perfect = pair_stages(s, t, ideal.assign(suppressor_2=ideal["suppressor_2"]), empty, 0.0)
    return pd.DataFrame({
        "frame": frame, "kind": t.ctx.frames["kind"].to_numpy()[frame], "alpha_mrad": t.alphas[frame].astype(int),
        "separation_px": d, "primary": (d >= low) & (d < high), "fine_bin_px": np.floor(d / width) * width,
        "separation_over_diameter": d / diameter[frame], "weak_members": weak[a].astype(int) + weak[b],
        "weaker_percentile": np.maximum(refs["percentile"].to_numpy()[a], refs["percentile"].to_numpy()[b]),
        "crowding": t.ctx.frames["crowding"].to_numpy()[frame],
        "nearest_neighbors": [k in keys for k in zip(a.tolist(), b.tolist(), strict=True)],
        "ideal_two_peaks": two_raw_maxima(pairs, ideal, refs, n), "ideal_both_accurate": perfect["refined"].to_numpy()})


def pair_outcomes(v: Scored) -> pd.DataFrame:
    """Per pair: the first condition that fails at both operating points, and a plain outcome.

    A pair counts as recovered only if two different detections above the cutoff are matched to its members, each
    within ``min(2, d / 2)`` px. ``peaks`` is the number of different raw anchors within 2 px of either member.

    .. code-block:: python

        pair_outcomes(v)["outcome_prefix"].value_counts()
    """
    pairs, refs, n = v.t.ctx.pairs, v.t.ctx.refs, len(v.t.ctx.frames)
    out, peaks = {}, np.zeros(len(pairs), np.int32)
    rc, anchor = refs[["row", "col"]].to_numpy(np.float64), v.table[["anchor_row", "anchor_col"]].to_numpy(np.float64)
    members = pairs[["a", "b"]].to_numpy(np.int64)
    for (a, b), (c, d) in zip(SC3.frame_bounds(pairs["frame"].to_numpy(), n),
                              SC3.frame_bounds(v.table["frame"].to_numpy(), n), strict=True):
        if b > a and d > c:
            tree = cKDTree(anchor[c:d])
            first, second = (tree.query_ball_point(rc[members[a:b, k]], 2.0) for k in (0, 1))
            peaks[a:b] = [len({*x, *y}) for x, y in zip(first, second, strict=True)]
    # Only the last condition depends on the cutoff, so the others are decided once, for the whole list.
    whole = pair_stages(v.s, v.t, v.table, v.ev, -np.inf)
    before = {k: whole[k].to_numpy() for k in ("raw", "survive", "refined", "associated")}
    for name in POINTS:
        found = SC3.matched_references(v.ev.assign(logit=v.ev[f"above_{name}"]), len(refs), 0.0)
        ranked = SC3.pair_outcomes(pairs, found, float(v.s.r5["evaluation"]["match_radius_px"]))["both"].to_numpy()
        first = np.where(ranked, 0, np.argmin(np.column_stack([*before.values(), ranked]), axis=1) + 1)
        stage = out[f"stage_{name}"] = np.array(PAIR_STAGES, object)[first]
        out[f"outcome_{name}"] = np.select([stage == "recovered", stage == "ranked_too_low", peaks == 0, peaks == 1],
                                           PAIR_OUTCOMES[:4], PAIR_OUTCOMES[4])
    return pd.DataFrame(out | before).assign(peaks=peaks)


def valley_table(s: Settings, t: SplitTables, facts: pd.DataFrame, maps: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Depth of the logit valley between the two peaks of every close pair on the diagnostic panel.

    The peaks are the nearest pixels of the finest map within 1 px of the members that are its highest there. The depth
    is the lower peak minus the minimum along the straight line; zero or less means one merged structure.

    .. code-block:: python

        valley_table(s, t, facts, np.load("maps_Mixed-s0.npz"))["valley_depth"].median()
    """
    where = {int(p): i for i, p in enumerate(maps["positions"])}
    rc = t.ctx.refs[["row", "col"]].to_numpy(np.float64)
    pairs, rows = t.ctx.pairs, []
    for i in np.flatnonzero(facts["primary"].to_numpy() & facts["frame"].isin(list(where)).to_numpy()):
        z = maps["logits"][where[int(facts["frame"].iloc[i])]]
        top = []
        for member in ("a", "b"):
            r, c = np.rint(rc[int(pairs[member].iloc[i])]).astype(int)
            r0, c0 = max(r - 1, 0), max(c - 1, 0)
            window = z[r0:r + 2, c0:c + 2]
            dr, dc = np.unravel_index(window.argmax(), window.shape)
            top.append((r0 + dr, c0 + dc))
        line = np.linspace(top[0], top[1], 4 * int(np.ceil(math.dist(*top))) + 1) if top[0] != top[1] else np.array(
            [top[0]], float)
        heights = map_coordinates(z.astype(np.float64), line.T, order=1)
        rows.append({"pair": i, "kind": facts["kind"].iloc[i], "alpha_mrad": facts["alpha_mrad"].iloc[i],
                     "fine_bin_px": facts["fine_bin_px"].iloc[i], "same_pixel": top[0] == top[1],
                     "valley_depth": float(min(heights[0], heights[-1]) - heights.min())})
    return pd.DataFrame(rows, columns=["pair", "kind", "alpha_mrad", "fine_bin_px", "same_pixel", "valley_depth"])


def synthetic_centers(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Known centers through the real target builder and decoder: single disks and pairs over five phases per axis.

    .. code-block:: python

        single, pairs = synthetic_centers(s)
        pairs.groupby("separation_px")["both_accurate"].mean()
    """
    d = s.r7["diagnostics"]
    side, sigma = int(d["phases_per_side"]), float(s.v2["loss"]["sigma_px"])
    limit = float(s.v2["decode"]["max_offset_px"])
    phases = (np.arange(side) + 0.5) / side - 0.5
    single, pairs = [], []
    for pr, pc in itertools.product(phases, phases):
        a = np.array([60.0 + pr, 60.0 + pc])
        m = ideal_maxima(a[None], 1.0, (2.0,), sigma, limit)
        error = np.hypot(m["row"] - a[0], m["col"] - a[1])
        single.append({"phase_row": pr, "phase_col": pc, "maxima": len(error), "error_px": float(error[0]),
                       "anchor_error_px": float(np.hypot(m["anchor_row"][0] - a[0], m["anchor_col"][0] - a[1])),
                       "status": int(m["status"][0])})
        for angle, separation in itertools.product(d["synthetic_directions_deg"], d["synthetic_separations_px"]):
            step = np.array([math.sin(math.radians(angle)), math.cos(math.radians(angle))])
            both = np.stack([a, a + separation * step])
            m = ideal_maxima(both, 1.0, (2.0,), sigma, limit)
            refined = np.column_stack([m["row"], m["col"]]).astype(np.float64)
            distance, index = cKDTree(refined).query(both)
            pairs.append({"direction_deg": angle, "separation_px": separation, "phase_row": pr, "phase_col": pc,
                          "maxima": len(refined), "two_peaks": len(refined) >= 2 and index[0] != index[1],
                          "both_accurate": bool(index[0] != index[1] and (distance <= min(2.0, separation / 2)).all())})
    return pd.DataFrame(single), pd.DataFrame(pairs)


# ---------------------------------------------------------------------------------------------------------------------
# What the flow correction buys
# ---------------------------------------------------------------------------------------------------------------------


def _errors(d: np.ndarray, bias: np.ndarray, within: Sequence[float], sites: int) -> dict[str, Any]:
    """Summary of localization errors ``d`` and their signed row and column parts."""
    if not len(d):
        return {"matches": 0, "sites": sites}
    return {"matches": len(d), "sites": sites, "median_px": float(np.median(d)), "p90_px": float(np.percentile(d, 90)),
            "bias_row_px": float(np.mean(bias[:, 0])), "bias_col_px": float(np.mean(bias[:, 1])),
            **{f"within_{r:g}px": float((d <= r).mean()) for r in within},
            **{f"sites_within_{r:g}px": float((d <= r).sum() / max(sites, 1)) for r in within}}


def error_histogram(distance: np.ndarray, kind: np.ndarray, position: str, width: float = 0.05, top: float = 2.0
                    ) -> pd.DataFrame:
    """Counts of center errors in bins of ``width`` pixels per kind of view; the last bin includes ``top``.

    .. code-block:: python

        error_histogram(np.array([0.1, 2.0]), np.array(["Z", "Z"]), "anchor")["matches"].sum()        # 2
    """
    edges = np.linspace(0.0, top, round(top / width) + 1)
    return pd.concat([pd.DataFrame({"kind": k, "position": position, "error_from_px": edges[:-1].round(6),
                                    "matches": np.histogram(distance[kind == k], edges)[0]}) for k in KINDS],
                     ignore_index=True)


def flow_tables(v: Scored, close: pd.DataFrame, pool: Executor | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The same ranked detections with their integer anchors and with the flow correction.

    ``close`` holds the events of the refined list at 1 px. Errors are given for ``fixed identities`` (pairs of anchor
    and site matched within 2 px before the correction and kept, even if the correction leaves the range) and
    ``common identities`` (same site matched before and after). The second table compares complete matching before and
    after at 1 and 2 px: recall, false and bright false detections, rescued and lost sites, and switched detections.
    The third counts the center errors of both complete matchings at 2 px.

    .. code-block:: python

        errors, changes, histogram = flow_tables(v, load_events(s, "Mixed", 0, "primary", radius=1.0), pool)
    """
    t, ev, e = v.t, v.ev, v.s.r5["evaluation"]
    refs, n, within = t.ctx.refs, len(t.ctx.frames), e["localization_px"]
    rc, kind = refs[["row", "col"]].to_numpy(np.float64), t.ctx.frames["kind"].to_numpy()
    anchors = ev[["frame", "rank", "site", "logit"]].assign(row=ev["anchor_row"].astype(np.float64),
                                                            col=ev["anchor_col"].astype(np.float64))
    on = ev["above_prefix"].to_numpy() >= 0
    site_kind = kind[refs["frame"].to_numpy()]
    changes, before = [], {}
    for radius, after in ((float(e["match_radius_px"]), ev), (float(e["sensitivity_match_px"]), close)):
        old = SC3.match_split(anchors, refs, t.ctx.labels.unresolved, n, radius, float(e["ignore_radius_px"]), pool)
        before[radius] = old
        sites = {}
        for name, m in (("anchor", old), ("refined", after)):
            found = np.zeros(len(refs), bool)
            found[m["ref"].to_numpy()[on & (m["status"].to_numpy() == TP)]] = True
            sites[name] = found
        a, b = (np.where(m["status"].to_numpy() == TP, m["ref"].to_numpy(), -1) for m in (old, after))
        for k in KINDS:
            here, own = kind[ev["frame"].to_numpy()] == k, site_kind == k
            frames, total = int((kind == k).sum()), int(own.sum())
            if not frames:
                continue
            row = {"kind": k, "radius_px": radius, "frames": frames, "sites": total,
                   "rescued_sites": int((own & sites["refined"] & ~sites["anchor"]).sum()),
                   "lost_sites": int((own & ~sites["refined"] & sites["anchor"]).sum()),
                   "switched_detections": int((on & here & (a >= 0) & (b >= 0) & (a != b)).sum())}
            for name, m in (("anchor", old), ("refined", after)):
                false = on & here & (m["status"].to_numpy() == FP)
                row |= {f"recall_{name}": float((own & sites[name]).sum() / max(total, 1)),
                        f"weak_recall_{name}": float((own & sites[name] & refs["weak"].to_numpy(bool)).sum()
                                                     / max(int((own & refs["weak"].to_numpy(bool)).sum()), 1)),
                        f"fp_per_frame_{name}": float(false.sum() / frames),
                        f"bright_fp_per_frame_{name}": float((false & ev["bright"].to_numpy(bool)).sum() / frames)}
            changes.append(row)
    old = before[float(e["match_radius_px"])]
    histogram = []
    for name, m in (("anchor", old), ("refined", ev)):
        hit = on & (m["status"].to_numpy() == TP)
        histogram.append(error_histogram(m["dist"].to_numpy(np.float64)[hit], kind[ev["frame"].to_numpy()[hit]], name))
    fixed = np.flatnonzero(on & (old["status"].to_numpy() == TP))
    ref = old["ref"].to_numpy()[fixed]
    offsets = {"anchor": anchors[["row", "col"]].to_numpy()[fixed] - rc[ref],
               "refined": ev[["row", "col"]].to_numpy(np.float64)[fixed] - rc[ref]}
    distance = {k: np.hypot(*o.T) for k, o in offsets.items()}
    common = (ev["status"].to_numpy()[fixed] == TP) & (ev["ref"].to_numpy()[fixed] == ref)
    phase = np.abs(rc - np.rint(rc)).max(axis=1)
    gap = refs["separation_px"].to_numpy()
    strata: dict[str, tuple[np.ndarray, Sequence[Any]]] = {
        "all": (np.zeros(len(refs), int), [0]), "alpha_mrad": (refs["alpha_mrad"].to_numpy().astype(int), [1, 2, 4]),
        "visible": (refs["visible"].to_numpy(bool).astype(int), [0, 1]),
        "phase": (np.digitize(phase, [0.15, 0.35]), [0, 1, 2]),
        "separation": (np.digitize(gap, [2.5, 4.0, 10.0]), [0, 1, 2, 3])}
    names = {"visible": ["below contrast cutoff", "visible"], "phase": ["< 0.15 px", "0.15 to 0.35 px", "> 0.35 px"],
             "separation": ["< 2.5 px", "2.5 to 4 px", "4 to 10 px", ">= 10 px"]}
    shift = np.digitize(distance["anchor"], [0.5, 1.0])
    rows = []
    for k in KINDS:
        own = site_kind == k
        for (stratum, (value, levels)), population in itertools.product(strata.items(), ("fixed identities",
                                                                                        "common identities")):
            for level in levels:
                member = own & (value == level)
                use = member[ref] & (common if population == "common identities" else True)
                label = names[stratum][level] if stratum in names else "all" if stratum == "all" else str(level)
                rows += [{"kind": k, "population": population, "stratum": stratum, "level": label, "position": name,
                          **_errors(distance[name][use], offsets[name][use], within, int(member.sum()))}
                         for name in offsets]
        for level, label in enumerate(("anchor error < 0.5 px", "0.5 to 1 px", "1 to 2 px")):
            use = own[ref] & (shift == level)
            rows += [{"kind": k, "population": "fixed identities", "stratum": "original error", "level": label,
                      "position": name, **_errors(distance[name][use], offsets[name][use], within, int(own.sum()))}
                     for name in offsets]
    return pd.DataFrame(rows), pd.DataFrame(changes), pd.concat(histogram, ignore_index=True)


__all__ = ["COVERAGE", "GROUPS", "NULLS", "PAIR_OUTCOMES", "POINTS", "STAGES", "Scored", "by_frame",
           "calibrated_radii", "chance_table", "chunked", "cover", "coverage_table", "detection_table",
           "error_histogram", "flow_tables", "ideal_table", "load_scored", "outcome_table", "pair_facts",
           "pair_outcomes", "prefix_cutoffs", "random_points", "recall_cutoffs", "site_outcomes", "stage_points",
           "synthetic_centers", "valley_table"]
