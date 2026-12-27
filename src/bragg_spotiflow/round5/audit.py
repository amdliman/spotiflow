"""Audits before and beside training: the B gate, candidate availability, ideal targets, close pairs and lattice fits.

.. code-block:: python

    gate(s, pool)["passed"]
    coverage(s, "B0", 0, "validation", positions, pool)
    ideal_pairs(s)
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from bragg_spotiflow.config import json_sha256, write_json
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.diagnosis import _members_found, fixed_frames
from bragg_spotiflow.round3.frames import hashed, load_labels, take_frames
from bragg_spotiflow.round3.maxima import spotiflow_maxima
from bragg_spotiflow.round3.scoring import frame_bounds
from bragg_spotiflow.round4.data import split_tables
from bragg_spotiflow.round4.scoring import FP, IGNORED, TP
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.lattice import fit_lattice, node_distance
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.mining import accepted_margin, extra_weight
from bragg_spotiflow.round5.settings import Settings, detector_spec
from bragg_spotiflow.round5.stability import (
    PAIRS,
    Protected,
    local_scores,
    panel_triplets,
    read_planes,
    two_map_mean,
)
from bragg_spotiflow.round5.targets import fine_target, site_widths
from bragg_spotiflow.targets import build_targets

WATERFALL = ("no_valid_measurement", "duplicate", "near_duplicate", "target_at_least_0.01", "near_accepted",
             "near_accepted_two_map", "near_unresolved", "near_unresolved_two_map")


# ---------------------------------------------------------------------------------------------------------------------
# B gate
# ---------------------------------------------------------------------------------------------------------------------


def eligibility(s: Settings, fp: pd.DataFrame, original: Mapping[str, np.ndarray],
                protected: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Reasons that exclude counted FPs from the extra penalty: one column per flag, ``reason`` the first that holds.

    ``original`` and ``protected`` hold, per class, the smaller of the anchor's and the refined position's distance to
    the nearest site of the original and of the enlarged (two-map) lists, and ``target`` the reference target.

    .. code-block:: python

        eligibility(s, fp, original, protected)["reason"].value_counts()       # 'eligible' where nothing holds
    """
    p = s.r5["penalty"]
    margin, unresolved = accepted_margin(float(p["target_max"])), float(p["unresolved_px"])
    flags = pd.DataFrame({
        "no_valid_measurement": ~(fp["valid_I"].to_numpy(bool) & fp["valid_C"].to_numpy(bool)),
        "duplicate": fp["duplicate"].to_numpy(bool), "near_duplicate": fp["near_duplicate"].to_numpy(bool),
        "target_at_least_0.01": original["target"] >= float(p["target_max"]),
        "near_accepted": original["accepted"] <= margin, "near_accepted_two_map": protected["accepted"] <= margin,
        "near_unresolved": original["unresolved"] <= unresolved,
        "near_unresolved_two_map": protected["unresolved"] <= unresolved}, index=fp.index)
    first = np.where(flags.to_numpy().any(axis=1), flags.to_numpy().argmax(axis=1), len(WATERFALL))
    return flags.assign(reason=np.asarray([*WATERFALL, "eligible"], object)[first])


def gate_decision(cfg: Mapping[str, Any], values: Mapping[str, float]) -> dict[str, Any]:
    """The four feasibility conditions of the B experiment; every limit itself passes.

    .. code-block:: python

        gate_decision(s.r5["gate"], {"eligible_bright_fp_per_frame": 1.0, "eligible_bright_fraction": 0.25,
                                     "families": 30, "mixed_frames": 100})["passed"]        # True
    """
    limits = {"eligible_bright_fp_per_frame": cfg["min_fp_per_frame"],
              "eligible_bright_fraction": cfg["min_eligible_fraction"], "families": cfg["min_families"],
              "mixed_frames": cfg["min_mixed_frames"]}
    conditions = {k: {"value": float(values[k]), "limit": float(v), "passed": bool(values[k] >= v)}
                  for k, v in limits.items()}
    return {"passed": all(c["passed"] for c in conditions.values()), "conditions": conditions}


def _distances(frame: np.ndarray, fp: pd.DataFrame, sites: Sequence[tuple[np.ndarray, np.ndarray]]
               ) -> dict[str, np.ndarray]:
    """Smaller distance of anchor and refined position to accepted and to unresolved sites, per frame lists."""
    out = {k: np.full(len(fp), np.inf) for k in ("accepted", "unresolved")}
    anchor, refined = (fp[c].to_numpy(np.float64) for c in (["anchor_row", "anchor_col"], ["row", "col"]))
    for (a, b), lists in zip(frame_bounds(frame, len(sites)), sites, strict=True):
        for name, rc in zip(out, lists, strict=True):
            if b > a and len(rc):
                tree = cKDTree(rc)
                out[name][a:b] = np.minimum(tree.query(anchor[a:b])[0], tree.query(refined[a:b])[0])
    return out


def sites_by_frame(sites: pd.DataFrame, n: int) -> list[np.ndarray]:
    """``(row, col)`` of every frame as views of one array: a copy per frame would hold the whole table each time.

    .. code-block:: python

        sites_by_frame(refs, len(frames))[0].shape      # (sites of frame 0, 2)
    """
    rc = sites[["row", "col"]].to_numpy(np.float64)
    return [rc[a:b] for a, b in frame_bounds(sites["frame"].to_numpy(), n)]


def _panel_sites(s: Settings, table: SC.SplitTables, positions: np.ndarray
                 ) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Original and protected (accepted, unresolved) lists of every panel frame."""
    refs, unresolved = table.ctx.refs, table.ctx.labels.unresolved
    n = len(positions)
    lists = [sites_by_frame(t, n) for t in (refs, unresolved)]
    protected = Protected.load(s)
    return (list(zip(*lists, strict=True)),
            [protected.sites(int(p), float(a)) for p, a in zip(positions, table.alphas, strict=True)])


def gate(s: Settings, pool: Executor | None) -> dict[str, Any]:
    """The B decision on the fixed detector-training panel with B0 seed 0 at the branch epoch.

    The cutoff is the most permissive complete score block with at most 50 counted FP per frame on the panel. Writes
    ``audit/gate.json``, ``gate_waterfall.csv``, ``gate_families.csv`` and ``gate_bright.parquet``.

    .. code-block:: python

        gate(s, pool)["passed"]
    """
    cfg, assets = s.r5["gate"], Assets(s)
    positions = panel_triplets(s, assets)
    t = SC.split_context(s, "train", positions, pool)
    table = SC.load_table(s, "B0", 0, "panel")
    ev = SC.event_table(s, t, table, pool=pool)
    choice = SC.curves_of(s, t, ev).thresholds([cfg["budget"]])[f"{cfg['budget']:g}"]
    kept = ev[ev["logit"].to_numpy(np.float64) >= choice["threshold"]]
    fp = kept[kept["status"].to_numpy() == FP].sort_values(["frame", "rank"]).reset_index(drop=True)
    frame, n = fp["frame"].to_numpy(), len(positions)
    original_sites, protected_sites = _panel_sites(s, t, positions)
    original, protected = _distances(frame, fp, original_sites), _distances(frame, fp, protected_sites)
    # The reference target at an anchor is the value of its nearest accepted center (all widths are equal).
    anchor_near = SC.nearest_site(frame, fp[["anchor_row", "anchor_col"]].to_numpy(np.float64), t.ctx.refs, n)
    original["target"] = np.exp(-np.minimum(anchor_near, 40.0) ** 2 / 2)
    flags = eligibility(s, fp, original, protected)
    kernels = Kernels.load(s.layout.measure / "kernels.npz")
    alpha = t.alphas[frame].astype(int)
    ranks = {k: np.full(len(fp), np.nan) for k in ("I", "C")}
    for kind, angle in itertools.product(ranks, s.r5["angles"]):
        ranks[kind][alpha == angle] = kernels.rank(kind, angle, fp[kind].to_numpy()[alpha == angle])
    eligible = flags["reason"].to_numpy() == "eligible"
    extra = np.where(eligible, extra_weight(np.nan_to_num(ranks["I"]), np.nan_to_num(ranks["C"]),
                                            s.r5["penalty"]["steps"]), np.nan)
    bright = fp["bright"].to_numpy(bool)
    family = t.ctx.frames["family_id"].to_numpy()[frame]
    weights = pd.Series(extra[eligible]).groupby(frame[eligible])
    values = {"eligible_bright_fp_per_frame": float((bright & eligible).sum() / n),
              "eligible_bright_fraction": float((bright & eligible).sum() / bright.sum()) if bright.any() else 0.0,
              "families": len(np.unique(family[bright & eligible])),
              "mixed_frames": int((weights.nunique() >= 2).sum())}
    decision = gate_decision(cfg, values)
    base = pd.DataFrame({"alpha": alpha, "reason": flags["reason"], "fp": 1, "bright_fp": bright,
                         "brightest_fp": fp["brightest"].to_numpy(bool),
                         "bright_C_fp": fp["bright_C"].to_numpy(bool)})
    out = s.layout.audit
    out.mkdir(parents=True, exist_ok=True)
    base.groupby(["alpha", "reason"], as_index=False).sum().to_csv(out / "gate_waterfall.csv", index=False)
    overlap = pd.concat([pd.DataFrame({"flag": k, "alpha": alpha, "fp": flags[k], "bright_fp": flags[k] & bright})
                         for k in WATERFALL]).groupby(["flag", "alpha"], as_index=False).sum()
    overlap.to_csv(out / "gate_flags.csv", index=False)
    pd.DataFrame({"family_id": family, "fp": 1, "bright_fp": bright, "eligible_bright_fp": bright & eligible}
                 ).groupby("family_id", as_index=False).sum().to_csv(out / "gate_families.csv", index=False)
    atomic_parquet(fp.assign(reason=flags["reason"], extra=extra, alpha=alpha,
                             frame_id=t.ctx.frames["frame_id"].to_numpy()[frame],
                             **{f"rank_{k}": v for k, v in ranks.items()}), out / "gate_fp.parquet")
    record = {"detector": "B0", "seed": 0, "epoch": int(s.r5["schedule"]["branch_epoch"]), "frames": n,
              "panel_sha256": json_sha256(t.ctx.frames["frame_id"].tolist()), "cutoff": choice["threshold"],
              "families_on_panel": int(t.ctx.frames["family_id"].nunique()),
              "fp_per_frame": choice["fp_per_frame"], "counted_fp": len(fp), "bright_fp": int(bright.sum()),
              "eligible_fp": int(eligible.sum()), "eligible_bright_fp": int((bright & eligible).sum()),
              "values": values} | decision
    write_json(out / "gate.json", record)
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Local search around bright errors
# ---------------------------------------------------------------------------------------------------------------------


def jittered(points: np.ndarray, alpha: float, low: float, high: float, seed: int, sites: np.ndarray | None = None,
             clear: float = 0.0) -> np.ndarray:
    """One control near every point: 4 to 8 px away, inside the valid geometry and off the given sites (else NaN).

    Controls keep the frame and the local crowding of the points they belong to.

    .. code-block:: python

        jittered(points, 2.0, 4.0, 8.0, seed=1, sites=refs, clear=3.0)
    """
    rng = np.random.default_rng(seed)
    out = np.full((len(points), 2), np.nan)
    mask, tree = geometric_mask(float(alpha)), cKDTree(sites) if sites is not None and len(sites) else None
    todo = np.arange(len(points))
    for _ in range(20):
        if not len(todo):
            break
        radius, turn = rng.uniform(low, high, len(todo)), rng.uniform(0, 2 * np.pi, len(todo))
        trial = points[todo] + np.column_stack([np.sin(turn), np.cos(turn)]) * radius[:, None]
        pixel = np.rint(trial).astype(np.int64)
        good = ((pixel >= 0) & (pixel < 256)).all(axis=1)
        good[good] = mask[pixel[good, 0], pixel[good, 1]]
        if tree is not None and good.any():
            good[good] = tree.query(trial[good])[0] >= clear
        out[todo[good]] = trial[good]
        todo = todo[~good]
    return out


def _search_job(job: tuple[Settings, pd.DataFrame, dict[int, list[tuple[np.ndarray, np.ndarray]]]]
                ) -> list[np.ndarray]:
    s, rows, points = job
    planes = read_planes(s, rows)
    out = []
    for depth in sorted(points):
        three = planes[depth]
        pairs = [two_map_mean(three[a], three[b]) for a, b in PAIRS]
        for number, rc in points[depth]:
            score = local_scores([*three, *pairs], rc, float(s.r5["stability"]["search_px"]))
            out.append(np.column_stack([number, score]))
    return out


def bright_search(s: Settings, pool: Executor | None) -> pd.DataFrame:
    """A8 scores near bright panel FPs that match no listed site, and near matched background controls.

    Every plane and every two-map mean is searched within 2 px, so a feature the three-map mean does not list is seen.

    .. code-block:: python

        bright_search(s, pool).query("alpha == 4")
    """
    assets, lo_hi = Assets(s), [float(v) for v in s.r5["audit"]["control_jitter_px"]]
    positions = panel_triplets(s, assets)
    fp = pd.read_parquet(s.layout.audit / "gate_fp.parquet")
    fp = fp[fp["bright"] & (fp["duplicate"] == 0)].reset_index(drop=True)
    labels = take_frames(load_labels(s, "train", assets.train_frames), positions)
    frames = labels.frames.reset_index(drop=True)
    sites = pd.concat([labels.references[["frame", "row", "col"]], labels.unresolved[["frame", "row", "col"]]]
                      ).sort_values("frame", kind="stable")
    bounds = frame_bounds(sites["frame"].to_numpy(), len(frames))
    rc = sites[["row", "col"]].to_numpy(np.float64)
    control, bright = np.full((len(fp), 2), np.nan), fp[["row", "col"]].to_numpy(np.float64)
    for f, rows in fp.groupby("frame").indices.items():
        control[rows] = jittered(bright[rows], float(fp["alpha"].iloc[rows[0]]),
                                 *lo_hi, stream_seed(s.r5["experiment_id"], 0, "search-control", int(f)),
                                 rc[slice(*bounds[f])], 3.0)
    points = np.concatenate([bright, control])
    table = pd.concat([fp[["frame", "alpha", "reason"]].assign(kind=k) for k in ("bright FP", "control")],
                      ignore_index=True)
    table["listed_px"] = np.nan
    use = np.flatnonzero(np.isfinite(points[:, 0]))
    order = use[np.argsort(table["frame"].to_numpy()[use], kind="stable")]
    table.loc[order, "listed_px"] = SC.nearest_site(table["frame"].to_numpy()[order], points[order], sites, len(frames))
    table["uuid"], table["depth"] = (frames[c].to_numpy()[table["frame"]] for c in ("uuid", "depth_index"))
    jobs = []
    for uuid, rows in table.iloc[use].groupby("uuid").indices.items():
        rows = use[rows]
        depth = table["depth"].to_numpy()[rows]
        own = assets.train_frames[(assets.train_frames["uuid"] == uuid)
                                  & assets.train_frames["depth_index"].isin(np.unique(depth))]
        jobs.append((s, own, {int(d): [(rows[depth == d], points[rows[depth == d]])] for d in np.unique(depth)}))
    names = [*(f"plane_{a}mrad" for a in s.r5["angles"]),
             *(f"mean_{s.r5['angles'][a]}+{s.r5['angles'][b]}" for a, b in PAIRS)]
    found = [r for part in (pool.map(_search_job, jobs) if pool else map(_search_job, jobs)) for r in part]
    score = np.full((len(table), len(names)), np.nan)
    if found:
        merged = np.concatenate(found)
        score[merged[:, 0].astype(np.int64)] = merged[:, 1:]
    atomic_parquet(table.drop(columns=["uuid", "depth"]).assign(**dict(zip(names, score.T, strict=True))),
                   s.layout.audit / "bright_search.parquet")
    # Per source: how often the local maximum reaches the accepted (5) and the unresolved (3) level.
    rows = []
    for (kind, alpha), part in table.groupby(["kind", "alpha"]).indices.items():
        for k, name in enumerate(names):
            z = score[part, k]
            ok = np.isfinite(z)
            rows.append({"kind": kind, "alpha": int(alpha), "source": name, "positions": int(ok.sum()),
                         "no_control_found": int((~ok).sum()), "z_at_least_5": int((z[ok] >= 5).sum()),
                         "z_3_to_5": int(((z[ok] >= 3) & (z[ok] < 5)).sum()),
                         "no_listed_site_within_2px": int((table["listed_px"].to_numpy()[part][ok] > 2).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(s.layout.audit / "bright_search.csv", index=False)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Candidate availability
# ---------------------------------------------------------------------------------------------------------------------


def assignment_bound(refs: np.ndarray, candidates: np.ndarray, radius: float) -> int:
    """Largest number of references that can own a distinct candidate within ``radius``: an exact matching.

    .. code-block:: python

        assignment_bound(np.array([[0., 0.], [0., 1.]]), np.array([[0., 0.5]]), 2.0)      # 1
    """
    if not len(refs) or not len(candidates):
        return 0
    near = cKDTree(candidates).query_ball_point(refs, radius)
    counts = [len(v) for v in near]
    graph = csr_matrix((np.ones(sum(counts), np.int8), np.concatenate(near).astype(np.int64),
                        np.r_[0, np.cumsum(counts)]), shape=(len(refs), len(candidates)))
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


def _coverage_job(job: tuple[Any, ...]) -> list[dict[str, Any]]:
    radius, low, high, frames = job
    rows = []
    for number, alpha, family, refs, weak, anchor, refined, seed in frames:
        control = jittered(refs, alpha, low, high, seed)
        clear = jittered(refs, alpha, low, high, seed, refs, 3.0)

        def near(points: np.ndarray, sites: np.ndarray) -> np.ndarray:
            ok = np.isfinite(sites[:, 0])
            out = np.zeros(len(sites), bool)
            if len(points) and ok.any():
                out[ok] = cKDTree(points).query(sites[ok])[0] <= radius
            return out

        loose = near(refined, refs)
        rows.append({"frame": number, "alpha": alpha, "family": family, "references": len(refs),
                     "weak_references": int(weak.sum()), "candidates": len(refined),
                     "near_anchor": int(near(anchor, refs).sum()), "near_refined": int(loose.sum()),
                     "weak_near_refined": int((loose & weak).sum()),
                     "bound": assignment_bound(refs, refined, radius),
                     "weak_bound": assignment_bound(refs[weak], refined, radius),
                     "bound_anchor": assignment_bound(refs, anchor, radius),
                     "controls": int(np.isfinite(control[:, 0]).sum()),
                     "controls_near_refined": int(near(refined, control).sum()),
                     "clear_controls": int(np.isfinite(clear[:, 0]).sum()),
                     "clear_controls_near_refined": int(near(refined, clear).sum()),
                     "competing": int(sum(len(v) > 1 for v in cKDTree(refined).query_ball_point(refs, radius)))
                     if len(refined) and len(refs) else 0})
    return rows


def coverage(s: Settings, system: str, seed: int, split: str, positions: np.ndarray, pool: Executor | None,
             name: str | None = None) -> pd.DataFrame:
    """Loose nearby fractions, exact assignment bounds and control proximity on fixed frames, one row per frame.

    The weak bound matches the weak sites alone, so it is their own upper limit, not a share of the joint one.
    ``positions`` number the frames of ``split``; ``name`` is the proposal file if it covers only those frames.

    .. code-block:: python

        coverage(s, "B0", 0, "validation", panel, pool)[["bound", "references"]].sum()
    """
    table = SC.load_table(s, system, seed, name or split)
    labels = take_frames(load_labels(s, split, split_tables(s, split)), positions)
    refs = SC.SC.build_context(s, split, None, labels).refs
    if name is None:
        lookup = np.full(int(table["frame"].max()) + 1 if len(table) else 0, -1, np.int64)
        inside = positions[positions < len(lookup)]
        lookup[inside] = np.flatnonzero(positions < len(lookup))
        table = table.assign(frame=lookup[table["frame"].to_numpy()])
        table = table[table["frame"] >= 0].sort_values(["frame", "site"])
    n = len(positions)
    rb, cb = (frame_bounds(v["frame"].to_numpy(), n) for v in (refs, table))
    rc, weak = refs[["row", "col"]].to_numpy(np.float64), refs["weak"].to_numpy(bool)
    anchor, refined = (table[c].to_numpy(np.float64) for c in (["anchor_row", "anchor_col"], ["row", "col"]))
    alphas, families = (labels.frames[c].to_numpy() for c in ("alpha_mrad", "family_id"))
    frames = [(int(positions[f]), float(alphas[f]), families[f], rc[a:b], weak[a:b], anchor[c:d], refined[c:d],
               stream_seed(s.r5["experiment_id"], 0, "coverage-control", labels.frames["frame_id"].iloc[f]))
              for f, ((a, b), (c, d)) in enumerate(zip(rb, cb, strict=True))]
    args = (float(s.r5["evaluation"]["match_radius_px"]), *map(float, s.r5["audit"]["control_jitter_px"]))
    jobs = [(*args, frames[k:k + 20]) for k in range(0, n, 20)]
    rows = [r for part in (pool.map(_coverage_job, jobs) if pool else map(_coverage_job, jobs)) for r in part]
    return pd.DataFrame(rows).assign(system=system, seed=seed, split=split)


# ---------------------------------------------------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------------------------------------------------


def ideal_table(points: np.ndarray, alpha: float, spec: Mapping[str, Any], sigma: float, max_offset: float
                ) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Maxima of the perfect prediction of an arm (its fine target with the reference flow), and that target.

    .. code-block:: python

        ideal_table(points, 4.0, detector_spec(s, "A2"), 1.0, 2**0.5)[0]["row"]
    """
    reference = build_targets(points, alpha, np.empty((0, 2)), 1, sigma)
    heat = reference["heatmap_lv0"][0] if spec["width"] == sigma else fine_target(points, site_widths(points, spec))
    maxima = spotiflow_maxima(heat, reference["flow"], np.zeros_like(heat), geometric_mask(alpha) & (heat > 0),
                              (2.0,), sigma, max_offset)
    return maxima, heat


def ideal_pairs(s: Settings) -> pd.DataFrame:
    """Isolated synthetic pairs decoded from the ideal targets of B0, A1 and A2, with their sampled valley.

    ``midpoint_formula`` is ``exp(-d^2 / (8 sigma^2))`` for the pair's common width; ``valley_pixel`` the target at
    the pixel nearest the midpoint and ``peak_pixel`` the smaller of the two members' nearest-pixel values.

    .. code-block:: python

        ideal_pairs(s).groupby(["detector", "separation_px"])["two_raw"].mean()
    """
    a, sigma, max_offset = s.r5["audit"], float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    side = int(a["phases_per_side"])
    phases = (np.arange(side) + 0.5) / side - 0.5
    rows = []
    for name, angle, d in itertools.product(("B0", "A1", "A2"), a["directions_deg"], a["separations_px"]):
        spec = detector_spec(s, name)
        step = np.array([math.sin(math.radians(angle)), math.cos(math.radians(angle))])
        for pr, pc in itertools.product(phases, phases):
            first = np.array([60.0 + pr, 60.0 + pc])
            pair = np.stack([first, first + d * step])
            maxima, heat = ideal_table(pair, 1.0, spec, sigma, max_offset)
            width = float(site_widths(pair, spec)[0])
            pixel, middle = np.rint(pair).astype(int), np.rint(pair.mean(axis=0)).astype(int)
            anchor = np.column_stack([maxima["anchor_row"], maxima["anchor_col"]]).astype(np.float64)
            keep = maxima["suppressor_2"] < 0
            refined = np.column_stack([maxima["row"], maxima["col"]]).astype(np.float64)[keep]
            matched, close = _members_found(pair, refined, min(2.0, d / 2))
            rows.append({"detector": name, "direction_deg": angle, "separation_px": d, "phase_row": pr,
                         "phase_col": pc, "width_px": width, "raw_maxima": len(anchor),
                         "two_raw": len(anchor) >= 2 and _members_found(pair, anchor, 2.0)[0],
                         "survivors": int(keep.sum()), "both_matched": matched, "both_within_tolerance": close,
                         "midpoint_formula": math.exp(-(d**2) / (8 * width**2)),
                         "valley_pixel": float(heat[tuple(middle)]),
                         "peak_pixel": float(min(heat[tuple(p)] for p in pixel))})
    return pd.DataFrame(rows)


def _target_job(job: tuple[Settings, list[tuple[np.ndarray, float]]]) -> tuple[list[dict[str, Any]], list[np.ndarray],
                                                                               dict[str, list[dict[str, Any]]]]:
    s, frames = job
    sigma, max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
    stats, sites, maxima = [], [], {name: [] for name in ("B0", "A1", "A2")}
    for points, alpha in frames:
        mask = geometric_mask(alpha)
        for k, name in enumerate(maxima):
            spec = detector_spec(s, name)
            table, heat = ideal_table(points, alpha, spec, sigma, max_offset)
            maxima[name].append(table)
            inside = heat[mask]
            stats.append({"detector": name, "alpha": int(alpha), "frames": 1, "sites": len(points),
                          "valid_pixels": int(mask.sum()), "target_mass": float(inside.sum()),
                          "pixels_at_least_0.01": int((inside >= 0.01).sum()),
                          "pixels_at_least_0.5": int((inside >= 0.5).sum())})
            pixel = np.clip(np.rint(points).astype(int), 0, 255)
            sites.append(np.column_stack([np.full(len(points), k), np.full(len(points), alpha),
                                          site_widths(points, spec), points - pixel,
                                          heat[pixel[:, 0], pixel[:, 1]]]) if len(points) else np.empty((0, 6)))
    return stats, sites, maxima


def targets_audit(s: Settings, pool: Executor | None) -> dict[str, pd.DataFrame]:
    """Widths, positive mass and peak heights of the three fine targets, and ideal decoding of real constellations.

    Uses fixed hash-chosen detector-training frames of every angle.

    .. code-block:: python

        targets_audit(s, pool)["ideal_real_pairs"]
    """
    from bragg_spotiflow.round3.maxima import concat_frames

    assets = Assets(s)
    train = take_frames(load_labels(s, "train", assets.train_frames), assets.detector)
    chosen = fixed_frames(train, int(s.r5["audit"]["real_frames_per_angle"]), "round5-ideal")
    labels = take_frames(train, chosen)
    ctx = SC.SC.build_context(s, "train", None, labels)
    rc = ctx.refs[["row", "col"]].to_numpy(np.float64)
    frames = [(rc[a:b], float(alpha)) for (a, b), alpha in zip(
        frame_bounds(ctx.refs["frame"].to_numpy(), len(labels.frames)), labels.frames["alpha_mrad"], strict=True)]
    jobs = [(s, frames[k:k + 10]) for k in range(0, len(frames), 10)]
    parts = list(pool.map(_target_job, jobs) if pool else map(_target_job, jobs))
    stats = pd.DataFrame([r for p in parts for r in p[0]]).groupby(["detector", "alpha"], as_index=False).sum()
    names = np.array(["B0", "A1", "A2"], object)
    sites = np.concatenate([a for p in parts for a in p[1]])
    site = pd.DataFrame(sites, columns=["detector", "alpha", "width_px", "phase_row", "phase_col", "peak_pixel"])
    site["detector"] = names[site["detector"].astype(int)]
    widths = site.assign(width_bin_px=np.floor(site["width_px"] / 0.05 + 1e-9) * 0.05, sites=1).groupby(
        ["detector", "alpha", "width_bin_px"], as_index=False)["sites"].sum()
    offset = np.hypot(site["phase_row"], site["phase_col"])
    phase = site.assign(phase_bin_px=np.floor(offset / 0.1) * 0.1).groupby(
        ["detector", "alpha", "phase_bin_px"], as_index=False).agg(sites=("peak_pixel", "size"),
                                                                   mean_peak=("peak_pixel", "mean"),
                                                                   min_peak=("peak_pixel", "min"))
    pairs = []
    t = SC.SplitTables(ctx, labels.frames["alpha_mrad"].to_numpy(np.float64), chosen)
    for name in names:
        maxima = concat_frames([m for p in parts for m in p[2][name]], range(len(frames)))
        ev = SC.SC.match_events(s, ctx, maxima, pool=pool)
        pairs.append(SC.fine_pairs(s, t, maxima, ev, -np.inf).assign(detector=name))
    out = {"target_mass": stats, "target_widths": widths, "target_peaks": phase,
           "ideal_real_pairs": pd.concat(pairs, ignore_index=True), "ideal_pairs": ideal_pairs(s)}
    s.layout.audit.mkdir(parents=True, exist_ok=True)
    for name, table in out.items():
        table.to_csv(s.layout.audit / f"{name}.csv", index=False)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------------------------------------------------


def _lattice_job(job: tuple[Any, ...]) -> list[dict[str, Any]]:
    cfg, frames = job
    radii = [float(cfg["on_grid_px"]), *map(float, cfg["on_grid_sensitivity_px"])]
    rows = []
    for number, alpha, points, score, status, above, seed in frames:
        fit = fit_lattice(points, score, cfg)
        row = {"frame": number, "alpha": int(alpha), "reason": fit["reason"], "anchors": fit["n_anchors"],
               "support_z": fit.get("support_z"), "heldout_fraction": fit.get("heldout_fraction"),
               "rms_px": fit.get("rms"), "chance_formula": fit.get("chance") if fit["reason"] == "ok" else None,
               "tp": int((above & (status == TP)).sum()), "fp": int((above & (status == FP)).sum())}
        if fit["reason"] == "ok":
            valid = np.argwhere(geometric_mask(alpha)).astype(np.float64)
            rng = np.random.default_rng(seed)
            control = valid[rng.integers(0, len(valid), 400)] + rng.uniform(-0.5, 0.5, (400, 2))
            d, dc = node_distance(fit, points), node_distance(fit | {"anchors": np.empty(0, int),
                                                                     "cross": np.empty(0)}, control)
            for r in radii:
                row |= {f"tp_on_{r:g}px": int((above & (status == TP) & (d <= r)).sum()),
                        f"fp_on_{r:g}px": int((above & (status == FP) & (d <= r)).sum()),
                        f"control_fraction_{r:g}px": float((dc <= r).mean())}
        rows.append(row)
    return rows


def lattice_audit(s: Settings, system: str, seed: int, t: SC.SplitTables, positions: np.ndarray, cutoff: float,
                  pool: Executor | None) -> pd.DataFrame:
    """Fit coverage with reasons, on-lattice counts and the chance occupancy of random valid positions on fixed frames.

    .. code-block:: python

        lattice_audit(s, "B0", 0, t, panel, cutoff, pool)["reason"].value_counts()
    """
    ev = pd.read_parquet(SC.result_folder(s, system, seed, t.ctx.split) / "events.parquet")
    bounds = frame_bounds(ev["frame"].to_numpy(), len(t.ctx.frames))
    rc, logit = ev[["row", "col"]].to_numpy(np.float64), ev["logit"].to_numpy(np.float64)
    status = ev["status"].to_numpy()
    frames = [(int(p), float(t.alphas[p]), rc[a:b], logit[a:b], status[a:b], logit[a:b] >= cutoff,
               stream_seed(s.r5["experiment_id"], 0, "lattice-control", int(p)))
              for p in positions for a, b in [bounds[p]]]
    jobs = [(s.r5["lattice"], frames[k:k + 20]) for k in range(0, len(frames), 20)]
    rows = [r for part in (pool.map(_lattice_job, jobs) if pool else map(_lattice_job, jobs)) for r in part]
    return pd.DataFrame(rows).assign(system=system, seed=seed, split=t.ctx.split)


def fixed_order(ids: Sequence[str], text: str) -> np.ndarray:
    """Positions of IDs in the order of their hash.

    .. code-block:: python

        fixed_order(frames["frame_id"], "round5-test-examples")[:4]
    """
    return np.argsort(hashed(pd.Series(list(ids)), text), kind="stable")


__all__ = ["IGNORED", "coverage", "gate", "gate_decision", "targets_audit"]
