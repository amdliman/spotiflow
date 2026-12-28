"""Matched comparisons: weak sites against nearby background, bright false against bright true detections, lattice
nodes against gaps, and the number of query slots that the training frames need.

Every control is chosen by a fixed rule from labels, geometry and the measured frame, never from a prediction, and is
the same for all fits. These are diagnostics. They show associations; none of them proves a mechanism or a benefit.

.. code-block:: python

    places = background_locations(s, load_context(s, "primary"), pool)
    proximity_table(load_scored(s, "Mixed", 0, pool), places).query("stage == 'refined' and radius_px == 2")
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from bragg_spotiflow.a7 import CENTER
from bragg_spotiflow.config import read_json
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round3 import scoring as SC3
from bragg_spotiflow.round4.froc import FP, TP
from bragg_spotiflow.round5.lattice import _distance, fit_lattice
from bragg_spotiflow.round5.measure import invert_window
from bragg_spotiflow.round5.mining import accepted_margin
from bragg_spotiflow.round5.scoring import SplitTables, nearest_site
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7.diagnostics import Scored, by_frame, chunked, stage_points
from bragg_spotiflow.round7.predict import proposals_path
from bragg_spotiflow.round7.settings import KINDS, Settings

I_BINS = (0.90, 0.95, 0.99)                            # training percentiles of I that separate bright detections
BRIGHT_CLASSES = ("true", "false", "duplicate", "ignored")
BRIGHT_FEATURES = ("I", "C", "texture", "radius_px", "neighbors", "logit", "nearest_accepted_px",
                   "nearest_unresolved_px", "thickness_A")


# ---------------------------------------------------------------------------------------------------------------------
# Contrast
# ---------------------------------------------------------------------------------------------------------------------


def contrast_band(t: SplitTables, edges: Mapping[str, Sequence[float]]) -> np.ndarray:
    """Frozen contrast band of every site, 0 to 9 with open outer bands, and -1 where C is undefined.

    .. code-block:: python

        contrast_band(t, calibration["contrast_bands"])
    """
    refs = t.ctx.refs
    angle, c, valid = refs["alpha_mrad"].to_numpy(), refs["measured_C"].to_numpy(), refs["valid_C"].to_numpy(bool)
    out = np.full(len(refs), -1, np.int64)
    for a, inner in edges.items():
        here = valid & (angle == int(a))
        out[here] = np.searchsorted(np.asarray(inner, np.float64), c[here], side="right")
    return out


def _site_rows(v: Scored, outcomes: pd.DataFrame) -> pd.DataFrame:
    refs, frames = v.t.ctx.refs, v.t.ctx.frames
    frame = refs["frame"].to_numpy()
    return pd.DataFrame({
        "kind": frames["kind"].to_numpy()[frame], "alpha_mrad": refs["alpha_mrad"].to_numpy().astype(int),
        "C": refs["measured_C"].to_numpy(), "percentile": refs["percentile"].to_numpy(),
        "sites_in_frame": frames["accepted_sites"].to_numpy()[frame], "found": outcomes["stage_prefix"].to_numpy() == 0,
        "found_pooled": outcomes["stage_pooled"].to_numpy() == 0,
        "candidate": outcomes["nearest_refined_px"].to_numpy() <= 2.0})


def contrast_table(v: Scored, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Weak sites per frozen contrast band: recall, share with any candidate in reach, strength and crowding.

    .. code-block:: python

        contrast_table(v, outcomes)[["kind", "alpha_mrad", "band", "sites", "recall", "candidate_share"]]
    """
    bands = read_json(v.s.layout.measure / "calibration.json")["contrast_bands"]
    rows = _site_rows(v, outcomes).assign(band=contrast_band(v.t, bands))[v.t.ctx.refs["weak"].to_numpy(bool)]

    def quartile(q: float) -> Any:
        return lambda x: x.quantile(q)

    return rows.groupby(["kind", "alpha_mrad", "band"], as_index=False).agg(
        sites=("found", "size"), recall=("found", "mean"), recall_pooled=("found_pooled", "mean"),
        candidate_share=("candidate", "mean"), median_C=("C", "median"),
        **{f"strength_percentile_q{int(100 * q)}": ("percentile", quartile(q)) for q in (0.25, 0.5, 0.75)},
        **{f"sites_in_frame_q{int(100 * q)}": ("sites_in_frame", quartile(q)) for q in (0.25, 0.5, 0.75)})


def visibility_table(v: Scored, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Weak sites above and below the contrast of the background at several training percentiles.

    .. code-block:: python

        visibility_table(v, outcomes).query("percentile == 'p99' and above")
    """
    angles, weak = read_json(v.s.layout.measure / "calibration.json")["angles"], v.t.ctx.refs["weak"].to_numpy(bool)
    rows, out = _site_rows(v, outcomes)[weak], []
    defined = rows["C"].notna()
    for name in next(iter(angles.values()))["control_C"]:
        limit = rows["alpha_mrad"].map({int(a): r["control_C"][name] for a, r in angles.items()})
        t = rows[defined].assign(above=(rows["C"] > limit)[defined])
        out.append(t.groupby(["kind", "alpha_mrad", "above"], as_index=False).agg(
            sites=("found", "size"), recall=("found", "mean"), candidate_share=("candidate", "mean")).assign(
                percentile=name))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Background next to weak sites
# ---------------------------------------------------------------------------------------------------------------------


def pick_background(sites: np.ndarray, weak: np.ndarray, others: np.ndarray, valid: np.ndarray,
                    cfg: Mapping[str, Any], rng: np.random.Generator, band: Any = None) -> dict[str, np.ndarray]:
    """One background pixel per weak site of a frame, chosen without replacement, and optionally a second one.

    A pixel qualifies if it is 4 to 8 px from its site, at least 3 px from every accepted site and every other
    (unresolved) one, inside ``valid``, in the same radial bin and with the same class of accepted neighbors within
    10 px, the site itself never counted. Among them a random order that is fixed per frame decides. ``band(pixels)``
    and the bands of the sites, given as ``(function, values)``, add a second choice with the same contrast band.

    .. code-block:: python

        pick_background(sites, weak, unresolved, valid, cfg, np.random.default_rng(0))["row"]       # -1: none
    """
    index = np.flatnonzero(weak)
    out = {k: np.full(len(index), -1, np.int64) for k in ("row", "col", "band_row", "band_col")}
    out |= {k: np.zeros(len(index), np.int64) for k in ("candidates", "neighbors")}
    if not len(index):
        return out
    inner, outer, reach = float(cfg["inner_px"]), float(cfg["outer_px"]), float(cfg["neighbor_px"])
    center, edges = np.asarray(CENTER, np.float64), np.asarray(cfg["neighbor_edges"])
    pixels = np.argwhere(valid)
    every = cKDTree(np.concatenate([sites, others]))
    pixels = pixels[~np.isfinite(every.query(pixels, distance_upper_bound=float(cfg["clear_px"]))[0])]
    accepted = cKDTree(sites)
    out["neighbors"] = accepted.query_ball_point(sites[index], reach, return_length=True) - 1
    if not len(pixels):
        return out
    level = np.searchsorted(edges, out["neighbors"], side="right")
    ring = np.hypot(*(sites[index] - center).T) // float(cfg["radial_bin_px"])
    # The site belongs to the neighborhood of each of its candidates, which are at most 8 px away.
    pixel_level = np.searchsorted(edges, accepted.query_ball_point(pixels, reach, return_length=True) - 1, side="right")
    pixel_ring = np.hypot(*(pixels - center).T) // float(cfg["radial_bin_px"])
    near = cKDTree(pixels).query_ball_point(sites[index], outer)
    lists = []
    for k, found in enumerate(near):
        c = np.asarray(found, np.int64)
        good = (pixel_ring[c] == ring[k]) & (pixel_level[c] == level[k]) \
            & (np.hypot(*(pixels[c] - sites[index[k]]).T) >= inner)
        lists.append(c[good])
        out["candidates"][k] = good.sum()
    priority = rng.permutation(len(pixels))
    for prefix, same in (("", None), ("band_", band)):
        if prefix and same is None:
            continue
        used = np.zeros(len(pixels), bool)
        if same is not None:
            wanted = np.unique(np.concatenate(lists))
            value = np.full(len(pixels), -2, np.int64)
            value[wanted] = same[0](pixels[wanted])
        for k, c in enumerate(lists):
            free = c[~used[c]]
            if same is not None:
                free = free[(value[free] == same[1][index[k]]) & (value[free] >= 0)]
            if len(free):
                chosen = free[priority[free].argmin()]
                used[chosen] = True
                out[f"{prefix}row"][k], out[f"{prefix}col"][k] = pixels[chosen]
    return out


def _background_chunk(jobs: list[tuple[Any, ...]], s: Settings, name: str, cfg: Mapping[str, Any],
                      edges: Mapping[str, Sequence[float]]) -> list[dict[str, np.ndarray]]:
    part, kernels = S.opened(s, name)
    out = []
    for source, frame_id, angle, sites, weak, bands, others in jobs:
        support, window = kernels.supports(angle), part.window(source)

        def band(pixels: np.ndarray, angle: int = angle, window: np.ndarray = window) -> np.ndarray:
            value = kernels.at(window, angle, pixels[:, 0], pixels[:, 1])
            level = np.searchsorted(np.asarray(edges[str(angle)], np.float64), value["C"], side="right")
            return np.where(value["valid_C"], level, -1)

        rng = np.random.default_rng(stream_seed(s.r7["experiment_id"], 0, "background", frame_id))
        found = pick_background(sites, weak, others, support["valid_I"] & support["valid_C"], cfg, rng, (band, bands))
        for prefix in ("", "band_"):
            row, col = found[f"{prefix}row"], found[f"{prefix}col"]
            value = kernels.at(window, angle, np.maximum(row, 0), np.maximum(col, 0))
            found |= {f"{prefix}{k}": np.where(row >= 0, value[k], np.nan) for k in ("I", "C")}
        out.append(found)
    return out


def background_locations(s: Settings, t: SplitTables, pool: Executor | None = None) -> pd.DataFrame:
    """The control pixels of all weak sites of a part, independent of every prediction.

    ``site`` is the row of the site table. ``row, col`` (-1 without a match) lies 4 to 8 px away under equal radial
    position and crowding; ``band_row, band_col`` also has the same contrast band as the site.

    .. code-block:: python

        (background_locations(s, t, pool)["row"] >= 0).mean()
    """
    refs, n, cfg = t.ctx.refs, len(t.ctx.frames), s.r7["diagnostics"]["background"]
    edges = read_json(s.layout.measure / "calibration.json")["contrast_bands"]
    rc, weak = refs[["row", "col"]].to_numpy(np.float64), refs["weak"].to_numpy(bool)
    own = by_frame([rc, weak, contrast_band(t, edges)], refs["frame"].to_numpy(), n)
    unclear = t.ctx.labels.unresolved
    others = by_frame([unclear[["row", "col"]].to_numpy(np.float64)], unclear["frame"].to_numpy(), n)
    source = np.arange(n) if t.positions is None else t.positions
    jobs = [(int(source[i]), t.ctx.frames["frame_id"].iloc[i], int(t.alphas[i]), *own[i], others[i][0])
            for i in range(n)]
    parts = chunked(pool, _background_chunk, jobs, 25, s=s, name=t.ctx.split, cfg=cfg, edges=edges)
    out = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    site = np.flatnonzero(weak)
    out.insert(0, "site", site)
    out.insert(1, "frame", refs["frame"].to_numpy()[site])
    return out


def background_balance(t: SplitTables, places: pd.DataFrame) -> pd.DataFrame:
    """How alike weak sites and their controls are, and how many sites have none.

    .. code-block:: python

        background_balance(t, places)[["kind", "alpha_mrad", "control", "unmatched_share"]]
    """
    refs, center = t.ctx.refs.iloc[places["site"].to_numpy()], np.asarray(CENTER, np.float64)
    kind = t.ctx.frames["kind"].to_numpy()[places["frame"].to_numpy()]
    rows = []
    for prefix, name in (("", "same radius and crowding"), ("band_", "also same contrast band")):
        at = places[[f"{prefix}row", f"{prefix}col"]].to_numpy(np.float64)
        d = pd.DataFrame({"kind": kind, "alpha_mrad": refs["alpha_mrad"].to_numpy().astype(int),
                          "matched": at[:, 0] >= 0, "site_radius_px": refs["radius_px"].to_numpy(),
                          "control_radius_px": np.hypot(*(at - center).T), "site_I": refs["measured_I"].to_numpy(),
                          "control_I": places[f"{prefix}I"].to_numpy(), "site_C": refs["measured_C"].to_numpy(),
                          "control_C": places[f"{prefix}C"].to_numpy()})
        base = d.groupby(["kind", "alpha_mrad"], as_index=False).agg(sites=("matched", "size"),
                                                                     matched=("matched", "sum"))
        middle = d[d["matched"]].groupby(["kind", "alpha_mrad"], as_index=False)[
            [c for c in d if c.startswith(("site_", "control_"))]].median()
        rows.append(base.merge(middle, how="left").assign(
            control=name, unmatched_share=1.0 - base["matched"] / base["sites"]))
    return pd.concat(rows, ignore_index=True)


def _proximity_chunk(jobs: list[tuple[Any, ...]], radii: Sequence[float]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for places, sets, logit in jobs:                       # places: (2, k, 2) sites and controls
        near = np.stack([[cKDTree(p).query(x)[0] if len(p) else np.full(len(x), np.inf) for x in places] for p in sets])
        strongest = np.full(places.shape[:2], -np.inf)
        if len(sets[1]) and places.shape[1]:
            tree = cKDTree(sets[1])
            for i, x in enumerate(places):
                strongest[i] = [logit[c].max(initial=-np.inf) for c in tree.query_ball_point(x, max(radii))]
        out.append((near, strongest))
    return out


def proximity_table(v: Scored, places: pd.DataFrame, pool: Executor | None = None) -> pd.DataFrame:
    """How often a candidate lies near weak sites and near their controls, by stage, tolerance, view and angle.

    The same statistic is applied to both: any candidate within the tolerance. It is not recall, which also needs an
    exclusive match. ``median_logit_*``: strongest surviving candidate within 2 px, where there is one.

    .. code-block:: python

        proximity_table(v, places)[["stage", "site_rate", "control_rate", "difference"]]
    """
    t, stages, radii = v.t, stage_points(v), (1.0, 2.0)
    refs, frames, n = t.ctx.refs, t.ctx.frames, len(t.ctx.frames)
    names = ("raw anchors", "refined", "refined, above cutoff")
    kept = v.table[v.table["suppressor_2"].to_numpy() < 0]
    logit = by_frame([kept["score"].to_numpy(np.float64)], kept["frame"].to_numpy(), n)
    rc, rows = refs[["row", "col"]].to_numpy(np.float64), []
    for prefix, control in (("", "same radius and crowding"), ("band_", "also same contrast band")):
        p = places[places[f"{prefix}row"].to_numpy() >= 0]
        site = p["site"].to_numpy()
        both = by_frame([rc[site], p[[f"{prefix}row", f"{prefix}col"]].to_numpy(np.float64)], p["frame"].to_numpy(), n)
        jobs = [(np.stack(both[i]), [stages[k][i] for k in names], logit[i][0]) for i in range(n)]
        found = chunked(pool, _proximity_chunk, jobs, 100, radii=radii)
        near = np.concatenate([f[0] for f in found], axis=2)                    # stage, site or control, place
        strongest = np.concatenate([f[1] for f in found], axis=1)
        base = pd.DataFrame({"kind": frames["kind"].to_numpy()[p["frame"].to_numpy()],
                             "alpha_mrad": refs["alpha_mrad"].to_numpy()[site].astype(int),
                             "family": frames["family"].to_numpy()[p["frame"].to_numpy()]})
        for group in ("weak", "visible_weak", "below_cutoff_weak"):
            member = refs[group].to_numpy(bool)[site]
            for (i, stage), radius in itertools.product(enumerate(names), radii):
                a, b = near[i] <= radius
                d = base.assign(site_rate=a, control_rate=b, only_site=a & ~b, only_control=b & ~a)[member]
                g = d.groupby(["kind", "alpha_mrad"], as_index=False).agg(
                    pairs=("site_rate", "size"), families=("family", "nunique"), site_rate=("site_rate", "mean"),
                    control_rate=("control_rate", "mean"), only_site=("only_site", "sum"),
                    only_control=("only_control", "sum"))
                rows.append(g.assign(control=control, group=group, stage=stage, radius_px=radius,
                                     difference=g["site_rate"] - g["control_rate"]))
            e = base.assign(site=np.where(np.isfinite(strongest[0]), strongest[0], np.nan),
                            control=np.where(np.isfinite(strongest[1]), strongest[1], np.nan))[member]
            m = e.groupby(["kind", "alpha_mrad"], as_index=False).agg(
                pairs=("site", "size"), median_logit_site=("site", "median"), median_logit_control=("control",
                                                                                                    "median"))
            rows.append(m.assign(control=control, group=group, stage="strongest logit within 2 px", radius_px=2.0))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Bright detections
# ---------------------------------------------------------------------------------------------------------------------


def _texture_chunk(jobs: list[tuple[int, int, np.ndarray]], s: Settings, name: str) -> list[np.ndarray]:
    """Standard deviation of the linear intensity over the disk footprint at some anchors of every frame."""
    part, kernels = S.opened(s, name)
    out = []
    for source, angle, anchors in jobs:
        geometry, offsets = geometric_mask(float(angle)), kernels.disks[angle]
        image = np.where(geometry, invert_window(part.window(source), kernels.offset, kernels.ceiling), np.nan)
        at = anchors[:, None] + offsets[None]
        inside = ((at >= 0) & (at < image.shape[0])).all(axis=2)
        at = np.clip(at, 0, image.shape[0] - 1)
        values = np.where(inside, image[at[..., 0], at[..., 1]], np.nan)
        enough = np.isfinite(values).mean(axis=1) >= kernels.support if len(values) else np.empty(0, bool)
        spread = np.full(len(anchors), np.nan)
        spread[enough] = np.nanstd(values[enough], axis=1)
        out.append(spread)
    return out


def bright_detections(v: Scored, pool: Executor | None = None) -> pd.DataFrame:
    """Every surviving measured-bright detection with its class, features and distance to the recall cutoff.

    ``above`` marks the list at the common recall of its kind of view. ``eligible``: a protected negative penalty of
    the Round 5 form could act on it (false, valid I and C, logit at least 0.01, no near duplicate, anchor and refined
    center outside the protected neighborhoods of accepted and unresolved sites).

    .. code-block:: python

        bright_detections(v, pool).query("above")["outcome"].value_counts()
    """
    s, t, rule = v.s, v.t, v.s.r5["penalty"]
    ev = v.ev[v.ev["bright"].to_numpy(bool)].reset_index(names="event")
    frames, n, frame = t.ctx.frames, len(t.ctx.frames), ev["frame"].to_numpy()
    refined, anchor = (ev[list(k)].to_numpy(np.float64) for k in (("row", "col"), ("anchor_row", "anchor_col")))
    status, unclear = ev["status"].to_numpy(), t.ctx.labels.unresolved
    near = {"accepted": nearest_site(frame, refined, t.ctx.refs, n),
            "unresolved": nearest_site(frame, refined, unclear, n)}
    margin = {"accepted": accepted_margin(float(rule["target_max"])), "unresolved": float(rule["unresolved_px"])}
    clear = (near["accepted"] > margin["accepted"]) & (near["unresolved"] > margin["unresolved"]) \
        & (nearest_site(frame, anchor, t.ctx.refs, n) > margin["accepted"]) \
        & (nearest_site(frame, anchor, unclear, n) > margin["unresolved"])
    neighbors, rc = np.zeros(len(ev), np.int64), t.ctx.refs[["row", "col"]].to_numpy(np.float64)
    source, pixel = np.arange(n) if t.positions is None else t.positions, anchor.astype(np.int64)
    jobs = []
    for i, ((a, b), (c, d)) in enumerate(zip(SC3.frame_bounds(frame, n), SC3.frame_bounds(
            t.ctx.refs["frame"].to_numpy(), n), strict=True)):
        jobs.append((int(source[i]), int(t.alphas[i]), pixel[a:b]))
        if b > a and d > c:
            neighbors[a:b] = cKDTree(rc[c:d]).query_ball_point(refined[a:b], float(
                s.r7["diagnostics"]["background"]["neighbor_px"]), return_length=True)
    texture = chunked(pool, _texture_chunk, jobs, 100, s=s, name=t.ctx.split)
    kernels = S.opened(s, t.ctx.split)[1]
    angle, rank = t.alphas[frame].astype(int), np.full(len(ev), np.nan)
    for a in np.unique(angle):
        rank[angle == a] = kernels.rank("I", int(a), ev["I"].to_numpy()[angle == a])
    false = status == FP
    return pd.DataFrame({
        "event": ev["event"], "frame": frame, "kind": frames["kind"].to_numpy()[frame], "alpha_mrad": angle,
        "thickness_A": frames["thickness_A"].to_numpy()[frame],
        "thickness_band": frames["thickness_band"].to_numpy()[frame], "family": frames["family"].to_numpy()[frame],
        "outcome": np.select([status == TP, false & ev["duplicate"].to_numpy(bool), false], ["true", "duplicate",
                                                                                            "false"], "ignored"),
        "brightest": ev["brightest"], "bright_C": ev["bright_C"], "logit": ev["logit"].astype(np.float64),
        "I": ev["I"], "C": ev["C"], "rank_I": rank, "texture": np.concatenate(texture) if texture else [],
        "radius_px": np.hypot(*(refined - np.asarray(CENTER, np.float64)).T),
        # A true detection does not count its own site as a neighbor.
        "neighbors": neighbors - (status == TP), "nearest_accepted_px": near["accepted"],
        "nearest_unresolved_px": near["unresolved"], "above": ev["above_recall"].to_numpy() >= 0,
        "above_prefix": ev["above_prefix"].to_numpy() >= 0,
        "eligible": false & clear & ev["valid_I"].to_numpy(bool) & ev["valid_C"].to_numpy(bool)
        & ~ev["near_duplicate"].to_numpy(bool) & (ev["logit"].to_numpy(np.float64) >= float(rule["min_logit"]))})


def bright_counts(v: Scored, bright: pd.DataFrame) -> pd.DataFrame:
    """Bright detections per class at the common recall, and the bright true sites found and missed there.

    .. code-block:: python

        bright_counts(v, bright).query("level == 'bright'")[["kind", "false", "duplicate", "true_sites_missed"]]
    """
    refs, frames = v.t.ctx.refs, v.t.ctx.frames
    per = frames.assign(alpha_mrad=frames["alpha_mrad"].astype(int)).groupby(["kind", "alpha_mrad"]).size()
    found = np.zeros(len(refs), bool)
    hit = (v.ev["above_recall"].to_numpy() >= 0) & (v.ev["status"].to_numpy() == TP)
    found[v.ev["ref"].to_numpy()[hit]] = True
    kind, angle = frames["kind"].to_numpy()[refs["frame"].to_numpy()], refs["alpha_mrad"].to_numpy().astype(int)
    rows = []
    for level, column in (("bright", None), ("very bright", "brightest"), ("bright in contrast", "bright_C")):
        own = bright[bright["above"] & (bright[column].to_numpy(bool) if column else True)]
        table = own.groupby(["kind", "alpha_mrad", "outcome"]).size().unstack(fill_value=0)
        member = refs[column or "bright"].to_numpy(bool)
        for (k, a), n in per.items():
            sites = member & (kind == k) & (angle == a)
            count = table.loc[(k, a)] if (k, a) in table.index else pd.Series(dtype=float)
            rows.append({"level": level, "kind": k, "alpha_mrad": a, "frames": int(n),
                         **{c: int(count.get(c, 0)) for c in BRIGHT_CLASSES}, "true_sites": int(sites.sum()),
                         "true_sites_found": int((sites & found).sum()),
                         "true_sites_missed": int((sites & ~found).sum())})
    return pd.DataFrame(rows)


def nearest_unused(wanted: np.ndarray, offered: np.ndarray) -> np.ndarray:
    """Index into ascending ``offered`` for every value, nearest first without replacement, -1 when none is left.

    Values are served in their given order; of two equally near offers the smaller one is taken.

    .. code-block:: python

        nearest_unused(np.array([5.0, 5.1]), np.array([4.0, 5.0, 9.0]))       # [1, 0]
    """
    n = len(offered)
    left, right = list(range(n + 1)), list(range(n + 1))       # next free offer at or below k - 1 / at or above k

    def free(links: list[int], k: int) -> int:
        while links[k] != k:
            links[k] = links[links[k]]
            k = links[k]
        return k

    out = np.full(len(wanted), -1, np.int64)
    for i, (x, start) in enumerate(zip(wanted.tolist(), np.searchsorted(offered, wanted).tolist(), strict=True)):
        low, high = free(left, start) - 1, free(right, start)
        if low < 0 and high >= n:
            break
        take = low if high >= n or (low >= 0 and x - offered[low] <= offered[high] - x) else high
        out[i] = take
        left[take + 1], right[take] = take, take + 1
    return out


def match_bright(bright: pd.DataFrame) -> pd.DataFrame:
    """Pairs of a bright false and a bright true detection of the same view, angle, thickness band and I class.

    Partners are sought in the same frame, then in the same family, then in any family; always the nearest I first,
    without replacement, false detections in order of decreasing score. ``true_event`` is -1 without a partner.

    .. code-block:: python

        match_bright(bright)["partner"].value_counts()
    """
    use = bright[bright["above"] & bright["outcome"].isin(("true", "false"))]
    use = use.assign(i_class=np.searchsorted(I_BINS, use["rank_I"].to_numpy(), side="right"))
    strata = ["kind", "alpha_mrad", "thickness_band", "i_class"]
    stratum = use.groupby(strata, sort=True).ngroup().to_numpy()
    false = np.flatnonzero((use["outcome"] == "false").to_numpy())
    true = np.flatnonzero((use["outcome"] == "true").to_numpy())
    false = false[np.lexsort((use["event"].to_numpy()[false], -use["logit"].to_numpy()[false]))]
    value, partner = use["I"].to_numpy(np.float64), np.full(len(use), -1, np.int64)
    how, taken = np.full(len(use), "none", object), np.zeros(len(use), bool)
    for name, own in (("same frame", use["frame"].to_numpy()), ("same family", use["family"].to_numpy()),
                      ("another family", np.zeros(len(use), np.int64))):
        key = stratum.astype(np.int64) * (int(own.max(initial=0)) + 1) + own
        a, b = false[partner[false] < 0], true[~taken[true]]
        if not len(a):
            break                                                                # everyone has a partner already
        b = b[np.lexsort((value[b], key[b]))]
        order = np.argsort(key[a], kind="stable")                                # keeps decreasing score in a group
        a = a[order]
        starts = np.flatnonzero(np.r_[True, key[a][1:] != key[a][:-1]])
        for i, j in zip(starts, np.r_[starts[1:], len(a)], strict=True):
            lo, hi = np.searchsorted(key[b], key[a[i]], side="left"), np.searchsorted(key[b], key[a[i]], side="right")
            pick = nearest_unused(value[a[i:j]], value[b[lo:hi]])
            got = pick >= 0
            chosen = b[lo:hi][pick[got]]
            partner[a[i:j][got]], how[a[i:j][got]], taken[chosen] = chosen, name, True
    event = use["event"].to_numpy()
    return use.iloc[false][["kind", "alpha_mrad", "thickness_band", "i_class", "frame", "family"]].assign(
        false_event=event[false], true_event=np.where(partner[false] >= 0, event[partner[false]], -1),
        partner=how[false]).reset_index(drop=True)


def bright_balance(bright: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Medians of every feature for matched bright false and true detections, and their standardized difference.

    .. code-block:: python

        bright_balance(bright, match_bright(bright)).query("feature == 'texture'")
    """
    rows, table = [], bright.set_index("event")
    for (k, a), g in pairs.groupby(["kind", "alpha_mrad"]):
        m = g[g["true_event"] >= 0]
        first, second = (table.loc[m[c].to_numpy()] for c in ("false_event", "true_event"))
        for f in BRIGHT_FEATURES:
            x, y = (d[f].to_numpy(np.float64) for d in (first, second))
            good = np.isfinite(x) & np.isfinite(y)
            spread = math.sqrt((x[good].var() + y[good].var()) / 2) if good.any() else 0.0
            rows.append({"kind": k, "alpha_mrad": a, "feature": f, "false_detections": len(g), "matched": len(m),
                         "unmatched_share": 1 - len(m) / len(g), "compared": int(good.sum()),
                         "median_false": float(np.median(x[good])) if good.any() else np.nan,
                         "median_true": float(np.median(y[good])) if good.any() else np.nan,
                         "standardized_difference": float((x[good] - y[good]).mean() / spread) if spread else np.nan})
    return pd.DataFrame(rows, columns=["kind", "alpha_mrad", "feature", "false_detections", "matched",
                                       "unmatched_share", "compared", "median_false", "median_true",
                                       "standardized_difference"])


def penalty_audit(v: Scored, bright: pd.DataFrame, reduction: float) -> pd.DataFrame:
    """Could a protected penalty reach the bright errors, and what could it cost?

    ``eligible_share``: bright counted errors at the common recall on which the penalty may act.
    ``already_rejected_share``: bright false candidates that the ranking keeps below the cutoff anyway.
    ``recall_at_risk``: bright true sites lost if bright detections were cut by score alone until ``reduction`` of the
    bright errors is gone, the worst case in which the network cannot tell the two apart.

    .. code-block:: python

        penalty_audit(v, bright, 0.15)[["kind", "eligible_share", "recall_at_risk"]]
    """
    refs, frames, rows = v.t.ctx.refs, v.t.ctx.frames, []
    kind = frames["kind"].to_numpy()
    wrong = bright["outcome"].isin(("false", "duplicate")).to_numpy()
    for k in KINDS:
        own, n = (bright["kind"] == k).to_numpy(), int((kind == k).sum())
        if not n:
            continue
        above = own & bright["above"].to_numpy(bool)
        errors, eligible = above & wrong, above & bright["eligible"].to_numpy(bool)
        score, right = bright["logit"].to_numpy(), above & (bright["outcome"] == "true").to_numpy()
        order = np.sort(score[errors])
        cut = order[min(math.ceil(reduction * len(order)), len(order) - 1)] if len(order) else -np.inf
        sites = int((refs["bright"].to_numpy(bool) & (kind[refs["frame"].to_numpy()] == k)).sum())
        rows.append({"kind": k, "frames": n, "bright_errors": int(errors.sum()),
                     "bright_errors_per_frame": errors.sum() / n, "eligible": int(eligible.sum()),
                     "eligible_per_frame": eligible.sum() / n, "eligible_share": eligible.sum() / max(errors.sum(), 1),
                     "eligible_families": len(np.unique(bright["family"].to_numpy()[eligible])),
                     "already_rejected_share": 1 - errors.sum() / max((own & wrong).sum(), 1),
                     "bright_true_sites": sites, "bright_true_recall": right.sum() / max(sites, 1),
                     "recall_at_risk": (right & (score < cut)).sum() / max(sites, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Lattice nodes
# ---------------------------------------------------------------------------------------------------------------------


def lattice_nodes(fit: Mapping[str, Any], inside: np.ndarray) -> np.ndarray:
    """Positions of all nodes of a fitted lattice whose nearest pixel lies in the mask.

    .. code-block:: python

        lattice_nodes(fit, geometric_mask(1.0)).shape
    """
    side = inside.shape[0] - 1
    corners = np.array(list(itertools.product((0.0, side), repeat=2)))
    index = (corners - fit["origin"]) @ np.linalg.inv(fit["basis"])
    low, high = np.floor(index.min(axis=0)).astype(int), np.ceil(index.max(axis=0)).astype(int)
    grid = np.stack(np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1), indexing="ij"), -1)
    nodes = grid.reshape(-1, 2) @ fit["basis"] + fit["origin"]
    pixel = np.rint(nodes).astype(int)
    nodes, pixel = (x[((pixel >= 0) & (pixel <= side)).all(axis=1)] for x in (nodes, pixel))
    return nodes[inside[pixel[:, 0], pixel[:, 1]]]


def lattice_frame(points: np.ndarray, scores: np.ndarray, sites: np.ndarray, unclear: np.ndarray, alpha: float,
                  cfg: Mapping[str, Any], d: Mapping[str, Any], clear: float, rng: np.random.Generator
                  ) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    """One label-free lattice, the distance of every site to it, and its empty nodes with a gap position for each.

    A location is judged by a lattice fitted without the detections within 5 px of it, wherever one of those was an
    anchor. Without such a fit it is NaN (not assessable), never off the lattice. A gap position is a pixel at most
    4 px from its node, more than 2 px from every node and at least 3 px from all sites.

    .. code-block:: python

        record, distance, nodes = lattice_frame(points, scores, sites, unclear, 2.0, cfg, d, 3.0, rng)
    """
    fit = fit_lattice(points, scores, cfg)
    record = {k: fit.get(k, np.nan) for k in ("reason", "n_anchors", "support_z", "heldout_fraction", "heldout_z",
                                              "chance", "rms")}
    nodes = {k: np.empty((0, 2)) for k in ("empty", "gap")}
    distance = np.full(len(sites), np.nan)
    if fit["reason"] != "ok":
        return record | {"nodes": 0, "occupied": 0, "uncertain": 0, "empty": 0, "unassessable": 0}, distance, nodes
    cache: dict[bytes, dict[str, Any]] = {}

    def without(place: np.ndarray) -> dict[str, Any]:
        near = np.hypot(*(points - place).T) <= float(d["neighborhood_px"])
        if not near[fit["anchors"]].any():
            return fit
        key = np.packbits(near).tobytes()
        if key not in cache:
            cache[key] = fit_lattice(points[~near], scores[~near], cfg)
        return cache[key]

    for i, place in enumerate(sites):
        other = without(place)
        if other["reason"] == "ok":
            distance[i] = _distance(place[None], other["origin"], other["basis"])[0][0]
    inside, tree = geometric_mask(float(alpha)), {k: cKDTree(x) if len(x) else None for k, x in (
        ("sites", sites), ("unclear", unclear))}

    def far(x: np.ndarray, name: str) -> np.ndarray:
        return tree[name].query(x)[0] > clear if tree[name] is not None else np.ones(len(x), bool)

    every = lattice_nodes(fit, inside)
    free, certain = far(every, "sites"), far(every, "unclear")
    record |= {"nodes": len(every), "occupied": int((~free).sum()), "uncertain": int((free & ~certain).sum())}
    pixels = np.argwhere(inside).astype(np.float64)
    pixels = pixels[far(pixels, "sites") & far(pixels, "unclear")]
    between = cKDTree(every).query(pixels)[0] > max(d["sensitivity_px"]) if len(pixels) else np.empty(0, bool)
    pixels = pixels[between]
    gaps = cKDTree(pixels) if len(pixels) else None
    used, empty, gap, lost = np.zeros(len(pixels), bool), [], [], 0
    for place in every[free & certain]:
        other = without(place)
        moved = _distance(place[None], other["origin"], other["basis"]) if other["reason"] == "ok" else None
        if moved is None or moved[0][0] > float(d["near_px"]):
            lost += 1
            continue
        empty.append(moved[1][0] @ other["basis"] + other["origin"])
        around = np.asarray(gaps.query_ball_point(place, float(d["control_px"])) if gaps else [], np.int64)
        around = around[~used[around]]
        choice = around[rng.integers(len(around))] if len(around) else -1
        if choice >= 0:
            used[choice] = True
        gap.append(pixels[choice] if choice >= 0 else np.full(2, np.nan))
    nodes = {"empty": np.array(empty).reshape(-1, 2), "gap": np.array(gap).reshape(-1, 2)}
    return record | {"empty": len(empty), "unassessable": lost}, distance, nodes


def _lattice_chunk(jobs: list[tuple[Any, ...]], cfg: Mapping[str, Any], d: Mapping[str, Any], clear: float,
                   experiment: str) -> list[Any]:
    return [lattice_frame(*rest, cfg, d, clear, np.random.default_rng(stream_seed(experiment, 0, "gaps", name)))
            for name, *rest in jobs]


def lattice_panel(v: Scored, positions: np.ndarray, pool: Executor | None = None) -> dict[str, Any]:
    """Lattices of the diagnostic panel from the surviving detections of one fit.

    .. code-block:: python

        mapping = lattice_panel(load_scored(s, "Original", 0, pool), panel, pool)
        mapping["fits"]["reason"].value_counts()
    """
    s, t, n = v.s, v.t, len(v.t.ctx.frames)
    kept = v.table[v.table["suppressor_2"].to_numpy() < 0]
    refs, unclear = t.ctx.refs, t.ctx.labels.unresolved
    points = by_frame([kept[["row", "col"]].to_numpy(np.float64), kept["score"].to_numpy(np.float64)],
                      kept["frame"].to_numpy(), n)
    sites = by_frame([refs[["row", "col"]].to_numpy(np.float64), np.arange(len(refs))], refs["frame"].to_numpy(), n)
    others = by_frame([unclear[["row", "col"]].to_numpy(np.float64)], unclear["frame"].to_numpy(), n)
    jobs = [(t.ctx.frames["frame_id"].iloc[i], *points[i], sites[i][0], others[i][0], float(t.alphas[i]))
            for i in positions]
    found = chunked(pool, _lattice_chunk, jobs, 2, cfg=s.r5["lattice"], d=s.r7["diagnostics"]["lattice"],
                    clear=float(s.r7["diagnostics"]["background"]["clear_px"]), experiment=s.r7["experiment_id"])
    fits = pd.DataFrame([f[0] for f in found]).assign(
        frame=positions, kind=t.ctx.frames["kind"].to_numpy()[positions], alpha_mrad=t.alphas[positions].astype(int))
    rows = {"site": np.concatenate([sites[i][1] for i in positions]),
            "distance_px": np.concatenate([f[1] for f in found])}
    nodes = {k: [f[2][k] for f in found] for k in ("empty", "gap")}
    return {"fits": fits, "sites": pd.DataFrame(rows), "nodes": nodes, "positions": np.asarray(positions)}


def standardized_gap(near: np.ndarray, found: np.ndarray, strata: np.ndarray) -> tuple[float, float]:
    """Recall near nodes minus recall off nodes at equal strata, and the share of off-node sites this covers.

    Strata count by their off-node sites; strata without a near-node site are left out.

    .. code-block:: python

        standardized_gap(near, found, strata)[0]
    """
    t = pd.DataFrame({"s": strata, "near": near, "found": found.astype(float)})
    g = t.groupby(["s", "near"])["found"].agg(["mean", "size"]).unstack("near")
    if len(g.columns) < 4:
        return math.nan, 0.0
    both = g[("size", True)].notna() & g[("size", False)].notna()
    weight = g.loc[both, ("size", False)]
    if not len(weight):
        return math.nan, 0.0
    gap = float((weight * (g.loc[both, ("mean", True)] - g.loc[both, ("mean", False)])).sum() / weight.sum())
    return gap, float(weight.sum() / (~near).sum())


def lattice_tables(v: Scored, mapping: Mapping[str, Any], outcomes: pd.DataFrame, name: str
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recall of sites near and off the lattice, and predictions at its empty nodes and in its gaps.

    .. code-block:: python

        recall, empty = lattice_tables(v, mapping, outcomes, "fixed, Original seed 0")
    """
    refs, d, frames = v.t.ctx.refs, v.s.r7["diagnostics"]["lattice"], v.t.ctx.frames
    own = mapping["sites"]
    r = refs.iloc[own["site"].to_numpy()]
    kind = frames["kind"].to_numpy()[r["frame"].to_numpy()]
    rank = np.select([~r["valid_I"], r["brightest"], r["bright"]], [0, 3, 2], 1)
    crowd = np.searchsorted([2.5, 4.0, 10.0], r["separation_px"].to_numpy(), side="right")
    strata = pd.DataFrame({"a": r["alpha_mrad"].to_numpy(), "i": rank, "w": r["weak"].to_numpy(bool), "c": crowd})
    code = strata.groupby(["a", "i", "w", "c"]).ngroup().to_numpy()
    found, distance = outcomes["stage_prefix"].to_numpy()[own["site"].to_numpy()] == 0, own["distance_px"].to_numpy()
    recall, empty, known = [], [], np.isfinite(distance)
    chosen = stage_points(v)["refined, above cutoff"]
    for radius, k in itertools.product((d["near_px"], *d["sensitivity_px"]), KINDS):
        use = known & (kind == k)
        near = distance[use] <= radius
        gap, covered = standardized_gap(near, found[use], code[use])
        recall.append({"mapping": name, "kind": k, "radius_px": radius, "near_sites": int(near.sum()),
                       "off_sites": int((~near).sum()), "not_assessable_sites": int((~known & (kind == k)).sum()),
                       "recall_near": float(found[use][near].mean()) if near.any() else np.nan,
                       "recall_off": float(found[use][~near].mean()) if (~near).any() else np.nan,
                       "difference_at_equal_strata": gap, "off_sites_compared": covered})
        rows = [i for i, p in enumerate(mapping["positions"]) if frames["kind"].iloc[p] == k]
        hits, count = {"empty": 0, "gap": 0}, 0
        for i in rows:
            places = {x: mapping["nodes"][x][i] for x in hits}
            paired = np.isfinite(places["gap"]).all(axis=1) if len(places["gap"]) else np.empty(0, bool)
            count += int(paired.sum())
            points = chosen[mapping["positions"][i]]
            if len(points) and paired.any():
                for x in hits:
                    hits[x] += int((cKDTree(points).query(places[x][paired])[0] <= radius).sum())
        f = mapping["fits"].iloc[rows]
        empty.append({"mapping": name, "kind": k, "radius_px": radius, "frames": len(f), "fitted": int(
            (f["reason"] == "ok").sum()), **{x: int(f[x].sum()) for x in ("nodes", "occupied", "uncertain", "empty",
                                                                          "unassessable")}, "compared_nodes": count,
                      "node_rate": hits["empty"] / count if count else np.nan,
                      "gap_rate": hits["gap"] / count if count else np.nan})
    return pd.DataFrame(recall), pd.DataFrame(empty)


# ---------------------------------------------------------------------------------------------------------------------
# Query slots
# ---------------------------------------------------------------------------------------------------------------------


def ceiling(counts: np.ndarray, queries: int, top: int | None = None) -> dict[str, float]:
    """Largest possible recall with a fixed number of query slots per frame, and the share of overflowing frames.

    Free slots of one frame cannot serve another. ``top`` is the limit of a decoder that keeps fewer detections.

    .. code-block:: python

        ceiling(np.array([1, 9]), 5)["ceiling"]        # 0.6
    """
    slots, counts = queries if top is None else min(queries, top), np.asarray(counts)
    total = counts.sum()
    return {"effective_slots": slots, "ceiling": float(np.minimum(counts, slots).sum() / total) if total else math.nan,
            "overflow": float((counts > slots).mean()) if len(counts) else math.nan}


def capacity_tables(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sites per frame of all retained training frames, and the ceiling of every query number, by view, angle, density.

    .. code-block:: python

        counts, ceilings = capacity_tables(s)
    """
    part, _ = S.opened(s, "train")
    cache = part.labels.cache
    accepted, unclear = (np.diff(np.asarray(cache.array(f"{k}_offsets"))) for k in ("peak", "unresolved"))
    edges = np.asarray(s.r5["evaluation"]["crowding_edges"], float)
    level = np.searchsorted(edges, accepted, side="right") - 1
    names = [*(f"{a:g}-{b:g}" for a, b in itertools.pairwise(edges)), f">={edges[-1]:g}"]
    kind, angle = part.frames["kind"].to_numpy(), part.frames["alpha_mrad"].to_numpy().astype(int)
    scopes = {("all", "all"): np.ones(len(kind), bool)}
    scopes |= {("view", k): kind == k for k in KINDS} | {("angle", str(a)): angle == a for a in np.unique(angle)}
    scopes |= {("view and angle", f"{k} {a}"): (kind == k) & (angle == a) for k in KINDS for a in np.unique(angle)}
    scopes |= {("accepted sites", names[i]): level == i for i in np.unique(level)}
    counts, rows = [], []
    for (division, value), use in scopes.items():
        if not use.any():
            continue
        for target, n in (("accepted", accepted[use]), ("accepted and unresolved", (accepted + unclear)[use])):
            base = {"division": division, "value": value, "target": target, "frames": int(use.sum())}
            counts.append(base | count_summary(n))
            rows += [base | {"queries": q} | ceiling(n, q) for q in s.r7["diagnostics"]["queries"]]
    return pd.DataFrame(counts), pd.DataFrame(rows)


def count_summary(n: np.ndarray) -> dict[str, float]:
    """Total, mean and quantiles of counts per frame.

    .. code-block:: python

        count_summary(np.array([1, 9]))["max"]        # 9.0
    """
    if not len(n):
        return {"total": 0.0}
    q = np.quantile(n, [0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"total": float(np.sum(n)), "mean": float(np.mean(n)), "min": float(np.min(n)),
            **dict(zip(("q05", "q25", "median", "q75", "q95", "q99"), q.tolist(), strict=True)),
            "max": float(np.max(n))}


def training_proposals(s: Settings, arm: str, seed: int, pool: Executor | None = None) -> pd.DataFrame:
    """Raw maxima and duplicate detections per frame on the fixed panel of detector-training frames.

    .. code-block:: python

        training_proposals(s, "Mixed", 0).groupby(["kind", "alpha_mrad"])["maxima"].median()
    """
    panel = pd.read_parquet(s.layout.manifest / "training.parquet").sort_values("frame", ignore_index=True)
    table, labels = pd.read_parquet(proposals_path(s, arm, seed, "training")), S.opened(s, "train")[0].labels
    where = {int(f): i for i, f in enumerate(panel["frame"])}
    tables = []
    for t in (labels.references, labels.unresolved):
        own = t[t["frame"].isin(panel["frame"])]
        tables.append(own[["row", "col"]].assign(frame=own["frame"].map(where).to_numpy()).reset_index(drop=True))
    table = table.assign(frame=table["frame"].map(where).to_numpy())
    kept = SC3.ranked(table[table["suppressor_2"].to_numpy() < 0], "score")
    ev, e = SC3.match_split(kept, *tables, len(panel), 2.0, 2.0, pool), s.r5["evaluation"]
    near = nearest_site(ev["frame"].to_numpy(), ev[["row", "col"]].to_numpy(np.float64), tables[0], len(panel))
    beside = (ev["status"].to_numpy() == FP) & (near <= float(e["match_radius_px"]))
    n = len(panel)
    return panel.assign(accepted=np.bincount(tables[0]["frame"], minlength=n),
                        unresolved=np.bincount(tables[1]["frame"], minlength=n),
                        maxima=np.bincount(table["frame"], minlength=n), duplicates=np.bincount(
                            ev["frame"].to_numpy()[beside], minlength=n))


def matching_cost(sizes: Sequence[Sequence[int]], repeats: int = 3) -> pd.DataFrame:
    """Seconds and memory of one optimal assignment between queries and synthetic centers (a sparse to a dense frame).

    .. code-block:: python

        matching_cost([[300, 100], [2400, 1500]])["assignment_seconds"]
    """
    rng, rows = np.random.default_rng(0), []
    for queries, sites in sizes:
        seconds = []
        for _ in range(repeats):
            centers = rng.uniform(4, 251, (sites, 2))
            guess = np.concatenate([centers + rng.normal(0, 1.5, centers.shape), rng.uniform(4, 251, (
                max(queries - sites, 0), 2))])[:queries]
            start = time.perf_counter()
            cost = np.abs(guess[:, None] - centers[None]).sum(axis=2) - rng.uniform(0, 1, queries)[:, None]
            built = time.perf_counter()
            linear_sum_assignment(cost)
            seconds.append((built - start, time.perf_counter() - built))
        build, assign = np.median(seconds, axis=0)
        rows.append({"queries": queries, "sites": sites, "cost_matrix_seconds": float(build),
                     "assignment_seconds": float(assign), "cost_matrix_bytes": queries * sites * 8})
    return pd.DataFrame(rows)


def memory_estimate(queries: Sequence[int], layers: int = 6, heads: int = 8, width: int = 256) -> pd.DataFrame:
    """Float32 bytes per frame of a set decoder: arithmetic from its shapes, not a measurement.

    Self-attention keeps ``heads x Q x Q`` weights per layer; cross-attention samples 4 points on 3 levels per head.
    ``dense_masks_avoided`` is what one 256 x 256 mask per query would add.

    .. code-block:: python

        memory_estimate([900])["self_attention_bytes"]
    """
    pyramid = 4 * width * (128**2 + 64**2 + 32**2)
    return pd.DataFrame([{
        "queries": q, "self_attention_bytes": 4 * layers * heads * q * q,
        "cross_attention_bytes": 4 * layers * heads * q * 3 * 4 * (1 + width // heads),
        "query_features_bytes": 4 * layers * q * width, "image_features_bytes": pyramid,
        "dense_masks_avoided_bytes": 4 * q * 256 * 256} for q in queries])


__all__ = ["BRIGHT_CLASSES", "BRIGHT_FEATURES", "background_balance", "background_locations", "bright_balance",
           "bright_counts", "bright_detections", "capacity_tables", "ceiling", "contrast_band", "contrast_table",
           "count_summary", "lattice_frame", "lattice_nodes", "lattice_panel", "lattice_tables", "match_bright",
           "matching_cost", "memory_estimate", "nearest_unused", "penalty_audit", "pick_background", "proximity_table",
           "standardized_gap", "training_proposals", "visibility_table"]
