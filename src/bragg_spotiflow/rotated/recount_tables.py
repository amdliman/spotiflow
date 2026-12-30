"""The detailed tables of a run, rebuilt from its saved lists for the comparison with what was exported.

A second implementation, like :mod:`~bragg_spotiflow.round7.reference`: it shares no code with the scoring and knows it
only through its files. First every saved match is compared with an independent one: the outcome, the site, its
distance, the score and the flags of every detection at every matching radius, whether each site had any candidate, and
every close pair. The tables of counts, center errors, flow changes, rescued sites and rescued pairs are then rebuilt
from these verified matches.

Integers, names and truth values must be equal and undefined cells must be undefined on both sides. Distances and
shares may differ by :data:`TOLERANCE`, because both sides compute them in 64-bit floats in another order. A missing, an
additional or a repeated row and a column that nobody recounted are errors too.

.. code-block:: python

    differences("flow", flow_again(root, "ordinary", 0, 1.0, cutoffs, (2.5, 4.0)), saved, KEYS["flow"])        # []
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.round7 import reference as R

TOLERANCE = 1e-9                                                # pixels for distances, otherwise a share
ANGLES = (1, 2, 4)
SCOPES = tuple(f"{k}{end}" for k in "ZF" for end in ("", *(f"_{a}" for a in ANGLES)))
FALLBACKS = {1: "offset_too_long", 2: "flow_not_finite", 3: "outside_grid", 4: "beam_or_border"}
LIST = ["system", "seed", "scope"]
KEYS = {"counts": LIST, "center_errors": LIST, "flow": [*LIST, "radius_px"],
        "rescues": ["system", "seed", "base_seed", "view", "angle", "visibility", "spotiflow_candidate",
                    "own_candidate"],
        "pair_rescues": [*LIST, "base_seed", "group"]}
Cutoffs = Mapping[str, float]


# ---------------------------------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------------------------------


def differences(name: str, mine: pd.DataFrame, saved: pd.DataFrame, keys: Sequence[str],
                tolerance: float = TOLERANCE) -> list[str]:
    """What a published table states differently from its recount, one line per kind of difference.

    .. code-block:: python

        differences("flow", again, pd.read_parquet(path), KEYS["flow"])        # []
    """
    keys, out = list(keys), []
    if set(mine.columns) != set(saved.columns):
        return [f"{name}: other columns {sorted(set(mine.columns) ^ set(saved.columns))}"]
    if repeated := int(saved.duplicated(keys).sum()):
        return [f"{name}: {repeated} repeated rows"]
    both = mine.merge(saved, on=keys, how="outer", suffixes=("", " (saved)"), indicator="where")
    for side, text in (("left_only", "missing"), ("right_only", "additional")):
        if count := int((both["where"] == side).sum()):
            first = both.loc[both["where"] == side, keys].iloc[0].to_dict()
            out.append(f"{name}: {count} {text} rows, first {first}")
    both = both[both["where"] == "both"]
    for column in (c for c in mine.columns if c not in keys):
        a, b = both[column], both[f"{column} (saved)"]
        wrong = (~np.isclose(a.to_numpy(np.float64), b.to_numpy(np.float64), rtol=0, atol=tolerance, equal_nan=True)
                 if mine[column].dtype.kind == "f" else a.to_numpy() != b.to_numpy())
        if wrong.any():
            row = both[wrong].iloc[0]
            out.append(f"{name}: {column} differs in {int(wrong.sum())} rows, first {row[keys].to_dict()}: "
                       f"{row[f'{column} (saved)']} instead of {row[column]}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Matches of some frames
# ---------------------------------------------------------------------------------------------------------------------


def nearest(detections: pd.DataFrame, data: Mapping[str, Any], frames: Sequence[int]
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance of every detection to the closest site and to the closest unresolved site, and of every site to the
    closest detection, from all distances in the frame; infinite if there is none.

    .. code-block:: python

        nearest(own, data, range(100))[2] <= 2.0        # sites with any candidate in reach
    """
    tables = (detections, data["sites"], data["unresolved"])
    points = [t[["row", "col"]].to_numpy(np.float64) for t in tables]
    edges = [np.searchsorted(t["frame"].to_numpy(), [np.asarray(frames), np.asarray(frames) + 1]) for t in tables]
    to_site, to_unresolved, to_detection = (np.full(len(points[k]), np.inf) for k in (0, 0, 1))
    for i in range(len(frames)):
        d, s, u = (slice(int(e[0][i]), int(e[1][i])) for e in edges)
        for own, other, forward, backward in ((d, s, to_site, to_detection), (d, u, to_unresolved, None)):
            others = points[1 if backward is not None else 2][other]
            if own.stop == own.start or not len(others):
                continue
            gap = np.sqrt((points[0][own][:, None, 0] - others[None, :, 0]) ** 2
                          + (points[0][own][:, None, 1] - others[None, :, 1]) ** 2)
            forward[own] = gap.min(axis=1)
            if backward is not None:
                backward[other] = gap.min(axis=0)
    return to_site, to_unresolved, to_detection


def events_again(own: pd.DataFrame, matched: pd.DataFrame, near: Sequence[np.ndarray], radius: float, offset: int
                 ) -> pd.DataFrame:
    """The saved columns of every surviving detection. ``offset`` is the row of the first site in the whole table.

    A false positive is a duplicate if any site lies in its reach: it must have been taken by a better detection.

    .. code-block:: python

        events_again(own, matched, nearest(own, data, chosen), 2.0, 0)["duplicate"].sum()
    """
    d, status = matched["detection"].to_numpy(), matched["status"].to_numpy()
    site, beside = matched["site"].to_numpy(), (near[0][d] <= radius) | (near[1][d] <= 2.0)
    return pd.DataFrame({
        "frame": matched["frame"].to_numpy(), "site": own["site"].to_numpy()[d], "status": status,
        "ref": np.where(site >= 0, site + offset, -1), "dist": matched["distance"].to_numpy(np.float64),
        "logit": own["score"].to_numpy(np.float64)[d], "refinement": own["status"].to_numpy()[d],
        "duplicate": (status == R.FALSE) & beside})


def flags_again(saved: pd.DataFrame, data: Mapping[str, Any]) -> pd.DataFrame:
    """Brightness classes of saved detections from their intensity, their contrast and the frozen limits.

    .. code-block:: python

        flags_again(saved, data)["bright"].mean()
    """
    angle = data["frames"]["alpha_mrad"].to_numpy()[saved["frame"].to_numpy()].astype(int)
    out = saved[["frame", "site"]].copy()
    for name, kind, level in (("bright", "I", "p90"), ("brightest", "I", "p99"), ("bright_C", "C", "p90")):
        limit = {a: float(data["limits"][str(a)][kind][level]) for a in np.unique(angle).tolist()}
        value = saved[kind].to_numpy(np.float64)
        out[name] = np.isfinite(value) & (np.nan_to_num(value) >= np.array([limit[a] for a in angle.tolist()]))
    return out.assign(valid_I=np.isfinite(saved["I"].to_numpy(np.float64)))


def match_problems(root: Path, name: str, end: str, radius: float, own: pd.DataFrame, matched: pd.DataFrame,
                   near: Sequence[np.ndarray], data: Mapping[str, Any], span: tuple[int, int, int]) -> list[str]:
    """Compare the saved matches of some frames at one radius; ``span`` is ``(first, last, offset)``.

    .. code-block:: python

        match_problems(root, "ordinary-s0", "_1px", 1.0, own, matched, near, data, (0, 100, 0))        # []
    """
    first, last, offset = span
    again, what = events_again(own, matched, near, radius, offset), f"matches of {name}{end}"
    saved = R.read_range(root / "matches" / f"{name}_primary{end}.parquet", first, last)
    # For an ignored detection the scoring keeps the distance to the unresolved site, which no table uses.
    saved["dist"] = saved["dist"].where(saved["status"] == R.TRUE)
    out = differences(what, again, saved[list(again.columns)], ["frame", "site"])
    flags = flags_again(saved, data)
    return out + differences(what, flags, saved[list(flags.columns)], ["frame", "site"])


def outcome_problems(root: Path, name: str, own: pd.DataFrame, matched: pd.DataFrame, near: Sequence[np.ndarray],
                     data: Mapping[str, Any], cutoffs: Cutoffs, offset: int) -> list[str]:
    """Compare the saved outcome of every site of some frames at the real cutoffs, with its candidate within 2 px.

    .. code-block:: python

        outcome_problems(root, "ordinary-s0", own, matched, near, data, {"Z": 0.3, "F": 0.2}, 0)        # []
    """
    hit = matched[matched["status"] == R.TRUE]
    limit = data["frames"]["kind"].map(cutoffs).to_numpy(np.float64)[hit["frame"].to_numpy()]
    hit = hit[own["score"].to_numpy(np.float64)[hit["detection"].to_numpy()] >= limit]
    distance = np.full(len(data["sites"]), np.nan)
    distance[hit["site"].to_numpy()] = hit["distance"].to_numpy()
    rows = np.arange(offset, offset + len(distance))
    again = pd.DataFrame({"row": rows, "found": np.isfinite(distance), "distance": distance,
                          "candidate": near[2] <= 2.0})
    saved = pd.read_parquet(root / "matches" / f"{name}_primary_sites.parquet").iloc[offset:offset + len(distance)]
    return differences(f"sites of {name}", again, saved.assign(row=rows[:len(saved)]), ["row"])


def pair_problems(root: Path, data: Mapping[str, Any], span: tuple[int, int, int], longest: float) -> list[str]:
    """Compare the saved close pairs of some frames, up to and including ``longest`` pixels, with all distances.

    .. code-block:: python

        pair_problems(root, data, (0, 100, 0), 5.0)        # []
    """
    first, last, offset = span
    again = R.close_pairs(data, 0.0, float(np.nextafter(longest, np.inf)))
    again = again.assign(a=again["a"] + offset, b=again["b"] + offset).rename(columns={"separation": "separation_px"})
    saved = R.read_range(root / "pairs" / "primary.parquet", first, last)
    return differences("close pairs", again, saved[list(again.columns)], ["frame", "a", "b"])


# ---------------------------------------------------------------------------------------------------------------------
# Tables of the whole run
# ---------------------------------------------------------------------------------------------------------------------


def quantile(values: np.ndarray, q: float) -> float:
    """Linear interpolation between the two closest ranks; NaN of nothing.

    .. code-block:: python

        quantile(np.array([1.0, 2.0, 4.0]), 0.75)        # 3.0
    """
    if not len(values):
        return math.nan
    ordered, at = np.sort(values), q * (len(values) - 1)
    low = min(math.floor(at), len(values) - 1)
    high = min(low + 1, len(values) - 1)
    return float(ordered[low] + (at - low) * (ordered[high] - ordered[low]))


def average(values: np.ndarray) -> float:
    """Mean, or NaN of nothing.

    .. code-block:: python

        average(np.array([1.0, 3.0]))        # 2.0
    """
    return float(values.sum() / len(values)) if len(values) else math.nan


def totals(place: pd.DataFrame, flags: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Integer sums of some flags in every view and in every view and angle; ``place`` holds both for every row.

    .. code-block:: python

        totals(place, {"found": found}).loc["Z_4", "found"]
    """
    table = pd.DataFrame({"view": place["view"].to_numpy(), "angle": place["angle"].to_numpy(),
                          **{k: np.asarray(v).astype(np.int64) for k, v in flags.items()}})
    fine = table.groupby(["view", "angle"]).sum()
    fine.index = [f"{k}_{a}" for k, a in fine.index]
    whole = table.drop(columns="angle").groupby("view").sum()
    return pd.concat([whole, fine]).reindex(SCOPES, fill_value=0)


def frame_places(root: Path) -> pd.DataFrame:
    """View, angle and family of every frame.

    .. code-block:: python

        frame_places(root)["view"].value_counts()
    """
    t = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["kind", "alpha_mrad", "family"])
    return pd.DataFrame({"view": t["kind"], "angle": t["alpha_mrad"].astype(int), "family": t["family"]})


def in_scope(place: pd.DataFrame, scope: str) -> np.ndarray:
    """Rows of a view, or of a view and angle.

    .. code-block:: python

        in_scope(frame_places(root), "F_2")
    """
    view, _, angle = scope.partition("_")
    return (place["view"] == view).to_numpy() & ((place["angle"] == int(angle)).to_numpy() if angle else True)


def site_groups(root: Path) -> pd.DataFrame:
    """Every accepted site with its place, strength and the groups of the count table, derived from rank and contrast.

    .. code-block:: python

        site_groups(root)["strong_decile"].mean()
    """
    t = pd.read_parquet(root / "references" / "primary_sites.parquet",
                        columns=["frame", "ordinal", "I_G", "measured_I", "measured_C"])
    limits = json.loads((root / "calibration" / "calibration.json").read_text())["angles"]
    place = frame_places(root).iloc[t["frame"].to_numpy()].reset_index(drop=True)
    order = t.assign(row=np.arange(len(t))).sort_values(["frame", "I_G", "ordinal"], ascending=[True, False, True])
    share = np.empty(len(t))
    group = order.groupby("frame")["row"]
    share[order["row"].to_numpy()] = (group.cumcount() + 0.5) / group.transform("size")
    contrast, defined = t["measured_C"].to_numpy(np.float64), np.isfinite(t["measured_C"].to_numpy(np.float64))
    faint = place["angle"].map({int(a): v["visible_threshold_C"] for a, v in limits.items()}).to_numpy(np.float64)
    strong = place["angle"].map({int(a): v["I"]["p90"] for a, v in limits.items()}).to_numpy(np.float64)
    visible, weak = defined & (np.nan_to_num(contrast) > faint), share > 0.75
    bright = np.nan_to_num(t["measured_I"].to_numpy(np.float64), nan=-np.inf) >= strong
    return place.assign(
        frame=t["frame"].to_numpy(), strength=t["I_G"].to_numpy(np.float64), defined=defined, weak=weak,
        strong_quarter=share <= 0.25, quarter_2=(share > 0.25) & (share <= 0.5),
        quarter_3=(share > 0.5) & (share <= 0.75), strong_decile=share <= 0.1, visible=visible,
        visible_weak=visible & weak, below_cutoff_weak=weak & defined & ~visible, undefined_weak=weak & ~defined,
        bright_ref=bright)


GROUPS = ("weak", "strong_quarter", "quarter_2", "quarter_3", "strong_decile", "visible", "visible_weak",
          "below_cutoff_weak", "undefined_weak", "bright_ref")


def listed(root: Path, name: str, end: str, cutoffs: Cutoffs, frames: pd.DataFrame, columns: Sequence[str]
           ) -> pd.DataFrame:
    """Saved detections at or above the cutoff of their view.

    .. code-block:: python

        listed(root, "ordinary-s0", "", {"Z": 0.3, "F": 0.2}, frame_places(root), ["dist"])
    """
    t = pd.read_parquet(root / "matches" / f"{name}_primary{end}.parquet",
                        columns=["frame", "site", "logit", "status", "ref", *columns])
    limit = frames["view"].map(cutoffs).to_numpy(np.float64)[t["frame"].to_numpy()]
    return t[t["logit"].to_numpy(np.float64) >= limit].reset_index(drop=True)


def found_sites(t: pd.DataFrame, n: int) -> np.ndarray:
    """Distance at which each of ``n`` sites was found, NaN where it was not.

    .. code-block:: python

        found_sites(listed(...), len(sites))
    """
    hit, out = t[t["status"] == R.TRUE], np.full(n, np.nan)
    out[hit["ref"].to_numpy()] = hit["dist"].to_numpy(np.float64)
    return out


def ratio(a: float, b: float) -> float:
    """``a / b``, NaN without a denominator.

    .. code-block:: python

        ratio(1, 0)        # nan
    """
    return a / b if b else math.nan


def counts_again(root: Path, system: str, seed: int, cutoffs: Cutoffs, band: Sequence[float]
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of ``counts`` and of ``center_errors`` of one list.

    .. code-block:: python

        counts_again(root, "ordinary", 0, {"Z": 0.3, "F": 0.2}, (45, 55))[0].set_index("scope").loc["Z", "tp"]
    """
    frames, sites = frame_places(root), site_groups(root)
    flags = ["duplicate", "bright", "brightest", "bright_C", "valid_I"]
    t = listed(root, f"{system}-s{seed}", "", cutoffs, frames, ["dist", *flags])
    distance = found_sites(t, len(sites))
    found, status = np.isfinite(distance), t["status"].to_numpy()
    false = status == R.FALSE
    own = totals(frames.iloc[t["frame"].to_numpy()], {
        "detections": np.ones(len(t)), "tp": status == R.TRUE, "fp": false, "ignored": status == R.IGNORED,
        "duplicates": t["duplicate"], "undefined_fp": false & ~t["valid_I"].to_numpy(bool),
        **{f"{k}_fp": false & t[k].to_numpy(bool) for k in flags[1:4]}})
    members = totals(sites, {"sites": np.ones(len(sites)), **{f"{g}_{end}": sites[g].to_numpy(bool) & have
                     for g in GROUPS for end, have in (("eligible", True), ("found", found))}})
    n = totals(frames, {"frames": np.ones(len(frames))})["frames"]
    # Strength that is found in each frame: frames count equally in their family, families equally in the scope.
    mass = np.bincount(sites["frame"], weights=sites["strength"], minlength=len(frames))
    part = np.bincount(sites["frame"], weights=sites["strength"].to_numpy() * found, minlength=len(frames))
    shares = frames.assign(share=np.divide(part, mass, out=np.full(len(mass), np.nan), where=mass > 0))
    counts, errors = [], []
    for scope in SCOPES:
        a, b, k = own.loc[scope], members.loc[scope], int(n[scope])
        tp, fp, total = int(a["tp"]), int(a["fp"]), int(b["sites"])
        numbers = {x: int(a[x]) for x in ("tp", "fp", "ignored", "duplicates")} | {"fn": total - tp}
        here = shares[in_scope(frames, scope)].dropna(subset="share")
        label = {"system": system, "seed": int(seed), "scope": scope}
        counts.append(label | numbers | {
            "cutoff": float(cutoffs[scope[0]]), "frames": k, "sites": total, "detections": int(a["detections"]),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, total), "f1": ratio(2 * tp, tp + fp + total),
            "strength": average(here.groupby("family")["share"].mean().to_numpy()),
            **{f"{x}_per_frame": ratio(v, k) for x, v in numbers.items()},
            "rate_in_band": bool(band[0] <= ratio(fp, k) <= band[1]), "undefined_fp": int(a["undefined_fp"]),
            **{f"{x}_fp_per_frame": ratio(int(a[f"{x}_fp"]), k) for x in flags[1:4]},
            **{f"{g}_{end}": int(b[f"{g}_{end}"]) for g in GROUPS for end in ("eligible", "found")}})
        d = distance[in_scope(sites, scope) & found]
        errors.append(label | {"matched": len(d), "mae_px": average(d), "rmse_px": math.sqrt(average(d * d)),
                               "median_px": quantile(d, 0.5), "p90_px": quantile(d, 0.9)})
    return pd.DataFrame(counts), pd.DataFrame(errors)


def both_found(distance: np.ndarray, pairs: pd.DataFrame, radius: float) -> np.ndarray:
    """Pairs of which both sites were found within the smaller of ``radius`` and half their separation.

    .. code-block:: python

        both_found(found_sites(t, n), pairs, 2.0).sum()
    """
    far = np.where(np.isnan(distance), np.inf, distance)
    worse = np.maximum(far[pairs["a"].to_numpy()], far[pairs["b"].to_numpy()])
    return worse <= np.minimum(radius, 0.5 * pairs["separation_px"].to_numpy(np.float64))


def flow_again(root: Path, system: str, seed: int, radius: float, cutoffs: Cutoffs, close: Sequence[float]
               ) -> pd.DataFrame:
    """The rows of ``flow`` of one learned system at one matching radius, from its raw and refined matches.

    .. code-block:: python

        flow_again(root, "ordinary", 0, 0.5, {"Z": 0.3, "F": 0.2}, (2.5, 4.0)).set_index("scope").loc["Z", "gained"]
    """
    frames, end = frame_places(root), "" if radius == 2.0 else f"_{radius:g}px"
    pairs = pd.read_parquet(root / "pairs" / "primary.parquet", columns=["frame", "a", "b", "separation_px"])
    pairs = pairs[(pairs["separation_px"] >= close[0]) & (pairs["separation_px"] < close[1])]
    of_site = pd.read_parquet(root / "references" / "primary_sites.parquet", columns=["frame"])["frame"].to_numpy()
    raw, new = (listed(root, f"{system}{x}-s{seed}", end, cutoffs, frames, ["dist", "refinement"])
                for x in ("-raw", ""))
    joined = raw.merge(new, on=["frame", "site"], how="outer", suffixes=("_raw", "_new"), validate="one_to_one")
    if len(joined) != len(raw) or len(raw) != len(new):
        raise RuntimeError(f"{system}-s{seed}: the raw and the refined list hold different candidates")
    hit = {k: (joined[f"status_{k}"] == R.TRUE).to_numpy() for k in ("raw", "new")}
    ref = {k: np.where(hit[k], joined[f"ref_{k}"], -1).astype(np.int64) for k in hit}
    n = len(of_site)
    distance = {"raw": found_sites(raw, n), "new": found_sites(new, n)}
    before, after = (np.isfinite(distance[k]) for k in ("raw", "new"))
    # A site that the same candidate finds twice; only there a change of the error is a change of the position.
    stays = hit["raw"] & hit["new"] & (ref["raw"] == ref["new"])
    same = np.zeros(n, bool)
    same[ref["raw"][stays]] = True
    pair = {k: both_found(distance[k], pairs, radius) for k in distance}
    a = totals(frames.iloc[of_site], {
        "eligible": np.ones(n), "found_raw": before, "found_refined": after, "gained": after & ~before,
        "lost": before & ~after, "retained": before & after, "retained_same_candidate": same})
    b = totals(frames.iloc[joined["frame"].to_numpy()], {
        "candidates": np.ones(len(joined)), "switched": hit["raw"] & hit["new"] & ~stays,
        **{f"fallback_{v}": joined["refinement_new"].to_numpy() == k for k, v in FALLBACKS.items()}})
    c = totals(frames.iloc[pairs["frame"].to_numpy()], {
        "pairs": np.ones(len(pairs)), "pairs_raw": pair["raw"], "pairs_refined": pair["new"],
        "pairs_gained": pair["new"] & ~pair["raw"], "pairs_lost": pair["raw"] & ~pair["new"]})
    rows, place = [], frames.iloc[of_site]
    for scope in SCOPES:
        here = in_scope(place, scope) & same
        old, now = distance["raw"][here], distance["new"][here]
        rows.append({"system": system, "seed": int(seed), "scope": scope, "radius_px": float(radius),
                     **{k: int(v) for t in (a, b, c) for k, v in t.loc[scope].items()}, "same_matches": len(old),
                     "raw_mae_px": average(old), "refined_mae_px": average(now), "mean_change_px": average(now - old),
                     "nearer_fraction": average((now < old).astype(float)),
                     **{f"{k}_change_px": quantile(now - old, q) for k, q in (("p10", 0.1), ("median", 0.5),
                                                                             ("p90", 0.9))}})
    return pd.DataFrame(rows)


def rescues_again(root: Path, system: str, seed: int, base_seed: int, cutoffs: Mapping[str, Cutoffs],
                  edges: Sequence[float], close: Sequence[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of ``rescues`` and ``pair_rescues`` of one list against the Spotiflow of seed ``base_seed``.

    .. code-block:: python

        rescues_again(root, "ordinary", 0, 0, cutoffs, (0, 2, 2.5, 3, 4, 5), (2.5, 4.0))[1]
    """
    frames, sites = frame_places(root), site_groups(root)
    names, label = (f"{system}-s{seed}", f"spotiflow-s{base_seed}"), {
        "system": system, "seed": int(seed), "base_seed": int(base_seed)}
    distance, candidate = [], []
    for name in names:
        distance.append(found_sites(listed(root, name, "", cutoffs[name], frames, ["dist"]), len(sites)))
        candidate.append(pd.read_parquet(root / "matches" / f"{name}_primary_sites.parquet",
                                         columns=["candidate"])["candidate"].to_numpy(bool))
    mine, base = (np.isfinite(d) for d in distance)
    seen = np.where(sites["visible"], "visible", np.where(sites["defined"], "at or below the cutoff", "undefined"))
    table = pd.DataFrame({"view": sites["view"], "angle": sites["angle"], "visibility": seen,
                          "spotiflow_candidate": candidate[1], "own_candidate": candidate[0],
                          "outcome": np.select([mine & base, mine, base], ["both", "rescues", "losses"], "neither")})
    keys = [k for k in KEYS["rescues"] if k not in label]
    counted = table.value_counts([*keys, "outcome"]).unstack("outcome", fill_value=0)
    counted = counted.reindex(columns=["both", "rescues", "losses", "neither"], fill_value=0)
    single = counted.assign(sites=counted.sum(axis=1)).reset_index().rename_axis(columns=None).assign(**label)
    pairs = pd.read_parquet(root / "pairs" / "primary.parquet", columns=["frame", "a", "b", "separation_px"])
    one, two = (both_found(d, pairs, 2.0) for d in distance)
    d, last, rows = pairs["separation_px"].to_numpy(np.float64), edges[-1], []
    bins = {f"pair_{a:g}_{b:g}": (d >= a) & ((d < b) | ((b == last) & (d <= b)))
            for a, b in itertools.pairwise(edges)}
    bins |= {"pair_all": (d >= edges[0]) & (d <= last), "pair_primary": (d >= close[0]) & (d < close[1])}
    for group, near in bins.items():
        t = totals(frames.iloc[pairs["frame"].to_numpy()], {
            "pairs": near, "both": near & one & two, "rescues": near & one & ~two, "losses": near & ~one & two})
        rows += [{"group": group, "scope": k, **{c: int(v) for c, v in t.loc[k].items()}, **label} for k in SCOPES]
    return single, pd.DataFrame(rows)


__all__ = ["FALLBACKS", "GROUPS", "KEYS", "SCOPES", "TOLERANCE", "both_found", "counts_again", "differences",
           "events_again", "flags_again", "flow_again", "found_sites", "match_problems", "nearest", "outcome_problems",
           "pair_problems", "quantile", "rescues_again", "site_groups", "totals"]
