"""A second, independent implementation of matching, ranked points, bootstrap weights and the decision rule.

It is written to be read and checked by hand. It imports none of the code that it checks, no network library and no
settings: only NumPy, pandas and the saved tables. Every whole-score prefix is enumerated by cumulative sums.

.. code-block:: python

    r = replays(root, "Mixed", 0, radius=2.0)["Z"]
    values(r, np.ones(len(r.frames), int), ["weak"], budget=50.0)
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FALSE, TRUE, IGNORED = 0, 1, 2
OUTCOMES = ("found", "matched elsewhere", "below the cutoff", "suppressed", "moved away", "no raw maximum")


# ---------------------------------------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------------------------------------


def nearest_free(points: np.ndarray, sites: np.ndarray, radius: float, skip: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """In rank order every point takes its nearest free site within ``radius``; ties go to the earlier site.

    .. code-block:: python

        nearest_free(np.array([[0.0, 0.0]]), np.array([[0.0, 2.0]]), 2.0, np.array([False]))[0]       # [0]
    """
    taken, owner, distance = np.zeros(len(sites), bool), np.full(len(points), -1), np.full(len(points), np.nan)
    if not len(points) or not len(sites):
        return owner, distance
    d = np.sqrt((points[:, None, 0] - sites[None, :, 0]) ** 2 + (points[:, None, 1] - sites[None, :, 1]) ** 2)
    for i in np.flatnonzero((d <= radius).any(axis=1) & ~skip):
        row = np.where(taken, np.inf, d[i])
        j = int(row.argmin())
        if row[j] <= radius:
            taken[j], owner[i], distance[i] = True, j, row[j]
    return owner, distance


def match(points: np.ndarray, sites: np.ndarray, unresolved: np.ndarray, radius: float, ignore: float
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Status, site and distance of every ranked detection of one frame.

    .. code-block:: python

        match(points, sites, unresolved, 2.0, 2.0)[0]        # 0 false, 1 true, 2 ignored
    """
    owner, distance = nearest_free(points, sites, radius, np.zeros(len(points), bool))
    absorbed, _ = nearest_free(points, unresolved, ignore, owner >= 0)
    return np.where(owner >= 0, TRUE, np.where(absorbed >= 0, IGNORED, FALSE)), owner, distance


# ---------------------------------------------------------------------------------------------------------------------
# Ranked points
# ---------------------------------------------------------------------------------------------------------------------


def at_budget(false: np.ndarray, frames: float, y: np.ndarray, budget: float) -> float:
    """``y`` at a number of false positives per frame, linear between real lists; NaN if the budget is not reached.

    Of several lists with the same false positives the longest counts.

    .. code-block:: python

        at_budget(np.array([0, 0, 2]), 1, np.array([0, 3, 5]), 1.0)        # 4.0
    """
    keep = np.r_[false[1:] != false[:-1], True]
    x, y = false[keep] / frames if frames else false[keep] * math.nan, y[keep]
    if not frames or false[-1] < budget * frames:
        return math.nan
    i = int(np.searchsorted(x, budget, side="right")) - 1
    return float(y[i]) if x[i] == budget else float(y[i] + (budget - x[i]) / (x[i + 1] - x[i]) * (y[i + 1] - y[i]))


def at_recall(true: np.ndarray, sites: float, y: np.ndarray, target: float) -> float:
    """``y`` where the recall of all sites equals ``target``; of several lists with the same recall the shortest counts.

    .. code-block:: python

        at_recall(np.array([0, 1, 2]), 4, np.array([0, 3, 9]), 0.375)        # 6.0
    """
    keep = np.r_[True, true[1:] != true[:-1]]
    x, y, want = true[keep], y[keep], target * sites
    reached = np.flatnonzero(x >= want - 1e-9)
    if not sites or not len(reached):
        return math.nan
    i = int(reached[0])
    if i == 0 or abs(x[i] - want) < 1e-6:
        return float(y[i])
    return float(y[i - 1] + (want - x[i - 1]) / (x[i] - x[i - 1]) * (y[i] - y[i - 1]))


@dataclass
class Replay:
    """The counted detections of one fit on one kind of view by decreasing score, and what each adds to every count.

    ``ends`` are the last rows of the complete blocks of equal scores. ``frames`` and ``totals`` are per family.

    .. code-block:: python

        r.gains["weak"].sum() / r.totals["weak"].sum()
    """

    score: np.ndarray
    family: np.ndarray
    gains: dict[str, np.ndarray]
    ends: np.ndarray
    frames: np.ndarray
    totals: dict[str, np.ndarray]


def build(score: np.ndarray, family: np.ndarray, gains: Mapping[str, np.ndarray], frames: np.ndarray,
          totals: Mapping[str, np.ndarray]) -> Replay:
    """Sort detections by decreasing score and find the blocks of equal scores.

    .. code-block:: python

        build(np.array([1.0, 2.0]), np.array([0, 0]), {"fp": np.array([1, 0]), "all": np.array([0, 1])}, f, n)
    """
    order = np.argsort(-score, kind="stable")
    ranked = score[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True]) if len(score) else np.empty(0, int)
    return Replay(ranked, family[order], {k: v[order] for k, v in gains.items()}, ends, frames, dict(totals))


def prefix_counts(r: Replay, name: str, weight: np.ndarray) -> np.ndarray:
    """Weighted count of the empty list and of every whole-score prefix.

    .. code-block:: python

        prefix_counts(r, "fp", np.ones(len(r.score), int))[-1]
    """
    return np.r_[0, np.cumsum(r.gains[name] * weight, dtype=np.int64)[r.ends]]


def values(r: Replay, multiplicity: np.ndarray, names: Sequence[str], budget: float | None = None,
           target: float | None = None) -> list[float]:
    """Quantities at a budget or at a target recall, with every family counted ``multiplicity`` times.

    Names ending in ``fp`` are rates per frame, all others are shares of their sites or pairs.

    .. code-block:: python

        values(r, np.ones(n, int), ["bright_fp"], target=0.41)
    """
    weight = np.asarray(multiplicity, np.int64)[r.family]
    axis = prefix_counts(r, "fp" if budget is not None else "all", weight)
    frames, sites, out = float(multiplicity @ r.frames), float(multiplicity @ r.totals["all"]), []
    for k in names:
        total = frames if k.endswith("fp") else float(multiplicity @ r.totals[k])
        y = prefix_counts(r, k, weight)
        point = at_budget(axis, frames, y, budget) if budget is not None else at_recall(axis, sites, y, target)
        out.append(point / total if total else math.nan)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Saved tables
# ---------------------------------------------------------------------------------------------------------------------


def read_range(path: Path, first: int, last: int) -> pd.DataFrame:
    """Rows of a table whose frame lies in ``first <= frame < last``.

    .. code-block:: python

        read_range(root / "references" / "primary_sites.parquet", 0, 100)
    """
    return pd.read_parquet(path, filters=[("frame", ">=", int(first)), ("frame", "<", int(last))])


def read_sites(root: Path, first: int = 0, last: int = 2**31, part: str = "primary") -> dict[str, Any]:
    """Frames, sites and unresolved sites of a range of frames, with the site groups derived again.

    Weak: strength percentile ``(rank + 0.5) / n`` above 0.75 by descending ``I_G``. Visible and bright: the frozen
    contrast and intensity limits of ``calibration.json``.

    .. code-block:: python

        read_sites(root)["sites"]["weak"].mean()
    """
    limits = json.loads((root / "calibration" / "calibration.json").read_text())["angles"]
    folder = root / "references"
    frames = pd.read_parquet(folder / f"{part}_frames.parquet")
    sites, unresolved = (read_range(folder / f"{part}_{k}.parquet", first, last) for k in ("sites", "unresolved"))
    order = np.lexsort((sites["ordinal"], -sites["I_G"].to_numpy(np.float64), sites["frame"]))
    n = np.bincount(sites["frame"], minlength=len(frames))
    start = np.r_[0, np.cumsum(n)][:-1]
    rank = np.empty(len(sites))
    rank[order] = np.arange(len(sites)) - start[sites["frame"].to_numpy()[order]]
    angle = frames["alpha_mrad"].to_numpy()[sites["frame"].to_numpy()].astype(int)
    strongest = {a: limits[str(a)]["I"]["p90"] for a in np.unique(angle)}
    faint = {a: limits[str(a)]["visible_threshold_C"] for a in np.unique(angle)}
    sites = pd.DataFrame({
        "frame": sites["frame"], "row": sites["row"].astype(np.float64), "col": sites["col"].astype(np.float64),
        "all": True, "weak": (rank + 0.5) / n[sites["frame"].to_numpy()] > 0.75,
        "visible": sites["measured_C"].to_numpy() > np.array([faint[a] for a in angle]),
        "bright_ref": sites["measured_I"].to_numpy() >= np.array([strongest[a] for a in angle])})
    return {"frames": frames, "sites": sites, "unresolved": unresolved, "limits": limits}


def read_fit(root: Path, arm: str, seed: int, first: int = 0, last: int = 2**31, part: str = "primary",
             raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Surviving detections of a fit in rank order, from its raw proposal table, with their measured intensity.

    .. code-block:: python

        read_fit(root, "Original", 0)[["frame", "row", "col", "score"]]
    """
    t = read_range(root / "proposals" / f"{arm}-s{seed}_{part}.parquet", first, last) if raw is None else raw
    t = t[t["suppressor_2"] < 0]
    order = np.lexsort((t["anchor_col"], t["anchor_row"], -t["score"].to_numpy(np.float64), t["frame"]))
    # Intensities were measured once, with the scoring; a maximum is identified by its frame and its number there.
    seen = read_range(root / "matches" / f"{arm}-s{seed}_{part}.parquet", first, last)[["frame", "site", "I"]]
    out = t.iloc[order].merge(seen, on=["frame", "site"], how="left", validate="one_to_one")
    if len(out) != len(seen):
        raise ValueError(f"{arm}-s{seed}: proposals and scored detections differ in number")
    return out


def match_all(detections: pd.DataFrame, data: Mapping[str, Any], radius: float, frames: Sequence[int],
              ignore: float = 2.0) -> pd.DataFrame:
    """Match the detections of some frames; ``site`` is the row of the site table.

    .. code-block:: python

        match_all(read_fit(root, "Mixed", 0), read_sites(root), 1.0, range(100))["status"]
    """
    out = []
    edges = {}
    for name, t in (("d", detections), ("s", data["sites"]), ("u", data["unresolved"])):
        edges[name] = np.searchsorted(t["frame"].to_numpy(), [np.asarray(frames), np.asarray(frames) + 1])
    points = {"d": detections[["row", "col"]].to_numpy(np.float64), "s": data["sites"][["row", "col"]].to_numpy(),
              "u": data["unresolved"][["row", "col"]].to_numpy(np.float64)}
    for i, frame in enumerate(frames):
        own = {k: points[k][edges[k][0][i]:edges[k][1][i]] for k in points}
        status, site, distance = match(own["d"], own["s"], own["u"], radius, ignore)
        out.append(pd.DataFrame({"frame": frame, "detection": np.arange(edges["d"][0][i], edges["d"][1][i]),
                                 "status": status, "site": np.where(site >= 0, site + edges["s"][0][i], -1),
                                 "distance": distance}))
    return pd.concat(out, ignore_index=True)


def close_pairs(data: Mapping[str, Any], low: float, high: float) -> pd.DataFrame:
    """Every unordered pair of accepted sites with ``low <= separation < high``, found by comparing all sites.

    .. code-block:: python

        close_pairs(read_sites(root), 2.5, 4.0)[["a", "b", "separation"]]
    """
    s, rows = data["sites"], [np.empty((0, 4))]
    rc, frame = s[["row", "col"]].to_numpy(), s["frame"].to_numpy()
    cuts = np.r_[0, np.flatnonzero(frame[1:] != frame[:-1]) + 1, len(frame)]
    for a, b in itertools.pairwise(cuts):
        d = np.sqrt(((rc[a:b, None] - rc[None, a:b]) ** 2).sum(axis=2))
        i, j = np.nonzero(np.triu((d >= low) & (d < high), 1))
        rows.append(np.column_stack([np.full(len(i), frame[a] if b > a else 0), i + a, j + a, d[i, j]]))
    t = np.concatenate(rows)
    return pd.DataFrame({"frame": t[:, 0].astype(int), "a": t[:, 1].astype(int), "b": t[:, 2].astype(int),
                         "separation": t[:, 3]})


def replay(detections: pd.DataFrame, matched: pd.DataFrame, data: Mapping[str, Any], pairs: pd.DataFrame, kind: str,
           radius: float, frames_used: np.ndarray) -> Replay:
    """What :func:`values` needs for one kind of view on the frames of the mask ``frames_used``.

    A pair is credited at the later of its two detections, and only if both lie within ``min(radius, d / 2)``.

    .. code-block:: python

        replay(detections, matched, data, pairs, "F", 2.0, np.ones(n_frames, bool)).totals["weak"].sum()
    """
    frames, sites = data["frames"], data["sites"]
    use, family = (frames["kind"] == kind).to_numpy() & frames_used, frames["family"].to_numpy()
    n = int(family.max()) + 1
    d = detections.iloc[matched["detection"].to_numpy()]
    status, site = matched["status"].to_numpy(), matched["site"].to_numpy()
    counted = np.flatnonzero((status != IGNORED) & use[matched["frame"].to_numpy()])
    frame, hit = matched["frame"].to_numpy()[counted], status[counted] == TRUE
    limit = np.array([data["limits"][str(int(a))]["I"]["p90"] for a in frames["alpha_mrad"]])
    bright = np.nan_to_num(d["I"].to_numpy(np.float64)[counted], nan=-np.inf) >= limit[frame]
    gains = {"fp": (~hit).astype(np.int8), "bright_fp": (~hit & bright).astype(np.int8)}
    place, distance = np.full(len(sites), -1), np.full(len(sites), np.inf)
    place[site[counted][hit]] = np.flatnonzero(hit)
    distance[site[counted][hit]] = matched["distance"].to_numpy()[counted][hit]
    own = use[sites["frame"].to_numpy()]
    site_family, totals = family[sites["frame"].to_numpy()], {}
    for group in ("all", "weak", "visible", "bright_ref"):
        member = sites[group].to_numpy(bool)
        gains[group] = np.zeros(len(counted), np.int8)
        gains[group][hit] = member[site[counted][hit]]
        totals[group] = np.bincount(site_family[own & member], minlength=n)
    p = pairs[use[pairs["frame"].to_numpy()]]
    a, b, reach = p["a"].to_numpy(), p["b"].to_numpy(), np.minimum(radius, p["separation"].to_numpy() / 2)
    both = (distance[a] <= reach) & (distance[b] <= reach)
    # Detections of one frame are in rank order here, so the later one has the larger row number.
    gains["pair"] = np.bincount(np.maximum(place[a], place[b])[both], minlength=len(counted)).astype(np.int16)
    totals["pair"] = np.bincount(family[p["frame"].to_numpy()], minlength=n)
    return build(d["score"].to_numpy(np.float64)[counted], family[frame], gains, np.bincount(family[use], minlength=n),
                 totals)


def reach(raw: pd.DataFrame, detections: pd.DataFrame, matched: pd.DataFrame, data: Mapping[str, Any], radius: float,
          frames: Sequence[int]) -> pd.DataFrame:
    """What every site has within ``radius``, which decides its outcome at any cutoff.

    ``own``: score of the detection matched to it. ``near``: best score of a surviving detection in reach. Both are
    ``-inf`` if there is none. ``suppressed`` and ``anchor``: a suppressed detection or an uncorrected maximum in reach.

    .. code-block:: python

        outcome(reach(raw, detections, matched, data, 2.0, range(100)), 0.3)
    """
    sites = data["sites"]
    n, rc = len(sites), sites[["row", "col"]].to_numpy()
    own, near = np.full(n, -np.inf), np.full(n, -np.inf)
    suppressed, anchor = np.zeros(n, bool), np.zeros(n, bool)
    hit = matched[matched["status"] == TRUE]
    own[hit["site"].to_numpy()] = detections["score"].to_numpy(np.float64)[hit["detection"].to_numpy()]
    raw = raw.sort_values("frame", kind="stable")
    refined, start = (raw[list(k)].to_numpy(np.float64) for k in (("row", "col"), ("anchor_row", "anchor_col")))
    score, kept = raw["score"].to_numpy(np.float64), raw["suppressor_2"].to_numpy() < 0
    cuts = [np.searchsorted(t["frame"].to_numpy(), [np.asarray(frames), np.asarray(frames) + 1]).T
            for t in (raw, sites)]
    for (a, b), (c, d) in zip(*cuts, strict=True):
        if b == a or d == c:
            continue
        close, first = (np.sqrt(((x[a:b, None] - rc[None, c:d]) ** 2).sum(axis=2)) <= radius for x in (refined, start))
        near[c:d] = np.where(close & kept[a:b, None], score[a:b, None], -np.inf).max(axis=0)
        suppressed[c:d] = (close & ~kept[a:b, None]).any(axis=0)
        anchor[c:d] = first.any(axis=0)
    return pd.DataFrame({"own": own, "near": near, "suppressed": suppressed, "anchor": anchor})


def outcome(r: pd.DataFrame, cutoff: np.ndarray | float) -> np.ndarray:
    """Index into :data:`OUTCOMES` for every site; the first condition that holds decides.

    .. code-block:: python

        np.bincount(outcome(r, 0.3), minlength=6)        # adds up to the sites
    """
    own, near = r["own"].to_numpy(), r["near"].to_numpy()
    some = np.isfinite(near)
    return np.select([np.isfinite(own) & (own >= cutoff), some & (near >= cutoff), some, r["suppressed"].to_numpy(),
                      r["anchor"].to_numpy()], range(5), 5)


def join(parts: Sequence[Replay]) -> Replay:
    """One ranking from the rankings of disjoint sets of frames.

    .. code-block:: python

        join([replay(...), replay(...)])
    """
    return build(np.concatenate([p.score for p in parts]), np.concatenate([p.family for p in parts]),
                 {k: np.concatenate([p.gains[k] for p in parts]) for k in parts[0].gains},
                 np.sum([p.frames for p in parts], axis=0),
                 {k: np.sum([p.totals[k] for p in parts], axis=0) for k in parts[0].totals})


def replays(root: Path, arm: str, seed: int, radius: float, first: int = 0, last: int = 2**31,
            pair_range: Sequence[float] = (2.5, 4.0)) -> tuple[dict[str, Replay], pd.DataFrame, pd.DataFrame]:
    """Match a range of frames from the saved tables: one ranking per kind of view, the matches and :func:`reach`.

    .. code-block:: python

        rankings, matched, reached = replays(root, "Mixed", 0, 2.0, 0, 100)
    """
    data = read_sites(root, first, last)
    count = len(data["frames"])
    chosen = np.arange(count)[first:min(last, count)]
    raw = read_range(root / "proposals" / f"{arm}-s{seed}_primary.parquet", first, last)
    detections = read_fit(root, arm, seed, first, last, raw=raw)
    matched, pairs = match_all(detections, data, radius, chosen), close_pairs(data, *pair_range)
    mask = np.zeros(count, bool)
    mask[chosen] = True
    found = {k: replay(detections, matched, data, pairs, k, radius, mask) for k in ("U", "Z", "F")}
    matched = matched.assign(number=detections["site"].to_numpy()[matched["detection"].to_numpy()])
    return found, matched, reach(raw, detections, matched, data, radius, chosen)


# ---------------------------------------------------------------------------------------------------------------------
# Effects and the decision
# ---------------------------------------------------------------------------------------------------------------------


def bootstrap_rows(families: int, draws: int, seed: int) -> np.ndarray:
    """Every family once, then ``draws`` samples of families with replacement as counts, then one row without each.

    .. code-block:: python

        bootstrap_rows(37, 2000, 0).shape        # (2038, 37)
    """
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, families, size=(draws, families))
    rows = np.stack([np.bincount(p, minlength=families) for p in picks]) if draws else np.empty((0, families), int)
    return np.concatenate([np.ones((1, families), int), rows, 1 - np.eye(families, dtype=int)])


def summarize(per_seed: Sequence[np.ndarray], families: int, omit: tuple[int, np.ndarray] | None = None
              ) -> dict[str, Any]:
    """Mean effect, 95 % interval, seeds and valid draws from one array per seed over the bootstrap rows.

    ``omit = (family, rows)`` gives the same without one family: its own last row, and the draws of ``rows``
    (:func:`bootstrap_rows`) in which it does not occur.

    .. code-block:: python

        summarize([gain0, gain1], 37)["low"]
    """
    mean = np.mean(per_seed, axis=0)
    draws, point = mean[1:len(mean) - families], 0
    if omit is not None:
        draws, point = draws[omit[1][1:len(mean) - families, omit[0]] == 0], len(mean) - families + omit[0]
    good = np.sort(draws[np.isfinite(draws)])

    def quantile(q: float) -> float:
        if len(good) < 2:
            return math.nan
        at = q * (len(good) - 1)
        i = min(int(at), len(good) - 2)
        return float(good[i] + (at - i) * (good[i + 1] - good[i]))

    return {"delta": float(mean[point]), "low": quantile(0.025), "high": quantile(0.975),
            "seeds": [float(x[point]) for x in per_seed], "valid": len(good), "draws": len(draws)}


def verdict(gain: Mapping[str, Any], safeguards: Sequence[Mapping[str, Any]], losses: Sequence[float],
            rules: Mapping[str, float], families: int) -> str:
    """The action that the declared rule gives for a weak-site comparison.

    ``losses`` are the mean recall changes that may hold an adoption for review.

    .. code-block:: python

        verdict(gain, [visible, bright], [-0.01], rules, 37)
    """
    def sound(e: Mapping[str, Any]) -> bool:
        numbers = [e["delta"], e["low"], e["high"], *e["seeds"]]
        return bool(np.isfinite(numbers).all()) and e["valid"] >= 0.99 * e["draws"] and families >= 2

    floor = -rules["safeguard"]
    if any(sound(g) and g["high"] < floor for g in safeguards):
        return "keep the reference"
    if not sound(gain):
        return "unresolved"
    if not (gain["delta"] >= rules["weak_gain"] and min(gain["seeds"]) > 0 and gain["low"] > 0):
        return "keep the reference" if gain["high"] < rules["weak_gain"] else "unresolved"
    if any(not sound(g) or g["low"] < floor for g in safeguards):
        return "unresolved"
    return "hold for review" if any(x < -rules["u_drop"] for x in losses) else "adopt"


__all__ = ["FALSE", "IGNORED", "OUTCOMES", "TRUE", "Replay", "at_budget", "at_recall", "bootstrap_rows", "build",
           "close_pairs", "join", "match", "match_all", "nearest_free", "outcome", "prefix_counts", "reach", "read_fit",
           "read_sites", "replay", "replays", "summarize", "values", "verdict"]
