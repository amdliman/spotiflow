"""Independent recount of the primary and safeguard results; it shares no scoring, bootstrap or decision code.

From the saved events of every locked test fit, AP, weak recall (all angles and 4 mrad), all-site recall and close-pair
recovery are computed again by plain cumulative sums, for the point estimate and the first family draws. Classes and
pairs come again from the label table. Intervals, seed means and the decision are derived by rules written here, and
the cutoffs, the common recall, the pair stages, the package tables and the example overlays are compared with them.

.. code-block:: python

    recount(s, s.package, 6)["passed"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round3.frames import load_labels
from bragg_spotiflow.round6.settings import Settings, load_settings
from bragg_spotiflow.train import decode_pool

DRAWS = 25                                  # family draws recomputed for every fit; all intervals use the saved draws
TOLERANCE = 1e-9
KEYS = {"pair": "pair_primary@50", "weak": "weak@50", "all": "all@50", "ap": "ap", "weak_4": "weak@50_4",
        "pair_recall": "pair_primary@recall", "weak_cut": "weak@cut", "fp_cut": "fp@cut"}
FIRST, SECOND = "MS16", "MS4"


def close_pairs(refs: pd.DataFrame, low: float, high: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row numbers and separation of every unordered pair with ``low <= d < high``, from full distance matrices.

    .. code-block:: python

        a, b, d = close_pairs(refs, 2.5, 4.0)
    """
    parts = [np.empty((3, 0))]
    for _, one in refs.groupby("frame", sort=True):
        rows, xy = one.index.to_numpy(), one[["row", "col"]].to_numpy(np.float64)
        d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(axis=2))
        i, j = np.nonzero(np.triu((d >= low) & (d < high), 1))
        parts.append(np.stack([rows[i], rows[j], d[i, j]]))
    a, b, d = np.concatenate(parts, axis=1)
    return a.astype(int), b.astype(int), d


def read_at(x: np.ndarray, value: float, y: np.ndarray, last: bool) -> float:
    """``y`` where the non-decreasing ``x`` equals ``value``, linear between neighbors, NaN beyond the end.

    Among equal ``x`` the last point counts for a false-positive budget (best recall), the first for a recall target.

    .. code-block:: python

        read_at(np.array([0, 1, 1, 3]), 1, np.array([0, .2, .5, .6]), last=True)      # 0.5
    """
    if x[-1] < value - 1e-9:
        return math.nan
    keep = np.append(x[1:] != x[:-1], True) if last else np.append(True, x[1:] != x[:-1])
    return float(np.interp(value, x[keep], y[keep]))


def evaluate(job: tuple[str, str, int, str, float, float]) -> dict[str, np.ndarray]:
    """Quantities of :data:`KEYS` for one fit on one split: point estimate, then the first draws (a pool task).

    .. code-block:: python

        evaluate((config, "MS16", 0, "test", 0.49, 0.24))["pair"][0]
    """
    config, system, seed, split, target, cutoff = job
    s = load_settings(config)
    e, labels = s.r5["evaluation"], load_labels(s, split)
    refs, frames = labels.references.reset_index(drop=True), labels.frames
    names, family = np.unique(frames["family_id"].to_numpy().astype(str), return_inverse=True)
    n, home = len(names), refs["frame"].to_numpy()
    order = refs.groupby("frame")["I_G"].rank(method="first", ascending=False).to_numpy()
    weak = (order - 0.5) / refs.groupby("frame")["I_G"].transform("size").to_numpy() > 0.75
    a, b, d = close_pairs(refs, *map(float, e["pair_primary_px"]))
    ev = pd.read_parquet(s.layout.evaluation / split / f"{system}-s{seed}" / "events.parquet",
                         columns=["frame", "logit", "status", "ref", "dist"])
    ev = ev[ev["status"] != 2].sort_values("logit", ascending=False, kind="stable")
    score, frame, hit = ev["logit"].to_numpy(np.float64), ev["frame"].to_numpy(), ev["status"].to_numpy() == 1
    ref, dist = ev["ref"].to_numpy(), ev["dist"].to_numpy()
    if len(np.unique(ref[hit])) != hit.sum() or (dist[hit] > float(e["match_radius_px"])).any():
        raise RuntimeError(f"{system}-s{seed} {split}: a site is matched twice or out of reach")
    # Equal scores enter together: everything is counted per block of one score.
    ends = np.flatnonzero(np.append(score[1:] != score[:-1], True)) if len(score) else np.empty(0, int)
    block, last = np.searchsorted(ends, np.arange(len(score))), len(ends)
    found, distance = np.full(len(refs), last), np.full(len(refs), np.inf)
    found[ref[hit]], distance[ref[hit]] = block[hit], dist[hit]
    limit = np.minimum(float(e["match_radius_px"]), d / 2)
    good = (distance[a] <= limit) & (distance[b] <= limit)
    pair_block = np.where(good, np.maximum(found[a], found[b]), last)
    angle = frames["alpha_mrad"].to_numpy()
    kept = int((score[ends] >= cutoff).sum())
    rng = np.random.default_rng(int(e["bootstrap"]["seed"]))
    picks = rng.integers(0, n, size=(int(e["bootstrap"]["draws"]), n))[:DRAWS]
    out: dict[str, list[float]] = {k: [] for k in KEYS}
    for w in [np.ones(n), *(np.bincount(p, minlength=n).astype(float) for p in picks)]:
        of_frame = w[family]
        event_w, site_w, pair_w = of_frame[frame], of_frame[home], of_frame[home[a]]

        def steps(which: np.ndarray, weight: np.ndarray) -> np.ndarray:
            return np.append(0.0, np.cumsum(np.bincount(which, weights=weight, minlength=last + 1)[:last]))

        def share(y: np.ndarray, whole: float) -> np.ndarray:
            return y / whole if whole > 0 else np.full(len(y), np.nan)

        fp = steps(block[~hit], event_w[~hit]) / of_frame.sum()
        every = share(steps(found, site_w), site_w.sum())
        faint = share(steps(found[weak], site_w[weak]), site_w[weak].sum())
        pair = share(steps(pair_block, pair_w), pair_w.sum())
        budget = float(e["budget"])
        out["pair"].append(read_at(fp, budget, pair, True))
        out["weak"].append(read_at(fp, budget, faint, True))
        out["all"].append(read_at(fp, budget, every, True))
        out["pair_recall"].append(read_at(every, target, pair, False))
        out["weak_cut"].append(faint[kept])
        out["fp_cut"].append(fp[kept])
        tp = every * site_w.sum()
        seen = tp[1:] + fp[1:] * of_frame.sum()
        precision = np.divide(tp[1:], seen, out=np.zeros(last), where=seen > 0)
        out["ap"].append(float((np.diff(every) * precision).sum()))
        # The 4 mrad scope counts its budget on its own frames.
        four, own = angle == 4, angle[home] == 4
        if of_frame[four].sum() > 0 and site_w[weak & own].sum() > 0:
            mine = ~hit & four[frame]
            fp4 = steps(block[mine], event_w[mine]) / of_frame[four].sum()
            out["weak_4"].append(read_at(fp4, budget, steps(found[weak & own], site_w[weak & own])
                                         / site_w[weak & own].sum(), True))
        else:
            out["weak_4"].append(math.nan)
    return {k: np.array(v) for k, v in out.items()} | {"pairs": np.array([len(d)]), "good": np.array([good.sum()])}


def verdict(rules: Mapping[str, float], effects: Mapping[str, Mapping[str, Any]], full: bool, least: float) -> str:
    """The decision of the brief, written again from its text.

    .. code-block:: python

        verdict(rules, {"pair": {...}, "ap": {...}, "weak": {...}}, True, 0.99)
    """
    p = effects["pair"]
    for e in effects.values():
        numbers = [e["mean"], e["low"], e["high"], *e["seeds"]]
        if not all(map(math.isfinite, numbers)) or e["share"] < least:
            return "unsupported"
    primary = p["mean"] >= rules["pair_gain"] and min(p["seeds"]) > 0 and p["low"] > 0
    safe = effects["ap"]["low"] >= -rules["safeguard"] and effects["weak"]["low"] >= -rules["safeguard"]
    if primary:
        return "failed safeguards" if not safe else "adoption supported" if full else "favorable, exploratory"
    if p["high"] < rules["pair_gain"]:
        return "gain excluded"
    return "mixed seeds" if min(p["seeds"]) < 0 < max(p["seeds"]) else "inconclusive"


def recount(s: Settings, package: Path, workers: int = 4) -> dict[str, Any]:
    """Recompute and compare; returns ``passed``, ``problems`` and the number of comparisons per kind.

    .. code-block:: python

        recount(s, s.package, 6)["problems"]
    """
    problems: list[str] = []
    checked: dict[str, int] = {}

    def agree(kind: str, name: str, mine: Any, theirs: Any, tolerance: float = TOLERANCE) -> None:
        checked[kind] = checked.get(kind, 0) + 1
        exact = isinstance(mine, (str, bool)) or mine is None or theirs is None
        same = mine == theirs if exact else np.shape(mine) == np.shape(theirs) and np.allclose(
            np.asarray(mine, float), np.asarray(theirs, float), rtol=0, atol=tolerance, equal_nan=True)
        if not same:
            problems.append(f"{kind} {name}: {mine} here, {theirs} recorded")

    lock = read_json(s.layout.lock_path)["content"]
    fits, seeds = [(n, int(k)) for n, k in lock["fits"]], [int(k) for k in lock["seeds"]]
    main, rules = f"{lock['evaluation']['budget']:g}", lock["rules"]
    root, target = s.layout.evaluation, float(lock["common_recall"])
    cutoffs = {(n, k): float(lock["cutoffs"][f"{n}-s{k}"][main]) for n, k in fits}
    jobs = [(str(s.config_path), n, k, split, target, cutoffs[n, k]) for split in ("test", "validation")
            for n, k in fits]
    with decode_pool(min(workers, len(jobs))) as pool:
        mine = {(j[1], j[2], j[3]): r for j, r in zip(jobs, pool.map(evaluate, jobs), strict=True)}
    # Points and draws.
    saved: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
    for key, values in mine.items():
        with np.load(root / key[2] / f"{key[0]}-s{key[1]}" / "draws.npz") as z:
            saved[key] = {k: z[name] for k, name in KEYS.items()}
        for k in KEYS:
            agree("endpoint", f"{key} {k}", values[k], saved[key][k][:len(values[k])])
    # The lock: common recall and the most permissive complete cutoffs.
    agree("lock", "common recall", float(np.mean([mine[SECOND, k, "validation"]["all"][0] for k in seeds])), target)
    for n, k in fits:
        fp = mine[n, k, "validation"]["fp_cut"][0]
        agree("lock", f"cutoff of {n}-s{k} keeps at most {main} FP per frame", bool(fp <= float(main) + 1e-9), True)
        ev = pd.read_parquet(root / "validation" / f"{n}-s{k}" / "events.parquet", columns=["logit", "status"])
        lower = ev.loc[(ev["status"] != 2) & (ev["logit"].astype(np.float64) < cutoffs[n, k]), "logit"]
        if len(lower):
            following = ev["logit"].astype(np.float64) >= float(lower.max())
            count = int((following & (ev["status"] == 0)).sum()) / len(load_labels(s, "validation").frames)
            agree("lock", f"the next score of {n}-s{k} exceeds the budget", bool(count > float(main)), True)
    # Effects, intervals and the decision.
    table = pd.read_csv(package / "tables" / "effects.csv").set_index(["split", "kind", "quantity", "system"])
    effects = {}
    for k in ("pair", "ap", "weak", "weak_4"):
        difference = np.stack([saved[FIRST, q, "test"][k] - saved[SECOND, q, "test"][k] for q in seeds])
        mean = difference.mean(axis=0)
        ok = np.sort(mean[1:][np.isfinite(mean[1:])])
        low, high = (np.quantile(ok, [0.025, 0.975]) if len(ok) else (math.nan, math.nan))
        row = table.loc[("test", "difference", KEYS[k], f"{FIRST} - {SECOND}")]
        effects[k] = {"mean": float(mean[0]), "low": float(low), "high": float(high), "share": len(ok) / len(mean[1:]),
                      "seeds": [float(v) for v in difference[:, 0]]}
        agree("effect", k, [mean[0], low, high, *difference[:, 0], len(ok)],
              [row["estimate"], row["low"], row["high"], *(row[f"seed{q}"] for q in seeds), row["valid"]])
        points = np.mean([[mine[n, q, "test"][k][0] for q in seeds] for n in (FIRST, SECOND)], axis=1)
        agree("effect", f"{k} from the recounted points", float(points[0] - points[1]), float(row["estimate"]))
    summary = read_json(package / "round6_summary.json")
    decision = verdict(rules, {k: effects[k] for k in ("pair", "ap", "weak")}, bool(lock["full_schedule"]),
                       float(lock["evaluation"]["min_valid_fraction"]))
    agree("decision", "verdict", decision, summary["decision"]["verdict"])
    agree("decision", "adoption", decision == "adoption supported", summary["decision"]["adopt"])
    agree("decision", "4 mrad alert", bool(effects["weak_4"]["mean"] < -rules["alert_4mrad"]),
          summary["decision"]["alert_4mrad_weak_recall"]["raised"])
    agree("decision", "summary estimate", effects["pair"]["mean"],
          summary["estimates"]["pair_primary@50"]["difference"])
    band = lock["evaluation"]["fp_band"]
    for n, k in fits:
        fp = float(mine[n, k, "test"]["fp_cut"][0])
        agree("transfer", f"{n}-s{k}", fp, summary["transferred_cutoff"][f"{n}-s{k}"]["fp_per_frame"])
        agree("transfer", f"{n}-s{k} band", not band[0] <= fp <= band[1],
              summary["transferred_cutoff"][f"{n}-s{k}"]["outside_band"])
    # Pair stages add up to the eligible pairs, and the matched ones are those found here.
    stages = pd.read_csv(package / "tables" / "pair_stages.csv")
    stages = stages[stages["separation_bin_px"] == "primary"]
    for (n, k, split), part in stages.groupby(["system", "seed", "split"]):
        names = [c for c in part if c.startswith("stage_")]
        agree("pairs", f"{n}-s{k} {split} total", int(part["pairs"].sum()), int(mine[n, k, split]["pairs"][0]))
        agree("pairs", f"{n}-s{k} {split} sum", int(part[names].to_numpy().sum()), int(part["pairs"].sum()))
        agree("pairs", f"{n}-s{k} {split} matched", int(part["associated"].sum()), int(mine[n, k, split]["good"][0]))
    # Example overlays: detections, outcomes and pairs of a frame tell one story.
    found, outcomes, pairs, sites = (pd.read_csv(package / "examples" / f"{f}.csv.gz") for f in (
        "detections", "site_outcomes", "pairs", "sites"))
    accepted = sites[sites["status"] == "accepted"].groupby("key").size()
    for (key, system), part in outcomes.groupby(["key", "system"]):
        shown = found[(found["key"] == key) & (found["system"] == system) & found["above_equal_fp"]]
        hits = shown.loc[shown["status"] == "TP", ["site_id", "distance_px"]].set_index("site_id")["distance_px"]
        agree("overlay", f"{key} {system} sites", set(part.loc[part["status_equal_fp"] == "TP", "site_id"])
              == set(hits.index) and hits.index.is_unique, True)
        agree("overlay", f"{key} {system} accepted", len(part), int(accepted[key]))
        mine_pairs = pairs[pairs["key"] == key]
        reach = np.minimum(2.0, mine_pairs["separation_px"] / 2) + 1e-5        # six digits are exported
        both = (mine_pairs["site_a"].map(hits).fillna(np.inf) <= reach) & (
            mine_pairs["site_b"].map(hits).fillna(np.inf) <= reach)
        agree("overlay", f"{key} {system} pairs", bool((both == (mine_pairs[f"stage_{system}"] == "recovered")).all()),
              True)
    return {"passed": not problems, "problems": problems, "checked": checked, "draws_recomputed": DRAWS,
            "effects": effects, "verdict": decision}


__all__ = ["close_pairs", "evaluate", "read_at", "recount", "verdict"]
