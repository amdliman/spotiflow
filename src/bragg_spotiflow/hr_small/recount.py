"""Independent recount of a finished run from its saved candidates and references, on the CPU.

It uses the second implementation of the rotated study: matching, matched rates, resamples and intervals of
:mod:`~bragg_spotiflow.round7.reference`, areas, cutoffs and rules of :mod:`~bragg_spotiflow.rotated.recount` and the
detailed tables of :mod:`~bragg_spotiflow.rotated.recount_tables`. None of it shares code with the scoring. What this
study adds is written here a second time: six lists, counts at every radius, reasons of misses, paired position errors,
recall at fixed cutoffs over the resamples, the three contrasts and the recommendation. Any difference raises, so
nothing is frozen or reported.

.. code-block:: python

    verify_run(load_study(), workers=64)["problems"]        # []
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import shutil
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.hr_small.settings import (
    BASE,
    CONTRASTS,
    KINDS,
    RAW,
    SYSTEMS,
    HRStudy,
    finished,
    receipt,
    write_receipt,
)
from bragg_spotiflow.rotated import recount as RC
from bragg_spotiflow.rotated import recount_tables as RT
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7.settings import fit_name

OWNER = {v: k for k, v in RAW.items()}
# The tasks of the rotated recount look up here whose candidates a raw list holds. Every worker imports this module
# before it runs one of them, because the tasks below are the ones that the pool gets.
RC.SYSTEM_OF.update(OWNER)
LISTS = (*SYSTEMS, *RAW.values())
RADII, TOLERANCE = RC.RADII, RC.TOLERANCE
LIST = ["system", "seed", "scope"]
KEYS = {**RT.KEYS, "radius_counts": [*LIST, "radius_px"], "paired_errors": [*LIST, "radius_px"], "missed": LIST}
# Reasons in the words of the reference module; "moved away" cannot occur for raw positions.
REASON = {"no raw maximum": "no_maximum", "suppressed": "all_suppressed", "below the cutoff": "below_cutoff",
          "matched elsewhere": "competition"}
CARD = {"recall": "all@50", "weak_recall": "weak@50", "visible_recall": "visible@50", "bright_ref_recall":
        "bright_ref@50", "bright_fp": "bright_fp@50", "strength_recall": "strength@50", "pair_recall":
        "pair_primary@50", "bright_fp_at_recall": "bright_fp@recall", "fp_at_recall": "fp@recall"}
FLOW = {"recall": "all@50", "recall_1px": "all@50_1px", "recall_0.5px": "all@50_0.5px", "weak_recall": "weak@50",
        "visible_recall": "visible@50", "pair_recall": "pair_primary@50", "pair_recall_1px": "pair_primary@50_1px",
        "recall_at_cutoff": "all@cutoff", "recall_at_cutoff_1px": "all@cutoff_1px",
        "recall_at_cutoff_0.5px": "all@cutoff_0.5px", "precision": "precision@cutoff", "bright_fp": "bright_fp@50"}


# ---------------------------------------------------------------------------------------------------------------------
# Tasks of the pool
# ---------------------------------------------------------------------------------------------------------------------


def _match_task(job: tuple[Any, ...]) -> list[str]:
    return RC._match_task(job)


def _pair_task(job: tuple[Any, ...]) -> list[str]:
    return RC._pair_task(job)


def _decode_task(job: tuple[Any, ...]) -> list[str]:
    return RC._decode_task(job)


def _rank_task(job: tuple[Any, ...]) -> None:
    RC._rank_task(job)


def _single_task(job: tuple[Any, ...]) -> dict[str, Any]:
    return RC._single_task(job)


def _value_task(job: tuple[Path, Path, str, str, np.ndarray, float]) -> np.ndarray:
    """The values of the rotated recount, and all false positives per frame at the common recall."""
    found = RC._value_task(job)
    _, folder, kind, end, rows, target = job
    if end:
        return found
    r = RC._RANKING[f"{folder}/{kind}{end}"][0]
    known = math.isfinite(target)
    return np.column_stack([found, [R.values(r, m, ["fp"], target=target)[0] if known else math.nan for m in rows]])


def _cutoff_task(job: tuple[Path, str, str, np.ndarray, float]) -> dict[str, np.ndarray]:
    """Recall and precision of the real list over the bootstrap rows, from counts per family."""
    folder, kind, end, rows, cutoff = job
    r, _ = RC._load(folder, f"{kind}{end}")
    listed, n = r.score >= cutoff, len(r.frames)
    true, false = (rows @ np.bincount(r.family[listed], weights=r.gains[k][listed], minlength=n) for k in ("all", "fp"))
    sites = (rows @ r.totals["all"]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {f"all@cutoff{end}": np.where(sites > 0, true / sites, np.nan),
                f"precision@cutoff{end}": np.where(true + false > 0, true / (true + false), np.nan),
                f"f1@cutoff{end}": np.where(true + false + sites > 0, 2 * true / (true + false + sites), np.nan)}


def _table_task(job: tuple[Any, ...]) -> list[tuple[str, pd.DataFrame]]:
    kind, *arguments = job
    own = {"radius": ("radius_counts", radius_again), "paired": ("paired_errors", paired_again),
           "missed": ("missed", missed_again)}
    return [(own[kind][0], own[kind][1](*arguments))] if kind in own else RC._table_task(job)


# ---------------------------------------------------------------------------------------------------------------------
# The added tables, a second time
# ---------------------------------------------------------------------------------------------------------------------


def _ending(radius: float) -> str:
    return next(end for end, value in RADII.items() if value == radius)


def radius_again(root: Path, system: str, seed: int, radius: float, cutoffs: Mapping[str, float]) -> pd.DataFrame:
    """The rows of ``radius_counts`` of one list and radius from its saved matches.

    .. code-block:: python

        radius_again(root, "hrformer_s-raw", 0, 0.5, {"Z": 0.3, "F": 0.2}).set_index("scope").loc["Z", "tp"]
    """
    frames = RT.frame_places(root)
    t = RT.listed(root, f"{system}-s{seed}", _ending(radius), cutoffs, frames, ["duplicate"])
    status = t["status"].to_numpy()
    own = RT.totals(frames.iloc[t["frame"].to_numpy()], {
        "detections": np.ones(len(t)), "tp": status == R.TRUE, "fp": status == R.FALSE, "ignored": status == R.IGNORED,
        "duplicates": t["duplicate"].to_numpy(bool)})
    of_site = pd.read_parquet(root / "references" / "primary_sites.parquet", columns=["frame"])["frame"].to_numpy()
    sites = RT.totals(frames.iloc[of_site], {"sites": np.ones(len(of_site))})["sites"]
    n, rows = RT.totals(frames, {"frames": np.ones(len(frames))})["frames"], []
    for scope in RT.SCOPES:
        a = {k: int(v) for k, v in own.loc[scope].items()}
        total, k = int(sites[scope]), int(n[scope])
        a["fn"] = total - a["tp"]
        rows.append({"system": system, "seed": int(seed), "scope": scope, "radius_px": float(radius),
                     "cutoff": float(cutoffs[scope[0]]), "frames": k, "sites": total, **a,
                     "precision": RT.ratio(a["tp"], a["tp"] + a["fp"]), "recall": RT.ratio(a["tp"], total),
                     "f1": RT.ratio(2 * a["tp"], a["tp"] + a["fp"] + total),
                     **{f"{x}_per_frame": RT.ratio(a[x], k) for x in ("tp", "fp", "fn", "ignored", "duplicates")}})
    return pd.DataFrame(rows)


def paired_again(root: Path, system: str, seed: int, radius: float, cutoffs: Mapping[str, float]) -> pd.DataFrame:
    """The rows of ``paired_errors`` of one system and radius: errors of a candidate that keeps its site.

    .. code-block:: python

        paired_again(root, "spotiflow", 0, 1.0, {"Z": 0.3, "F": 0.2})[["scope", "matches", "raw_rmse_px"]]
    """
    frames, end = RT.frame_places(root), _ending(radius)
    raw, new = (RT.listed(root, f"{x}-s{seed}", end, cutoffs, frames, ["dist"]) for x in (RAW[system], system))
    raw, new = (t[t["status"] == R.TRUE] for t in (raw, new))
    same = raw.merge(new, on=["frame", "site", "ref"], suffixes=("_raw", "_refined"), validate="one_to_one")
    place, rows = frames.iloc[same["frame"].to_numpy()], []
    for scope in RT.SCOPES:
        here = same[RT.in_scope(place, scope)]
        row = {"system": system, "seed": int(seed), "scope": scope, "radius_px": float(radius), "matches": len(here)}
        for k in ("raw", "refined"):
            d = here[f"dist_{k}"].to_numpy(np.float64)
            row |= {f"{k}_mean_px": RT.average(d), f"{k}_rmse_px": math.sqrt(RT.average(d * d)),
                    f"{k}_median_px": RT.quantile(d, 0.5), f"{k}_p90_px": RT.quantile(d, 0.9)}
        rows.append(row)
    return pd.DataFrame(rows)


def _reach_task(job: tuple[Path, str, int, tuple[int, int, int], Mapping[str, float]]) -> np.ndarray:
    """Outcome of every site of some frames in the raw list, as an index into the words of the reference module."""
    root, system, seed, (first, last, _), cutoffs = job
    data, name = R.read_sites(root, first, last), RAW[system]
    chosen = np.arange(first, min(last, len(data["frames"])))
    table = R.read_range(root / "proposals" / f"{system}-s{seed}_primary.parquet", first, last)
    raw = table.assign(row=table["raw_row"], col=table["raw_col"])
    own = RC.read_list(root, name, seed, first, last)
    near = R.reach(raw, own, R.match_all(own, data, 2.0, chosen), data, 2.0, chosen)
    limit = data["frames"]["kind"].map(cutoffs).to_numpy(np.float64)[data["sites"]["frame"].to_numpy()]
    return R.outcome(near, limit)


def missed_again(root: Path, system: str, seed: int, outcome: np.ndarray, cutoffs: Mapping[str, float]
                 ) -> pd.DataFrame:
    """The rows of ``missed`` of one system from the outcome of every site in the raw list.

    .. code-block:: python

        missed_again(root, "spotiflow", 0, outcome, {"Z": 0.3, "F": 0.2})["competition"]
    """
    frames, sites = RT.frame_places(root), pd.read_parquet(root / "references" / "primary_sites.parquet",
                                                           columns=["frame"])["frame"].to_numpy()
    before, after = (np.isfinite(RT.found_sites(RT.listed(root, f"{x}-s{seed}", "", cutoffs, frames, ["dist"]),
                                                len(sites))) for x in (RAW[system], system))
    word = np.array(R.OUTCOMES)[outcome]
    if (word == "moved away").any() or not np.array_equal(word == "found", before):
        raise RuntimeError(f"{system}: the outcomes of the sites contradict the raw matches")
    total = RT.totals(frames.iloc[sites], {
        "sites": np.ones(len(sites)), "tp_raw": before, "missed": ~before, "tp_refined": after,
        "gained": after & ~before, "lost": before & ~after, **{name: word == text for text, name in REASON.items()}})
    return total.rename_axis("scope").reset_index().assign(system=system, seed=int(seed))


# ---------------------------------------------------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------------------------------------------------


def replay_run(s: HRStudy, choices: Mapping[str, Any], workers: int) -> dict[str, Any]:
    """Recount the six lists: values over the bootstrap rows, areas, cutoffs, differing matches and all tables.

    .. code-block:: python

        replay_run(s, choices, 64)["values"]["hrformer_s", "Z"]["all@50_1px"].shape        # (2001,)
    """
    root, work, seed, targets = s.layout.root, s.layout.root / "recount", s.seed, choices["targets"]
    e = s.cfg["evaluation"]
    b, edges, close = e["bootstrap"], e["pair_edges_px"], e["pair_main_px"]
    frames = pd.read_parquet(root / "references" / "primary_frames.parquet", columns=["family"])
    of_site = pd.read_parquet(root / "references" / "primary_sites.parquet", columns=["frame"])["frame"].to_numpy()
    if (np.diff(of_site) < 0).any():
        raise RuntimeError("the sites are not sorted by frame")
    n, m = len(frames), R.bootstrap_rows(int(frames["family"].max()) + 1, int(b["draws"]), int(b["seed"]))[
        :1 + int(b["draws"])]
    cuts = np.unique(np.linspace(0, n, min(n, 64) + 1).astype(int)).tolist()
    spans = [(a, z, int(np.searchsorted(of_site, a))) for a, z in itertools.pairwise(cuts)]
    limits = {x: choices["cutoffs"][fit_name(OWNER.get(x, x), seed)] for x in LISTS}
    folder = {x: work / fit_name(x, seed) for x in LISTS}
    few = m[[0, 1, len(m) // 2, -1]]
    shutil.rmtree(work, ignore_errors=True)
    try:
        with ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn")) as pool:
            for x in LISTS:
                folder[x].mkdir(parents=True)
            matches = [v for part in pool.map(_match_task, [(root, x, seed, span, folder[x], limits[x])
                                                            for x in LISTS for span in spans]) for v in part]
            matches += [v for part in pool.map(_pair_task, [(root, span, float(edges[-1])) for span in spans])
                        for v in part]
            parts: list[tuple[str, pd.DataFrame]] = []
            if not matches:              # tables rebuilt from the saved matches mean something only if those are right
                reached = list(pool.map(_reach_task, [(root, x, seed, span, limits[x]) for x in SYSTEMS
                                                      for span in spans]))
                outcome = {x: np.concatenate(reached[i * len(spans):(i + 1) * len(spans)])
                           for i, x in enumerate(SYSTEMS)}
                jobs = [("counts", root, x, seed, limits[x], e["band"]) for x in LISTS]
                jobs += [("radius", root, x, seed, float(r), limits[x]) for x in LISTS for r in e["radii_px"]]
                jobs += [("flow", root, x, seed, float(r), limits[x], close) for x in SYSTEMS for r in e["radii_px"]]
                jobs += [("paired", root, x, seed, float(r), limits[x]) for x in SYSTEMS for r in e["radii_px"]]
                jobs += [("missed", root, x, seed, outcome[x], limits[x]) for x in SYSTEMS]
                names = {fit_name(x, seed): limits[x] for x in SYSTEMS}
                jobs += [("rescues", root, x, seed, names, edges, close) for x in SYSTEMS if x != BASE]
                parts = [v for part in pool.map(_table_task, jobs) for v in part]
            keys = [(x, k, end) for x in LISTS for k in KINDS for end in RADII]
            list(pool.map(_rank_task, [(folder[x], k, end, targets[k]) for x, k, end in keys]))
            step = RC.ROWS
            done = list(pool.map(_value_task, [(root, folder[x], k, end, m[i:i + step], targets[k])
                                               for x, k, end in keys for i in range(0, len(m), step)]))
            real = list(pool.map(_cutoff_task, [(folder[x], k, end, m, float(limits[x][k])) for x, k, end in keys]))
            views = [(x, k) for x in LISTS for k in KINDS]
            single = dict(zip(views, pool.map(_single_task, [
                (root, folder[x], k, few, float(limits[x][k]), x in SYSTEMS) for x, k in views]), strict=True))
            sigma, reach = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
            decoded = [v for part in pool.map(_decode_task, [
                (root, x, seed, a, z, sigma, reach) for x in SYSTEMS for a, z in itertools.pairwise(cuts)])
                for v in part]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    count, values = math.ceil(len(m) / step), {v: {} for v in views}
    for i, (x, k, end) in enumerate(keys):
        table = np.concatenate(done[i * count:(i + 1) * count])
        values[x, k] |= {q: table[:, j] for j, q in enumerate((*RC.PUBLISHED[end], *(() if end else ("fp@recall",))))}
        values[x, k] |= real[i]
    return {"values": values, "single": single, "targets": targets, "matches": matches, "decoded": decoded,
            "tables": {k: pd.concat([t for name, t in parts if name == k], ignore_index=True) for k in KEYS if parts}}


def both(run: Mapping[str, Any], system: str, quantity: str, views: Sequence[str] = KINDS) -> np.ndarray:
    """A recounted quantity over the bootstrap rows, averaged over views; undefined if one view is.

    .. code-block:: python

        both(run, "hrformer_s-raw", "all@cutoff_1px")[0]
    """
    return np.mean([run["values"][system, k][quantity] for k in views], axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------------------------------


def _differ(have: Any, want: Any, tolerance: float = TOLERANCE) -> bool:
    return not np.allclose(np.asarray(have, float), np.asarray(want, float), rtol=0, atol=tolerance, equal_nan=True)


def draw_problems(s: HRStudy, run: Mapping[str, Any], choices: Mapping[str, Any]) -> list[str]:
    """Differences in the saved resamples, areas, cutoffs and recall targets.

    .. code-block:: python

        draw_problems(s, run, choices)        # []
    """
    out = []
    for x in LISTS:
        name = fit_name(x, s.seed)
        with np.load(s.layout.scored / "draws" / f"{name}_primary.npz") as z:
            for k in KINDS:
                for q, mine in run["values"][x, k].items():
                    if f"{q}|{k}" in z.files:
                        out += [f"{name} {k}: {q} differs"] if _differ(mine, z[f"{q}|{k}"]) else []
                    elif np.isfinite(mine).any() and not q.startswith(("precision@cutoff_", "f1@cutoff_")):
                        out.append(f"{name} {k}: {q} was not published")
                rows = [0, 1, len(z[f"ap|{k}"]) // 2, -1]
                for i, q in enumerate(("ap", "irap")):
                    if _differ([a[i] for a in run["single"][x, k]["areas"]], z[f"{q}|{k}"][rows]):
                        out.append(f"{name} {k}: {q} differs")
                best = run["single"][x, k]["cutoff"]
                if best and best["cutoff"] != choices["cutoffs"][name][k]:
                    out.append(f"{name} {k}: another cutoff")
    for k in KINDS:
        if _differ(run["values"][BASE, k]["all@50"][0], choices["targets"][k]):
            out.append(f"another recall target for {k}")
    return out


def summary_problems(s: HRStudy, run: Mapping[str, Any]) -> list[str]:
    """Differences in the exported summaries: scorecard, flow scorecard, gains of the flow, effects and points.

    .. code-block:: python

        summary_problems(s, run)        # []
    """
    folder, out, area = s.layout.scored, [], {"count_ap": 0, "ir_ap": 1}

    def value(system: str, name: str, names: Mapping[str, str]) -> float:
        if name in area:
            return float(np.mean([run["single"][system, k]["areas"][0][area[name]] for k in KINDS]))
        return float(both(run, system, names[name])[0])

    def check(name: str, rows: list[dict[str, Any]], saved: pd.DataFrame, keys: Sequence[str]) -> None:
        again = pd.DataFrame(rows)
        absent = sorted(set(again.columns) - set(saved.columns))
        out.extend([f"{name}: no column {absent}"] if absent else RT.differences(
            name, again, saved[list(again.columns)], keys, 1e-8))

    names = CARD | {"precision": "precision@cutoff", "recall_at_cutoff": "all@cutoff", "f1": "f1@cutoff"}
    check("scorecard", [{"system": x} | {k: value(x, k, names) for k in (*names, *area)} for x in SYSTEMS],
          pd.read_parquet(folder / "scorecard.parquet"), ["system"])

    saved, rows, bare = pd.read_parquet(folder / "flow_scorecard.parquet"), [], []
    for x in SYSTEMS:
        for name, q in FLOW.items():
            rows.append({"system": x, "quantity": name, "raw": value(RAW[x], name, FLOW), "refined": value(
                x, name, FLOW), **RC.interval(both(run, x, q) - both(run, RAW[x], q))})
        for name in area:
            old, new = (value(k, name, FLOW) for k in (RAW[x], x))
            bare.append({"system": x, "quantity": name, "raw": old, "refined": new, "delta": new - old})
    known = saved["quantity"].isin(list(area))
    check("flow scorecard", rows, saved[~known], ["system", "quantity"])
    check("flow scorecard", bare, saved[known], ["system", "quantity"])

    saved, rows = pd.read_parquet(folder / "flow_gains.parquet"), []
    for new, reference in CONTRASTS:
        for point, (end, radius) in itertools.product(("cutoff", "50"), RADII.items()):
            a, b = (both(run, x, f"all@{point}{end}") - both(run, RAW[x], f"all@{point}{end}")
                    for x in (new, reference))
            rows.append({"new": new, "reference": reference, "point": point, "radius_px": radius,
                         "gain_new": float(a[0]), "gain_reference": float(b[0]), **RC.interval(a - b)})
    check("flow gains", rows, saved, ["new", "reference", "point", "radius_px"])

    saved, rows = pd.read_parquet(folder / "effects.parquet"), []
    scopes, one = {"ZF": KINDS, **{k: (k,) for k in KINDS}}, run["values"][BASE, KINDS[0]]
    quantities = [q for q in one if not q.startswith(("precision@cutoff_", "f1@cutoff_"))]
    for new, reference in [*CONTRASTS, *RAW.items()]:
        for (scope, views), q in itertools.product(scopes.items(), quantities):
            # Without a recall target nothing exists at equal recall in that view, nor in the mean.
            if q.endswith("@recall") and not all(np.isfinite(run["targets"][k]) for k in views):
                continue
            a, b = (both(run, x, q, views) for x in (new, reference))
            rows.append({"new": new, "reference": reference, "quantity": q, "scope": scope,
                         "value_new": float(a[0]), "value_reference": float(b[0]), **RC.interval(a - b)})
    known = saved["quantity"].isin(quantities) & saved["scope"].isin(list(scopes))
    check("effects", rows, saved[known], ["new", "reference", "quantity", "scope"])

    saved, rows = pd.read_parquet(folder / "points.parquet"), []
    groups = {end: [q.split("@")[0] for q in RC.PUBLISHED[end] if "@50" in q] for end in RADII}
    for x, k, (end, names) in itertools.product(LISTS, KINDS, groups.items()):
        for g in names:
            v = float(run["values"][x, k][f"{g}@50{end}"][0])
            rows.append({"system": x, "seed": int(s.seed), "scope": k, "radius_px": RADII[end], "point": "50",
                         "group": g, "value": v, "supported": bool(np.isfinite(v))})
    saved = saved[(saved["point"] == "50") & saved["scope"].isin(KINDS)]
    use = [g in groups[_ending(r)] for g, r in zip(saved["group"], saved["radius_px"], strict=True)]
    check("points", rows, saved[use], [*LIST, "radius_px", "group"])
    return out


def recommend(words: Mapping[str, str], back: str, times: Mapping[str, float]) -> tuple[list[str], str | None]:
    """The viable systems and the one to deploy, from the verdicts of ``new - reference`` and of the reversed direct
    contrast.

    .. code-block:: python

        recommend({"hrformer_s - spotiflow": "useful gain", ...}, "uncertain", {"hrformer_s": 61.0, "hrvmamba_s": 70.0})
    """
    first, second = (words[f"{k} - spotiflow"] == "useful gain" for k in ("hrformer_s", "hrvmamba_s"))
    if not first and not second:
        viable = ["spotiflow"]
    elif first != second:
        viable = ["hrformer_s" if first else "hrvmamba_s"]
    elif words["hrvmamba_s - hrformer_s"] == "useful gain":
        viable = ["hrvmamba_s"]
    else:
        viable = ["hrformer_s"] if back == "useful gain" else ["hrformer_s", "hrvmamba_s"]
    if len(viable) == 1:
        return viable, viable[0]
    a, b = (float(times.get(k, math.nan)) for k in viable)
    return viable, viable[0] if a < b else viable[1] if b < a else None


def decision_problems(s: HRStudy, run: Mapping[str, Any]) -> list[str]:
    """Differences in effects, guardrails, joint intervals, verdicts and the recommendation of ``decisions.json``.

    .. code-block:: python

        decision_problems(s, run)        # []
    """
    d, out, words, rules, back = read_json(s.layout.root / "decisions.json"), [], {}, s.cfg["rules"], ""

    def compare(what: str, e: Mapping[str, Any], old: Mapping[str, Any]) -> None:
        out.extend(f"{what}: {k} is {e[k]} instead of {old[k]}" for k in ("delta", "low", "high", "valid", "draws")
                   if not np.isclose(e[k], old[k], rtol=0, atol=1e-8, equal_nan=True))

    arrays = {}
    for new, reference in CONTRASTS:
        name = f"{new} - {reference}"
        moved = {q: both(run, new, f"{q}@50") - both(run, reference, f"{q}@50") for q in (
            "all", "visible", "bright_ref", "bright_fp")}
        arrays[name], (primary, *guards) = moved["all"], [RC.interval(v) for v in moved.values()]
        words[name] = RC.word(primary, *guards, rules)
        if (new, reference) == CONTRASTS[2]:
            back = "unresolved" if words[name] == "unresolved" else RC.word(
                RC.negated(primary), *map(RC.negated, guards), rules)
        old = d["comparisons"][name]
        compare(name, primary, old["primary"])
        for g, e in zip(("visible", "bright_ref", "bright_fp"), guards, strict=True):
            compare(f"{name}, {g}", e, old["guards"][g])
        if old["verdict"] != words[name]:
            out.append(f"{name}: {words[name]} instead of {old['verdict']}")
    if set(d["comparisons"]) != set(words):
        out.append("the decision holds other contrasts")
    valid = np.isfinite(np.array(list(arrays.values()))[:, 1:]).all(axis=0).sum()
    if valid > 1:
        for (name, _), (low, high) in zip(arrays.items(), RC.joint_intervals(list(arrays.values())), strict=True):
            old = d["joint_intervals"][name]
            if _differ([low, high, valid], [old["low"], old["high"], old["valid"]], 1e-8):
                out.append(f"{name}: another joint interval")
    single = pd.read_parquet(s.layout.accounting / "latency.parquet")
    times = single[single["batch"] == 1].set_index("system")["with_decoding_median_ms"].to_dict()
    viable, deploy = recommend(words, back, times)
    chosen, scores = d["selection"], {x: float(both(run, x, "all@50")[0]) for x in SYSTEMS}
    if chosen["viable"] != viable or chosen["deployment"] != deploy or chosen["direct"]["backward"] != back or \
            chosen["recommendation"] != (viable[0] if len(viable) == 1 else None):
        out.append(f"recommendation: {viable}, deploy {deploy}, instead of {chosen}")
    if _differ(list(scores.values()), [d["primary_scores"][x] for x in SYSTEMS], 1e-8):
        out.append("other primary scores")
    return out


def problems_of(s: HRStudy, run: Mapping[str, Any], choices: Mapping[str, Any]) -> list[str]:
    """Every difference between the recount and what was published.

    .. code-block:: python

        problems_of(s, replay_run(s, choices, 64), choices)        # []
    """
    out = [*run["matches"], *sorted(set(run["decoded"])), *draw_problems(s, run, choices)]
    for k, again in run["tables"].items():
        out += RT.differences(k, again, pd.read_parquet(s.layout.scored / f"{k}.parquet"), KEYS[k])
    return out + summary_problems(s, run) + decision_problems(s, run)


def verify_run(s: HRStudy, workers: int) -> dict[str, Any]:
    """Recount the run and fail on any difference.

    Raises
    ------
    RuntimeError
        With the first differences; all are written to ``recount.json``.

    .. code-block:: python

        verify_run(s, 64)
    """
    done = receipt(s, "recount")
    if done is not None:
        return done["record"]
    choices = finished(s, "choices")["record"]
    run = replay_run(s, choices, workers)
    problems = problems_of(s, run, choices) + RC.brightness_problems(s, [(x, s.seed) for x in LISTS])
    record = {"problems": problems, "lists": [fit_name(x, s.seed) for x in LISTS], "tolerance": TOLERANCE,
              "quantities": sorted(run["values"][BASE, KINDS[0]]), "tables": [*KEYS, "scorecard", "flow_scorecard",
                                                                            "flow_gains", "effects", "points"],
              "rows": int(s.cfg["evaluation"]["bootstrap"]["draws"]) + 1}
    write_json(s.layout.root / "recount.json", record)
    if problems:
        raise RuntimeError(f"the recount disagrees in {len(problems)} places: " + "; ".join(problems[:8]))
    write_receipt(s, "recount", "hr-recount", [s.layout.root / "recount.json"], record, after=["decisions", "draws"])
    return record


__all__ = ["CARD", "FLOW", "KEYS", "LISTS", "both", "decision_problems", "draw_problems", "missed_again",
           "paired_again", "problems_of", "radius_again", "recommend", "replay_run", "summary_problems", "verify_run"]
