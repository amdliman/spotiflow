"""Independent recount of the decisions and endpoints; it shares no metric, selection or decision code.

Every test ranking is evaluated again by weighted cumulative sums over its events, for the point estimate and a subset
of family draws, with close pairs, weak and strong classes derived again from the site table. Intervals are recomputed
from all saved draws. The gate, the width, the common recall, the combination and the verdicts are derived by rules
written here and compared with the recorded ones, as are the counts of the package tables.

.. code-block:: python

    recount(s, s.package, workers=8)["passed"]
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.round3.frames import load_labels
from bragg_spotiflow.round5.settings import Settings, load_settings
from bragg_spotiflow.train import decode_pool

TOLERANCE = 1e-9
DRAWS = 25                                  # full-family draws recomputed for every test system
KEYS = {"weak": "weak@50_all", "strong": "strong_quarter@50_all", "pair": "pair_primary@50_all", "ap": "ap",
        "bright_fp": "bright_fp@r", "bright_ref": "bright_ref@r"}


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _close_pairs(refs: pd.DataFrame, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row numbers and distance of all site pairs of one frame up to ``limit`` (plain distance matrix)."""
    first, second, distance = [], [], []
    for _, part in refs.groupby("frame", sort=True):
        rows, xy = part.index.to_numpy(), part[["row", "col"]].to_numpy(np.float64)
        d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(axis=2))
        i, j = np.nonzero(np.triu(d <= limit, 1))
        first.append(rows[i])
        second.append(rows[j])
        distance.append(d[i, j])
    return np.concatenate(first), np.concatenate(second), np.concatenate(distance)


def _site_classes(s: Settings, split: str) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Sites with their classes, primary pairs and frames of a split, from the labels and saved measurements."""
    labels = load_labels(s, split)
    refs = labels.references.reset_index(drop=True)
    # Strength rank within a frame: 1 is the strongest.
    order = refs.groupby("frame")["I_G"].rank(method="first", ascending=False).to_numpy()
    count = refs.groupby("frame")["I_G"].transform("size").to_numpy()
    measured = pd.read_parquet(s.layout.measure / f"references_{split}.parquet")
    e = s.r5["evaluation"]
    a, b, d = _close_pairs(refs, float(e["pair_max_px"]))
    low, high = e["pair_primary_px"]
    use = (d >= low) & (d < high)
    classes = pd.DataFrame({"frame": refs["frame"], "fraction": (order - 0.5) / count,
                            "bright": measured["bright"].to_numpy(bool)})
    return classes, {"a": a[use], "b": b[use], "d": d[use]}, labels.frames


def _family_ids(frames: pd.DataFrame) -> tuple[np.ndarray, int]:
    names, index = np.unique(frames["family_id"].to_numpy().astype(str), return_inverse=True)
    return index, len(names)


def _read(x: np.ndarray, value: float, y: np.ndarray, whole: float, first: bool) -> float:
    """Share of ``whole`` where the monotone ``x`` equals ``value``, linear between blocks; among blocks of equal ``x``
    the first or the last one counts."""
    if whole <= 0 or x[-1] < value - 1e-9:
        return math.nan
    keep = np.append(True, x[1:] != x[:-1]) if first else np.append(x[1:] != x[:-1], True)
    return float(np.interp(value, x[keep], y[keep]) / whole)


def _evaluate(job: tuple[str, str, int, float]) -> dict[str, np.ndarray]:
    """Endpoints of one test ranking for the point estimate and the first draws."""
    config, system, seed, target = job
    s = load_settings(config)
    e = s.r5["evaluation"]
    folder = s.layout.evaluation / "test" / f"{system}-s{seed}"
    refs, pairs, frames = _site_classes(s, "test")
    family, n = _family_ids(frames)
    ev = pd.read_parquet(folder / "events.parquet", columns=["frame", "logit", "status", "ref", "dist", "bright"])
    ev = ev[ev["status"] != 2].sort_values("logit", ascending=False, kind="stable")
    score, frame = ev["logit"].to_numpy(np.float64), ev["frame"].to_numpy()
    tp, ref = ev["status"].to_numpy() == 1, ev["ref"].to_numpy()
    last = np.flatnonzero(np.append(score[1:] != score[:-1], True)) if len(score) else np.empty(0, int)
    block = np.searchsorted(last, np.arange(len(score)))                 # complete score block of every event
    # Block at which every site is found, and how far away its detection lies.
    found, distance = np.full(len(refs), len(last)), np.full(len(refs), np.inf)
    found[ref[tp]], distance[ref[tp]] = block[tp], ev["dist"].to_numpy()[tp]
    limit = np.minimum(float(e["match_radius_px"]), pairs["d"] / 2)
    good = (distance[pairs["a"]] <= limit) & (distance[pairs["b"]] <= limit)
    pair_block = np.where(good, np.maximum(found[pairs["a"]], found[pairs["b"]]), len(last))
    fraction, home = refs["fraction"].to_numpy(), refs["frame"].to_numpy()
    site = {"all": np.ones(len(refs), bool), "weak": fraction > 0.75, "strong": fraction <= 0.25,
            "bright_ref": refs["bright"].to_numpy()}
    rng = np.random.default_rng(int(e["bootstrap"]["seed"]))
    picks = rng.integers(0, n, size=(int(e["bootstrap"]["draws"]), n))[:DRAWS]
    weights = [np.ones(n), *(np.bincount(p, minlength=n).astype(float) for p in picks)]
    out: dict[str, list[float]] = {k: [] for k in KEYS}
    for w in weights:
        event_w, site_w, pair_w = w[family[frame]], w[family[home]], w[family[home[pairs["a"]]]]

        def steps(which: np.ndarray, weight: np.ndarray) -> np.ndarray:
            """Cumulative weight after every block, starting from nothing accepted."""
            return np.append(0.0, np.cumsum(np.bincount(which, weights=weight, minlength=len(last) + 1)[:len(last)]))

        fp = steps(block[~tp], event_w[~tp])
        curves = {k: (steps(found[m], site_w[m]), site_w[m].sum()) for k, m in site.items()}
        curves["pair"] = steps(pair_block, pair_w), pair_w.sum()
        bright = ~tp & ev["bright"].to_numpy(bool)
        curves["bright_fp"] = steps(block[bright], event_w[bright]), w[family].sum()
        total = w[family].sum()

        for name in ("weak", "strong", "pair"):
            out[name].append(_read(fp, float(e["budget"]) * total, *curves[name], False) if total > 0 else math.nan)
        overall, sites = curves["all"]
        for name in ("bright_fp", "bright_ref"):
            out[name].append(_read(overall, target * sites, *curves[name], True) if sites > 0 else math.nan)
        hits, seen = np.diff(overall), fp[1:] + overall[1:]
        out["ap"].append(float((hits * np.divide(overall[1:], seen, out=np.zeros_like(seen), where=seen > 0)).sum()
                               / sites) if sites > 0 else math.nan)
    return {k: np.array(v) for k, v in out.items()}


def _interval(values: np.ndarray) -> tuple[float, float, int]:
    ok = np.sort(values[np.isfinite(values)])
    if not len(ok):
        return math.nan, math.nan, 0
    return float(np.quantile(ok, 0.025)), float(np.quantile(ok, 0.975)), len(ok)


def _gate(s: Settings) -> bool:
    """The gate from the exported list of false positives on the panel."""
    fp = pd.read_parquet(s.layout.audit / "gate_fp.parquet")
    record, g = _json(s.layout.audit / "gate.json"), s.r5["gate"]
    bright = fp["bright"].to_numpy(bool)
    eligible = (fp["reason"] == "eligible").to_numpy()
    both = fp[bright & eligible]
    levels = fp[eligible].groupby("frame")["extra"].agg(lambda v: len(set(v)))
    share = len(both) / bright.sum() if bright.any() else 0.0
    return bool(len(both) / record["frames"] >= g["min_fp_per_frame"] and share >= g["min_eligible_fraction"]
                and _families(s, both) >= g["min_families"]
                and (levels > 1).sum() >= g["min_mixed_frames"])


def _families(s: Settings, fp: pd.DataFrame) -> int:
    manifest = pd.read_parquet(s.layout.manifest_path, columns=["frame_id", "family_id"])
    return manifest.loc[manifest["frame_id"].isin(set(fp["frame_id"])), "family_id"].nunique()


def _validation(s: Settings, system: str, seed: int) -> dict[str, float]:
    folder = s.layout.evaluation / "validation" / f"{system}-s{seed}"
    whole, matched = _json(folder / "points.json")["scopes"]["all"], _json(folder / "matched.json")["scopes"]["all"]
    at = whole["budget"][f"{s.r5['evaluation']['budget']:g}"]
    return {"ap": whole["ap"], "weak": at["weak"], "pair": at["pair_primary"], "strong": at["strong_quarter"],
            "all": at["all"], "bright_fp": matched["bright_fp"], "bright_ref": matched["bright_ref"]}


def _decisions(s: Settings) -> dict[str, Any]:
    """Gate, width, common recall and combination from saved validation numbers, by rules of this module."""
    r, seeds = s.r5["rules"], s.r5["seeds"]
    tiny, slack = 1e-12, float(r["safeguard"])

    def v(system: str, key: str) -> list[float]:
        return [_validation(s, system, k)[key] for k in seeds]

    def loses_little(a: str, b: str, keys: tuple[str, ...]) -> bool:
        return all(x - y >= -slack - tiny for k in keys for x, y in zip(v(a, k), v(b, k), strict=True))

    def gain(d: list[float], margin: float) -> bool:
        return min(d) > min(0.0, margin) and sum(d) / len(d) >= margin - tiny if all(map(math.isfinite, d)) else False

    def less(a: str, b: str) -> list[float]:
        return [1 - x / y if y > 0 else math.nan for x, y in zip(v(a, "bright_fp"), v(b, "bright_fp"), strict=True)]

    out: dict[str, Any] = {"gate": _gate(s), "penalty": bool(_json(s.layout.decisions / "penalty.json")["runs"]),
                           "recall_target": float(np.mean(v("B0", "all")))}
    zero = {n: _validation(s, n, seeds[0]) for n in ("B0", "A1", "A2")}
    fine = [n for n in ("A1", "A2") if math.isfinite(zero[n]["pair"]) and math.isfinite(zero["B0"]["pair"])
            and all(zero[n][k] - zero["B0"][k] >= -slack - tiny for k in ("ap", "weak"))]
    width = None
    if fine:
        top = max(zero[n]["pair"] for n in fine)
        near = [n for n in fine if top - zero[n]["pair"] <= float(r["pair_tie"]) + tiny]
        width = sorted(near, key=lambda n: (zero[n]["weak"], zero[n]["ap"], n))[-1]
    out["width"] = width
    difference = [[x - y for x, y in zip(v("B0.R3", "weak"), v(b, "weak"), strict=True)] for b in ("B0", "B0.R1")]
    context = (gain(difference[0], float(r["weak_gain_r0"])) and gain(difference[1], float(r["weak_gain_r1"]))
               and all(loses_little("B0.R3", b, ("ap", "strong")) for b in ("B0", "B0.R1")))
    wide = bool(width) and loses_little(width, "B0", ("ap", "weak")) and gain(
        [x - y for x, y in zip(v(width, "pair"), v("B0", "pair"), strict=True)], float(r["pair_gain"]))
    bright = out["penalty"] and gain(less("B1", "B0"), float(r["bright_reduction"])) and gain(
        less("B1", "Bperm"), float(r["bright_reduction_control"])) and loses_little("B1", "B0", (
            "ap", "weak", "bright_ref"))
    out["combination"] = None
    if context and (wide or bright):
        out["combination"] = f"{width if wide else 'B1'}.R3"
    elif wide and bright:
        out["combination"] = f"{width}+B1"
    return out


def _verdict(d: Mapping[str, Any], margin: float, guards: list[float], slack: float, valid: float) -> str:
    """The rule of the brief for one contrast."""
    if not all(map(math.isfinite, [d["delta"], d["low"], d["high"], *d["seeds"]])) or d["valid"] < valid:
        return "unsupported endpoint"
    if min(d["seeds"]) > 0 and d["delta"] >= margin and d["low"] > 0:
        safe = all(math.isfinite(g) and g >= -slack for g in guards)
        return "supported" if safe else "gain without its safeguards"
    if margin > 0 and d["high"] < margin:
        return "useful gain excluded"
    if min(d["seeds"]) <= 0 < max(d["seeds"]):
        return "sign conflict between seeds"
    return "no gain" if margin == 0 and d["high"] <= 0 else "inconclusive"


def recount(s: Settings, package: Path, workers: int = 4) -> dict[str, Any]:
    """Recompute points, a subset of draws, intervals, decisions, verdicts and counts, and compare them all.

    .. code-block:: python

        recount(s, s.package)["problems"]
    """
    problems: list[str] = []
    checked: dict[str, int] = {}

    def agree(kind: str, name: str, mine: Any, theirs: Any, tolerance: float = TOLERANCE) -> None:
        checked[kind] = checked.get(kind, 0) + 1
        exact = mine is None or isinstance(mine, (str, bool)) or theirs is None
        same = mine == theirs if exact else np.allclose(np.asarray(mine, float), np.asarray(theirs, float),
                                                        rtol=0, atol=tolerance, equal_nan=True)
        if not same:
            problems.append(f"{kind} {name}: {mine} here, {theirs} recorded")

    root = s.layout.root
    lock = _json(s.layout.lock_path)["content"]
    systems, seeds = [(n, int(k)) for n, k in lock["systems"]], [int(k) for k in s.r5["seeds"]]
    statistics = s.layout.evaluation / "statistics"
    # Points and draws.
    jobs = [(str(s.config_path), n, k, float(lock["recall_target"])) for n, k in systems]
    with decode_pool(min(workers, len(jobs))) as pool:
        mine = dict(zip(systems, pool.map(_evaluate, jobs), strict=True))
    saved: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for key in systems:
        with np.load(statistics / f"{key[0]}-s{key[1]}.npz") as z:
            saved[key] = {k: z[name] for k, name in KEYS.items()}
        for k in KEYS:
            agree("endpoint", f"{key} {k}", mine[key][k], saved[key][k][:len(mine[key][k])])
    # Validation decisions.
    decided = _decisions(s)
    record = {n: _json(s.layout.decisions / f"{n}.json")
              for n in ("gate", "penalty", "width", "recall_target", "combination")}
    agree("decision", "gate", decided["gate"], record["gate"]["passed"])
    # A budget decision cannot be recomputed, but it must respect the gate and give its reason.
    agree("decision", "penalty arms only after the gate", True, decided["gate"] or not decided["penalty"])
    agree("decision", "reason of absent penalty arms", True, decided["penalty"] or bool(record["penalty"]["reason"]))
    agree("decision", "width", decided["width"], record["width"]["selected"])
    agree("decision", "common recall", decided["recall_target"], record["recall_target"]["value"])
    agree("decision", "combination", decided["combination"], record["combination"]["justified"])
    combined = record["combination"]["main"]
    agree("decision", "combination run", True, combined in (None, decided["combination"]))
    # What was evaluated on test follows from the decisions.
    names = {"B0", "B0.tta", "B0.R1", "B0.R2", "B0.R3"} | ({decided["width"]} if decided["width"] else set())
    names |= {"B1", "Bperm"} if decided["penalty"] else set()
    if combined:
        names |= {combined, combined.replace(".R3", ".R1")}
    agree("decision", "test systems", ",".join(sorted(names)), ",".join(sorted({n for n, _ in systems})))
    # Verdicts from all saved draws.
    analysis, rules = _json(statistics / "analysis.json"), s.r5["rules"]
    draws = int(s.r5["evaluation"]["bootstrap"]["draws"])
    valid, slack = float(s.r5["evaluation"]["min_valid_fraction"]) * draws, float(rules["safeguard"])

    def contrast(first: str, second: str, key: str, relative: bool = False) -> dict[str, Any]:
        parts = []
        for k in seeds:
            a, b = saved[(first, k)][key], saved[(second, k)][key]
            with np.errstate(divide="ignore", invalid="ignore"):
                parts.append(np.where(b > 0, (b - a) / b, np.nan) if relative else a - b)
        mean = sum(parts) / len(parts)
        low, high, ok = _interval(mean[1:])
        return {"delta": float(mean[0]), "seeds": [float(p[0]) for p in parts], "low": low, "high": high, "valid": ok}

    names_of = {"weak": "weak", "pair": "pair_primary", "strong": "strong_quarter", "ap": "ap",
                "bright_ref": "bright_recall"}
    for row in lock["comparisons"]:
        theirs = analysis["contrasts"][row["name"]]
        for key, name in names_of.items():
            c = contrast(row["first"], row["second"], key)
            for part in ("delta", "low", "high", "seeds", "valid"):
                agree("contrast", f"{row['name']} {name} {part}", c[part], theirs[name][part])
        c = contrast(row["first"], row["second"], "bright_fp", True)
        for part in ("delta", "low", "high", "seeds", "valid"):
            agree("contrast", f"{row['name']} bright reduction {part}", c[part], theirs["bright_reduction"][part])

    def judge(first: str, second: str, key: str, margin: float, guards: tuple[str, ...], relative: bool = False) -> str:
        return _verdict(contrast(first, second, key, relative), margin,
                        [contrast(first, second, g)["low"] for g in guards], slack, valid)

    width = decided["width"]
    questions = {"C2": [judge("B0.R3", "B0.R1", "weak", float(rules["weak_gain_r1"]), ("ap", "strong")),
                        judge("B0.R3", "B0", "weak", float(rules["weak_gain_r0"]), ("ap", "strong"))],
                 "A": [judge(width, "B0", "pair", float(rules["pair_gain"]), ("ap", "weak"))] if width else [],
                 "B": [judge("B1", "B0", "bright_fp", float(rules["bright_reduction"]), ("ap", "weak", "bright_ref"),
                             True),
                       judge("B1", "Bperm", "bright_fp", float(rules["bright_reduction_control"]), (), True)]
                 if decided["penalty"] else []}
    verdicts = {}
    for q, parts in questions.items():
        verdicts[q] = "not tested" if not parts else next((p for p in parts if p != "supported"), "supported")
        agree("verdict", q, verdicts[q], analysis["verdicts"][q]["verdict"])
    # Counts of the package against the raw evidence.
    tables = package / "tables"
    frames = pd.read_csv(tables / "frame_counts.csv.gz")
    refs, _, whole = _site_classes(s, "test")
    for n, k in systems:
        part = frames[(frames["system"] == n) & (frames["seed"] == k) & (frames["split"] == "test")]
        ev = pd.read_parquet(root / "evaluation" / "test" / f"{n}-s{k}" / "events.parquet",
                             columns=["frame", "logit", "status"])
        shown = ev[ev["logit"] >= lock["cutoffs"][f"{n}-s{k}"][f"{s.r5['evaluation']['budget']:g}"]]
        for column, code in (("tp", 1), ("fp", 0), ("ignored", 2)):
            agree("count", f"{n}-s{k} {column}", int((shown["status"] == code).sum()), int(part[column].sum()))
        agree("count", f"{n}-s{k} frames", len(whole), len(part))
        agree("count", f"{n}-s{k} sites", len(refs), int(part["n_ref"].sum()))
        agree("count", f"{n}-s{k} missed", len(refs) - int((shown["status"] == 1).sum()),
              int((part["n_ref"] - part["tp"]).sum()))
        agree("count", f"{n}-s{k} weak sites", int((refs["fraction"] > 0.75).sum()), int(part["weak_n"].sum()))
    planes = pd.read_csv(package / "examples" / "planes.csv")
    agree("count", "preview images", int(planes["png"].notna().sum()),
          len(list((package / "examples" / "previews").glob("*.png"))))
    index = pd.read_csv(package / "examples" / "index.csv")
    agree("count", "example frames", index["key"].nunique(), planes["key"].nunique())
    agree("count", "score-independent test frames", int((index["role"] == "score-independent").sum()),
          len(s.r5["angles"]) * int(s.r5["examples"]["per_angle"]))
    return {"passed": not problems, "problems": problems, "comparisons_checked": checked, "decisions": decided,
            "verdicts": verdicts, "draws_recomputed": DRAWS, "tolerance": TOLERANCE,
            "families": int(whole["family_id"].nunique())}
