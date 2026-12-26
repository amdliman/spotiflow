"""Independent recount of the primary result from the saved tables; it shares no code with the evaluation.

Weak recall at the FP budget and count AP are recomputed by weighted cumulative sums over the sorted matched events
(not the evaluation's binary search), for the point estimate and every family draw, and the frozen operating point from
the per-frame counts. The decision is derived by its own rules and compared with the recorded one.

.. code-block:: python

    recount(s, workers=4)["passed"]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.round4.settings import Settings
from bragg_spotiflow.train import decode_pool

TOLERANCE = 1e-9


def _events(folder: Path, scope: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Counted events sorted by score, and the per-family frames, weak sites and sites of the scope."""
    ev = pd.read_parquet(folder / "events.parquet", columns=["logit", "status", "weak", "family", "alpha"])
    ev = ev[ev["status"] != 2]
    if scope != "all":
        ev = ev[ev["alpha"] == int(scope)]
    order = np.argsort(-ev["logit"].to_numpy(np.float64), kind="stable")
    score = ev["logit"].to_numpy(np.float64)[order]
    tp = ev["status"].to_numpy()[order] == 1
    last = np.flatnonzero(np.r_[score[1:] != score[:-1], True]) if len(score) else np.empty(0, np.int64)
    families = pd.read_csv(folder / "families.csv", dtype={"scope": str})
    families = families[families["scope"] == scope].sort_values("family")
    data = {"tp": tp, "weak": ev["weak"].to_numpy(bool)[order] & tp,
            "family": ev["family"].to_numpy(np.int64)[order], "last": last}
    return data, families[["frames", "weak", "refs"]].to_numpy(np.float64).T


def _one(data: dict[str, np.ndarray], totals: np.ndarray, weight: np.ndarray, budget: float, with_ap: bool
         ) -> tuple[float, float]:
    """Weak recall at the budget and count AP of one vector of family multiplicities."""
    frames, weak_total, ref_total = totals @ weight
    w = weight[data["family"]]
    last = data["last"]
    fp = np.concatenate(([0.0], np.cumsum(w * ~data["tp"])[last]))
    weak = np.concatenate(([0.0], np.cumsum(w * data["weak"])[last]))
    value = float("nan")
    if frames > 0 and weak_total > 0 and fp[-1] >= budget * frames:
        # The last block at every distinct FP count has the largest recall there.
        keep = np.r_[fp[1:] != fp[:-1], True]
        x, y = fp[keep] / frames, weak[keep] / weak_total
        i = int(np.searchsorted(x, budget + 1e-12, side="right")) - 1
        if abs(x[i] - budget) <= 1e-12:
            value = float(y[i])
        elif i + 1 < len(x):
            value = float(y[i] + (budget - x[i]) / (x[i + 1] - x[i]) * (y[i + 1] - y[i]))
    ap = float("nan")
    if with_ap and ref_total > 0:
        tp = np.cumsum(w * data["tp"])[last]
        seen = np.cumsum(w)[last]
        precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
        ap = float(np.sum(np.diff(tp, prepend=0.0) * precision) / ref_total)
    return value, ap


def _values(job: tuple[str, str, float, int, int]) -> np.ndarray:
    """``(draws + 1, 2)``: weak recall and AP of the point estimate and of every draw."""
    folder, scope, budget, draws, seed = job
    data, totals = _events(Path(folder), scope)
    n = totals.shape[1]
    picks = np.random.default_rng(seed).integers(0, n, size=(draws, n))
    weights = np.vstack([np.ones(n)] + [np.bincount(row, minlength=n) for row in picks])
    return np.array([_one(data, totals, w, budget, scope == "all") for w in weights])


def _interval(d: np.ndarray) -> tuple[float, float]:
    ok = d[np.isfinite(d)]
    return (float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))) if len(ok) else (np.nan, np.nan)


def recount(s: Settings, workers: int = 4) -> dict[str, Any]:
    """Recompute C-M0, its intervals, the decision, the alert and the deployment checks, and compare.

    .. code-block:: python

        recount(s)["decision"]
    """
    evaluation = s.layout.root / "evaluation"
    analysis = json.loads((evaluation / "statistics" / "analysis.json").read_text())
    lock = json.loads((s.layout.root / "lock" / "lock.json").read_text())
    challenger = lock["content"]["selected"]["challenger"]
    e, rules = s.r4["evaluation"], s.r4["decision"]
    budget, draws, rng = float(e["budget"]), int(e["bootstrap"]["draws"]), int(e["bootstrap"]["seed"])
    seeds = s.r4["seeds"]
    jobs = [(str(evaluation / "test" / f"{arm}-s{k}"), scope, budget, draws, rng)
            for arm in (challenger, "M0") for k in seeds for scope in ("all", "4")]
    with decode_pool(min(workers, len(jobs))) as pool:
        results = dict(zip([(Path(j[0]).name, j[1]) for j in jobs], pool.map(_values, jobs), strict=True))

    def paired(scope: str, column: int) -> tuple[list[float], np.ndarray]:
        a = np.stack([results[(f"{challenger}-s{k}", scope)][:, column] for k in seeds])
        b = np.stack([results[(f"M0-s{k}", scope)][:, column] for k in seeds])
        return (a[:, 0] - b[:, 0]).tolist(), (a[:, 1:] - b[:, 1:]).mean(axis=0)

    weak_seeds, weak_draws = paired("all", 0)
    ap_seeds, ap_draws = paired("all", 1)
    four_seeds, four_draws = paired("4", 0)
    weak = {"delta": float(np.mean(weak_seeds)), "seeds": weak_seeds}
    ap = {"delta": float(np.mean(ap_seeds)), "seeds": ap_seeds}
    four = {"delta": float(np.mean(four_seeds)), "seeds": four_seeds}
    for part, d in ((weak, weak_draws), (ap, ap_draws), (four, four_draws)):
        part["low"], part["high"] = _interval(d)
    joint = int((np.isfinite(weak_draws) & np.isfinite(ap_draws)).sum())

    gain, margin = float(rules["min_gain"]), float(rules["ap_margin"])
    numbers = [weak["delta"], weak["low"], weak["high"], ap["delta"], ap["low"], ap["high"]]
    # Technical failures of the challenger's objective, counted from the cache arrays themselves.
    empty = False
    if s.r4["stage2"].get(challenger, {}).get("consistency"):
        for k in seeds:
            with np.load(s.layout.root / "cache" / "teacher" / f"s{k}.npz") as cache:
                empty |= len(cache["target"]) == 0
    if empty or not all(np.isfinite(numbers)) or joint < float(e["min_valid_fraction"]) * draws:
        verdict = "Unavailable"
    elif weak["delta"] >= gain and weak["low"] > 0 and min(weak["seeds"]) > 0 and ap["low"] >= -margin:
        verdict = "Ranking gain supported"
    elif weak["high"] < gain:
        verdict = "Useful gain ruled out"
    elif weak["delta"] >= gain and weak["low"] > 0 and ap["high"] < -margin:
        verdict = "Material AP trade-off"
    else:
        verdict = "Inconclusive"
    alert = bool(four["delta"] < float(rules["alert_4mrad"]) or four["high"] < 0)

    frozen = {}
    for arm in (challenger, "M0"):
        fp, found = [], []
        for k in seeds:
            t = pd.read_parquet(evaluation / "test" / f"{arm}-s{k}" / "frames.parquet",
                                columns=["fp", "weak_tp", "weak_n"])
            fp.append(float(t["fp"].sum() / len(t)))
            found.append(float(t["weak_tp"].sum() / t["weak_n"].sum()))
        frozen[arm] = (float(np.mean(fp)), float(np.mean(found)))
    (fp, found), (fp0, found0) = frozen[challenger], frozen["M0"]
    low, high = map(float, rules["fp_band"])
    matched = fp == 0 if fp0 == 0 else abs(fp - fp0) <= float(rules["fp_relative"]) * fp0
    transfer, better = bool(low <= fp <= high), bool(found > found0 and (matched or fp < fp0))
    recommendation = bool(verdict == "Ranking gain supported" and not alert and np.isfinite(four["high"])
                          and transfer and better and analysis["prefix_invariance"])

    problems: list[str] = []

    def agree(name: str, mine: Any, recorded: Any) -> None:
        same = (mine == recorded) if isinstance(mine, (str, bool)) else bool(
            np.allclose(mine, np.asarray(recorded, np.float64), atol=TOLERANCE, rtol=0, equal_nan=True))
        if not same:
            problems.append(f"recount of {name}: {mine} differs from {recorded}")

    primary = analysis["contrasts"]["C-M0"]
    for name, mine, recorded in (("weak50", weak, primary["weak50"]), ("ap", ap, primary["ap"]),
                                 ("weak4", four, primary["weak4"])):
        for key in ("delta", "low", "high", "seeds"):
            agree(f"{name} {key}", mine[key], recorded[key])
    agree("joint valid draws", joint, analysis["joint_valid_draws"])
    if analysis["prefix_invariance"]:
        agree("decision", verdict, analysis["decision"]["decision"])
    agree("4 mrad alert", alert, analysis["alert_4mrad"]["raised"])
    agree("threshold transfer", transfer, analysis["deployment"]["transfer"])
    agree("frozen-cutoff comparison", better, analysis["deployment"]["frozen_improvement"])
    recorded_rates = [analysis["deployment"][k] for k in ("fp_mean", "fp_mean_reference")]
    agree("frozen FP/frame", [fp, fp0], recorded_rates)
    agree("recommendation", recommendation, analysis["recommendation"])
    return {"passed": not problems, "problems": problems, "challenger": challenger, "weak50": weak, "ap": ap,
            "weak4": four, "joint_valid_draws": joint, "draws": draws, "decision": verdict, "alert_4mrad": alert,
            "transfer": transfer, "frozen_improvement": better, "recommendation": recommendation,
            "tolerance": TOLERANCE}
