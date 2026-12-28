"""Which single next comparison the measured failures support, and the record that a later round would start from.

Every route states the largest loss it could recover, the benefit that is plausible after chance, and the risks for
bright true sites and from losses below the visibility cutoff. ``supported`` needs a plausible benefit of at least the
declared minimum in both seeds. Weak sites below the cutoff count: a detector can find many of them. None of this fits a
model, and an association in the diagnostics does not show that a model will benefit.

.. code-block:: python

    write_branches(s)["next_comparison"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round7 import extensions as X
from bragg_spotiflow.round7.decisions import MIN_VALID
from bragg_spotiflow.round7.evaluate import NEW, REFERENCE
from bragg_spotiflow.round7.settings import Settings, receipt, write_receipt

LIMIT = "An association in these diagnostics does not establish that a model would benefit."
VIEWS = ("Z", "F")                                       # zone and free views count equally
UNITS = {"weak": "weak_gain", "pair": "pair_gain", "bright": "bright_reduction", "localization": "weak_gain"}


def totals(table: pd.DataFrame, names: str | Sequence[str], seeds: Sequence[int]) -> np.ndarray:
    """Sum of some columns over the zone views and over the free views: one row per seed, one column per kind.

    .. code-block:: python

        totals(outcomes, ["suppressed_by_nms", "no_raw_maximum"], [0, 1]).shape        # (2, 2)
    """
    names = [names] if isinstance(names, str) else list(names)
    return np.array([[float(table.loc[(table["seed"] == seed) & (table["kind"] == kind), names].to_numpy(float).sum())
                      for kind in VIEWS] for seed in seeds])


def ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """``top / bottom``, undefined where the denominator is zero.

    .. code-block:: python

        ratio(np.array([1.0, 1.0]), np.array([2.0, 0.0]))        # [0.5, nan]
    """
    return np.divide(top, bottom, out=np.full(np.shape(top), np.nan), where=np.asarray(bottom) > 0)


def shares(table: pd.DataFrame, top: str | Sequence[str], bottom: str, seeds: Sequence[int]) -> np.ndarray:
    """Pooled ``top / bottom`` of :func:`totals`.

    .. code-block:: python

        shares(outcomes, "below_cutoff", "sites", [0, 1]).mean(axis=1)
    """
    return ratio(totals(table, top, seeds), totals(table, bottom, seeds))


def judge(plausible: Sequence[float], minimum: float, blocked: str = "", unclear: str = "", unit: str = "points"
          ) -> tuple[str, str]:
    """Status of a route from its plausible benefit in every seed, unless a condition blocks it or leaves it open.

    .. code-block:: python

        judge([0.05, 0.04], 0.03)        # ('supported', ...)
    """
    if unclear or not np.isfinite(plausible).all():
        return "unresolved", unclear or "the loss cannot be measured in every seed and kind of view"
    if blocked:
        return "unsupported", blocked
    text = " and ".join(f"{100 * v:.1f}" for v in plausible)
    if min(plausible) >= minimum:
        return "supported", f"plausible benefit of {text} {unit} in the two seeds, minimum {100 * minimum:g}"
    if max(plausible) < minimum:
        return "unsupported", f"plausible benefit of only {text} {unit}, below the minimum of {100 * minimum:g}"
    return "unresolved", f"the seeds disagree: {text} {unit} around the minimum of {100 * minimum:g}"


def tables(s: Settings, arm: str) -> dict[str, pd.DataFrame]:
    """The joined diagnostic tables of the arm that serves as reference for later rounds.

    .. code-block:: python

        tables(s, "Original")["outcomes"]
    """
    from bragg_spotiflow.round7.post import table_path

    out = {}
    for k in ("outcomes", "coverage", "chance", "pair_summary", "penalty", "flow_errors", "flow_changes"):
        t = pd.read_parquet(table_path(s, k))
        out[k] = t[t["arm"] == arm]
    return out | {"capacity": pd.read_parquet(table_path(s, "capacity")),
                  "effects": pd.read_parquet(s.layout.scores / "effects.parquet")}


def chance_share(t: Mapping[str, pd.DataFrame], column: str, seeds: Sequence[int]) -> np.ndarray:
    """Part of the observed coverage of surviving candidates that random points with the same counts also reach.

    One row per seed, one column per kind of view.

    .. code-block:: python

        chance_share(t, "any_weak", [0, 1])
    """
    c = t["chance"]
    c = c[(c["stage"] == "refined") & (c["radius_px"] == 2.0) & (c["alpha_mrad"] == "all") & (c["coverage"] == column)]
    return np.minimum(shares(c, "null_mean", "observed", seeds), 1.0)


def pair_support(t: Mapping[str, pd.DataFrame]) -> str:
    """Why the close pairs of the zone and free views are too few for a decision, or nothing.

    .. code-block:: python

        pair_support(t)        # ''
    """
    e = t["effects"]
    e = e[(e["quantity"] == "pair_primary@50") & (e["scope"] == "ZF") & (e["measure"] == "difference")]
    good = len(e) and e["valid"].iloc[0] >= MIN_VALID * e["draws"].iloc[0] > 0 and e["families"].iloc[0] >= 2
    return "" if good else "too few families have such pairs"


def weight(route: Mapping[str, Any], rules: Mapping[str, float]) -> float:
    """The most that a route could recover in its worse seed, in units of its declared minimum.

    .. code-block:: python

        weight({"recoverable": [0.6, 0.5], "primary_benefit": "weak"}, {"weak_gain": 0.03})        # 16.7
    """
    worse = min(route["recoverable"])
    return worse / float(rules[UNITS[route["primary_benefit"]]]) if math.isfinite(worse) else -1.0


def candidate_formation(weak: Mapping[str, np.ndarray], pair: Mapping[str, np.ndarray], too_few: str,
                        rules: Mapping[str, float]) -> dict[str, Any]:
    """Status and sole primary benefit of new candidates, for weak sites or for close pairs.

    ``weak`` and ``pair`` hold the ``loss`` per seed and kind of view and the ``rate`` at which sites (pairs) that have
    their candidates are found today. New candidates are expected to succeed as often. Candidates that lie near a site
    by chance lower this rate, so the benefit is a cautious one. If both benefits have the same status, the larger loss
    in units of its minimum decides.

    .. code-block:: python

        candidate_formation({"loss": lost, "rate": rate}, {"loss": merged, "rate": pair_rate}, "", rules)["status"]
    """
    options, text = [], []
    for name, label, x, unclear in (("weak", "weak sites", weak, ""), ("pair", "close pairs", pair, too_few)):
        gain = (x["loss"] * x["rate"]).mean(axis=1).tolist()
        status, why = judge(gain, float(rules[UNITS[name]]), unclear=unclear)
        options.append({"primary_benefit": name, "status": status, "recoverable": x["loss"].mean(axis=1).tolist(),
                        "plausible_benefit": gain})
        text.append(f"{label}: {why}")
    order = ("unsupported", "unresolved", "supported")
    best = max(options, key=lambda x: (order.index(x["status"]), weight(x, rules)))
    return best | {"reason": "; ".join(text)}


def routes(s: Settings, t: Mapping[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """All routes of the brief with their losses, plausible benefits, risks and status, from :func:`tables`.

    ``recoverable`` is an upper bound: the loss without the part that chance or the target itself explains.
    ``plausible_benefit`` decides the status. The two differ only where new candidates have to be formed.

    .. code-block:: python

        [(r["route"], r["status"]) for r in routes(s, tables(s, "Original"))]
    """
    seeds, rules = [int(k) for k in s.r7["training"]["seeds"]], s.r7["rules"]
    o = t["outcomes"][t["outcomes"]["point"] == "prefix"]
    weak, visible = (o[o["group"] == k] for k in ("weak", "visible_weak"))
    missing = ["suppressed_by_nms", "moved_by_refinement", "no_raw_maximum"]
    lost, low, found = (shares(weak, k, "sites", seeds) for k in (missing, "below_cutoff", "found"))
    c = t["coverage"][(t["coverage"]["stage"] == "refined") & (t["coverage"]["radius_px"] == 2.0)]
    covered, chance = shares(c, "distinct_weak_only", "weak_sites", seeds), chance_share(t, "distinct_weak_only", seeds)
    rate, distinct = ratio(found, 1.0 - lost), 1.0 - covered
    p = t["pair_summary"][t["pair_summary"]["division"] == "all"]
    merged = shares(p, ["one merged peak", "no peak"], "pairs", seeds)
    alike = 1.0 - shares(p, "ideal_two_peaks", "pairs", seeds)
    pen = t["penalty"][t["penalty"]["kind"].isin(VIEWS)].groupby("seed").mean(numeric_only=True)
    gate = s.r5["gate"]

    def mean(x: np.ndarray) -> list[float]:
        return x.mean(axis=1).tolist()

    def risks(names: str | Sequence[str]) -> dict[str, list[float]]:
        """Bright true sites found today, and how much of a loss of weak sites lies above the visibility cutoff."""
        return {"bright_true_recall": pen["bright_true_recall"].tolist(),
                "visible_share_of_the_loss": mean(ratio(totals(visible, names, seeds), totals(weak, names, seeds)))}

    out = []
    best = candidate_formation({"loss": lost, "rate": rate}, {
        "loss": merged - np.minimum(alike, merged),
        "rate": ratio(shares(p, "recovered_prefix", "pairs", seeds), 1.0 - merged)}, pair_support(t), rules)
    if np.mean(alike) > 0.5:
        best["reason"] += f". Representation limit: the ideal target merges {100 * np.mean(alike):.0f} % of close pairs"
    out.append({"route": "candidate formation", "stage": 4, **best,
                "largest_loss": {"weak sites without a surviving candidate": mean(lost),
                                 "close pairs without two peaks": mean(merged),
                                 "close pairs merged by the ideal target": mean(alike)},
                "risks": risks(missing) | {"weak_sites_found_if_they_have_a_candidate": mean(rate)},
                "comparison": {"arms": ["one 32 x 32 global self-attention block",
                                        "parameter-matched convolutional block at 32 x 32"],
                               "fixed": "skip features, decoder, targets, slot order, optimizer, seeds 0 and 1",
                               "require": "distinct candidate coverage and final recall improve at equal FP cost"}})
    # Ranking. It can add no more than the gap between distinct coverage and recall, without the part due to chance.
    gain = mean((covered - found) * (1.0 - chance))
    status, why = judge(gain, float(rules["weak_gain"]))
    why += ", with a perfect ranking" if np.isfinite(gain).all() else ""
    out.append({"route": "candidate ranking", "stage": 5, "status": status, "reason": why,
                "primary_benefit": "weak", "recoverable": gain, "plausible_benefit": gain,
                "largest_loss": {"weak sites with a candidate below the cutoff": mean(low),
                                 "weak sites with a distinct candidate that are not found": mean(covered - found)},
                "risks": risks("below_cutoff") | {"coverage_expected_by_chance": mean(chance)},
                "comparison": {"arms": ["original score", "independent per-candidate MLP (R1)",
                                        "sparse candidate attention (R3)"],
                               "code": "src/bragg_spotiflow/round5/heads.py",
                               "fixed": "frozen detector and proposals; no lattice input; rematching after reranking",
                               "training_data": "reserved head families only, unseen by the detector"}})
    # Protected penalty. Its eligible errors must be numerous enough to carry the declared reduction.
    eligible = pen["eligible_share"].tolist()
    few = [text for bad, text in (
        ((pen["bright_errors_per_frame"] < float(gate["min_fp_per_frame"])).any(), "too few bright errors per frame"),
        ((pen["eligible_share"] < float(gate["min_eligible_fraction"])).any(), "too few bright errors are eligible"),
        ((pen["eligible_families"] < int(gate["min_families"])).any(), "eligible errors come from too few families"))
        if bad]
    status, why = judge(eligible, float(rules["bright_reduction"]), "; ".join(few), unit="% of these errors")
    out.append({"route": "bright errors", "stage": 5, "status": status, "reason": why, "primary_benefit": "bright",
                "recoverable": eligible, "plausible_benefit": eligible,
                "largest_loss": {
                    "bright errors per frame at the common recall": pen["bright_errors_per_frame"].tolist()},
                "risks": {"bright_true_recall": pen["bright_true_recall"].tolist(),
                          "bright_recall_lost_if_cut_by_score": pen["recall_at_risk"].tolist(),
                          "already_rejected_by_ranking": pen["already_rejected_share"].tolist()},
                "comparison": {"arms": ["unchanged training", "extra negative weight on eligible bright peaks",
                                        "the same weights shuffled within the frame"],
                               "code": "src/bragg_spotiflow/round5/{mining,loss}.py",
                               "fixed": "state of pass 2, remaining slots, protected accepted and unresolved sites"}})
    # A set detector. Sites that share one candidate are what a fixed list cannot split.
    cap = t["capacity"][(t["capacity"]["division"] == "all") & (t["capacity"]["target"] == "accepted")]
    enough = cap[cap["ceiling"] >= 0.99]["queries"]
    blocked = "" if len(enough) else "no tabulated query number covers 99 % of the sites"
    if (distinct.mean(axis=1) <= low.mean(axis=1)).any():
        blocked = blocked or "missing distinct candidates are not the largest loss"
    status, why = judge(mean(distinct * rate), float(rules["weak_gain"]), blocked)
    if status == "supported":
        status, why = "unresolved", f"{why}; candidate formation has to be tested first"
    out.append({"route": "set detector", "stage": 6, "status": status, "reason": why, "primary_benefit": "weak",
                "recoverable": mean(distinct), "plausible_benefit": mean(distinct * rate),
                "largest_loss": {"weak sites without a distinct candidate": mean(distinct)}, "risks": risks(missing),
                "queries_for_99_percent": int(enough.min()) if len(enough) else None,
                "comparison": {"arms": ["D0 ordinary refinement without query attention",
                                        "D1 ordinary refinement with query attention"],
                               "later": "D2 and D3 (denoising) only for a residual coverage or localization problem",
                               "fixed": "query number, image features, capacity, slots, three decoder evaluations"}})
    # Localization. What a perfect correction of the matched detections would add at the strict tolerance.
    f = t["flow_changes"]
    strict, wide = (shares(f[f["radius_px"] == r].assign(one=1.0), "recall_refined", "one", seeds) for r in (1.0, 2.0))
    e = t["flow_errors"]
    e = e[(e["population"] == "fixed identities") & (e["stratum"] == "all") & (e["position"] == "refined")]
    gain = mean(wide - strict)
    status, why = judge(gain, float(rules["weak_gain"]))
    out.append({"route": "subpixel refinement", "stage": 7, "status": status, "reason": f"recall within 1 px: {why}",
                "primary_benefit": "localization", "recoverable": gain, "plausible_benefit": gain,
                "largest_loss": {"median center error of fixed anchor-site pairs (px)": mean(
                    shares(e.assign(one=1.0), "median_px", "one", seeds))},
                "risks": {"bright_true_recall": pen["bright_true_recall"].tolist()},
                "comparison": {"arms": ["continuous center", "two-coordinate residual, Smooth L1",
                                        "stereographic flow, componentwise L1"],
                               "fixed": "detector, proposals and confidences; patches centered on predictions",
                               "deferred": "geodesic loss: its scale is 2 / (1 + r^2) per pixel"}})
    return out


def recommend(rows: Sequence[Mapping[str, Any]], rules: Mapping[str, float]) -> dict[str, Any]:
    """At most one next comparison: the supported route for the dominant loss, in units of its own minimum.

    .. code-block:: python

        recommend(routes(s, tables(s, "Original")), s.r7["rules"])["route"]
    """
    good = [r for r in rows if r["status"] == "supported"]
    if not good:
        return {"route": None, "reason": "no route is supported; nothing further is recommended"}
    best = max(good, key=lambda r: weight(r, rules))
    return {"route": best["route"], "stage": best["stage"], "reason": best["reason"], "comparison": best["comparison"]}


def write_branches(s: Settings) -> dict[str, Any]:
    """Write ``branches.json``: extensions, routes with reusable inputs, and one recommendation or none.

    .. code-block:: python

        write_branches(s)["extensions"][0]["decision_reason"]
    """
    if receipt(s, "diagnostics") is None:
        raise RuntimeError("the diagnostics are missing; no route can be judged")
    primary = read_json(s.layout.root / "decisions.json")["primary"]["recommendation"]
    arm = NEW if primary["action"] == "adopt" else REFERENCE
    rows = routes(s, tables(s, arm))
    root = s.layout.root
    inputs = {"proposals": root / "proposals", "labels": root / "cache", "calibration": root / "calibration",
              "checkpoints": root / "fits", "diagnostics": root / "diagnostics"}
    content = {
        "reference": {"arm": arm, "primary_action": primary["action"], "provisional": primary["action"] not in (
            "adopt", "keep the reference"), "reason": primary["reason"]},
        "extensions": X.resolve(s), "routes": rows, "next_comparison": recommend(rows, s.r7["rules"]),
        "minimum_benefits": s.r7["rules"], "reusable_inputs": {k: str(p.relative_to(root)) for k, p in inputs.items()},
        "kept_fixed": "data policy, seed pairing, evaluation, thresholds and the chosen reference",
        "head_families": "reserved and unread in this round; their labels and proposals have to be prepared first",
        "limitation": LIMIT, "started": False}
    path = root / "branches.json"
    write_json(path, content)
    write_receipt(s, "branches", "diagnostics", [path])
    return content


__all__ = ["candidate_formation", "chance_share", "judge", "pair_support", "ratio", "recommend", "routes", "shares",
           "tables", "totals", "weight", "write_branches"]
