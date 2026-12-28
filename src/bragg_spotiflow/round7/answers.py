"""The questions of the round and their answers: one row per question, built from the saved tables and decisions.

A row names both methods, the effect with its uncertainty, what it is based on, its status, a conclusion in plain words,
the evidence, the limits and the next comparison that the result makes eligible. A value that is not supported says so;
it is never shown as zero. Nothing here computes a score.

.. code-block:: python

    [r["conclusion"] for r in build(tables, decisions, branches, s.r7)]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.round7.decisions import MIN_VALID
from bragg_spotiflow.round7.figures import OUTCOMES
from bragg_spotiflow.round7.routing import shares

NAMES = {"Original": "repeated original view", "Mixed": "mixed native views"}
FULL = {"Original": "The training shows the original view (U) of a crystal in all four passes.",
        "Mixed": "The training shows the original view (U) in two passes, a stored zone view (Z) in one and a stored "
                 "free view (F) in one."}
BOTH = f"{NAMES['Mixed']} against {NAMES['Original']}"
FINAL = "both final fits of each seed"
VIEWS = {"ZF": "zone and free views", "Z": "zone views", "F": "free views", "U": "original views"}
SEEDS_ONLY = "values of the two seeds; no family interval was computed for this diagnostic"
DISAGREEMENT = "A false detection is one without an accepted A8 site. It may still be a real reflection."


def number(value: float, unit: str) -> str:
    """A value as text; an undefined one says so.

    .. code-block:: python

        number(0.412, "recall"), number(3.4, "count"), number(math.nan, "recall")   # ('41.2 %', '3.40', 'undefined')
    """
    if value is None or not math.isfinite(value):
        return "undefined"
    return {"recall": f"{100 * value:.1f} %", "count": f"{value:.2f}", "px": f"{value:.2f} px"}[unit]


def signed(value: float, unit: str) -> str:
    """A change as text: recalls in percentage points, reductions in percent.

    .. code-block:: python

        signed(0.031, "recall"), signed(0.0002, "recall")         # ('+3.1 points', '+0.02 points')
        signed(-0.2, "reduction")                                 # '20 % more'
    """
    if value is None or not math.isfinite(value):
        return "undefined"
    if unit == "reduction":
        return f"{abs(100 * value):.0f} % {'fewer' if value >= 0 else 'more'}"
    text = f"{100 * value:+.1f}" if unit == "recall" else f"{value:+.2f}"
    if unit == "recall" and not float(text):
        text = f"{100 * value:+.2f}" if abs(value) >= 5e-5 else "+0.0"        # the side of zero stays visible
    return (text if float(text) else text[1:]) + (" points" if unit == "recall" else "")      # no signed zero


def reading(e: Mapping[str, Any]) -> str:
    """What the family interval of an effect shows.

    .. code-block:: python

        reading({"delta": 0.02, "low": 0.01, "high": 0.03, "valid": 2000, "draws": 2000, "families": 37})   # 'higher'
    """
    if not all(math.isfinite(e[k]) for k in ("delta", "low", "high")) or e["valid"] < MIN_VALID * e["draws"] \
            or e["families"] < 2:
        return "not supported"
    return "higher" if e["low"] > 0 else "lower" if e["high"] < 0 else "no clear difference"


class Results:
    """Access to the saved tables by quantity and kind of view.

    .. code-block:: python

        Results(tables, decisions, branches, s.r7).effect("weak@50")["delta"]
    """

    def __init__(self, tables: Mapping[str, pd.DataFrame], decisions: Mapping[str, Any], branches: Mapping[str, Any],
                 config: Mapping[str, Any]) -> None:
        self.t, self.primary, self.branches, self.config = tables, decisions["primary"], branches, config
        self.arms, self.seeds = config["training"]["arms"], [int(k) for k in config["training"]["seeds"]]
        self.rules = config["rules"]

    def effect(self, quantity: str, scope: str = "ZF", measure: str = "difference", table: str = "effects",
               new: str = "Mixed") -> dict[str, Any]:
        """One row of the effects with the seed means of both methods; undefined if it could not be computed."""
        t = self.t[table]
        r = t[(t["quantity"] == quantity) & (t["scope"] == scope) & (t["measure"] == measure) & (t["new"] == new)]
        # Without a list that reaches the budget there is no common recall and no effect at it.
        e = r.iloc[0].to_dict() if len(r) else dict.fromkeys(t, math.nan) | {"valid": 0, "draws": 0, "families": 0}
        return e | {"new_mean": float(np.mean([e[f"new_seed{k}"] for k in self.seeds])),
                    "reference_mean": float(np.mean([e[f"reference_seed{k}"] for k in self.seeds]))}

    def based_on(self, group: str, scope: str, families: int, what: str = "sites") -> str:
        """Eligible sites or pairs, families and frames behind a pooled recall."""
        p, c = self.t["operating_points"], self.t["coverage_by_role"]
        kinds = list(scope) if scope == "ZF" else [scope]
        first = p[(p["part"] == "primary") & (p["arm"] == self.arms[0]) & (p["seed"] == self.seeds[0])
                  & (p["group"] == group) & (p["angle"].astype(str) == "all")].drop_duplicates("kind").set_index("kind")
        total = " + ".join(f"{int(first.loc[k, 'total']):,} {k}" for k in kinds)
        frames = int(c[(c["part"] == "primary") & c["kind"].isin(kinds)]["frames"].sum())
        return f"{total} {what}, {frames:,} frames, {int(families)} families"

    def route(self, name: str) -> str:
        """Status of a later comparison in one line."""
        r = next(r for r in self.branches["routes"] if r["route"] == name)
        return f"{r['route']}: {r['status']} ({r['reason']})"

    def pooled(self, table: str, top: str | Sequence[str], bottom: str, **where: Any) -> dict[str, list[float]]:
        """``top / bottom`` pooled within Z and within F, then averaged; one value per seed for both methods."""
        t = self.t[table]
        for column, value in where.items():
            t = t[t[column] == value]
        return {a: shares(t[t["arm"] == a], top, bottom, self.seeds).mean(axis=1).tolist() for a in self.arms}


def row(name: str, question: str, effect: str, based_on: str, status: str, conclusion: str, *,
        methods: str = BOTH, uncertainty: str = SEEDS_ONLY, evidence: Sequence[str] = (),
        limitations: Sequence[str] = (), safeguards: str = "none", skipped_reason: str | None = None,
        reuse: Sequence[str] = (), next_comparison: str | None = None, numbers: Mapping[str, Any] | None = None
        ) -> dict[str, Any]:
    """One answer. ``evidence`` are tables of the package, ``reuse`` are folders of the run on scratch.

    .. code-block:: python

        row("flow", "Does the correction help?", "...", "...", "measured", "...")["methods"]
    """
    return {"id": name, "question": question, "methods": methods, "effect": effect, "uncertainty": uncertainty,
            "based_on": based_on, "safeguards": safeguards, "status": status, "conclusion": conclusion,
            "evidence": [f"tables/{t}.csv.gz" for t in evidence], "limitations": list(limitations),
            "skipped_reason": skipped_reason, "reuse": list(reuse), "next_comparison": next_comparison,
            "numbers": dict(numbers or {})}


def recall_row(r: Results, name: str, question: str, quantity: str, scope: str, what: str, *,
               guard: str | None = None, unit: str = "sites", **more: Any) -> dict[str, Any]:
    """A recall of both methods at equal false positives; ``guard`` names the safeguard that it belongs to.

    .. code-block:: python

        recall_row(r, "zone", "Is the gain present on zone views?", "weak@50", "Z", "weak disks")
    """
    e, group = r.effect(quantity, scope), quantity.split("@")[0]
    status = reading(e)
    text = {"higher": f"Mixed views find more {what} on {VIEWS[scope]}.",
            "lower": f"Mixed views find fewer {what} on {VIEWS[scope]}.",
            "no clear difference": f"The data show no clear difference for {what} on {VIEWS[scope]}.",
            "not supported": f"The data do not support an estimate for {what} on {VIEWS[scope]}."}[status]
    safeguards = "none"
    if guard is not None:
        g = r.primary["safeguards"]["each"][guard]
        limit = f"{-100 * g['limit']:g} point"
        safeguards = f"loss of at most {limit}: {g['status']}"
        text += {"kept": f" A loss of more than {limit} is excluded.",
                 "failed": f" The loss is larger than the allowed {limit}.",
                 "unresolved": f" A loss of more than {limit} is not excluded."}[g["status"]]
    return row(name, question, comparison(e, "recall"), r.based_on(group, scope, e["families"], unit), status, text,
               uncertainty=interval(e, "recall", r.seeds), safeguards=safeguards,
               evidence=("effects", "operating_points", "support"), reuse=("scores", "matches"),
               skipped_reason="too few defined draws or families" if status == "not supported" else None,
               numbers=numeric(e), **more)


def comparison(e: Mapping[str, Any], unit: str) -> str:
    """Both values and their difference.

    .. code-block:: python

        comparison(r.effect("weak@50"), "recall")     # 'repeated original view 41.2 %, mixed native views 45.0 %: ...'
    """
    kind = "count" if unit == "reduction" else unit
    old, new = (f"{NAMES[a]} {number(e[k], kind)}" for a, k in (("Original", "reference_mean"), ("Mixed", "new_mean")))
    return f"{old}, {new}: {signed(e['delta'], unit)}"


def interval(e: Mapping[str, Any], unit: str, seeds: Sequence[int]) -> str:
    """The family interval and the effect of every seed.

    .. code-block:: python

        interval(r.effect("weak@50"), "recall", [0, 1])
    """
    per_seed = ", ".join(signed(e[f"effect_seed{k}"], unit) for k in seeds)
    if not math.isfinite(e["low"]):
        return f"interval undefined; seeds {per_seed}"
    return f"95 % interval {signed(e['low'], unit)} to {signed(e['high'], unit)}; seeds {per_seed}"


def numeric(e: Mapping[str, Any]) -> dict[str, float]:
    """The unrounded numbers of an effect row, as fractions.

    .. code-block:: python

        numeric(r.effect("weak@50"))["delta"]
    """
    return {k: float(v) for k, v in e.items() if isinstance(v, (int, float, np.integer, np.floating))
            and not isinstance(v, bool)}


def pair_text(values: Mapping[str, Sequence[float]], unit: str = "recall") -> str:
    """Seed values of both methods, for example ``repeated original view 12.0 and 13.1 %``.

    .. code-block:: python

        pair_text({"Original": [0.12, 0.13], "Mixed": [0.10, 0.11]})
    """
    return "; ".join(f"{NAMES[a]} {' and '.join(number(v, unit) for v in seeds)}" for a, seeds in values.items())


def change_text(values: Mapping[str, Sequence[float]]) -> str:
    """Changes of a recall in both seeds of both methods.

    .. code-block:: python

        change_text({"Original": [0.01, 0.02]})        # 'repeated original view +1.0 points and +2.0 points'
    """
    return "; ".join(f"{NAMES[a]} {' and '.join(signed(v, 'recall') for v in seeds)}" for a, seeds in values.items())


# ---------------------------------------------------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------------------------------------------------


def cohort(r: Results) -> dict[str, Any]:
    """Which crystals the comparison covers.

    .. code-block:: python

        cohort(r)["conclusion"]
    """
    t, c = r.t["crystal_systems"], r.t["coverage_by_role"]
    role = {k: t[t["role"] == k] for k in ("detector", "validation")}
    used = {k: v[v["parents_used"] > 0]["system"].tolist() for k, v in role.items()}
    lost = sorted(set(t["system"]) - (set(used["detector"]) & set(used["validation"])))
    counts = {k: (int(v["parents_used"].sum()), int(v["parents_before"].sum())) for k, v in role.items()}
    frames = {p: int(c[c["part"] == p]["frames"].sum()) for p in ("train", "primary")}
    families = {p: int(c[c["part"] == p]["families"].max()) for p in ("train", "primary")}
    shared = [x for x in used["validation"] if x in used["detector"]]
    text = f"The comparison covers {', '.join(shared) or 'no'} crystals."
    if lost:
        text += f" It says nothing reliable about {', '.join(lost)} crystals: training or validation lacks them."
    return row("cohort", "Which crystals and views can be compared without distorted lattices or shared families?",
               f"{counts['detector'][0]} of {counts['detector'][1]} training crystals and {counts['validation'][0]} of "
               f"{counts['validation'][1]} validation crystals keep a valid original, zone and free view",
               f"{families['train']} training families, {frames['train']:,} frames; {families['primary']} validation "
               f"families, {frames['primary']:,} frames", "complete count", text,
               methods="no comparison of methods", uncertainty="complete count, no sampling",
               evidence=("eligibility", "crystal_systems", "coverage_by_role", "excluded_parents"),
               limitations=("A crystal leaves with all its views if the archive stores its cell with a changed metric.",
                            "The written crystal axes of a view are not known, only its archive category."),
               reuse=("manifest", "cache"), numbers={f"{k}_{x}": v for k, both in counts.items()
                                                     for x, v in zip(("used", "before"), both, strict=True)})


def primary_row(r: Results) -> dict[str, Any]:
    """The declared question with the prespecified decision.

    .. code-block:: python

        primary_row(r)["status"]
    """
    e, p = r.effect("weak@50"), r.primary
    action, why = p["recommendation"]["action"], p["recommendation"]["reason"]
    least = f"{100 * p['effect']['minimum']:g} points"
    text = {"adopt": f"Use mixed views from now on: the gain reaches the useful size of {least}, no safeguard fails.",
            "hold for review": f"The gain reaches the useful size of {least}, but review the losses first: {why}.",
            "keep the reference": f"Keep the repeated original view. Reason: {why}.",
            "unresolved": f"The question stays open, and the repeated original view stays in use. Reason: {why}.",
            "none": f"Nothing is concluded: {why}."}[action]
    support = p["support"]
    fragile = "one family alone can change the result" if support.get("fragile") else \
        "no single family changes the result"
    return row("weak recall", "At equal false positives, how many more weak disks are found if two repeated views are "
               "replaced by two native simulations?", comparison(e, "recall"),
               r.based_on("weak", "ZF", e["families"]), action, text, uncertainty=f"{interval(e, 'recall', r.seeds)}; "
               f"{fragile}", safeguards=f"visible and bright true sites: {p['safeguards']['status']}",
               evidence=("effects", "operating_points", "family_changes", "omitted_families", "family_balanced"),
               limitations=("Validation families were seen in earlier rounds, so the result is developmental.",
                            "Two seeds cannot describe the variability of the training."),
               reuse=("fits", "proposals", "matches", "scores"),
               skipped_reason=why if action == "none" else None,
               next_comparison=next_text(r.branches), numbers=numeric(e) | {"minimum": p["effect"]["minimum"]})


def bright_row(r: Results) -> dict[str, Any]:
    """Bright false positives at the recall that both Original seeds reach.

    .. code-block:: python

        bright_row(r)["effect"]
    """
    e, d = r.effect("bright_fp@recall", measure="reduction"), r.effect("bright_fp@recall")
    status = {"higher": "fewer", "lower": "more"}.get(reading(e), reading(e))
    text = {"fewer": "At equal recall, mixed views give fewer bright false detections.",
            "more": "At equal recall, mixed views give more bright false detections.",
            "no clear difference": "At equal recall, the number of bright false detections shows no clear difference.",
            "not supported": "The data do not support a relative change of the bright false detections."}[status]
    return row("bright errors", "At equal recall of all sites, how many bright detections are false?",
               f"{comparison(e, 'reduction')} per frame (difference {signed(d['delta'], 'count')} per frame)",
               r.based_on("all", "ZF", e["families"]), status, text, uncertainty=interval(e, "reduction", r.seeds),
               evidence=("effects", "bright_counts", "penalty"), limitations=(
                   "Bright means measured intensity above the 90th percentile of the training views at that angle.",
                   DISAGREEMENT), reuse=("matches", "diagnostics"), next_comparison=r.route("bright errors"),
               skipped_reason="too few defined draws or a reference without bright errors" if status == "not supported"
               else None, numbers=numeric(e))


def losses_row(r: Results) -> dict[str, Any]:
    """The first step at which weak sites are lost.

    .. code-block:: python

        losses_row(r)["conclusion"]
    """
    names = [k for k in OUTCOMES if k != "found"]
    shares = {k: r.pooled("outcomes", k, "sites", point="prefix", group="weak") for k in ("found", *names)}
    largest = {a: max(names, key=lambda k: np.nan_to_num(np.mean(shares[k][a]))) for a in r.arms}
    first = largest[r.arms[0]]
    same = "with both methods" if len(set(largest.values())) == 1 else \
        f"with the repeated original view; with mixed views: {OUTCOMES[largest[r.arms[1]]][0]}"
    return row("lost weak sites", "At which step are weak disks lost?",
               f"{OUTCOMES[first][0]}: {pair_text(shares[first])}. Found: {pair_text(shares['found'])}",
               r.based_on("weak", "ZF", r.effect("weak@50")["families"]), "measured",
               f"Most weak disks are lost for this reason: {OUTCOMES[first][0]}, {same}.",
               evidence=("outcomes", "site_transitions", "coverage"),
               limitations=("Counts are those of the longest real list with at most 50 false positives per frame.",),
               reuse=("proposals", "diagnostics"), next_comparison=r.route("candidate formation"),
               numbers={f"{a}_{k}": v[a] for k, v in shares.items() for a in r.arms})


def chance_row(r: Results) -> dict[str, Any]:
    """Weak sites near any candidate, compared with the same number of random points.

    .. code-block:: python

        chance_row(r)["effect"]
    """
    c = r.t["chance"]
    c = c[(c["stage"] == "refined") & (c["radius_px"] == 2) & (c["alpha_mrad"] == "all")
          & (c["coverage"] == "any_weak") & c["kind"].isin(("Z", "F"))]
    seen, null = ({a: [float(c[(c["arm"] == a) & (c["seed"] == k)][x].mean()) for k in r.seeds] for a in r.arms}
                  for x in ("observed", "null_mean"))
    excess = float(np.mean([np.subtract(seen[a], null[a]) for a in r.arms]))
    mostly = np.mean(list(null.values())) > 0.5 * np.mean(list(seen.values()))
    text = "The coverage is undefined." if not math.isfinite(excess) else \
        "More than half of this coverage could be chance, so it overstates what a better ranking could recover." \
        if mostly else "Random points explain less than half of this coverage."
    frames = int(c.groupby(["arm", "seed"])["frames"].sum().max())
    return row("coverage and chance", "Do candidates near weak disks show more than chance?",
               f"Weak disks with a candidate within 2 px: {pair_text(seen)}. The same with random points: "
               f"{pair_text(null)}", f"fixed panel of {frames:,} zone and free frames", "measured", text,
               evidence=("chance", "coverage", "ideal_coverage"),
               limitations=("Panel only. Random points keep the number of candidates in every frame.",),
               reuse=("proposals", "diagnostics"), next_comparison=r.route("candidate ranking"),
               numbers={f"{a}_{x}": v[a] for x, v in (("observed", seen), ("random", null)) for a in r.arms})


def background_row(r: Results) -> dict[str, Any]:
    """Detections near weak sites and near matched background places of the same frame.

    .. code-block:: python

        background_row(r)["effect"]
    """
    t = r.t["proximity"]
    t = t[(t["control"] == "same radius and crowding") & (t["group"] == "weak") & (t["radius_px"] == 2)
          & (t["stage"] == "refined, above cutoff") & t["kind"].isin(("Z", "F"))]

    def rate(arm: str, seed: int, column: str) -> float:
        own = t[(t["arm"] == arm) & (t["seed"] == seed)]
        parts = [np.average(g[column], weights=g["pairs"]) if g["pairs"].sum() else np.nan
                 for _, g in own.groupby("kind")]
        return float(np.mean(parts)) if parts else math.nan

    site, control = ({a: [rate(a, k, c) for k in r.seeds] for a in r.arms} for c in ("site_rate", "control_rate"))
    v = r.t["visibility"]
    v = v[(v["percentile"] == "p99") & v["kind"].isin(("Z", "F"))]
    recall = {above: {a: [float(np.average(x["recall"].fillna(0), weights=x["sites"])) if len(x) and x["sites"].sum()
                          else math.nan for k in r.seeds for x in [v[(v["arm"] == a) & (v["seed"] == k)
                                                                     & (v["above"] == above)]]] for a in r.arms}
              for above in (True, False)}
    better = all(s > c for a in r.arms for s, c in zip(site[a], control[a], strict=True))
    pairs = int(t.groupby(["arm", "seed"])["pairs"].sum().max()) if len(t) else 0
    return row("background", "Are weak disks detected more often than background of the same frame?",
               f"A listed detection within 2 px of a weak disk: {pair_text(site)}; of a matched background place: "
               f"{pair_text(control)}", f"{pairs:,} weak sites with a background place", "measured",
               (f"{'Yes, with both methods and seeds.' if better else 'Not with every method and seed.'} Recall of "
                f"weak disks above the visibility limit: {pair_text(recall[True])}; below it: "
                f"{pair_text(recall[False])}."),
               evidence=("proximity", "background_balance", "visibility", "contrast"),
               limitations=("This is proximity, not recall: one detection can serve several places.",
                            "Low contrast in the measured disk does not prove that a site has no signal."),
               reuse=("references", "diagnostics"),
               numbers={f"{a}_{x}": w[a] for x, w in (("sites", site), ("background", control)) for a in r.arms})


def lattice_row(r: Results) -> dict[str, Any]:
    """Recall on and off a lattice that was fitted without labels, and detections at its empty nodes.

    .. code-block:: python

        lattice_row(r)["effect"]
    """
    one = "one mapping, Original seed 0"
    near, node = (r.t[k][(r.t[k]["mapping"] == one) & (r.t[k]["radius_px"] == 1.5) & r.t[k]["kind"].isin(("Z", "F"))]
                  for k in ("lattice_recall", "lattice_nodes"))

    def by_seed(t: pd.DataFrame, column: str) -> dict[str, list[float]]:
        return {a: [float(t[(t["arm"] == a) & (t["seed"] == k)][column].mean(skipna=False)) for k in r.seeds]
                for a in r.arms}

    difference, at_node, in_gap = by_seed(near, "difference_at_equal_strata"), by_seed(node, "node_rate"), \
        by_seed(node, "gap_rate")
    first = node[(node["arm"] == r.arms[0]) & (node["seed"] == r.seeds[0])]
    fitted, frames = int(first["fitted"].sum()), int(first["frames"].sum())
    known = all(math.isfinite(v) for x in (at_node, in_gap) for w in x.values() for v in w)
    if not known:
        text = "Too few frames have a fitted lattice for an answer."
    elif all(a > b for k in r.arms for a, b in zip(at_node[k], in_gap[k], strict=True)):
        text = ("Detections occur more often at empty lattice nodes than in the gaps. The detector completes the "
                "pattern there, or A8 leaves real reflections out.")
    else:
        text = "Empty lattice nodes do not attract more detections than the gaps in every fit."
    return row("lattice", "Does the detector complete a lattice where A8 sees no site?",
               (f"Empty nodes with a detection: {pair_text(at_node)}; places in the gaps: {pair_text(in_gap)}. Recall "
                f"on minus off the lattice at equal brightness, crowding and angle: {change_text(difference)}")
               if known else "undefined",
               f"{fitted} of {frames} panel frames have a fitted lattice", "measured" if known else "not supported",
               text, evidence=("lattice_fits", "lattice_recall", "lattice_nodes"),
               limitations=("A diagnostic only: no lattice enters the model, the targets or the scoring.",
                            "A frame without a fitted lattice is not an example of a missing lattice."),
               skipped_reason=None if known else "a lattice was fitted in too few frames", reuse=("diagnostics",),
               numbers={f"{a}_{x}": w[a] for x, w in (("nodes", at_node), ("gaps", in_gap)) for a in r.arms})


def flow_row(r: Results) -> dict[str, Any]:
    """Center error before and after the flow correction of the same detections.

    .. code-block:: python

        flow_row(r)["conclusion"]
    """
    f = r.t["flow_errors"]
    f = f[(f["population"] == "fixed identities") & (f["stratum"] == "all") & f["kind"].isin(("Z", "F"))]
    median = {x: {a: [float(f[(f["position"] == x) & (f["arm"] == a) & (f["seed"] == k)]["median_px"].mean())
                      for k in r.seeds] for a in r.arms} for x in ("anchor", "refined")}
    c = r.t["flow_changes"]
    c = c[(c["radius_px"] == 1) & c["kind"].isin(("Z", "F"))]
    gain = {a: [float((g["recall_refined"] - g["recall_anchor"]).mean()) for k in r.seeds
                for g in [c[(c["arm"] == a) & (c["seed"] == k)]]] for a in r.arms}
    helps = all(b < a for k in r.arms for a, b in zip(median["anchor"][k], median["refined"][k], strict=True))
    matches = int(f[f["position"] == "refined"].groupby(["arm", "seed"])["matches"].sum().max())
    return row("flow", "Does the predicted offset improve the centers?",
               f"Median center error of the same detections, integer peak: {pair_text(median['anchor'], 'px')}; "
               f"corrected: {pair_text(median['refined'], 'px')}. Change of the recall within 1 px: "
               f"{change_text(gain)}",
               f"up to {matches:,} matched detections per fit", "measured",
               "The offset reduces the center error in every fit." if helps else
               "The offset does not reduce the center error in every fit.",
               evidence=("flow_errors", "flow_changes", "center_errors", "synthetic_single"),
               limitations=("Accuracy is measured against A8 centers, not against an independent standard.",),
               reuse=("proposals", "diagnostics"), next_comparison=r.route("subpixel refinement"),
               numbers={f"{a}_{x}": median[x][a] for x in median for a in r.arms})


def queries_row(r: Results) -> dict[str, Any]:
    """How many queries a set decoder would need.

    .. code-block:: python

        queries_row(r)["conclusion"]
    """
    t = r.t["capacity"]
    t = t[(t["division"] == "all") & (t["target"] == "accepted")].sort_values("queries")
    enough = t[t["ceiling"] >= 0.99]["queries"]
    low, high = t.iloc[0], t.iloc[-1]
    text = "No tabulated number of queries can cover 99 % of the sites." if not len(enough) else \
        f"{int(enough.min()):,} queries per frame are the smallest tabulated number that can cover 99 % of the sites."
    return row("queries", "Can a fixed number of queries hold all disks of a frame?",
               f"{int(low['queries'])} queries: at most {number(low['ceiling'], 'recall')} of the sites, "
               f"{number(low['overflow'], 'recall')} of the frames overflow; {int(high['queries'])} queries: "
               f"{number(high['ceiling'], 'recall')} and {number(high['overflow'], 'recall')}",
               f"{int(low['frames']):,} detector-training frames", "measured", text,
               methods="numbers of queries, before any set decoder is trained",
               uncertainty="exact counts of the frames in use",
               evidence=("capacity", "capacity_counts", "matching_cost", "memory", "training_counts"),
               limitations=("A ceiling says what is possible, not what a set decoder would reach.",),
               reuse=("cache",), next_comparison=r.route("set detector"),
               numbers={"queries": t["queries"].tolist(), "ceiling": t["ceiling"].tolist()})


def next_text(branches: Mapping[str, Any]) -> str:
    """The recommended comparison of a later round, or the reason why there is none.

    .. code-block:: python

        next_text(branches)
    """
    n = branches["next_comparison"]
    return n["reason"] if n["route"] is None else f"{n['route']}: {' against '.join(n['comparison']['arms'])}"


def next_row(r: Results) -> dict[str, Any]:
    """What the measured losses recommend for a later round.

    .. code-block:: python

        next_row(r)["conclusion"]
    """
    n = r.branches["next_comparison"]
    others = "; ".join(f"{x['route']} {x['status']}" for x in r.branches["routes"])
    text = "No later comparison is supported by these losses." if n["route"] is None else \
        f"Test {n['route']} next. Reason: {n['reason']}."
    return row("next comparison", "Which single comparison should come next?", others,
               f"diagnostics of the fits with the {NAMES[r.branches['reference']['arm']]}",
               "none" if n["route"] is None else "proposed, not run", text, methods="later comparisons, none was run",
               uncertainty="a route needs its minimum benefit in both seeds", evidence=(
                   "outcomes", "chance", "pair_summary", "penalty", "flow_changes", "capacity"),
               limitations=(r.branches["limitation"],), reuse=tuple(r.branches["reusable_inputs"].values()),
               next_comparison=next_text(r.branches))


def extension_row(r: Results, e: Mapping[str, Any]) -> dict[str, Any]:
    """A conditional schedule check: its result, or why it did not run and what it would cost.

    .. code-block:: python

        extension_row(r, branches["extensions"][0])["skipped_reason"]
    """
    stage, c = e["stage"], r.config["extensions"][e["stage"]]
    new, reference = (stage, c["reference"]) if "reference" in c else (c["arms"][1], c["arms"][0])
    question = {"Mixed-wide": "Do more native views per crystal help further?",
                "Eight-pass": "Does the result change with twice the training?"}.get(stage, stage)
    names = {"Mixed-wide": "all eligible zone and free views in turn", "Mixed": NAMES["Mixed"],
             "Mixed-8": f"{NAMES['Mixed']}, eight passes", "Original-8": f"{NAMES['Original']}, eight passes"}
    methods = f"{names.get(new, new)} against {names.get(reference, reference)}"
    cost = f"{e['incremental_gpu_hours']:.2f} GPU-hours expected, {e['with_margin_gpu_hours']:.2f} with margin"
    table = f"effects_{stage.lower()}"
    if table in r.t:
        x = r.effect("weak@50", table=table, new=new)
        status = reading(x)
        return row(stage, question, f"{names.get(reference, reference)} {number(x['reference_mean'], 'recall')}, "
                   f"{names.get(new, new)} {number(x['new_mean'], 'recall')}: {signed(x['delta'], 'recall')}",
                   r.based_on("weak", "ZF", x["families"]), status,
                   {"higher": "It finds more weak disks.", "lower": "It finds fewer weak disks."}.get(
                       status, "The data show no clear difference."), methods=methods,
                   uncertainty=interval(x, "recall", r.seeds), evidence=(table, "learning_curves"),
                   limitations=("Secondary study. It cannot change the primary decision.",),
                   reuse=("fits", "proposals"), numbers=numeric(x))
    return row(stage, question, "not run", "no data", e["status"], f"Not run: {e['decision_reason']}.",
               methods=methods, uncertainty=f"cost if it were run: {cost}", evidence=("learning_curves",),
               skipped_reason=e["decision_reason"], reuse=("fits",),
               next_comparison=f"{stage}: {e['status']}; {cost}", numbers={
                   k: e[k] for k in ("incremental_gpu_hours", "with_margin_gpu_hours")})


def build(tables: Mapping[str, pd.DataFrame], decisions: Mapping[str, Any], branches: Mapping[str, Any],
          config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """All questions in the order of the summary.

    .. code-block:: python

        build(tables, decisions, branches, s.r7)[0]["question"]
    """
    r = Results(tables, decisions, branches, config)
    return [
        primary_row(r), cohort(r),
        recall_row(r, "zone views", "Is the change present on zone views?", "weak@50", "Z", "weak disks"),
        recall_row(r, "free views", "Is the change present on free views?", "weak@50", "F", "weak disks"),
        recall_row(r, "original views", "What happens on the original views?", "weak@50", "U", "weak disks",
                   limitations=(f"A loss of more than {100 * r.rules['u_drop']:g} points holds adoption for review.",)),
        recall_row(r, "visible sites", "Do clearly visible disks suffer?", "visible@50", "ZF", "visible disks",
                   guard="visible sites"),
        recall_row(r, "bright true sites", "Do bright true disks suffer?", "bright_ref@50", "ZF", "bright true disks",
                   guard="bright true sites"),
        bright_row(r),
        recall_row(r, "close pairs", "Are both disks of a close pair found, 2.5 to 4 px apart?", "pair_primary@50",
                   "ZF", "complete close pairs", unit="pairs", next_comparison=r.route("candidate formation")),
        losses_row(r), chance_row(r), background_row(r), lattice_row(r), flow_row(r), queries_row(r), next_row(r),
        *(extension_row(r, e) for e in branches["extensions"])]


__all__ = ["BOTH", "FULL", "NAMES", "Results", "build", "comparison", "interval", "next_text", "number", "reading",
           "row", "signed"]
