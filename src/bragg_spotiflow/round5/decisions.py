"""Validation decisions and the test verdicts, all from unrounded values and prespecified limits.

Each validation decision is written once to ``decisions/`` with the numbers it used: the gate (B), whether the penalty
arms ran, the target width (A), the common recall target, and the single combination (D). ``systems`` and
``comparisons`` follow from them.

.. code-block:: python

    choose_width(s)["selected"], choose_combination(s)["kind"]
    [c["name"] for c in comparisons(s)]
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round4.lock import frozen
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.settings import Settings

RECORDS = ("gate", "penalty", "width", "recall_target", "combination")


def decision(s: Settings, name: str) -> dict[str, Any] | None:
    """A frozen decision record, or ``None`` before it was made.

    .. code-block:: python

        decision(s, "width")["selected"]       # 'A2', or None if neither width passed
    """
    path = s.layout.decisions / f"{name}.json"
    return read_json(path) if path.is_file() else None


def record(s: Settings, name: str, content: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze a decision; a different later one is an error."""
    return frozen(s.layout.decisions / f"{name}.json", content)


# ---------------------------------------------------------------------------------------------------------------------
# Rules on plain numbers
# ---------------------------------------------------------------------------------------------------------------------


def guard(first: float, second: float, margin: float) -> bool:
    """Whether ``first`` is at most ``margin`` below ``second``; undefined values fail.

    .. code-block:: python

        guard(0.390, 0.400, 0.010)       # True
    """
    # A difference of exactly the margin passes despite binary rounding.
    return bool(np.isfinite([first, second]).all() and first - second >= -margin - 1e-12)


def width_rule(base: Mapping[str, float], candidates: Mapping[str, Mapping[str, float]], rules: Mapping[str, Any]
               ) -> dict[str, Any]:
    """The seed-0 choice between the target widths from ``ap``, ``weak`` and ``pair`` of each.

    .. code-block:: python

        width_rule({"ap": 0.5, "weak": 0.2, "pair": 0.3}, {"A1": {...}, "A2": {...}}, rules)["selected"]
    """
    margin, tie = float(rules["safeguard"]), float(rules["pair_tie"])
    rows = {}
    for name, v in candidates.items():
        checks = {"ap": guard(v["ap"], base["ap"], margin), "weak": guard(v["weak"], base["weak"], margin),
                  "pair_defined": bool(math.isfinite(v["pair"]) and math.isfinite(base["pair"]))}
        rows[name] = {"values": dict(v), "checks": checks, "qualifies": all(checks.values())}
    good = [n for n in rows if rows[n]["qualifies"]]
    out = {"base": dict(base), "candidates": rows, "selected": None}
    if not good:
        return out | {"reason": "neither width kept count AP and weak recall within the safeguards"}
    best = max(rows[n]["values"]["pair"] for n in good)
    close = [n for n in good if best - rows[n]["values"]["pair"] <= tie + 1e-12]
    chosen = max(close, key=lambda n: (rows[n]["values"]["weak"], rows[n]["values"]["ap"], n == "A2"))
    reason = "higher primary-pair recovery" if len(close) == 1 else "pair recovery tied; weak recall, AP, then A2"
    return out | {"selected": chosen, "reason": reason if len(good) > 1 else "only this width passed the safeguards"}


def paired(first: Sequence[float], second: Sequence[float]) -> dict[str, Any]:
    """Seed differences and their mean; undefined if any seed is.

    .. code-block:: python

        paired([0.31, 0.30], [0.28, 0.29])["mean"]        # 0.02
    """
    seeds = [float(a) - float(b) for a, b in zip(first, second, strict=True)]
    return {"seeds": seeds, "mean": float(np.mean(seeds))}


def reduction(first: Sequence[float], second: Sequence[float]) -> dict[str, Any]:
    """Relative reduction ``1 - first / second`` per seed; undefined for a zero or missing baseline.

    .. code-block:: python

        reduction([0.8, 0.6], [1.0, 1.0])["mean"]         # 0.3
    """
    seeds = [1.0 - float(a) / float(b) if math.isfinite(b) and b > 0 else float("nan")
             for a, b in zip(first, second, strict=True)]
    return {"seeds": seeds, "mean": float(np.mean(seeds))}


def reaches(effect: Mapping[str, Any], margin: float) -> bool:
    """Positive in every seed with a mean of at least ``margin`` (the smoke run uses negative margins)."""
    values = np.array([*effect["seeds"], effect["mean"]])
    return bool(np.isfinite(values).all() and (values[:-1] > min(0.0, margin)).all()
                and effect["mean"] >= margin - 1e-12)


Values = Mapping[str, Sequence[float]]


def qualifies(kind: str, own: Values, references: Mapping[str, Values], rules: Mapping[str, Any]) -> dict[str, Any]:
    """Whether a component may enter the combination; every check is listed.

    ``kind`` is ``width`` (reference ``B0``), ``penalty`` (``B0`` and ``Bperm``) or ``context`` (``R0`` and ``R1``).
    Values are seed lists of ``ap, weak, pair, strong, bright_rate`` (bright FP per frame at the common recall) and
    ``bright_recall``.

    .. code-block:: python

        qualifies("context", r3, {"R0": r0, "R1": r1}, s.r5["rules"])["passed"]
    """
    margin = float(rules["safeguard"])

    def guards(reference: str, names: Sequence[str]) -> dict[str, bool]:
        return {f"{n} vs {reference}": all(guard(a, b, margin) for a, b in zip(own[n], references[reference][n],
                                                                              strict=True)) for n in names}

    if kind == "width":
        effects = {"pair vs B0": (paired(own["pair"], references["B0"]["pair"]), float(rules["pair_gain"]))}
        checks = guards("B0", ("ap", "weak"))
    elif kind == "penalty":
        effects = {"bright reduction vs B0": (reduction(own["bright_rate"], references["B0"]["bright_rate"]),
                                              float(rules["bright_reduction"])),
                   "bright reduction vs Bperm": (reduction(own["bright_rate"], references["Bperm"]["bright_rate"]),
                                                 float(rules["bright_reduction_control"]))}
        checks = guards("B0", ("ap", "weak", "bright_recall"))
    elif kind == "context":
        effects = {"weak vs R0": (paired(own["weak"], references["R0"]["weak"]), float(rules["weak_gain_r0"])),
                   "weak vs R1": (paired(own["weak"], references["R1"]["weak"]), float(rules["weak_gain_r1"]))}
        checks = guards("R0", ("ap", "strong")) | guards("R1", ("ap", "strong"))
    else:
        raise ValueError(f"unknown component {kind!r}")
    rows = {k: e | {"margin": m, "passed": reaches(e, m)} for k, (e, m) in effects.items()}
    return {"kind": kind, "effects": rows, "safeguards": checks,
            "passed": all(r["passed"] for r in rows.values()) and all(checks.values())}


def combination_rule(context: bool, width: str | None, penalty: bool) -> dict[str, Any]:
    """The at most one combination that the qualified components justify.

    .. code-block:: python

        combination_rule(True, "A2", False)["systems"]       # ['A2.R1', 'A2.R3']
    """
    if context and (width or penalty):
        detector = width or "B1"
        return {"kind": "context", "detector": detector, "systems": [f"{detector}.R1", f"{detector}.R3"],
                "main": f"{detector}.R3", "reason": f"R3 and {detector} both qualify"}
    if width and penalty:
        name = f"{width}+B1"
        return {"kind": "penalty", "detector": name, "systems": [name], "main": name,
                "reason": f"{width} and B1 qualify without R3"}
    missing = [n for n, ok in (("R3", context), ("a target width", bool(width)), ("B1", penalty)) if not ok]
    return {"kind": None, "detector": None, "systems": [], "main": None,
            "reason": "no two components qualify; not qualified: " + ", ".join(missing)}


# ---------------------------------------------------------------------------------------------------------------------
# Validation decisions of the run
# ---------------------------------------------------------------------------------------------------------------------


def endpoint_values(s: Settings, system: str, seed: int, split: str = "validation") -> dict[str, float]:
    """AP and the ranked endpoints of a scored system at the main budget (NaN where unsupported).

    .. code-block:: python

        endpoint_values(s, "B0", 0)["weak"]
    """
    scope = SC.points(s, system, seed, split)["scopes"]["all"]
    at = scope["budget"][f"{s.r5['evaluation']['budget']:g}"]
    out = {"ap": scope["ap"], "weak": at["weak"], "pair": at["pair_primary"], "strong": at["strong_quarter"],
           "recall": at["all"]}
    matched = SC.result_folder(s, system, seed, split) / "matched.json"
    if matched.is_file():
        point = read_json(matched)["scopes"]["all"]
        out |= {"bright_rate": point["bright_fp"], "bright_recall": point["bright_ref"]}
    return out


def seed_values(s: Settings, system: str) -> dict[str, list[float]]:
    """Validation endpoints as seed lists."""
    rows = [endpoint_values(s, system, k) for k in s.r5["seeds"]]
    return {k: [r[k] for r in rows] for k in rows[0]}


def choose_width(s: Settings) -> dict[str, Any]:
    """Select the target width on seed 0 of the whole validation split.

    .. code-block:: python

        choose_width(s)["selected"]
    """
    seed = int(s.r5["seeds"][0])
    keys = ("ap", "weak", "pair")
    values = {n: {k: endpoint_values(s, n, seed)[k] for k in keys} for n in ("B0", "A1", "A2")}
    return record(s, "width", width_rule(values.pop("B0"), values, s.r5["rules"]) | {"seed": seed})


def recall_target(s: Settings) -> float:
    """The common recall ``r*``: mean over the B0 seeds of the validation recall of all sites at the main budget.

    .. code-block:: python

        recall_target(s)
    """
    values = [endpoint_values(s, "B0", k)["recall"] for k in s.r5["seeds"]]
    return float(record(s, "recall_target", {"value": float(np.mean(values)), "seeds": values,
                                             "definition": "mean over B0 seeds of the pooled validation recall at "
                                             f"{s.r5['evaluation']['budget']} counted FP per frame"})["value"])


def choose_combination(s: Settings, room: Callable[[str], str | None] | None = None) -> dict[str, Any]:
    """Test every component against its validation limits and derive the one allowed combination.

    ``room`` names the shortage if a combination of a kind does not fit the GPU limit. ``justified`` keeps what the
    results alone would have started.

    .. code-block:: python

        choose_combination(s)["systems"]
    """
    rules, base = s.r5["rules"], seed_values(s, "B0")
    checks = {"R3": qualifies("context", seed_values(s, "B0.R3"), {"R0": base, "R1": seed_values(s, "B0.R1")}, rules)}
    width = decision(s, "width")["selected"]
    if width:
        checks[width] = qualifies("width", seed_values(s, width), {"B0": base}, rules)
    penalty = decision(s, "penalty")["runs"]
    if penalty:
        checks["B1"] = qualifies("penalty", seed_values(s, "B1"), {"B0": base, "Bperm": seed_values(s, "Bperm")}, rules)
    rule = combination_rule(checks["R3"]["passed"], width if width and checks[width]["passed"] else None,
                            penalty and checks["B1"]["passed"])
    known = decision(s, "combination")
    if known is not None:
        # The time left differs in a later job, so only the part that follows from the results is compared.
        if known["justified"] != rule["main"]:
            raise RuntimeError("the combination no longer follows from the validation results")
        return known
    justified, shortage = rule["main"], room(rule["kind"]) if room and rule["kind"] else None
    if shortage:
        rule = {"kind": None, "detector": None, "systems": [], "main": None,
                "reason": f"{rule['reason']}, but it was not started: {shortage}"}
    return record(s, "combination", rule | {"justified": justified, "components": checks})


# ---------------------------------------------------------------------------------------------------------------------
# Systems and comparisons
# ---------------------------------------------------------------------------------------------------------------------


def systems(s: Settings, split: str) -> list[tuple[str, int]]:
    """Every ``(system, seed)`` evaluated on a split under the recorded decisions.

    .. code-block:: python

        systems(s, "test")        # never a rejected width, R3x or another diagnostic replay
    """
    seeds = [int(k) for k in s.r5["seeds"]]
    names = ["B0", "B0.tta", "B0.R1", "B0.R2", "B0.R3"]
    width, penalty, combined = (decision(s, k) for k in ("width", "penalty", "combination"))
    if split == "validation":
        names += ["B0.R3x", "B0.R3self"]
    if width and width["selected"]:
        names.append(width["selected"])
    if penalty and penalty["runs"]:
        names += ["B1", "Bperm"]
    if combined:
        names += combined["systems"]
    out = [(n, k) for n in names for k in seeds]
    if split == "validation":
        out += [(n, seeds[0]) for n in ("A1", "A2") if (n, seeds[0]) not in out]
    return out


def comparisons(s: Settings) -> list[dict[str, Any]]:
    """The registered paired comparisons ``first - second`` with their question and role.

    .. code-block:: python

        [c["name"] for c in comparisons(s) if c["role"] == "primary"]
    """
    def row(first: str, second: str, question: str, role: str) -> dict[str, Any]:
        return {"name": f"{first} vs {second}", "first": first, "second": second, "question": question, "role": role}

    out = [row("B0.R3", "B0.R1", "C2", "primary"), row("B0.R3", "B0", "C2", "primary"),
           row("B0.R1", "B0", "C2", "secondary"), row("B0.R2", "B0.R1", "C2", "diagnostic"),
           row("B0.tta", "B0", "TTA", "descriptive")]
    width, penalty, combined = (decision(s, k) for k in ("width", "penalty", "combination"))
    if width and width["selected"]:
        out.append(row(width["selected"], "B0", "A", "primary"))
    if penalty and penalty["runs"]:
        out += [row("B1", "B0", "B", "primary"), row("B1", "Bperm", "B", "primary"),
                row("Bperm", "B0", "B", "secondary")]
    if combined and combined["kind"] == "context":
        d, main = combined["detector"], combined["main"]
        out += [row(main, other, "D", "secondary") for other in (d, "B0.R3", f"{d}.R1", "B0")]
    elif combined and combined["kind"] == "penalty":
        out += [row(combined["main"], other, "D", "secondary") for other in (width["selected"], "B1", "B0")]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Test verdicts
# ---------------------------------------------------------------------------------------------------------------------


def support(effect: Mapping[str, Any], margin: float, safeguards: Mapping[str, Mapping[str, Any]],
            rules: Mapping[str, Any], min_valid: float) -> dict[str, Any]:
    """The mechanical verdict on one contrast.

    ``effect`` and every safeguard hold ``delta, seeds, low, high, valid, draws``, positive meaning better.

    .. code-block:: python

        support(contrast["weak"], 0.010, {"ap": contrast["ap"]}, s.r5["rules"], 0.99)["verdict"]
    """
    def defined(c: Mapping[str, Any]) -> bool:
        return bool(np.isfinite([c["delta"], c["low"], c["high"], *c["seeds"]]).all()
                    and c["valid"] >= min_valid * c["draws"])

    out: dict[str, Any] = {"margin": float(margin)}
    if not defined(effect):
        return out | {"verdict": "unsupported endpoint", "reason": "the endpoint is undefined, not reached or has "
                      "fewer valid draws than required"}
    broken = [k for k, c in safeguards.items() if not defined(c)]
    kept = {k: bool(defined(c) and c["low"] >= -float(rules["safeguard"])) for k, c in safeguards.items()}
    out["safeguards"] = kept
    favorable = all(x > 0 for x in effect["seeds"])
    gained = favorable and effect["delta"] >= margin and effect["low"] > 0
    if gained and all(kept.values()):
        return out | {"verdict": "supported", "reason": "both seeds favorable, mean at least the margin, lower bound "
                      "above zero, safeguards kept"}
    if gained:
        lost = [k for k, ok in kept.items() if not ok]
        return out | {"verdict": "gain without its safeguards", "reason": "not established: " + ", ".join(lost)
                      + (f" (undefined: {', '.join(broken)})" if broken else "")}
    if margin > 0 and effect["high"] < margin:
        return out | {"verdict": "useful gain excluded", "reason": "the upper bound lies below the margin"}
    if not favorable and any(x > 0 for x in effect["seeds"]):
        return out | {"verdict": "sign conflict between seeds", "reason": "the seeds disagree in direction"}
    if margin == 0 and effect["high"] <= 0:
        return out | {"verdict": "no gain", "reason": "the upper bound is not above zero"}
    return out | {"verdict": "inconclusive", "reason": "the interval allows both a useful gain and none"}


PRIMARY = {"A": (("pair_primary", "B0", "pair_gain"),),
           "B": (("bright_reduction", "B0", "bright_reduction"),
                 ("bright_reduction", "Bperm", "bright_reduction_control")),
           "C2": (("weak", "B0.R1", "weak_gain_r1"), ("weak", "B0", "weak_gain_r0"))}
SAFEGUARDS = {"A": ("ap", "weak"), "B": ("ap", "weak", "bright_recall"), "C2": ("ap", "strong_quarter")}


def verdicts(s: Settings, contrasts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Practical support of A, B and C2 on test, and the complementarity of a combination.

    A question that never ran is ``not tested``; it cannot be ranked or called a failure.

    .. code-block:: python

        verdicts(s, contrasts)["C2"]["verdict"]
    """
    rules, valid = s.r5["rules"], float(s.r5["evaluation"]["min_valid_fraction"])
    width, penalty, combined = (decision(s, k) for k in ("width", "penalty", "combination"))
    first = {"A": width["selected"], "B": "B1" if penalty["runs"] else None, "C2": "B0.R3"}
    skipped = {"A": width["reason"], "B": penalty["reason"]}
    out: dict[str, Any] = {}
    for question, rows in PRIMARY.items():
        if first[question] is None:
            out[question] = {"verdict": "not tested", "reason": skipped[question], "contrasts": {}}
            continue
        parts = {}
        for metric, second, margin in rows:
            c = contrasts[f"{first[question]} vs {second}"]
            # The brightness control answers one question only: is the direction right against equal added weight?
            guards = {} if second == "Bperm" else {k: c[k] for k in SAFEGUARDS[question]}
            parts[f"{metric} vs {second}"] = support(c[metric], float(rules[margin]), guards, rules,
                                                     valid)
        kinds = [p["verdict"] for p in parts.values()]
        overall = "supported" if set(kinds) == {"supported"} else next(k for k in kinds if k != "supported")
        out[question] = {"system": first[question], "verdict": overall, "contrasts": parts}
    out["D"] = complementarity(s, contrasts, combined, rules, valid)
    return out


def complementarity(s: Settings, contrasts: Mapping[str, Mapping[str, Any]], combined: Mapping[str, Any],
                    rules: Mapping[str, Any], valid: float) -> dict[str, Any]:
    """Whether a combination keeps each parent's benefit and beats each parent on the other parent's endpoint.

    .. code-block:: python

        complementarity(s, contrasts, decision(s, "combination"), rules, 0.99)["complementary"]
    """
    if not combined["kind"]:
        return {"verdict": "not tested", "reason": combined["reason"], "contrasts": {}}
    main, detector = combined["main"], combined["detector"]
    own = {"B1": "bright_reduction", "B0.R3": "weak"}
    parents = [detector, "B0.R3"] if combined["kind"] == "context" else [main.split("+")[0], "B1"]
    parts, kept, gained = {}, [], []
    for parent, other in (parents, parents[::-1]):
        c = contrasts[f"{main} vs {parent}"]
        endpoint, gain = own.get(parent, "pair_primary"), own.get(other, "pair_primary")
        retained = bool(np.isfinite(c[endpoint]["low"]) and c[endpoint]["low"] >= -float(rules["safeguard"]))
        verdict = support(c[gain], 0.0, {}, rules, valid)
        parts[parent] = {"own_endpoint": endpoint, "own_benefit_retained": retained, "added_endpoint": gain,
                         "added_gain": verdict["verdict"]}
        kept.append(retained)
        gained.append(verdict["verdict"] == "supported")
    good = all(kept) and all(gained)
    return {"system": main, "verdict": "complementary" if good else "not shown to be complementary",
            "complementary": good, "exploratory": True, "contrasts": parts}
