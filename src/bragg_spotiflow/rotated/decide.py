"""Paired effects and the decision rules of the study, all fixed before any prediction exists.

Every quantity is an array whose first value is the estimate and whose other values belong to the family resamples.
Every system was trained once, so an effect is the one paired difference of two such arrays. It describes these fitted
weights; no rule asks for agreement between training runs. The rules read unrounded values.

.. code-block:: python

    e = effect(new - reference)
    verdict(e, {"visible": v, "bright_ref": b, "bright_fp": f}, rules, 0.99)["verdict"]        # 'useful gain'
    select({("ordinary", "spotiflow"): ...}, scores)["selected"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bragg_spotiflow.rotated.settings import FITTED, RAW

FCUNET, BASE = "fcunet", FITTED[0]
CONTRASTS = (("ordinary", "spotiflow"), ("diffusion", "ordinary"), ("advanced", "diffusion"),
             ("diffusion", "spotiflow"), ("advanced", "spotiflow"), ("advanced", "ordinary"),
             *((k, FCUNET) for k in FITTED))
FLOW = tuple((k, RAW[k]) for k in FITTED)        # what the flow changes at inference; secondary, decides nothing
CONTROLS = {"spotiflow": (), "ordinary": (), "diffusion": ("ordinary",), "advanced": ("ordinary", "diffusion")}
GUARDS = {"visible": "visible-site recall", "bright_ref": "bright true-site recall", "bright_fp": "bright FP per frame"}


def effect(difference: np.ndarray) -> dict[str, Any]:
    """The estimate of a paired difference with its pointwise 95% interval and the number of valid paired draws.

    .. code-block:: python

        effect(np.array([0.02, 0.01, 0.03]))["delta"]        # 0.02
    """
    values = np.asarray(difference, np.float64)
    draws = values[1:]
    good = draws[np.isfinite(draws)]
    low, high = np.percentile(good, [2.5, 97.5]).tolist() if len(good) > 1 else (math.nan, math.nan)
    return {"delta": float(values[0]), "low": low, "high": high, "valid": len(good), "draws": len(draws),
            "interval": "pointwise percentile"}


def reverse(e: Mapping[str, Any]) -> dict[str, Any]:
    """The same comparison in the other direction.

    .. code-block:: python

        reverse({"delta": 0.02, "low": 0.01, "high": 0.03})["low"]        # -0.03
    """
    return {**e, "delta": -e["delta"], "low": -e["high"], "high": -e["low"]}


def usable(e: Mapping[str, Any], min_valid: float) -> bool:
    """Whether an effect is defined, with its interval, in enough paired draws.

    .. code-block:: python

        usable(e, 0.99)
    """
    return all(math.isfinite(e[k]) for k in ("delta", "low", "high")) and e["draws"] > 0 \
        and e["valid"] >= min_valid * e["draws"]


def simultaneous(arrays: Mapping[Any, np.ndarray], min_valid: float) -> dict[Any, dict[str, Any]]:
    """Effects with simultaneous 95% intervals over a locked list of contrasts.

    In every draw the largest absolute deviation from the estimate, in units of each contrast's bootstrap standard
    deviation, is taken over the list; the 95th percentile of these maxima times the standard deviation is the half
    width. Only draws in which every contrast is defined count. A contrast without variation takes no part in the
    maximum: if all paired outputs are identical its interval is the estimate itself, otherwise it is ``degenerate``.

    .. code-block:: python

        simultaneous({("ordinary", "spotiflow"): new - reference}, 0.99)["ordinary", "spotiflow"]["low"]
    """
    out = {k: effect(v) for k, v in arrays.items()}
    if not out:
        return out
    values = np.stack([np.asarray(v, np.float64) for v in arrays.values()])
    joint = np.isfinite(values).all(axis=0)
    joint[0] = False
    valid, center = values[:, joint], values[:, :1]
    sd = valid.std(axis=1, ddof=1) if valid.shape[1] > 1 else np.full(len(values), math.nan)
    moves = sd > 1e-15
    factor = math.nan
    if moves.any():
        z = np.abs(valid[moves] - center[moves]) / sd[moves, None]
        factor = float(np.percentile(z.max(axis=0), 95))
    for i, (key, e) in enumerate(out.items()):
        same = bool(not moves[i] and np.all(np.nan_to_num(values[i]) == 0))
        half = float(factor * sd[i]) if moves[i] else 0.0 if same else math.nan
        out[key] = e | {"pointwise_low": e["low"], "pointwise_high": e["high"], "low": e["delta"] - half,
                        "high": e["delta"] + half, "valid": int(valid.shape[1]), "sd": float(sd[i]), "factor": factor,
                        "identical": same, "degenerate": bool(not moves[i] and not same),
                        "interval": "simultaneous, largest standardized deviation"}
    enough = valid.shape[1] >= min_valid * (values.shape[1] - 1)
    return {k: e | {"jointly_supported": bool(enough)} for k, e in out.items()}


def verdict(primary: Mapping[str, Any], guards: Mapping[str, Mapping[str, Any]], rules: Mapping[str, float],
            min_valid: float) -> dict[str, Any]:
    """The prespecified reading of one comparison at 50 counted false positives per frame.

    ``useful gain``: at least two points, lower bound above zero, every guardrail kept.
    ``trade-off``: the same gain with a failed guardrail. ``smaller gain``: lower bound above zero, but not a useful
    gain. ``worse``: upper bound below zero. ``useful gain excluded``: upper bound below two points. ``uncertain``:
    none of these. ``unresolved``: a required estimate or interval has no support.

    .. code-block:: python

        verdict(e, {"visible": v, "bright_ref": b, "bright_fp": f}, {"gain": .02, "guard": .01, "bright_fp": 0}, .99)
    """
    gain, checks = float(rules["gain"]), {}
    for name, e in guards.items():
        rate = name == "bright_fp"
        known = usable(e, min_valid) if not rate else math.isfinite(e["delta"])
        kept = e["delta"] <= float(rules["bright_fp"]) if rate else e["low"] >= -float(rules["guard"])
        checks[name] = {"kept": bool(kept) if known else None,
                        **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}}
    supported = usable(primary, min_valid)
    useful = supported and primary["delta"] >= gain and primary["low"] > 0
    broken = [k for k, c in checks.items() if c["kept"] is False]
    open_checks = [k for k, c in checks.items() if c["kept"] is None]
    if not supported:
        word = "unresolved"
    elif useful:
        word = "trade-off" if broken else "unresolved" if open_checks else "useful gain"
    elif primary["high"] < 0:
        word = "worse"
    elif primary["low"] > 0:
        word = "smaller gain"
    else:
        word = "useful gain excluded" if primary["high"] < gain else "uncertain"
    return {"verdict": word, "passed": word == "useful gain", "target_size_excluded": bool(
        supported and primary["high"] < gain), "primary": dict(primary), "guards": checks, "failed_guards": broken,
        "unresolved_guards": open_checks}


def select(verdicts: Mapping[tuple[str, str], Mapping[str, Any]], scores: Mapping[str, float]) -> dict[str, Any]:
    """The pipeline to use: Spotiflow, unless a more complex one passes against it and against the current choice.

    ``scores`` are the primary scores; the numerical leader is shown but decides nothing.

    .. code-block:: python

        select(verdicts, {"spotiflow": 0.41, "ordinary": 0.44, "diffusion": 0.45, "advanced": 0.45})["selected"]
    """
    current, steps = BASE, []
    for challenger in FITTED[1:]:
        needed = list(dict.fromkeys([(challenger, BASE), (challenger, current)]))
        words = {f"{a} - {b}": verdicts[a, b]["verdict"] for a, b in needed}
        passed = all(verdicts[k]["passed"] for k in needed)
        steps.append({"challenger": challenger, "against": current, "verdicts": words, "switch": passed})
        current = challenger if passed else current
    finite = {k: scores[k] for k in FITTED if math.isfinite(scores.get(k, math.nan))}
    # max() keeps the first of equal scores, which is the simplest system.
    return {"selected": current, "steps": steps, "numerical_leader": max(finite, key=finite.get) if finite else None}


def confirmation_sets(selected: str, scores: Mapping[str, float], verdicts: Mapping[tuple[str, str], Mapping[str, Any]],
                      fcunet: bool = True) -> dict[str, dict[str, Any]]:
    """The full confirmation and the smallest one that still supports the claims of Run 1.

    The smallest holds Spotiflow, FCU-Net, the selected pipeline and its direct simpler controls. If Spotiflow stays,
    the challenger with the best primary score among the resolved comparisons takes that place. Without ``fcunet``,
    because its input failed in Run 1, no contrast with it is locked: an unusable list must not widen the simultaneous
    intervals of the others.

    .. code-block:: python

        confirmation_sets("diffusion", scores, verdicts)["minimum"]["systems"]
    """
    focus = selected
    if selected == BASE:
        valid = [k for k in FITTED[1:] if verdicts[k, BASE]["verdict"] != "unresolved" and math.isfinite(scores[k])]
        focus = max(valid, key=scores.get) if valid else FITTED[1]
    few = [k for k in FITTED if k in {BASE, focus, *CONTROLS[focus]}]

    def described(systems: Sequence[str]) -> dict[str, Any]:
        known = {*systems, FCUNET} if fcunet else set(systems)
        inside = [list(c) for c in CONTRASTS if known >= set(c)]
        return {"systems": list(systems), "fcunet": fcunet, "contrasts": inside, "omitted": [list(c) for c in CONTRASTS
                                                                           if list(c) not in inside]}

    return {"full": described(FITTED), "minimum": described(few) | {"focus": focus}}


def confirmed(claims: Mapping[tuple[str, str], str], verdicts: Mapping[tuple[str, str], Mapping[str, Any]]
              ) -> list[dict[str, str]]:
    """For every contrast, the claim of Run 1, the verdict of Run 2 and whether a claimed gain was confirmed.

    .. code-block:: python

        confirmed({("ordinary", "spotiflow"): "useful gain"}, verdicts)[0]["status"]        # 'confirmed'
    """
    out = []
    for (a, b), claim in claims.items():
        now = verdicts[a, b]["verdict"] if (a, b) in verdicts else "omitted"
        status = "exploratory only" if now == "omitted" else "no claim" if claim != "useful gain" else \
            "confirmed" if now == "useful gain" else "unconfirmed"
        out.append({"contrast": f"{a} - {b}", "run_1": claim, "run_2": now, "status": status})
    return out


__all__ = ["BASE", "CONTRASTS", "CONTROLS", "FCUNET", "FLOW", "GUARDS", "confirmation_sets", "confirmed", "effect",
           "reverse", "select", "simultaneous", "usable", "verdict"]
