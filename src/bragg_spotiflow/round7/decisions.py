"""Paired effects and the decision rules, both declared before any comparison was computed.

An effect is ``new minus reference`` averaged over the seeds, or a relative reduction where stated. Every quantity is
an array over the rows of :func:`multiplicities`: the point estimate, the family bootstrap, and one row without each
family. The answer to a comparison has separate fields for data validity, effect, support, safeguards and trade-offs,
so that one good number cannot hide a failed check.

.. code-block:: python

    m = multiplicities(37, 2000, 0)
    benefit = effect([new0 - ref0, new1 - ref1], m)
    decide("weak", benefit, {"visible sites": guard(change, -0.01)}, [], s.r7["rules"])["recommendation"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bragg_spotiflow.metrics import bootstrap_multiplicity

# Declared minimum useful effect of every kind of intervention: key in ``rules``, unit of the text.
MINIMUM = {"weak": "weak_gain", "bright": "bright_reduction", "pair": "pair_gain",
           "localization": "localization_reduction"}
MIN_VALID = 0.99
ACTIONS = ("adopt", "hold for review", "keep the reference", "unresolved", "none")


def multiplicities(n_families: int, draws: int, seed: int) -> np.ndarray:
    """Family weights: every family once, then the bootstrap draws, then one row that leaves out each family.

    .. code-block:: python

        multiplicities(3, 2000, 0).shape        # (2004, 3)
    """
    return np.vstack([np.ones((1, n_families)), bootstrap_multiplicity(n_families, draws, seed),
                      1 - np.eye(n_families)]).astype(np.int64)


def _state(delta: float, seeds: Sequence[float], low: float, high: float, minimum: float) -> str:
    if delta >= minimum and all(v > 0 for v in seeds) and low > 0:
        return "useful"
    return "useful gain excluded" if high < minimum else "inconclusive"


def _percentiles(values: np.ndarray) -> tuple[float, float]:
    good = values[np.isfinite(values)]
    return tuple(np.percentile(good, [2.5, 97.5]).tolist()) if len(good) > 1 else (math.nan, math.nan)


def effect(per_seed: Sequence[np.ndarray], m: np.ndarray, contributing: np.ndarray | None = None) -> dict[str, Any]:
    """Mean effect over the seeds with its family interval and its values without each family.

    ``per_seed`` holds one array over the rows of ``m`` per seed. A draw is valid only if every seed is defined.
    ``contributing`` marks the families with any site of the endpoint. The values without a family use the draws that
    happen not to contain it; see :func:`without`.

    .. code-block:: python

        effect([d0, d1], m)["low"]
    """
    n = m.shape[1]
    stack = np.stack([np.asarray(v, np.float64) for v in per_seed])
    mean = stack.mean(axis=0)
    draws, left = mean[1:-n], mean[-n:]
    low, high = _percentiles(draws)
    used = np.ones(n, bool) if contributing is None else np.asarray(contributing, bool)
    rows = []
    for f in range(n):
        kept = draws[m[1:-n, f] == 0]
        rows.append({"family": f, "delta": float(left[f]), "seeds": stack[:, len(mean) - n + f].tolist(),
                     **dict(zip(("low", "high"), _percentiles(kept), strict=True)),
                     "valid": int(np.isfinite(kept).sum()), "draws": len(kept),
                     "families": int(used.sum()) - int(used[f])})
    return {"delta": float(mean[0]), "low": low, "high": high, "seeds": stack[:, 0].tolist(),
            "valid": int(np.isfinite(draws).sum()), "draws": len(draws), "families": int(used.sum()),
            "without_family": rows}


def without(e: Mapping[str, Any], family: int) -> dict[str, Any]:
    """An effect with one family left out, in the form that the rules read.

    .. code-block:: python

        without(benefit, 3)["low"]
    """
    return e["without_family"][family] | {"without_family": []}


def reduction(new: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Relative reduction ``1 - new / reference``, NaN where the reference is zero or either value is undefined.

    .. code-block:: python

        reduction(np.array([8.5, 1.0]), np.array([10.0, 0.0]))         # [0.15, nan]
    """
    new, reference = np.asarray(new, np.float64), np.asarray(reference, np.float64)
    ratio = np.divide(new, reference, out=np.full(np.broadcast(new, reference).shape, np.nan),
                      where=np.isfinite(reference) & (reference > 0))
    return 1.0 - ratio


def guard(change: Mapping[str, Any], limit: float, side: str = "low") -> dict[str, Any]:
    """Status of a safeguard: the whole interval must stay on the allowed side of ``limit``.

    ``side="low"``: the lower bound must be at least ``limit`` (recalls). ``side="high"``: the upper bound may be at
    most ``limit`` (errors). It has failed if the interval lies entirely on the other side.

    .. code-block:: python

        guard({"low": -0.004, "high": 0.02, ...}, -0.01)["status"]        # 'kept'
    """
    low, high = change["low"], change["high"]
    if not usable(change):
        status = "unresolved"
    elif side == "low":
        status = "kept" if low >= limit else "failed" if high < limit else "unresolved"
    else:
        status = "kept" if high <= limit else "failed" if low > limit else "unresolved"
    return {"status": status, "limit": limit, "side": side,
            **{k: change[k] for k in ("delta", "low", "high", "seeds", "valid", "draws", "families")}}


def usable(e: Mapping[str, Any], min_families: int = 2) -> bool:
    """Whether an effect is defined in every seed, in 99 % of the draws and for at least two families.

    .. code-block:: python

        usable(effect([d0, d1], m))
    """
    numbers = (e["delta"], e["low"], e["high"], *e["seeds"])
    return all(math.isfinite(v) for v in numbers) and e["draws"] > 0 and e["valid"] >= MIN_VALID * e["draws"] \
        and e["families"] >= min_families


def fragility(e: Mapping[str, Any], minimum: float) -> dict[str, Any]:
    """Families whose omission changes the sign of the effect or its practical state.

    .. code-block:: python

        fragility(benefit, 0.03)["fragile"]
    """
    state = _state(e["delta"], e["seeds"], e["low"], e["high"], minimum)
    rows = e["without_family"]
    sign = [r["family"] for r in rows if not math.isfinite(r["delta"]) or r["delta"] * e["delta"] <= 0]
    changed = [r["family"] for r in rows if math.isfinite(r["delta"])
               and _state(r["delta"], r["seeds"], r["low"], r["high"], minimum) != state]
    values = [r["delta"] for r in rows if math.isfinite(r["delta"])]
    return {"fragile": bool(sign or changed), "direction_changes_without": sign, "state_changes_without": changed,
            "range": [min(values), max(values)] if values else [math.nan, math.nan]}


def decide(kind: str, benefit: Mapping[str, Any], safeguards: Mapping[str, Mapping[str, Any]],
           flags: Sequence[str], rules: Mapping[str, float], problems: Sequence[str] = (),
           omitted: Sequence[str] = ()) -> dict[str, Any]:
    """The prespecified answer to one comparison.

    ``adopt`` needs a useful effect, every safeguard kept and no trade-off flag; with a flag the result is held for
    review. A failed safeguard or an excluded useful gain keeps the reference. Everything else is unresolved, and the
    reference stays in use. ``problems`` are defects of the data or missing fits: nothing is concluded then.
    ``omitted`` lists the action that the same rule gives without each family; a different one makes the result fragile.

    .. code-block:: python

        decide("weak", benefit, {"visible sites": guard(...)}, ["U loses 4.1 points"], rules)["recommendation"]
    """
    minimum = float(rules[MINIMUM[kind]])
    fields = {k: benefit.get(k) for k in ("delta", "low", "high", "seeds")} | {"minimum": minimum}
    if problems:
        return {"data_validity": {"status": "blocked", "reasons": list(problems)},
                "effect": fields | {"status": "not estimated"}, "support": {"status": "not assessed"},
                "safeguards": {"status": "not assessed"}, "trade_offs": [],
                "recommendation": {"action": "none", "reason": "; ".join(problems)}}
    enough = usable(benefit, int(rules["min_families"]))
    fragile = fragility(benefit, minimum)
    support = {"status": "sufficient" if enough else "insufficient", "families": benefit["families"],
               "valid_draws": benefit["valid"], "draws": benefit["draws"], **fragile}
    state = _state(benefit["delta"], benefit["seeds"], benefit["low"], benefit["high"], minimum) if enough \
        else "inconclusive"
    reasons = []
    if not enough:
        reasons.append("the effect is undefined, has too few valid draws or fewer than two families")
    else:
        reasons += [text for ok, text in (
            (benefit["delta"] >= minimum, "the mean effect is below the useful minimum"),
            (all(v > 0 for v in benefit["seeds"]), "not every seed is favorable"),
            (benefit["low"] > 0, "the interval includes zero or less")) if not ok]
    status = [g["status"] for g in safeguards.values()]
    guards = "failed" if "failed" in status else "unresolved" if "unresolved" in status else "kept"
    broken = " and ".join(k for k, g in safeguards.items() if g["status"] == guards)
    if guards == "failed":
        action, why = "keep the reference", f"the safeguard fails for {broken}"
    elif state == "useful gain excluded":
        action, why = "keep the reference", "a gain of the useful size is excluded"
    elif state == "inconclusive":
        action, why = "unresolved", "; ".join(reasons)
    elif guards == "unresolved":
        action, why = "unresolved", f"the safeguard is not shown to hold for {broken}"
    elif flags:
        action, why = "hold for review", "; ".join(flags)
    else:
        action, why = "adopt", "useful effect in every seed, interval above zero, every safeguard kept"
    support["action_changes_without"] = [i for i, other in enumerate(omitted) if other != action]
    support["fragile"] = support["fragile"] or bool(support["action_changes_without"])
    return {"data_validity": {"status": "valid", "reasons": []}, "effect": fields | {"status": state,
                                                                                     "reasons": reasons},
            "support": support, "safeguards": {"status": guards, "each": {k: dict(v) for k, v in safeguards.items()}},
            "trade_offs": list(flags), "recommendation": {"action": action, "reason": why}}


def trade_offs(changes: Mapping[str, Mapping[str, Mapping[str, Any]]], drop: float) -> list[str]:
    """Losses that hold an adoption for review, and disagreements in direction between zone and free views.

    ``changes[group][scope]`` are effects; scopes are ``U``, ``Z``, ``F`` and ``ZF_4``. A mean loss of more than
    ``drop`` counts for weak sites and for the protected groups.

    .. code-block:: python

        trade_offs({"weak sites": {"U": u, "Z": z, "F": f}}, 0.03)
    """
    names = {"U": "original views", "Z": "zone views", "F": "free views", "ZF_4": "4 mrad zone and free views",
             "U_4": "4 mrad original views"}
    out = []
    for group, scopes in changes.items():
        for scope, e in scopes.items():
            if math.isfinite(e["delta"]) and e["delta"] < -drop:
                out.append(f"{group} on {names.get(scope, scope)} lose {-100 * e['delta']:.1f} points of recall")
    return out


__all__ = ["ACTIONS", "MINIMUM", "decide", "effect", "fragility", "guard", "multiplicities", "reduction", "trade_offs",
           "usable", "without"]
