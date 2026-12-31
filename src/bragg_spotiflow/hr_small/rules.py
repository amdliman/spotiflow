"""The decision rule of this study, fixed before any prediction exists.

A comparison is ``candidate - reference`` with its paired 95% interval over whole material families; all values are read
with full precision. A useful gain needs at least two points of all-site recall with a lower bound above zero, and four
guards: the lower bounds of visible, bright true-site and weak-site recall may not lie below minus one point, and the
upper bound of the change of bright false positives per frame may not lie above zero.

A guard that is not kept is not yet a loss. ``not shown`` says that a loss beyond the limit cannot be excluded, ``loss
shown`` that the whole interval lies below zero as well. An interval of the bright false positives on both sides of
zero is ``uncertain``: neither safe nor harmful. The rules of the earlier studies stay as they are in
:mod:`bragg_spotiflow.rotated.decide`.

.. code-block:: python

    read(e, {"visible": v, "bright_ref": b, "weak": w, "bright_fp": f}, s.cfg["rules"], 0.99)["verdict"]
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from bragg_spotiflow.rotated.decide import reverse, usable

RECALLS = {"visible": "visible-site recall", "bright_ref": "bright true-site recall", "weak": "weak-site recall"}
GUARDS = RECALLS | {"bright_fp": "bright FP per frame"}
GAIN, PROMISING = "useful gain", "promising but inconclusive"
NOT_SHOWN, TRADE = "gain without all guards", "trade-off"
MEANING = {
    GAIN: "at least two points, lower bound above zero, all four guards kept",
    PROMISING: "the same gain and all recall guards kept, but the effect on bright false positives is uncertain",
    NOT_SHOWN: "the same gain, but a recall loss of more than one point cannot be excluded; no loss is shown either",
    TRADE: "the same gain with a shown loss in a failed recall guard, or with a shown increase of bright false "
           "positives",
    "smaller gain": "lower bound above zero, but less than two points", "worse": "upper bound below zero",
    "useful gain excluded": "upper bound below two points", "uncertain": "none of these",
    "unresolved": "a required value or interval has no support"}


def guard(name: str, e: Mapping[str, Any], rules: Mapping[str, float], min_valid: float) -> dict[str, Any]:
    """The state of one guard: ``kept`` or ``unsupported``, for a recall also ``not shown`` or ``loss shown``, and for
    the bright false positives ``uncertain`` or ``increase shown``.

    ``point_test`` is the former test of the bright false positives, the sign of their estimate. It decides nothing.

    .. code-block:: python

        guard("weak", {"delta": -0.02, "low": -0.03, "high": -0.01, ...}, rules, 0.99)["state"]        # 'loss shown'
    """
    rate = name == "bright_fp"
    if not usable(e, min_valid):
        state = "unsupported"
    elif rate:
        state = "kept" if e["high"] <= float(rules["bright_fp"]) else \
            "increase shown" if e["low"] > float(rules["bright_fp"]) else "uncertain"
    else:
        state = "kept" if e["low"] >= -float(rules["guard"]) else "loss shown" if e["high"] < 0 else "not shown"
    out = {"state": state, **{k: e[k] for k in ("delta", "low", "high", "valid", "draws")}}
    # A comparison with NaN is false, so the former test needs a finite estimate.
    return out | ({"point_test": bool(e["delta"] <= float(rules["bright_fp"])) if e["delta"] == e["delta"] else None}
                  if rate else {})


def read(primary: Mapping[str, Any], guards: Mapping[str, Mapping[str, Any]], rules: Mapping[str, float],
         min_valid: float) -> dict[str, Any]:
    """The reading of one comparison at 50 counted false positives per frame; the words are those of :data:`MEANING`.

    A shown harm comes before a guard that failed without one, that before missing support, and that before an
    uncertain effect on the bright false positives.

    .. code-block:: python

        read(e, guards, {"gain": 0.02, "guard": 0.01, "bright_fp": 0.0}, 0.99)["passed"]
    """
    if set(guards) != set(GUARDS):
        raise ValueError(f"the rule needs the guards {', '.join(GUARDS)}")
    checks = {k: guard(k, guards[k], rules, min_valid) for k in GUARDS}
    having = {x: [k for k, c in checks.items() if c["state"] == x] for x in (
        "not shown", "loss shown", "increase shown", "uncertain", "unsupported")}
    harm, gain = having["loss shown"] + having["increase shown"], float(rules["gain"])
    supported = usable(primary, min_valid)
    if not supported:
        word = "unresolved"
    elif primary["delta"] >= gain and primary["low"] > 0:
        word = TRADE if harm else NOT_SHOWN if having["not shown"] else "unresolved" if having["unsupported"] else \
            PROMISING if having["uncertain"] else GAIN
    elif primary["high"] < 0:
        word = "worse"
    elif primary["low"] > 0:
        word = "smaller gain"
    else:
        word = "useful gain excluded" if primary["high"] < gain else "uncertain"
    return {"verdict": word, "passed": word == GAIN, "gain_reached": bool(
        supported and primary["delta"] >= gain and primary["low"] > 0),
        "target_size_excluded": bool(supported and primary["high"] < gain), "primary": dict(primary), "guards": checks,
        "shown_harm": harm, "not_shown": having["not shown"], "uncertain_guards": having["uncertain"],
        "unresolved_guards": having["unsupported"]}


def backwards(v: Mapping[str, Any], rules: Mapping[str, float], min_valid: float) -> dict[str, Any]:
    """The same comparison read in the other direction.

    .. code-block:: python

        backwards(verdicts["hrvmamba_s - hrformer_s"], rules, 0.99)["verdict"]
    """
    return read(reverse(v["primary"]), {k: reverse(e) for k, e in v["guards"].items()}, rules, min_valid)


__all__ = ["GAIN", "GUARDS", "MEANING", "NOT_SHOWN", "PROMISING", "RECALLS", "TRADE", "backwards", "guard", "read"]
