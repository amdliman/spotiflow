"""The validation selection rule.

In a pool, an arm is eligible if its seed-mean count AP is within the margin of the pool's best. The largest seed-mean
validation weak recall at the FP budget wins; eligible arms within the tie width of it are ordered by median batch-1
latency, then deployed parameters, then arm number.

.. code-block:: python

    winner, rows = select(["M0", "M1"], values, latency, parameters, s.r4["selection"])
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def select(pool: Sequence[str], values: Mapping[str, Mapping[str, Sequence[float]]], latency_ms: Mapping[str, float],
           parameters: Mapping[str, int], rules: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """The selected arm and every row with its eligibility and tie break.

    ``values[arm]`` holds the seed lists ``weak50`` and ``ap``; arms with an undefined or unsupported weak recall are
    listed as excluded.

    Raises
    ------
    RuntimeError
        If no arm of the pool has a defined result.

    .. code-block:: python

        select(["M1"], {"M1": {"weak50": [0.3, 0.31], "ap": [0.7, 0.7]}}, {"M1": 9.0}, {"M1": 10}, rules)[0]  # 'M1'
    """
    margin, tie = float(rules["ap_margin"]), float(rules["recall_tie"])
    rows = []
    for arm in pool:
        v = values[arm]
        weak, ap = float(np.mean(v["weak50"])), float(np.mean(v["ap"]))
        rows.append({"arm": arm, "weak50": weak, "ap": ap, "weak50_seeds": [float(x) for x in v["weak50"]],
                     "ap_seeds": [float(x) for x in v["ap"]], "latency_ms": float(latency_ms[arm]),
                     "parameters": int(parameters[arm]), "defined": bool(np.isfinite([weak, ap]).all())})
    defined = [r for r in rows if r["defined"]]
    if not defined:
        raise RuntimeError(f"no arm of {list(pool)} has a supported validation endpoint")
    best_ap = max(r["ap"] for r in defined)
    for r in rows:
        r["eligible"] = bool(r["defined"] and r["ap"] >= best_ap - margin)
        r["excluded"] = "" if r["eligible"] else ("undefined endpoint" if not r["defined"] else
                                                  f"count AP more than {margin} below the best {best_ap:.6f}")
    eligible = [r for r in rows if r["eligible"]]
    top = max(r["weak50"] for r in eligible)
    close = [r for r in eligible if r["weak50"] >= top - tie]
    winner = min(close, key=lambda r: (r["latency_ms"], r["parameters"], int(r["arm"][1:])))
    for r in rows:
        r["within_tie"] = r in close
        r["selected"] = r is winner
    return winner["arm"], rows
