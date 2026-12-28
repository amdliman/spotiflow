"""What the GPU job costs, and the choice of the schedule on cost alone.

Before any Round 6 timing the prices come from Round 5's measured baseline; the unknown price of MS16 is a range. The
job replaces them by its own measurements and freezes the first schedule of the configuration that fits.

.. code-block:: python

    forecast(s, prior_timing("expected"), s.r6["plans"][0], reused=[0, 1])["hours"]
    choose(s, timing, reused=[0, 1], available=13800)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round6.settings import Settings, fit_name, receipt, utc

SYSTEMS = ("MS4", "MS16")
TRAIN_FRAMES, VALIDATION_FRAMES, TEST_FRAMES = 47175, 6525, 12900
# Round 5, job 63999471 on a shared A100: B0 update, evaluation and checkpoint around an epoch, one pass per frame.
UPDATE_SECONDS, EPOCH_SECONDS, FRAME_SECONDS = 0.1127, 6.5, 0.0039
# MS16 price relative to MS4 before it is measured: multiply-adds suggest 1.45; the range is a guess around it.
MS16_FACTOR = {"optimistic": 1.25, "expected": 1.45, "conservative": 2.0}


def prior_timing(case: str = "expected") -> dict[str, Any]:
    """Prices before the first measurement of this round.

    .. code-block:: python

        prior_timing("conservative")["update_seconds"]["MS16"]
    """
    return {"source": f"Round 5 baseline; MS16 assumed {MS16_FACTOR[case]:g} times MS4 ({case})",
            "update_seconds": {"MS4": UPDATE_SECONDS, "MS16": UPDATE_SECONDS * MS16_FACTOR[case]},
            "epoch_seconds": dict.fromkeys(SYSTEMS, EPOCH_SECONDS), "frame_seconds": FRAME_SECONDS,
            "setup_seconds": 360.0,          # start, data checks, reuse check, gradients and timing
            "finish_seconds": 300.0}         # last validation scoring, latency, maps, lock, shutdown


def timing(s: Settings, case: str = "expected") -> dict[str, Any]:
    """The measured prices of the GPU job if there are any, else the prior ones."""
    path = s.layout.root / "timing.json"
    return read_json(path) if path.is_file() else prior_timing(case)


def frozen_plan(s: Settings) -> dict[str, Any] | None:
    """The schedule frozen by the GPU job, or ``None``.

    .. code-block:: python

        frozen_plan(s)["seeds"]
    """
    return read_json(s.layout.plan_path) if s.layout.plan_path.is_file() else None


def reused_seeds(s: Settings) -> list[int]:
    """Seeds whose archived B0 fit passed every check that ran so far.

    .. code-block:: python

        reused_seeds(s)       # [0, 1]
    """
    for name in ("reuse_gpu.json", "reuse.json"):
        path = s.layout.root / name
        if path.is_file():
            return [int(k) for k, v in read_json(path)["seeds"].items() if v["accepted"]]
    return []


def fit_order(plan: Mapping[str, Any], archived: Sequence[int]) -> list[tuple[str, int]]:
    """New fits of a plan: the arms of the archived seeds first, then complete pairs.

    .. code-block:: python

        fit_order({"seeds": [0, 1, 2]}, [0, 1])     # [('MS16', 0), ('MS16', 1), ('MS4', 2), ('MS16', 2)]
    """
    return [(name, int(k)) for k in plan["seeds"] for name in SYSTEMS if not (name == "MS4" and k in archived)]


def frame_counts(s: Settings) -> dict[str, int]:
    """Frames per split: counted by the data check, else those of the brief.

    .. code-block:: python

        frame_counts(s)["train"]       # 47175
    """
    data = receipt(s, "data")
    return data["record"]["frames"] if data else {"train": TRAIN_FRAMES, "validation": VALIDATION_FRAMES,
                                                  "test": TEST_FRAMES}


def units(s: Settings, cost: Mapping[str, Any], plan: Mapping[str, Any], reused: Sequence[int]
          ) -> list[dict[str, Any]]:
    """Every GPU unit of a schedule with its price and receipt.

    Archived fits cost nothing here, but only a full schedule may use them.

    .. code-block:: python

        sum(u["seconds"] for u in units(s, prior_timing(), s.r6["plans"][0], [0, 1]))
    """
    n = frame_counts(s)
    epochs = int(plan["epochs"])
    updates = epochs * (n["train"] // int(s.v2["train"]["effective_batch"]))
    archived = [k for k in reused if k in plan["seeds"]] if epochs == int(s.r6["full_epochs"]) else []
    out = [{"unit": "setup, checks and timing", "seconds": cost["setup_seconds"], "receipt": "plan"}]
    for name, k in fit_order(plan, archived):
        out.append({"unit": f"fit {fit_name(name, k)}", "receipt": f"fit-{fit_name(name, k)}", "updates": updates,
                    "seconds": updates * cost["update_seconds"][name] + epochs * cost["epoch_seconds"][name]})
    pairs = [(name, k) for k in plan["seeds"] for name in SYSTEMS]
    out += [{"unit": f"validation {fit_name(name, k)}", "receipt": f"proposals-{fit_name(name, k)}-validation",
             "seconds": n["validation"] * cost["frame_seconds"]} for name, k in pairs]
    out.append({"unit": "last scoring, latency and lock", "seconds": cost["finish_seconds"], "receipt": "lock"})
    out += [{"unit": f"test {fit_name(name, k)}", "receipt": f"proposals-{fit_name(name, k)}-test",
             "seconds": n["test"] * cost["frame_seconds"]} for name, k in pairs]
    return out


def remaining(s: Settings, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The units without a valid receipt; a started fit is priced by its saved updates.

    .. code-block:: python

        sum(u["seconds"] for u in remaining(s, units(s, cost, plan, [0, 1])))
    """
    out = []
    for u in rows:
        if receipt(s, u["receipt"]) is not None:
            continue
        share = 1.0
        if "updates" in u:
            state = s.layout.fits / u["receipt"].removeprefix("fit-") / "resume.json"
            share -= read_json(state)["update"] / u["updates"] if state.is_file() else 0.0
        out.append(dict(u) | {"seconds": u["seconds"] * share})
    return out


def forecast(s: Settings, cost: Mapping[str, Any], plan: Mapping[str, Any], reused: Sequence[int]
             ) -> dict[str, Any]:
    """Seconds of the unfinished units, and with the safety margin and the exit reserve.

    .. code-block:: python

        forecast(s, prior_timing(), s.r6["plans"][0], [0, 1])["with_margin"] / 3600
    """
    r = s.r6["resources"]
    rows = remaining(s, units(s, cost, plan, reused))
    seconds = sum(u["seconds"] for u in rows)
    return {"plan": dict(plan), "timing": cost["source"], "units": rows, "seconds": seconds, "hours": seconds / 3600,
            "with_margin": seconds * float(r["margin"]) + float(r["exit_reserve_seconds"]) if rows else 0.0}


def choose(s: Settings, cost: Mapping[str, Any], reused: Sequence[int], available: float) -> dict[str, Any]:
    """The first schedule whose cost with margin fits into ``available`` seconds; ``plan`` is ``None`` if none does.

    ``available`` runs to the end of the allocation (or balance), so the exit reserve is part of the price.

    .. code-block:: python

        choose(s, cost, [0, 1], 13000)["plan"]["epochs"]
    """
    rows = [forecast(s, cost, p, reused) for p in s.r6["plans"]]
    fits = [r for r in rows if r["with_margin"] <= available]
    return {"plan": fits[0]["plan"] if fits else None, "available_seconds": available,
            "options": [{**r["plan"], "seconds": r["seconds"], "with_margin": r["with_margin"],
                         "fits": r["with_margin"] <= available} for r in rows],
            "rule": "first row whose remaining cost times the margin plus the exit reserve fits; cost only"}


def freeze_plan(s: Settings, choice: Mapping[str, Any], reused: Sequence[int], cost: Mapping[str, Any],
                path: str) -> dict[str, Any]:
    """Write ``plan.json`` once; a later job must find the same schedule.

    .. code-block:: python

        freeze_plan(s, choice, [0, 1], cost, "feature")["archived"]
    """
    old = frozen_plan(s)
    if old is not None:
        return old
    plan = choice["plan"]
    full = int(plan["epochs"]) == int(s.r6["full_epochs"])
    record = {"seeds": [int(k) for k in plan["seeds"]], "epochs": int(plan["epochs"]), "role": plan["role"],
              "full_schedule": full, "archived": sorted(set(reused) & set(plan["seeds"])) if full else [],
              "resizing": path, "choice": dict(choice), "timing": dict(cost), "utc": utc(),
              "units": units(s, cost, plan, reused)}
    write_json(s.layout.plan_path, record)
    return record


__all__ = ["SYSTEMS", "choose", "fit_order", "forecast", "freeze_plan", "frozen_plan", "prior_timing", "remaining",
           "reused_seeds", "timing", "units"]
