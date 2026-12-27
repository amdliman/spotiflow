"""Forecast of the GPU work, the walltime request and what finished (no torch import).

Unit costs start from the Round 3 and Round 4 measurements on the A100 and are replaced by the calibration of the
first production job. Conditional units are the penalty arms (gate), the second seed of a width and the combination.

.. code-block:: python

    forecast(s, prior_timing())["expected_gpu_hours"]
    request_seconds(s)["seconds"]
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round2.ledger import used_seconds
from bragg_spotiflow.round4.accounting import job_records, sacct, submitted_jobs
from bragg_spotiflow.round5.settings import Settings, receipt

# Measured in the first Round 5 job (63991858, A100-SXM4-40GB): updates, panel, inference, averaging, start, overhead.
# Heads and mined updates: production-size samples on busy login-node A100s; the head times are divided by the 1.8 by
# which such a card overstated inference.
PRIOR = {"seconds_per_update": 0.113, "penalty_factor": 1.15, "panel_seconds": 5.0,
         "inference_seconds_per_frame": 0.0046, "tta_factor": 3.3, "head_seconds_per_epoch": 15.0}
STARTUP_HOURS = 0.04                   # data checks, calibration and pools
FIT_OVERHEAD_SECONDS = 30.0            # start, checkpoints, captures, panel targets
HEAD_DIAGNOSTIC_SECONDS = 165.0        # R3x and R3self of a B0 seed, and all its validation scores
DECISION_HOURS = 0.10                  # waiting for the last scoring before D and the lock
UPDATES_PER_EPOCH = 2948               # 47,175 detector frames in batches of 16


def prior_timing() -> dict[str, Any]:
    """Unit costs assumed before any Round 5 GPU measurement.

    .. code-block:: python

        prior_timing()["seconds_per_update"]       # 0.117
    """
    return dict(PRIOR) | {"source": "Round 3 and Round 4 measurements"}


def timing(s: Settings) -> dict[str, Any]:
    """The prior with the update time that the calibration measured on the production GPU, if there is one."""
    path = s.layout.root / "calibration.json"
    if not path.is_file():
        return prior_timing()
    measured = read_json(path)["timing"]
    return prior_timing() | {k: v for k, v in measured.items() if k == "seconds_per_update" or k not in PRIOR}


def units(s: Settings, cost: Mapping[str, Any], planned: str | None = None) -> list[dict[str, Any]]:
    """Every GPU unit with its hours, receipts, prerequisites and condition.

    ``condition`` is ``always``, ``width``, ``gate`` or ``combination``. A decision already taken either removes a
    conditional unit or makes it certain. ``planned`` prices a combination of this kind before it is decided.

    .. code-block:: python

        sum(u["hours"] for u in units(s, prior_timing()))
    """
    epochs, branch = int(s.r5["schedule"]["epochs"]), int(s.r5["schedule"]["branch_epoch"])
    updates = int(s.r5["resources"].get("updates_per_epoch", UPDATES_PER_EPOCH))
    seeds = [int(k) for k in s.r5["seeds"]]
    first = seeds[0]
    frames = {"panel": 7176, "head": 5175, "validation": 6525, "test": 12900}

    def path(name: str) -> dict[str, Any] | None:
        p = s.layout.decisions / f"{name}.json"
        return read_json(p) if p.is_file() else None

    width, gate, penalty, combined = (path(n) for n in ("width", "gate", "penalty", "combination"))
    # The gate alone settles only that the arms cannot run; whether they did is recorded after them.
    arms = bool(penalty["runs"]) if penalty else False if gate and not gate["passed"] else None
    chosen = (width or {}).get("selected") or "A*"

    def fit(n: int, penalty: bool = False) -> float:
        step = cost["seconds_per_update"] * (cost["penalty_factor"] if penalty else 1.0)
        return (n * (updates * step + cost["panel_seconds"]) + FIT_OVERHEAD_SECONDS) / 3600

    def infer(split: str, factor: float = 1.0) -> float:
        return (frames[split] * cost["inference_seconds_per_frame"] * factor + 10) / 3600

    heads = 3 * int(s.r5["heads"]["epochs"]) * cost["head_seconds_per_epoch"] / 3600
    out: list[dict[str, Any]] = []

    def add(unit: str, hours: float, receipts: list[str], after: tuple[str, ...] = (), condition: str = "always",
            known: bool | None = None) -> None:
        if known is not False:
            out.append({"unit": unit, "hours": float(hours), "receipts": receipts, "after": list(after),
                        "condition": "always" if known else condition})

    def detector(name: str, k: int, fitting: float, inference: float, splits: tuple[str, ...], after: tuple[str, ...],
                 condition: str = "always", known: bool | None = None) -> None:
        """A fit and its inference as two units, so that a finished fit counts before its inference is done."""
        unit = f"{name}-s{k}"
        add(unit, fitting, [f"fit-{unit}-e{epochs}"], after, condition, known)
        add(f"{unit} inference", inference, [f"proposals-{unit}-{x}" for x in splits], (unit,), condition, known)

    add("start and calibration", STARTUP_HOURS, ["calibration"])
    add(f"B0-s{first} to epoch {branch}, panel", fit(branch) + infer("panel"), [f"proposals-B0-s{first}-panel"],
        ("start and calibration",))
    for k in seeds:
        before = (f"B0-s{first} to epoch {branch}, panel",) if k == first else ("start and calibration",)
        detector("B0", k, fit(epochs - (branch if k == first else 0)),
                 infer("validation", cost["tta_factor"]) + infer("head"), ("validation", "head"), before)
        add(f"heads on B0-s{k}", heads + HEAD_DIAGNOSTIC_SECONDS / 3600, [f"heads-B0-s{k}"], (f"B0-s{k} inference",))
    for name in ("A1", "A2"):
        detector(name, first, fit(epochs), infer("validation"), ("validation",), ("start and calibration",))
    for k in seeds[1:]:
        detector(chosen, k, fit(epochs), infer("validation"), ("validation",),
                 tuple(f"{n}-s{first} inference" for n in ("A1", "A2")), "width",
                 None if width is None else bool(width["selected"]))
    for k in seeds:
        for name in ("B1", "Bperm"):
            detector(name, k, fit(epochs - branch, True), infer("validation"), ("validation",),
                     (f"B0-s{k}", f"B0-s{first} to epoch {branch}, panel"), "gate", arms)
    add("diagnostics", 0.05, ["latency"], (f"B0-s{first}",))
    add("wait for the combination", DECISION_HOURS, ["combination"])
    detector = (combined or {}).get("detector")
    kind = combined["kind"] if combined else planned
    for k in seeds:
        # Before the decision the more expensive branch is priced: a continuation from the branch epoch.
        hours = heads + infer("head") if kind == "context" else fit(epochs - branch, True) + infer("validation")
        done = f"heads-{detector}-s{k}" if kind == "context" else f"proposals-{detector}-s{k}-validation"
        add(f"combination-s{k}", hours, [done], ("wait for the combination",), "combination",
            None if combined is None else bool(kind))
    add("lock", 0.03, ["lock"])
    test = 2 * infer("test", cost["tta_factor"]) + 2 * heads / 24
    add("test inference (B0, heads, TTA)", test, ["test-complete"])
    add("test inference (width)", 2 * infer("test"), ["test-complete"], (), "width",
        None if width is None else bool(width["selected"]))
    add("test inference (penalty)", 4 * infer("test"), ["test-complete"], (), "gate", arms)
    add("test inference (combination)", 2 * infer("test"), ["test-complete"], (), "combination",
        None if combined is None else bool(kind))
    return out


def packed(rows: list[dict[str, Any]], gpus: int) -> dict[str, float]:
    """Wall and allocated hours of the units on ``gpus`` devices with the internal dependencies (greedy schedule).

    .. code-block:: python

        packed(units(s, prior_timing()), 2)["allocated_gpu_hours"]
    """
    free, end = [0.0] * gpus, {}
    names = [r["unit"] for r in rows]
    barrier = ("wait for the combination", "lock")
    for r in rows:
        ready = max([end[a] for a in r["after"] if a in end], default=0.0)
        if r["unit"] in barrier or r["unit"].startswith("test inference"):
            # These follow everything that came before them, except each other's test passes.
            before = names[:names.index(r["unit"])]
            ready = max([end[n] for n in before if not n.startswith("test inference")], default=0.0)
        k = min(range(gpus), key=lambda g: (max(free[g], ready), g))
        end[r["unit"]] = free[k] = max(free[k], ready) + r["hours"]
    wall = max(end.values(), default=0.0)
    return {"gpus": gpus, "wall_hours": wall, "allocated_gpu_hours": gpus * wall,
            "busy_fraction": sum(r["hours"] for r in rows) / (gpus * wall) if wall else 0.0}


def forecast(s: Settings, cost: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Mandatory, expected and worst-case GPU hours, and one GPU against two and four packed ones.

    ``mandatory`` assumes that no width qualifies, the gate fails and nothing is combined; ``expected`` that a width
    is confirmed and the gate fails; ``with_penalty`` adds the penalty arms; ``worst`` runs every branch.

    .. code-block:: python

        forecast(s)["worst_gpu_hours"]
    """
    rows = units(s, cost or timing(s))

    def hours(*conditions: str) -> float:
        return sum(u["hours"] for u in rows if u["condition"] in ("always", *conditions))

    return {"mandatory_gpu_hours": hours(), "expected_gpu_hours": hours("width"),
            "with_penalty_gpu_hours": hours("width", "gate"),
            "worst_gpu_hours": hours("width", "gate", "combination"), "units": rows,
            "layouts": [packed(rows, n) for n in (1, 2, 4)], "ceiling_gpu_hours": ceiling_hours(s)}


def detector_epochs(s: Settings) -> dict[str, int]:
    """Detector epochs of the mandatory and conditional parts, counted from the configuration.

    .. code-block:: python

        detector_epochs(s)      # {'mandatory': 32, 'width': 8, 'gate': 24, 'combination': 12}
    """
    epochs, branch, seeds = int(s.r5["schedule"]["epochs"]), int(s.r5["schedule"]["branch_epoch"]), len(s.r5["seeds"])
    return {"mandatory": epochs * (seeds + 2), "width": epochs * (seeds - 1), "gate": 2 * seeds * (epochs - branch),
            "combination": seeds * (epochs - branch)}


def ceiling_hours(s: Settings) -> float:
    """The GPU cap in force: the last ``--gpu-hours`` of the launcher, else the configured one."""
    path = s.layout.root / "authorization.jsonl"
    if path.is_file() and (lines := path.read_text().splitlines()):
        return float(json.loads(lines[-1])["gpu_hours"])
    return float(s.r5["resources"]["gpu_hours_ceiling"])


def remaining(s: Settings) -> dict[str, float]:
    """Hours of the unfinished GPU units: expected and worst case.

    .. code-block:: python

        remaining(s)["worst"]       # 0 once the test inference is complete
    """
    if receipt(s, "test-complete") is not None:
        return {"expected": 0.0, "worst": 0.0}
    left = [u for u in units(s, timing(s)) if not all(receipt(s, r) is not None for r in u["receipts"])]
    return {"expected": sum(u["hours"] for u in left if u["condition"] in ("always", "width")),
            "worst": sum(u["hours"] for u in left)}


def needed_hours(s: Settings, part: str, planned: str | None = None) -> float:
    """Hours of a conditional part (``gate`` or ``combination``) together with all that must still follow.

    The core of the run counts as needed, also the second seed of a width. If the finished units took longer than
    forecast, the rest is scaled up by the same factor.

    .. code-block:: python

        needed_hours(s, "gate")       # penalty arms, second seed, lock and test
    """
    rows = units(s, timing(s), planned)
    done = [all(receipt(s, r) is not None for r in u["receipts"]) for u in rows]
    finished = sum(u["hours"] for u, ok in zip(rows, done, strict=True) if ok)
    pace = max(1.0, used_seconds(s) / 3600.0 / finished) if finished else 1.0
    left = sum(u["hours"] for u, ok in zip(rows, done, strict=True)
               if not ok and u["condition"] in ("always", "width", part))
    return pace * left * float(s.r5["resources"]["conditional_margin"])


def request_seconds(s: Settings, ceiling: float | None = None) -> dict[str, float]:
    """Walltime of the next GPU job: worst case with margin, within the site limit and the ceiling.

    A shared job is charged for the time it runs, so an unused reserve costs nothing.

    .. code-block:: python

        request_seconds(s, 12)["seconds"]
    """
    r = s.r5["resources"]
    ceiling = ceiling_hours(s) if ceiling is None else float(ceiling)
    used, left = used_seconds(s) / 3600.0, remaining(s)
    out = {"used_hours": used, "ceiling_hours": ceiling, **left}
    if left["worst"] <= 0:
        return {"seconds": 0, **out}
    wanted = left["worst"] * float(r["walltime_margin"]) + float(r["reserve_minutes"]) / 60.0
    # Whole quarter hours, rounded down at a binding ceiling so that it is never exceeded.
    limit = min(float(r["max_job_hours"]), ceiling - used)
    hours = min(math.ceil(wanted * 4) / 4, math.floor(limit * 4) / 4)
    return {"seconds": int(max(0.0, hours) * 3600), **out}


__all__ = ["forecast", "job_records", "needed_hours", "remaining", "request_seconds", "sacct", "submitted_jobs",
           "units"]
