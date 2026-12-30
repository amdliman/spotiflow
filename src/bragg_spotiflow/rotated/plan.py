"""GPU units of both runs, their prices, and the choice of the schedule from timing alone.

Prices are assumed until the GPU job has measured them with throwaway models in its own allocation. The first schedule
in the order of the configuration is taken that leaves room for the projected confirmation; if none does, the first
that lets Run 1 finish; if not even the leanest does, nothing is trained. No result of a model takes part in this.

Two limits are kept apart. The *credit* is what the cumulative ledger still allows; it decides the schedule. The *wall
time* of one allocation may be shorter: then the run goes on in further sessions, whose setup and exit reserve are paid
from the credit. The launcher, the running job and the published replay all get the credit from :func:`usable_credit`
and the price of the sessions from :func:`with_sessions`, so a forecast never allows what the job would refuse.

.. code-block:: python

    forecast(s, (4, 4))["with_margin"] / 3600
    choose_schedule(s, credit=usable_credit(s, 26512, 422), wall=13978)["sessions"]        # 2
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.rotated.census import catalog_forecast
from bragg_spotiflow.rotated.guard import AUTHORIZATION, authorized
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, SHARED, Study, receipt
from bragg_spotiflow.round7.settings import fit_name

Plan = tuple[int, int]
LAST_PAUSE = "last_pause.json"                   # from a paused GPU job; tells the launcher if a session may follow


def schedules(s: Study) -> list[Plan]:
    """The allowed plans ``(shared, further)`` in their order of preference.

    .. code-block:: python

        schedules(s)        # [(4, 20), (4, 19), ..., (4, 4), (2, 4), (2, 3)]
    """
    return [(int(a), int(b)) for a, b in s.cfg["training"]["schedules"]]


def limited(s: Study, plan: Plan) -> bool:
    """Whether a schedule is one of the two shortest, which give only limited evidence about trained models.

    .. code-block:: python

        limited(s, (2, 4))        # True
    """
    return tuple(plan) in schedules(s)[-2:]


def counts(s: Study) -> dict[str, int]:
    """Updates per pass and frames to predict in each run, exact once the preparation has finished.

    .. code-block:: python

        counts(s)        # {'updates_per_pass': 1002, 'compare': 5550, 'confirm': 9000}
    """
    schedule, labels = receipt(s.first, "schedule"), {m: receipt(x, "labels") for m, x in (
        ("compare", s.first), ("confirm", s.confirmation))}
    known = {m: r["record"]["parts"]["primary"]["frames"] for m, r in labels.items() if r is not None}
    if len(known) < 2:
        seen = catalog_forecast(s.first)
        known = {"compare": seen["primary"]["frames"], "confirm": seen["confirm"]["frames"]} | known
    per_pass = schedule["record"]["updates_per_pass"] if schedule else s.cfg["data"]["expected"]["updates_per_pass"]
    return {"updates_per_pass": int(per_pass), **known}


def prices(s: Study) -> dict[str, Any]:
    """GPU seconds per update, frame and fixed step: measured in Run 1's allocation, else assumed.

    .. code-block:: python

        prices(s)["update"]["advanced"], prices(s)["source"]
    """
    a, path = s.cfg["resources"]["assumed"], s.first.layout.root / "timing.json"
    out = {"source": "assumed", "update": {k: float(a[k]) for k in (SHARED, *FITTED)},
           "frame": {**{k: float(a["frame_centers" if k in CENTERS else "frame_maps"]) for k in FITTED},
                     "fcunet": float(a["frame_fcunet"])},
           "pass_end": dict.fromkeys((SHARED, *FITTED), float(a["pass_end"])),
           **{k: float(a[k]) for k in ("setup", "timing", "finish", "latency")}}
    if receipt(s.first, "timing") is not None:
        seen = read_json(path)
        out |= {k: seen[k] for k in ("source", "update", "frame", "pass_end", "setup")} | {"timing": 0.0}
    return out


def chosen_plan(s: Study) -> Plan | None:
    """The schedule that the GPU job of Run 1 chose, or ``None`` before that.

    .. code-block:: python

        chosen_plan(s)        # (2, 3)
    """
    done = receipt(s.first, "plan")
    return None if done is None else tuple(done["record"]["plan"])


def confirmed_systems(s: Study) -> list[str]:
    """Trained systems of the confirmation: those locked by its authorization, or all before that.

    .. code-block:: python

        confirmed_systems(s)        # ['spotiflow', 'ordinary', 'diffusion', 'advanced']
    """
    path = s.confirmation.layout.root / AUTHORIZATION
    return list(authorized(s)["locked"]["systems"]) if path.is_file() else list(FITTED)


def uses_fcunet(s: Study) -> bool:
    """Whether the GPU makes FCU-Net maps: not if its input is wrong, nor if Run 1 had to use the CPU route. A
    confirmation leaves it out if Run 1 could not judge it.

    .. code-block:: python

        uses_fcunet(s)
    """
    reference, accepted = receipt(s.first, "fcunet-reference"), receipt(s.first, "fcunet-acceptance")
    if reference is not None and not reference["record"]["usable"]:
        return False
    return s.mode == "compare" or accepted is None or (
        accepted["record"]["route"] == "gpu" and accepted["record"]["contract_passed"])


def units(s: Study, plan: Plan, mode: str | None = None) -> list[dict[str, Any]]:
    """Every GPU unit of a run in its order, with the name of its receipt and its price in seconds.

    The shared fit comes first and is counted once. Every system is predicted right after its fit.

    .. code-block:: python

        [u["unit"] for u in units(s, (2, 3))]
    """
    mode, cost, n = mode or s.mode, prices(s), counts(s)
    frames, out = n[mode], []
    if uses_fcunet(s):
        out.append({"unit": "fcunet-maps", "seconds": frames * cost["frame"]["fcunet"] + 15.0})

    def predictions(system: str, seed: int) -> dict[str, Any]:
        extra = 3 * cost["pass_end"][system] if system in ("diffusion", "advanced") and mode == "compare" else 0.0
        return {"unit": f"proposals-{fit_name(system, seed)}", "system": system, "seed": seed,
                "seconds": frames * cost["frame"][system] + 3.0 + extra}

    if mode == "confirm":
        return out + [predictions(k, seed) for seed in s.seeds for k in confirmed_systems(s)]
    for seed in s.seeds:
        for system in (SHARED, *FITTED):
            passes = plan[0] if system == SHARED else plan[1]
            updates = passes * n["updates_per_pass"]
            out.append({"unit": f"fit-{fit_name(system, seed)}", "system": system, "seed": seed, "updates": updates,
                        "seconds": updates * cost["update"][system] + (passes + 1) * cost["pass_end"][system]})
            if system != SHARED:
                out.append(predictions(system, seed))
    return [*out, {"unit": "latency", "seconds": cost["latency"]}]


def forecast(s: Study, plan: Plan, mode: str | None = None) -> dict[str, Any]:
    """Seconds of the unfinished units of a run, and the same with setup, margin and exit reserve.

    .. code-block:: python

        forecast(s, (2, 4))["expected"]
    """
    r, cost, rows = s.cfg["resources"], prices(s), []
    own = {"compare": s.first, "confirm": s.confirmation}[mode or s.mode]
    for u in units(s, plan, mode):
        if receipt(own, u["unit"]) is not None:
            continue
        path = own.layout.fit_dir(u["system"], u["seed"]) / "resume.json" if "updates" in u else None
        done = read_json(path)["update"] / u["updates"] if path is not None and path.is_file() else 0.0
        rows.append(u | {"seconds": u["seconds"] * (1.0 - done)})
    work = sum(u["seconds"] for u in rows)
    fixed = cost["setup"] + cost["finish"] + (cost["timing"] if (mode or s.mode) == "compare" else 0.0)
    expected = work + fixed if rows else 0.0
    return {"plan": list(plan), "source": cost["source"], "units": rows, "work": work, "expected": expected,
            "with_margin": expected * float(r["margin"]) + float(r["exit_reserve_seconds"]) if rows else 0.0}


def usable_credit(s: Study, left: float, elapsed: float = 0.0) -> float:
    """GPU seconds that may still be used, from ``left`` after all charges and reservations of *other* allocations.

    The unrequested buffer comes off once. ``elapsed`` is what the present allocation has lasted; its own reservation
    must not be in ``left``, because it is this very time.

    .. code-block:: python

        usable_credit(s, 28800 - 2288, 422)        # 25790.0
    """
    return left - float(s.cfg["resources"]["unrequested_seconds"]) - elapsed


def whole_minutes(seconds: float) -> int:
    """The walltime that Slurm is asked for: requests are whole minutes.

    .. code-block:: python

        whole_minutes(61.0)        # 120
    """
    return 60 * math.ceil(seconds / 60)


def further_sessions(s: Study, need: float, wall: float) -> int:
    """Allocations after the present one for ``need`` seconds, of which ``wall`` still fit into the present one.

    Each further one lasts at most ``resources.session_hours`` and loses its setup and exit reserve.

    .. code-block:: python

        further_sessions(s, 24000.0, 13900.0)        # 1
    """
    if need <= wall:
        return 0
    r = s.cfg["resources"]
    usable = 3600 * float(r["session_hours"]) - prices(s)["setup"] - float(r["exit_reserve_seconds"])
    return math.ceil((need - wall) / usable)


def with_sessions(s: Study, work: float, wall: float) -> tuple[float, int]:
    """Credit that ``work`` seconds take from now on, and the number of allocations they are spread over.

    Every allocation keeps its exit reserve. Further ones also pay their setup; all but the last use their whole
    length, and the last is requested in whole minutes. ``work`` holds the planning margin if there is one.

    .. code-block:: python

        with_sessions(s, 18000.0, 13900.0)        # (18540.0, 2)
    """
    r = s.cfg["resources"]
    reserve, session = float(r["exit_reserve_seconds"]), 3600 * float(r["session_hours"])
    need, fixed = work + reserve, prices(s)["setup"] + reserve
    more = further_sessions(s, need, wall)
    if not more:
        return need, 1
    last = need - wall - (more - 1) * (session - fixed)
    return wall + (more - 1) * session + whole_minutes(last + fixed), 1 + more


def choose_schedule(s: Study, credit: float, wall: float = math.inf) -> dict[str, Any]:
    """The schedule for the seconds that the ledger still allows, with the cost of every alternative.

    ``credit`` and ``wall`` count from now, inside the allocation: setup and timing have passed. ``wall`` is what this
    allocation still lasts. ``plan`` is ``None`` if not even the leanest schedule fits with its margin and reserves.
    The confirmation is a request of its own, so it counts in whole minutes.

    .. code-block:: python

        choose_schedule(s, 25800.0, 13900.0)["covers_confirmation"]
    """
    cost, n = prices(s), counts(s)["updates_per_pass"]
    later, rows = whole_minutes(forecast(s, (0, 0), "confirm")["with_margin"]), []
    for plan in schedules(s):
        work = forecast(s, plan, "compare")["work"]
        need, sessions = with_sessions(s, (work + cost["finish"]) * float(s.cfg["resources"]["margin"]), wall)
        rows.append({"plan": list(plan), "work": work, "needed": need, "sessions": sessions, "fits": need <= credit,
                     "fits_with_confirmation": need + later <= credit, "limited_evidence": limited(s, plan)})
    best = next((x for x in rows if x["fits_with_confirmation"]), None) or next((x for x in rows if x["fits"]), None)
    out = {"plan": best["plan"] if best else None, "seconds_left": credit, "wall_left": min(wall, credit),
           "confirmation_seconds": later, "covers_confirmation": bool(best and best["fits_with_confirmation"]),
           "prices": cost["source"], "schedules": rows}
    if best is None:
        return out | {"shortfall_seconds": rows[-1]["needed"] - credit,
                      "reason": "not even the leanest schedule fits the balance"}
    shared, further = best["plan"]
    out |= {"sessions": best["sessions"], "limited_evidence": best["limited_evidence"],
            "horizons": {"shared": shared * n, "further": further * n},
            "updates": len(s.seeds) * n * (shared + len(FITTED) * further)}
    if best["fits_with_confirmation"]:
        return out | {"reason": "the first schedule in the fixed order that fits together with the full confirmation"}
    return out | {"confirmation_shortfall_seconds": best["needed"] + later - credit, "reason":
                  "no schedule fits together with the full confirmation; the first one that fits Run 1 alone"}


def grid(s: Study, scale: Sequence[float] = (1.0,)) -> list[dict[str, Any]]:
    """Expected GPU-hours of every schedule, also if the updates of the center detectors cost ``scale`` times as much.

    .. code-block:: python

        grid(s, (0.8, 1.0, 1.2))[0]
    """
    out, r = [], s.cfg["resources"]
    for plan in schedules(s):
        f = forecast(s, plan, "compare")
        slow = sum(u["seconds"] for u in f["units"] if u.get("system") in CENTERS and "updates" in u)
        for x in scale:
            expected = f["expected"] + (x - 1.0) * slow
            safe = expected * float(r["margin"]) + float(r["exit_reserve_seconds"])
            out.append({"plan": f"{plan[0]}+{plan[1]}", "center_price": x, "expected_h": expected / 3600,
                        "with_margin_h": safe / 3600})
    return out


__all__ = ["LAST_PAUSE", "Plan", "choose_schedule", "chosen_plan", "confirmed_systems", "counts", "forecast",
           "further_sessions", "grid", "limited", "prices", "schedules", "units", "usable_credit", "uses_fcunet",
           "whole_minutes", "with_sessions"]
