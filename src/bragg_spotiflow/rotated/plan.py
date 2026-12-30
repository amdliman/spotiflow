"""GPU units of both runs, their prices, and the choice of the schedule from timing alone.

Prices are assumed until the GPU job has measured them with throwaway models in its own allocation. The longest
schedule is preferred that leaves room for the projected confirmation; if none does, the longest that lets Run 1
finish; if not even the leanest does, nothing is trained. No result of a model takes part in this choice.

.. code-block:: python

    forecast(s, (4, 4))["with_margin"] / 3600
    choose_schedule(s, seconds_left=11000)["plan"]        # [2, 3]
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.rotated.census import catalog_forecast
from bragg_spotiflow.rotated.guard import AUTHORIZATION
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, SHARED, Study, receipt
from bragg_spotiflow.round7.settings import fit_name

Plan = tuple[int, int]


def schedules(s: Study) -> list[Plan]:
    """The allowed plans ``(shared, further)`` in their order of preference.

    .. code-block:: python

        schedules(s)        # [(4, 4), (2, 4), (2, 3)]
    """
    return [(int(a), int(b)) for a, b in s.cfg["training"]["schedules"]]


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
    out = {"source": "assumed", "update": {k: float(a[k]) for k in FITTED},
           "frame": {k: float(a[f"frame_{k}"]) for k in ("maps", "centers", "fcunet")},
           **{k: float(a[k]) for k in ("pass_end", "setup", "timing", "finish", "latency")}}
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
    return list(read_json(path)["locked"]["systems"]) if path.is_file() else list(FITTED)


def uses_fcunet(s: Study) -> bool:
    """Whether the GPU makes FCU-Net maps: not if its input is wrong, nor if Run 1 had to use the CPU route.

    .. code-block:: python

        uses_fcunet(s)
    """
    reference, accepted = receipt(s.first, "fcunet-reference"), receipt(s.first, "fcunet-acceptance")
    if reference is not None and not reference["record"]["usable"]:
        return False
    return s.mode == "compare" or accepted is None or accepted["record"]["route"] == "gpu"


def units(s: Study, plan: Plan, mode: str | None = None) -> list[dict[str, Any]]:
    """Every GPU unit of a run in its order, with the name of its receipt and its price in seconds.

    The seeds follow each other, so a stop leaves whole paired comparisons.

    .. code-block:: python

        [u["unit"] for u in units(s, (2, 3))]
    """
    mode, cost, n = mode or s.mode, prices(s), counts(s)
    frames, out = n[mode], []
    if uses_fcunet(s):
        out.append({"unit": "fcunet-maps", "seconds": frames * cost["frame"]["fcunet"] + 15.0})

    def predictions(system: str, seed: int) -> dict[str, Any]:
        kind = "centers" if system in CENTERS else "maps"
        extra = 3 * cost["pass_end"] if system in ("diffusion", "advanced") and mode == "compare" else 0.0
        return {"unit": f"proposals-{fit_name(system, seed)}", "system": system, "seed": seed,
                "seconds": frames * cost["frame"][kind] + 3.0 + extra}

    if mode == "confirm":
        return out + [predictions(k, seed) for seed in s.seeds for k in confirmed_systems(s)]
    for seed in s.seeds:
        for system in (SHARED, *FITTED):
            passes = plan[0] if system == SHARED else plan[1]
            price = cost["update"]["spotiflow" if system == SHARED else system]
            updates = passes * n["updates_per_pass"]
            out.append({"unit": f"fit-{fit_name(system, seed)}", "system": system, "seed": seed, "updates": updates,
                        "seconds": updates * price + (passes + 1) * cost["pass_end"]})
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


def choose_schedule(s: Study, seconds_left: float) -> dict[str, Any]:
    """The schedule for the seconds that the GPU balance still holds, with the cost of every alternative.

    ``seconds_left`` counts from now, inside the allocation: setup and timing have passed. ``plan`` is ``None`` if not
    even the leanest schedule fits with its margin and the exit reserve.

    .. code-block:: python

        choose_schedule(s, 11500.0)["covers_confirmation"]
    """
    r = s.cfg["resources"]
    later = forecast(s, (0, 0), "confirm")["with_margin"]
    rows = []
    for plan in schedules(s):
        work = forecast(s, plan, "compare")["work"]
        need = (work + prices(s)["finish"]) * float(r["margin"]) + float(r["exit_reserve_seconds"])
        rows.append({"plan": list(plan), "work": work, "needed": need, "fits": need <= seconds_left,
                     "fits_with_confirmation": need + later <= seconds_left})
    best = next((x for x in rows if x["fits_with_confirmation"]), None) or next((x for x in rows if x["fits"]), None)
    out = {"plan": best["plan"] if best else None, "seconds_left": seconds_left, "confirmation_seconds": later,
           "covers_confirmation": bool(best and best["fits_with_confirmation"]), "schedules": rows}
    if best is None:
        out["shortfall_seconds"] = rows[-1]["needed"] - seconds_left
    elif not best["fits_with_confirmation"]:
        out["confirmation_shortfall_seconds"] = best["needed"] + later - seconds_left
    return out


def grid(s: Study, scale: Sequence[float] = (1.0,)) -> list[dict[str, Any]]:
    """Expected GPU-hours of every schedule, also if the center detectors cost ``scale`` times their price.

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


__all__ = ["Plan", "choose_schedule", "chosen_plan", "confirmed_systems", "counts", "forecast", "grid", "prices",
           "schedules", "units", "uses_fcunet"]
