"""The number of matched passes, chosen from measured times and memory alone.

There is no assumed price for an update of the new networks. Until the GPU job has measured all three systems in its own
allocation, the study has no forecast. Then every allowed number of passes is priced with all remaining work, and the
largest one that fits the balance with its margin and reserves is taken for all three systems. 32-bit floats are kept
if they reach the target range; otherwise the policy with the longest affordable training wins, 32-bit floats on a tie.
Another precision needs a saved comparison with 32-bit floats that passes for all three systems. What it compared, the
index and learning rate of its update and its numbers are judged again wherever a schedule is chosen or resumed. A
chosen schedule is locked: if its record no longer agrees with its files, the study stops and nothing is chosen in its
place.

The *credit* is the smaller of what the ledger of this study and the balance of the project still allow, and decides the
passes. The *wall time* of one allocation may be shorter:
then the work goes on in further sessions, whose setup and exit reserve are paid from the credit. Whole-minute requests,
the exit reserves and the part that is never requested follow the planner of the rotated study.

.. code-block:: python

    choose(s, timing, credit=26000.0, wall=13500.0)["passes"]        # 18, or None if 10 do not fit
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from bragg_spotiflow.config import json_sha256, read_json
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, code_digest, receipt, science_sha256
from bragg_spotiflow.rotated.plan import usable_credit, whole_minutes
from bragg_spotiflow.round7.settings import fit_name

LAST_PAUSE = "last_pause.json"                   # from a paused GPU job; tells the launcher if a session may follow
REPORTED = (10, 18, 22)                          # passes whose extra hours are given if the study does not fit
REFERENCE = "fp32"                               # needs no comparison; the other precision does
COMPARED = "bf16"


def fixed(s: HRStudy) -> dict[str, float]:
    """Seconds for setup and end of a session: measured, once a session has got that far, else from the configuration.

    .. code-block:: python

        fixed(s)["setup"]
    """
    out = {k: float(v) for k, v in s.cfg["resources"]["fixed"].items()}
    path = s.layout.root / "timing.json"
    if receipt(s, "timing") is not None:
        out["setup"] = max(out["setup"], float(read_json(path)["setup"]))
    return out


def chosen(s: HRStudy) -> dict[str, Any] | None:
    """The record of the choice, or ``None`` before the GPU job made one; its ``passes`` may be ``None``.

    .. code-block:: python

        chosen(s)["passes"]
    """
    done = receipt(s, "plan")
    return None if done is None else done["record"]


def counts(s: HRStudy) -> dict[str, int]:
    """Updates per pass and frames of the predictions and of the angle diagnostic.

    .. code-block:: python

        counts(s)        # {'updates_per_pass': 1002, 'frames': 5550, 'film': 96}
    """
    schedule, labels, own = receipt(s, "schedule"), receipt(s, "labels"), s.cfg["data"]
    return {"updates_per_pass": int(schedule["record"]["updates_per_pass"] if schedule else
                                    own["expected"]["updates_per_pass"]),
            "frames": int(labels["record"]["parts"]["primary"]["frames"] if labels else
                          own["protocol"]["primary_frames"]),
            "film": int(schedule["record"]["film_panel"]["frames"] if schedule else
                        6 * s.cfg["panels"]["film"]["triplets"])}


# ---------------------------------------------------------------------------------------------------------------------
# What allows another precision than 32-bit floats
# ---------------------------------------------------------------------------------------------------------------------


def evidence_identity(s: HRStudy) -> dict[str, str]:
    """The settings and the code that a comparison of two precisions belongs to.

    .. code-block:: python

        evidence_identity(s)["science"]
    """
    return {"science": science_sha256(s), **{k: code_digest(k) for k in ("hr-schedule", "hr-training")}}


def outside(row: Mapping[str, Any], limits: Mapping[str, float]) -> list[str]:
    """The metrics of a comparison that are missing, no numbers, not finite or beyond their limit.

    A number is given with as many digits as it takes to tell it from the limit.

    .. code-block:: python

        outside({"cosine": 0.97999}, {"cosine": 0.98})        # ['cosine 0.97999 (limit 0.98)']
    """
    wrong = []
    for name, limit in limits.items():
        value = row.get(name)
        shown = repr(value)
        if isinstance(value, float) and math.isfinite(value):
            if value >= limit if name == "cosine" else value <= limit:
                continue
            shown = next((x for x in (f"{value:.{n}g}" for n in range(3, 17)) if float(x) != limit), shown)
        wrong.append(f"{name} {shown} (limit {limit:g})")
    return wrong


def conditions(s: HRStudy, evidence: Mapping[str, Any], strict: Any) -> list[str]:
    """What a comparison should have compared but did not, or does not say: precisions, frames, settings and limits.

    The frames are those of the frozen schedule, as soon as it exists.

    .. code-block:: python

        conditions(s, evidence, True)        # ["the precisions ['fp32', 'fp32'] instead of ['fp32', 'bf16']"]
    """
    pair, frames, wrong = [REFERENCE, COMPARED], evidence.get("frames"), []
    if evidence.get("precisions") != pair:
        wrong.append(f"the precisions {evidence.get('precisions')!r} instead of {pair}")
    count, schedule = int(s.v2["train"]["effective_batch"]), receipt(s, "schedule")
    frozen = schedule["record"].get("comparison_frames") if schedule else None
    if not isinstance(frames, list) or any(type(i) is not int or i < 0 for i in frames) \
            or not len(frames) == len(set(frames)) == count:
        wrong.append(f"no list of {count} different training frames")
    elif frozen is not None and frames != frozen:
        wrong.append("other frames than those of the frozen schedule")
    if type(strict) is not bool or evidence.get("strict") is not strict:
        wrong.append(f"strict mode {evidence.get('strict')!r} instead of {strict!r}")
    if type(evidence.get("save_memory")) is not bool:
        wrong.append(f"memory-saving mode {evidence.get('save_memory')!r}")
    if evidence.get("limits") != s.cfg["checks"]["bf16"]:
        wrong.append(f"the limits {evidence.get('limits')!r} instead of {s.cfg['checks']['bf16']}")
    return wrong


def compared_update(s: HRStudy) -> tuple[int, float]:
    """Index and learning rate of the one update on which BF16 is compared with FP32: the last one of the warm-up.

    Both follow from the frozen schedule and the learning-rate rule of the fits, never from a saved comparison.

    .. code-block:: python

        compared_update(s)        # (499, 0.0001)
    """
    horizon = T.probe_horizon(s, counts(s)["updates_per_pass"] * int(s.v2["train"]["effective_batch"]))
    index = T.warm_updates(s, horizon) - 1
    return index, T.lr_at(s, index, horizon)


def other_update(row: Mapping[str, Any], index: int, rate: float) -> list[str]:
    """What a row of a comparison says about its update that is missing, malformed or not the expected index and rate.

    .. code-block:: python

        other_update({"update_index": 0, "learning_rate": 1e-4}, 499, 1e-4)        # ['update_index 0 instead of 499']
    """
    at, lr = (row.get(k, "missing") for k in ("update_index", "learning_rate"))
    wrong = [] if type(at) is int and at == index else [f"update_index {at!r} instead of {index}"]
    good = isinstance(lr, float) and math.isfinite(lr) and lr == rate > 0
    return wrong if good else [*wrong, f"learning_rate {lr!r} instead of {rate!r}"]


def evidence_problem(s: HRStudy, evidence: Any, strict: Any) -> str | None:
    """Why a saved comparison does not allow BF16 in the given strict mode, or ``None`` if it does.

    The numbers are judged again with the limits of the configuration; saved verdicts are not trusted. Whatever is
    missing or has another form than :func:`bragg_spotiflow.hr_small.timing.precision_evidence` writes is a problem.
    The batch may be smaller than the one BF16 trains with.

    .. code-block:: python

        evidence_problem(s, None, True)        # 'no comparison with 32-bit floats exists'
    """
    if not evidence:
        return "no comparison with 32-bit floats exists"
    own = "its comparison with 32-bit floats"
    if not isinstance(evidence, Mapping):
        return f"{own} is no record"
    if evidence.get("identity") != evidence_identity(s):
        return f"{own} belongs to other settings or code"
    wrong = conditions(s, evidence, strict)
    if wrong:
        return f"{own} has {'; '.join(wrong)}"
    batch, rows, states = (evidence.get(k, "missing") for k in ("batch", "rows", "states"))
    if batch is None:
        return f"{own} did not fit into the memory of the GPU"
    if type(batch) is not int or batch not in s.cfg["training"]["batches"]:
        return f"{own} has the batch {batch!r}"
    if not isinstance(rows, list) or not all(isinstance(r, Mapping) for r in rows):
        return f"{own} has no table of results"
    names = [r.get("system") for r in rows]
    if names != list(SYSTEMS):
        return f"{own} covers {names} instead of {list(SYSTEMS)}"
    if not isinstance(states, Mapping) or not all(isinstance(states.get(k), str) and states[k] for k in SYSTEMS):
        return f"{own} does not name the state of every system"
    index, rate = compared_update(s)
    found = [f"{r['system']}: {x}" for r in rows for x in other_update(r, index, rate)]
    if found:
        return f"{own} was not made with the full learning rate at the end of the warm-up: {'; '.join(found)}"
    for r in rows:
        same = {"batch": batch, "save_memory": evidence["save_memory"], "state": states[r["system"]]}
        bad = r.get("nonfinite") or outside(r, s.cfg["checks"]["bf16"])
        bad = bad if isinstance(bad, list) else [f"not finite: {bad!r}"]
        found += [f"{r['system']}: {x}" for x in (
            bad or [f"compared with another {k}" for k, v in same.items() if r.get(k) != v])]
    return f"it differs too much from 32-bit floats: {'; '.join(found)}" if found else None


def policy_problem(s: HRStudy, plan: Mapping[str, Any]) -> str | None:
    """Why the precision of a measured policy or a saved schedule may not be used, or ``None``.

    .. code-block:: python

        policy_problem(s, chosen(s))
    """
    name = plan["policy"]["precision"]
    if name == REFERENCE:
        return None
    problem = evidence_problem(s, plan.get("evidence"), plan["policy"].get("strict")) if name == COMPARED else \
        "the study does not know this precision"
    return f"{name} is not available: {problem}" if problem else None


def lock_problem(s: HRStudy, plan: Mapping[str, Any]) -> str | None:
    """Why a chosen schedule may not be resumed, or ``None``: its precision, or a record that disagrees with its files.

    The record must equal ``schedule_choice.json``, and its policy, prices and comparison those of ``timing.json``.

    .. code-block:: python

        lock_problem(s, chosen(s))
    """
    problem = policy_problem(s, plan)
    if problem:
        return problem
    try:
        saved = read_json(s.layout.accounting / "schedule_choice.json")
        timing = read_json(s.layout.root / "timing.json")
        measured = [{k: p.get(k) for k in ("policy", "cost", "evidence")} for p in timing["policies"]]
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as err:
        return f"its files cannot be read ({type(err).__name__}: {err})"
    if json_sha256(saved) != json_sha256(plan):
        return "its record differs from schedule_choice.json"
    if json_sha256({k: plan.get(k) for k in ("policy", "cost", "evidence")}) not in map(json_sha256, measured):
        return "its policy, prices or comparison differ from timing.json"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# The work and its price
# ---------------------------------------------------------------------------------------------------------------------


def units(s: HRStudy, passes: int, cost: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every GPU unit in its order, with the name of its receipt and its price in seconds.

    .. code-block:: python

        [u["unit"] for u in units(s, 18, cost)][:2]        # ['fit-spotiflow-s0', 'normalization-spotiflow-s0']
    """
    n, out = counts(s), []
    seed = int(s.cfg["training"]["seeds"][0])
    for system in SYSTEMS:
        name, updates = fit_name(system, seed), passes * n["updates_per_pass"]
        out.append({"unit": f"fit-{name}", "system": system, "updates": updates,
                    "seconds": updates * cost["update"][system] + (passes + 1) * cost["pass_end"][system]})
        # The final statistics of batch normalization, before anything is predicted for a result.
        out.append({"unit": f"normalization-{name}", "system": system, "seconds": cost["normalization"][system] + 5.0})
        out.append({"unit": f"proposals-{name}", "system": system,
                    "seconds": n["frames"] * cost["frame"][system] + 5.0})
        # Tables and maps of the small panel, with the true and with the exchanged angles.
        out.append({"unit": f"film-{name}", "system": system, "seconds": 4 * n["film"] * cost["frame"][system] + 5.0})
    return [*out, {"unit": "latency", "seconds": sum(cost["latency"].values()) + 5.0}]


def unfinished(s: HRStudy, passes: int, cost: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The units without a receipt, with the price of what is left of a fit that has a saved state.

    .. code-block:: python

        sum(u["seconds"] for u in unfinished(s, 18, cost))
    """
    rows, seed = [], int(s.cfg["training"]["seeds"][0])
    for u in units(s, passes, cost):
        if receipt(s, u["unit"]) is not None:
            continue
        path = s.layout.fit_dir(u["system"], seed) / "resume.json" if "updates" in u else None
        done = read_json(path)["update"] / u["updates"] if path is not None and path.is_file() else 0.0
        rows.append(u | {"seconds": u["seconds"] * (1.0 - done)})
    return rows


def remaining(s: HRStudy) -> dict[str, Any]:
    """Expected seconds of the unfinished work of a chosen schedule.

    .. code-block:: python

        remaining(s)["work"]
    """
    plan = chosen(s)
    if plan is None or plan["passes"] is None:
        raise RuntimeError("no schedule has been chosen")
    rows = unfinished(s, plan["passes"], plan["cost"])
    return {"units": rows, "work": sum(u["seconds"] for u in rows)}


def with_sessions(s: HRStudy, work: float, wall: float) -> tuple[float, int]:
    """Credit that ``work`` seconds take from now on, and the number of allocations they are spread over.

    Every allocation keeps its exit reserve. Further ones also pay their setup; all but the last use their whole
    length, and the last is requested in whole minutes. ``work`` holds the planning margin if there is one.

    .. code-block:: python

        with_sessions(s, 18000.0, 13900.0)
    """
    r = s.cfg["resources"]
    reserve, session = float(r["exit_reserve_seconds"]), 3600 * float(r["session_hours"])
    need, extra = work + reserve, fixed(s)["setup"] + reserve
    if need <= wall:
        return need, 1
    more = math.ceil((need - wall) / (session - extra))
    last = need - wall - (more - 1) * (session - extra)
    return wall + (more - 1) * session + whole_minutes(last + extra), 1 + more


def price(s: HRStudy, passes: int, cost: Mapping[str, Any], credit: float, wall: float) -> dict[str, Any]:
    """What a number of passes costs from now on, with margin and reserves, and whether it fits the credit.

    .. code-block:: python

        price(s, 18, cost, 26000.0, 13500.0)["fits"]
    """
    work = sum(u["seconds"] for u in unfinished(s, passes, cost)) + fixed(s)["finish"]
    need, sessions = with_sessions(s, work * float(s.cfg["resources"]["margin"]), wall)
    return {"passes": passes, "updates_per_system": passes * counts(s)["updates_per_pass"], "work": work,
            "needed": need, "sessions": sessions, "fits": need <= credit, "shortfall": max(0.0, need - credit)}


def choose(s: HRStudy, timing: Mapping[str, Any], credit: float, wall: float = math.inf) -> dict[str, Any]:
    """The passes and the policy for the seconds that may still be used, with the cost of every alternative.

    ``credit`` and ``wall`` count from now, inside the allocation: setup, checks and timing have passed. ``passes`` is
    ``None`` if even the smallest number does not fit, or if a system cannot hold one frame in any policy.

    .. code-block:: python

        choose(s, read_json(s.layout.root / "timing.json"), 26000.0)["reason"]
    """
    own, options = s.cfg["training"], []
    target, best = int(own["target_passes"]), None
    for policy in timing["policies"]:                                  # 32-bit floats come first
        reason = policy_problem(s, policy) if policy["usable"] else policy["reason"]
        if reason:
            options.append({"policy": policy["policy"], "reason": reason, "schedules": []})
            continue
        rows = [price(s, p, policy["cost"], credit, wall) for p in own["passes"]]
        first = next((x for x in rows if x["fits"]), None)
        options.append({"policy": policy["policy"], "schedules": rows, "passes": first["passes"] if first else None,
                        "reported": [price(s, p, policy["cost"], credit, wall) for p in REPORTED]})
        if first and (best is None or first["passes"] > best[0]["passes"]):
            best = first, policy
        if best and best[0]["passes"] >= target:
            break
    out = {"seconds_left": credit, "wall_left": min(wall, credit), "options": options, "target_passes": target}
    if best is None:
        usable = [o for o in options if o["schedules"]]
        reason = f"not even {own['passes'][-1]} matched passes fit the balance" if usable else \
            "no policy can train and predict all three systems: " + "; ".join(str(o["reason"]) for o in options)
        return out | {"passes": None, "reason": reason, "affordable": affordable(s, timing, credit, wall)}
    row, policy = best
    limited = row["passes"] < target
    return out | {
        "passes": row["passes"], "policy": policy["policy"], "cost": policy["cost"], "sessions": row["sessions"],
        "evidence": policy.get("evidence"),
        "needed": row["needed"], "limited_evidence": limited, "updates_per_system": row["updates_per_system"],
        "reason": ("the longest schedule that fits, below the target range: limited training evidence" if limited else
                   "the first schedule in the fixed order that fits with margin and reserves")}


def affordable(s: HRStudy, timing: Mapping[str, Any], credit: float, wall: float) -> dict[str, Any]:
    """The matched passes that would fit under each usable policy, down to none, for a study that does not fit.

    .. code-block:: python

        affordable(s, timing, 26000.0, 13500.0)        # {'fp32': 7}
    """
    return {p["policy"]["precision"]: next((n for n in range(max(s.cfg["training"]["passes"]), 0, -1) if
                                            price(s, n, p["cost"], credit, wall)["fits"]), 0)
            for p in timing["policies"] if p["usable"] and policy_problem(s, p) is None}


def measurements(s: HRStudy, timing: Mapping[str, Any], spent: float = 0.0) -> list[dict[str, Any]]:
    """What the GPU measured, one row per usable policy and system: seconds per update of 16 frames, batches, memory and
    the hours of 10, 18 and 22 passes.

    ``system_h`` holds the fit of the system with its statistics and predictions, ``study_h`` all three systems with
    margin, reserves and the ``spent`` seconds of the measurement itself. Both belong to a study without saved work.

    .. code-block:: python

        measurements(s, read_json(s.layout.root / "timing.json"))[0]["study_h"]["18"]        # 6.3
    """
    out, r = [], s.cfg["resources"]
    for p in (p for p in timing["policies"] if p["usable"]):
        work = {n: units(s, n, p["cost"]) for n in REPORTED}
        whole = {n: with_sessions(s, (sum(u["seconds"] for u in w) + fixed(s)["finish"]) * float(r["margin"]),
                                  3600 * float(r["session_hours"]) - spent)[0] + spent for n, w in work.items()}
        attempts = [a for a in timing.get("training_attempts", []) if a["fits"] and (a["precision"], a["batch"], a[
            "save_memory"]) == tuple(p["policy"][k] for k in ("precision", "batch", "save_memory"))]
        for system in SYSTEMS:
            peak = [a.get("peak_reserved_bytes") for a in attempts if a["system"] == system]
            out.append({"system": system, "precision": p["policy"]["precision"], "batch": p["policy"]["batch"],
                        "prediction_batch": p["policy"]["predict"], "recomputed_blocks": p["policy"]["save_memory"],
                        "seconds_per_update": p["cost"]["update"][system],
                        "training_peak_gb": peak[0] / 1e9 if peak and peak[0] else None,
                        "system_h": {str(n): sum(u["seconds"] for u in w if u.get("system") == system) / 3600
                                     for n, w in work.items()},
                        "study_h": {str(n): v / 3600 for n, v in whole.items()}})
    return out


def shortfall(plan: Mapping[str, Any]) -> dict[str, float] | None:
    """Hours that are missing for the shortest schedule of every usable policy, if none fits.

    .. code-block:: python

        shortfall(chosen(s))        # {'fp32': 1.2}
    """
    if plan["passes"] is not None:
        return None
    return {o["policy"]["precision"]: o["schedules"][-1]["shortfall"] / 3600 for o in plan["options"] if o["schedules"]}


def table(options: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The priced schedules of all policies as rows for the report.

    .. code-block:: python

        table(chosen(s)["options"])[0]
    """
    return [{"precision": o["policy"]["precision"], "batch": o["policy"]["batch"], "passes": x["passes"],
             "expected_h": x["work"] / 3600, "needed_h": x["needed"] / 3600, "sessions": x["sessions"],
             "fits": x["fits"], "shortfall_h": x["shortfall"] / 3600} for o in options for x in o["schedules"]]


__all__ = ["COMPARED", "LAST_PAUSE", "REFERENCE", "REPORTED", "affordable", "choose", "chosen", "compared_update",
           "conditions", "counts", "evidence_identity", "evidence_problem", "fixed", "lock_problem", "measurements",
           "other_update", "outside", "policy_problem", "price", "remaining", "shortfall", "table", "unfinished",
           "units", "usable_credit", "whole_minutes", "with_sessions"]
