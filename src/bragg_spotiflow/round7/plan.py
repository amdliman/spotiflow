"""What the GPU stages of Round 7 cost: every unit with its price, before and after the prices were measured.

Before the first Round 7 measurement the prices are those of Round 6 (job 64030338: the same network, batch size, frame
size and GPU type). The counts come from the finished preparation, else from an upper bound of the cohort.

.. code-block:: python

    forecast(s, "main")["with_margin"] / 3600
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round7.census import matched_upper_bound
from bragg_spotiflow.round7.settings import Settings, fit_name, main_fits, receipt

MAIN = "main"
PARTS_INFERRED = ("primary", "additional", "training")
# Round 6 on a shared A100: one MS4 update, what ends a pass, one frame through network and decoder; start until the
# schedule was frozen; latency, last receipts and shutdown.
PRIOR = {"source": "Round 6, job 64030338", "update_seconds": 0.1128, "pass_seconds": 6.24, "frame_seconds": 0.0034,
         "setup_seconds": 180.0, "finish_seconds": 90.0}


def timing(s: Settings) -> dict[str, Any]:
    """Prices measured by the GPU job if there are any, else those of Round 6.

    .. code-block:: python

        timing(s)["update_seconds"]
    """
    path = s.layout.root / "timing.json"
    return read_json(path) if path.is_file() else dict(PRIOR)


def counts(s: Settings) -> dict[str, Any]:
    """Updates per pass and frames per part: actual numbers after the preparation, an upper bound before it.

    .. code-block:: python

        counts(s)["updates_per_pass"]
    """
    schedule, labels = receipt(s, "schedule"), receipt(s, "labels")
    if schedule is not None and labels is not None:
        return {"source": "finished preparation", "updates_per_pass": schedule["record"]["updates_per_pass"],
                "training": schedule["record"]["training_panel"]["frames"],
                **{p: labels["record"]["parts"][p]["frames"] for p in ("train", "primary", "additional")}}
    bound, angles = matched_upper_bound(s), len(s.r7["data"]["alpha_beam_max"])
    depths, multiple = int(s.v2["data"]["n_depths"]), int(s.r7["training"]["triplet_multiple"])
    slots = bound["detector"]["parents"] * depths // multiple * multiple * angles
    frames = {role: bound[role]["views"] * depths * angles for role in ("detector", "validation")}
    primary = 3 * bound["validation"]["parents"] * depths * angles
    return {"source": "upper bound from the catalogs", "problems": bound["problems"],
            "updates_per_pass": slots // int(s.v2["train"]["effective_batch"]),
            "train": 3 * bound["detector"]["parents"] * depths * angles, "primary": primary,
            "additional": frames["validation"] - primary,
            "training": 3 * angles * int(s.r7["panels"]["training"]["frames"])}


def stage_fits(s: Settings, stage: str) -> list[tuple[str, int, int]]:
    """Arm, seed and passes of every fit of a stage, in training order: both arms of a seed follow each other.

    .. code-block:: python

        stage_fits(s, "Eight-pass")[0]        # ('Original-8', 0, 8)
    """
    if stage == MAIN:
        return [(a, k, len(s.r7["training"]["pattern"][a])) for a, k in main_fits(s)]
    e = s.r7["extensions"][stage]
    return [(a, int(k), int(e["passes"])) for k in e["seeds"] for a in e.get("arms", [stage])]


def units(s: Settings, stage: str, cost: Mapping[str, Any], n: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every GPU unit of a stage with its price and the receipt that marks it as finished.

    The main stage infers both validation parts and the training panel, an extension only the primary part.

    .. code-block:: python

        sum(u["seconds"] for u in units(s, "main", PRIOR, counts(s)))
    """
    main = stage == MAIN
    out = [{"unit": "start, checks and timing", "receipt": "plan" if main else None,
            "seconds": cost["setup_seconds"] if main else 0.5 * cost["setup_seconds"]}]
    fits = stage_fits(s, stage)
    for arm, seed, passes in fits:
        updates = passes * int(n["updates_per_pass"])
        out.append({"unit": f"fit {fit_name(arm, seed)}", "receipt": f"fit-{fit_name(arm, seed)}", "updates": updates,
                    "folder": f"{arm}/seed-{seed}",
                    "seconds": updates * cost["update_seconds"] + passes * cost["pass_seconds"]})
    for part in PARTS_INFERRED if main else ("primary",):
        out += [{"unit": f"{part} views, {fit_name(arm, seed)}", "seconds": n[part] * cost["frame_seconds"],
                 "receipt": f"proposals-{fit_name(arm, seed)}-{part}"} for arm, seed, _ in fits]
    return [*out, {"unit": "latency, receipts and shutdown", "seconds": cost["finish_seconds"],
                   "receipt": complete_name(stage)}]


def complete_name(stage: str) -> str:
    """Receipt of a finished GPU stage.

    .. code-block:: python

        complete_name("main"), complete_name("Mixed-wide")       # ('gpu-complete', 'gpu-complete-Mixed-wide')
    """
    return "gpu-complete" if stage == MAIN else f"gpu-complete-{stage}"


def remaining(s: Settings, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The units without a valid receipt; a started fit is priced by the updates that its resume file still lacks.

    .. code-block:: python

        sum(u["seconds"] for u in remaining(s, units(s, "main", timing(s), counts(s))))
    """
    if receipt(s, rows[-1]["receipt"]) is not None:
        return []
    out = []
    for u in rows:
        if u["receipt"] is not None and receipt(s, u["receipt"]) is not None:
            continue
        share = 1.0
        if "updates" in u:
            state = s.layout.fits / u["folder"] / "resume.json"
            share -= read_json(state)["update"] / u["updates"] if state.is_file() else 0.0
        out.append(dict(u) | {"seconds": u["seconds"] * share})
    return out


def forecast(s: Settings, stage: str, cost: Mapping[str, Any] | None = None, n: Mapping[str, Any] | None = None
             ) -> dict[str, Any]:
    """Expected seconds of the unfinished units of a stage, and the same with the margin and the exit reserve.

    .. code-block:: python

        forecast(s, "main")["expected"]
    """
    r, cost, n = s.r7["resources"], cost or timing(s), n or counts(s)
    rows = remaining(s, units(s, stage, cost, n))
    expected = sum(u["seconds"] for u in rows)
    return {"stage": stage, "timing": cost["source"], "counts": dict(n), "units": rows, "expected": expected,
            "with_margin": expected * float(r["margin"]) + float(r["exit_reserve_seconds"]) if rows else 0.0}


def alternative(s: Settings, cost: Mapping[str, Any], n: Mapping[str, Any], available: float) -> dict[str, Any]:
    """The largest balanced paired experiment for a balance that cannot hold the full one. It is never started.

    One seed with both arms over all four passes keeps the exposures balanced, but it cannot meet the decision rule.

    .. code-block:: python

        alternative(s, timing(s), counts(s), 1800.0)["fits"]
    """
    seed = int(s.r7["training"]["seeds"][0])
    rows = [u for u in units(s, MAIN, cost, n) if u["receipt"] is None or f"-s{seed}" in u["receipt"]
            or "-s" not in u["receipt"]]
    need = sum(u["seconds"] for u in rows) * float(s.r7["resources"]["margin"]) \
        + float(s.r7["resources"]["exit_reserve_seconds"])
    return {"description": f"exploratory: both arms of seed {seed} only, four passes, same data and scoring",
            "limitation": "one seed cannot satisfy the prespecified decision rule", "seconds_with_margin": need,
            "fits": need <= available, "started": False}


__all__ = ["MAIN", "PARTS_INFERRED", "PRIOR", "alternative", "complete_name", "counts", "forecast", "remaining",
           "stage_fits", "timing", "units"]
