"""The last check of the GPU job: the final models must predict in batches what they predict frame by frame.

The batch was chosen with briefly trained weights. Here the three final models, with their recalibrated statistics, are
compared again on fixed validation frames. The numbers are saved in one step whether they pass or not, together with the
models, statistics, batch and frames that they belong to. They are judged again from that file whenever the study goes
on: in the GPU job, in the launcher and before every result of the evaluation.

A failure closes the study until someone decides. Fits and predictions stay as they are. A check that was cut off has
left no file, so it runs again like any other unfinished unit.

.. code-block:: python

    save(s, rows, models, frame_ids, "1234")["problems"]        # [] if all three systems passed
    require(s)["rows"]["hrformer_s"]["logit_rms"]               # raises unless the saved check passed
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, code_digest, receipt, science_sha256, utc
from bragg_spotiflow.hr_small.timing import latency_frames
from bragg_spotiflow.hr_small.training import sync
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.settings import fit_name

UNIT = "latency"                                                  # the GPU unit that measures and signs the check
JUDGED = {"logit_rms": "batch_logit", "flow_rms": "batch_flow"}   # the other numbers of a row are diagnostics


def path(s: HRStudy) -> Path:
    """The file of the check.

    .. code-block:: python

        path(s).name        # 'batch_agreement.json'
    """
    return s.layout.accounting / "batch_agreement.json"


def positions(frames: pd.DataFrame, batch: int) -> np.ndarray:
    """The compared validation frames: one full batch and an incomplete one, from the frames of the latency run.

    .. code-block:: python

        len(positions(part.frames, 32))        # 48
    """
    return latency_frames(SimpleNamespace(frames=frames), batch)[:batch + max(1, batch // 2)]


# ---------------------------------------------------------------------------------------------------------------------
# What a check must have compared, and its numbers
# ---------------------------------------------------------------------------------------------------------------------


def model_identity(s: HRStudy, system: str, model: torch.nn.Module) -> dict[str, str]:
    """The checkpoint of a verified final model and the digest of the statistics that it holds now.

    .. code-block:: python

        model_identity(s, "spotiflow", N.final_model(s, "spotiflow", "cuda"))["statistics_sha256"]
    """
    return {"checkpoint_sha256": receipt(s, f"fit-{fit_name(system, s.seed)}")["record"]["checkpoint_sha256"],
            "statistics_sha256": state_sha256(N.statistics(model))}


def expected(s: HRStudy) -> dict[str, Any]:
    """What a check of the present study belongs to, from its schedule, receipts and frames and never from the check.

    .. code-block:: python

        expected(s)["comparison"]        # 'batches of 32 and 16 frames against one frame at a time'
    """
    batch = int(P.chosen(s)["policy"]["predict"])
    frames = pd.read_parquet(s.layout.manifest / "primary.parquet", columns=["frame_id"])
    ids = frames["frame_id"].iloc[positions(frames, batch)].tolist()
    sizes = [len(ids[a:a + batch]) for a in range(0, len(ids), batch)]
    models = {}
    for k in SYSTEMS:
        fit, own = (receipt(s, x)["record"] for x in (f"fit-{fit_name(k, s.seed)}", N.unit(s, k)))
        models[k] = {"checkpoint_sha256": fit["checkpoint_sha256"], "statistics_sha256": own["statistics_sha256"]}
    return {"identity": {"experiment_id": s.cfg["experiment_id"], "science": science_sha256(s),
                         "code": code_digest("hr-inference")},
            "models": models, "batch": batch, "batches": sizes, "frames": ids,
            "limits": {k: float(s.cfg["checks"][v]) for k, v in JUDGED.items()},
            "comparison": "repeat at batch 1" if batch == 1 else
            f"batches of {' and '.join(map(str, sizes))} frames against one frame at a time"}


def failures(s: HRStudy, rows: Any) -> list[dict[str, Any]]:
    """Every judged number that is missing, no finite number, negative or above its limit; equality passes.

    .. code-block:: python

        failures(s, rows)        # [{'system': 'hrformer_s', 'metric': 'logit_rms', 'observed': 0.05, ...}]
    """
    out = []
    for system in SYSTEMS:
        row = rows.get(system) if isinstance(rows, Mapping) else None
        for metric, key in JUDGED.items():
            limit = float(s.cfg["checks"][key])
            present = isinstance(row, Mapping) and metric in row
            value = row[metric] if present else None
            if not present:
                reason = "missing"
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                reason = "not a number"
            elif isinstance(value, float) and not math.isfinite(value):
                reason = "not finite"
            elif value < 0:
                reason = "negative"
            elif value > limit:
                reason = "above the limit"
            else:
                continue
            out.append({"system": system, "metric": metric, "observed": value if reason in (
                "negative", "above the limit") else repr(value) if present else "missing", "limit": limit,
                "reason": reason})
    return out


def foreign(s: HRStudy, check: Mapping[str, Any]) -> list[str]:
    """The parts of a check that belong to other models, statistics, frames, limits or code, or to another batch.

    .. code-block:: python

        foreign(s, read_json(path(s)))        # ['batch']
    """
    try:
        return [k for k, v in expected(s).items() if json_sha256(check.get(k)) != json_sha256(v)]
    except (OSError, TypeError, KeyError, ValueError) as err:
        return [f"its origin cannot be verified ({type(err).__name__}: {err})"]


# ---------------------------------------------------------------------------------------------------------------------
# Saving and judging
# ---------------------------------------------------------------------------------------------------------------------


def save(s: HRStudy, rows: Mapping[str, Mapping[str, Any]], models: Mapping[str, Mapping[str, str]],
         frame_ids: Sequence[str], job: Any) -> dict[str, Any]:
    """Write the finished check in one step, with its failures, and return it.

    ``models`` and ``frame_ids`` are those that were really used.

    .. code-block:: python

        save(s, {k: batch_agreement(...) for k in SYSTEMS}, models, frame_ids, "1234")["problems"]
    """
    check = expected(s) | {"models": dict(models), "frames": list(frame_ids), "rows": dict(rows), "job": job,
                           "utc": utc()}
    check["problems"] = [*failures(s, rows), *({"reason": f"belongs to another study: {x}"} for x in foreign(s, check))]
    target = path(s)
    new = target.with_name(f"{target.name}.new")
    write_json(new, check)
    sync(new)
    os.replace(new, target)
    sync(target.parent)
    return check


def problem(s: HRStudy) -> str | None:
    """Why the saved check forbids every further step, or ``None`` if it passed or has not finished.

    A saved failure counts even without a receipt. A saved success does not: its numbers are judged again, and a signed
    one must belong to the present models, statistics, batch and frames.

    .. code-block:: python

        problem(s)        # 'the final models do not predict in batches what ... hrformer_s: logit_rms 0.05 ...'
    """
    file, signed = path(s), receipt(s, UNIT) is not None
    if not signed and not file.is_file():
        return None
    name = "the final check of batched against single-frame prediction"
    try:
        check = read_json(file)
    except (OSError, ValueError) as err:
        return f"{name} cannot be read ({type(err).__name__}); see {file}"
    if not isinstance(check, Mapping):
        return f"{name} is no record; see {file}"
    wrong = [f"{x['system']}: {x['metric']} {x['observed']} ({x['reason']}; limit {x['limit']:g})"
             for x in failures(s, check.get("rows"))]
    if not wrong and check.get("problems") != []:
        wrong = [f"its recorded problems are {check.get('problems')!r}"]
    if wrong:
        return (f"{name} failed ({check.get('comparison')}): {'; '.join(wrong)}. Fits and predictions are kept; frames "
                f"and values: {file}")
    if not signed:
        return None
    if receipt(s, UNIT, hashes=True) is None:
        return f"{name} changed after it was signed; see {file}"
    other = foreign(s, check)
    return f"{name} does not belong to the present study: {', '.join(other)}; see {file}" if other else None


def require(s: HRStudy) -> dict[str, Any]:
    """The passed check; called before every official result.

    Raises
    ------
    Blocked
        If the check has not finished, failed, or belongs to something else.

    .. code-block:: python

        require(s)["comparison"]
    """
    wrong = problem(s)
    if wrong is None and receipt(s, UNIT) is None:
        wrong = "the final check of batched against single-frame prediction has not finished; the GPU work comes first"
    if wrong:
        raise Blocked(f"{wrong}. No result is selected, frozen or reported")
    return read_json(path(s))


def table(check: Mapping[str, Any]) -> pd.DataFrame:
    """The passed check as one row per system for the report.

    .. code-block:: python

        table(require(s))[["system", "logit_rms", "passed"]]
    """
    return pd.DataFrame([{"system": k, "comparison": check["comparison"], "batch": check["batch"],
                          **check["rows"][k], **{f"{m}_limit": v for m, v in check["limits"].items()},
                          "passed": not check["problems"]} for k in SYSTEMS])


__all__ = ["JUDGED", "UNIT", "expected", "failures", "foreign", "model_identity", "path", "positions", "problem",
           "require", "save", "table"]
