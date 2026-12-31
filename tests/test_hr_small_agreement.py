"""The final models must predict in batches what they predict frame by frame. A failure is kept, closes the study in the
job, in the launcher and in the evaluation, and is never measured again by an unchanged command.

The job, the launcher, the comparison and all receipts are the real ones. The networks are stand-ins of one layer."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hr_small_helpers import AGREES, save_check, sign_check, signed_models
from test_hr_small_launcher import here, planned, s  # noqa: F401  (s and here are fixtures)
from test_round6_launcher import Slurm, slurm  # noqa: F401  (slurm is a fixture)
from torch import nn

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import gpu as J
from bragg_spotiflow.hr_small import launch as L
from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import report as RP
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, receipt, write_receipt
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused

LIMIT, MISSING = 5e-3, object()
RESULTS = ("decisions", "frozen", "report")


def rows_with(system: str, metric: str, value: Any) -> dict[str, dict[str, Any]]:
    """Passing numbers of all systems with one other value; ``MISSING`` leaves the field out."""
    out = {k: dict(AGREES) for k in SYSTEMS}
    if value is MISSING:
        del out[system][metric]
    else:
        out[system][metric] = value
    return out


def entries(s: HRStudy) -> list[Callable[[], Any]]:  # noqa: F811
    """Every way to an official result, the command of the CPU job first."""
    return [lambda: E.run_post(s, 1), lambda: E.conclude(s, {}), lambda: E.freeze(s), lambda: RP.write_report(s)]


def refused_everywhere(s: HRStudy, slurm: Slurm, here: dict[str, str], match: str) -> None:  # noqa: F811
    """Job, launcher, status and evaluation name the reason; nothing is submitted, measured, selected or changed."""
    before = {p: p.read_bytes() for p in s.layout.root.rglob("*") if p.is_file()}
    sent = len(slurm.sent())
    assert match in J.blocker(s) and match in L.status(s)["stopped"]
    for how in ({}, {"preflight": True}, {"dry": True}):
        with pytest.raises(Refused, match="Nothing is submitted") as err:
            L.launch(s, environment=here, **how)
        assert match in str(err.value)
    for entry in entries(s):
        with pytest.raises(Blocked, match="No result is selected, frozen or reported") as stop:
            entry()
        assert match in str(stop.value)
    assert len(slurm.sent()) == sent and not any(receipt(s, k) for k in RESULTS)
    assert {p: p.read_bytes() for p in s.layout.root.rglob("*") if p.is_file()} == before


# ------------------------------------------------------------------------------------------------------- the numbers


@pytest.mark.parametrize("metric", ["logit_rms", "flow_rms"])
@pytest.mark.parametrize(("value", "reason"), [
    (LIMIT, None), (0.0, None), (0, None), (math.nextafter(LIMIT, 1), "above the limit"), (0.05, "above the limit"),
    (math.nan, "not finite"), (math.inf, "not finite"), (-math.inf, "not finite"), (-1e-12, "negative"),
    (True, "not a number"), ("0.001", "not a number"), (None, "not a number"), ([1e-4], "not a number"),
    (MISSING, "missing")])
def test_one_number_decides(s: HRStudy, metric: str, value: Any, reason: str | None) -> None:  # noqa: F811
    assert s.cfg["checks"]["batch_logit"] == s.cfg["checks"]["batch_flow"] == LIMIT
    found = A.failures(s, rows_with("hrformer_s", metric, value))
    if reason is None:
        assert found == []
        return
    row, = found
    assert (row["system"], row["metric"], row["limit"], row["reason"]) == ("hrformer_s", metric, LIMIT, reason)
    # A value beyond the limit is kept with all digits, everything else as text that JSON can hold.
    assert row["observed"] == (value if reason in ("above the limit", "negative") else "missing" if value is MISSING
                               else repr(value))


@pytest.mark.parametrize("rows", [None, [], {}, "x", {"spotiflow": None}])
def test_every_system_must_be_there(s: HRStudy, rows: Any) -> None:  # noqa: F811
    assert [(r["system"], r["metric"], r["reason"]) for r in A.failures(s, rows)] == [
        (k, m, "missing") for k in SYSTEMS for m in ("logit_rms", "flow_rms")]
    two = {k: dict(AGREES) for k in SYSTEMS[:2]}
    assert {r["system"] for r in A.failures(s, two)} == {"hrvmamba_s"}


def test_the_diagnostics_decide_nothing(s: HRStudy) -> None:  # noqa: F811
    wild = {k: AGREES | {"logit_max": 9.0, "flow_max": math.nan, "same_maxima": 0.0} for k in SYSTEMS}
    assert A.failures(s, wild) == []


# --------------------------------------------------------------------------------------------- the saved check decides


@pytest.mark.parametrize("sign", [True, False])
@pytest.mark.parametrize(("metric", "value", "match"), [
    ("logit_rms", 0.05, "hrformer_s: logit_rms 0.05 (above the limit; limit 0.005)"),
    ("flow_rms", math.nextafter(LIMIT, 1), "hrformer_s: flow_rms 0.005000000000000001 (above the limit"),
    ("flow_rms", math.nan, "flow_rms nan (not finite"), ("logit_rms", math.inf, "logit_rms inf (not finite"),
    ("logit_rms", -1.0, "logit_rms -1.0 (negative"), ("flow_rms", MISSING, "flow_rms missing (missing")])
def test_a_saved_failure_closes_every_way_on(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                             monkeypatch: pytest.MonkeyPatch, sign: bool, metric: str, value: Any,
                                             match: str) -> None:
    """Without a receipt, as the job leaves it, and with one: then no GPU work is pending, only the CPU stage."""
    monkeypatch.setattr(E, "verify_protocol", lambda s: {})
    plan = planned(s)
    for u in P.units(s, plan["passes"], plan["cost"])[:-1]:
        write_receipt(s, u["unit"], "hr-training")
    check = save_check(s, rows_with("hrformer_s", metric, value), sign)
    assert L.finished(s)["gpu"] is sign
    assert [p["system"] for p in check["problems"]] == ["hrformer_s"] and len(check["frames"]) == 12
    refused_everywhere(s, slurm, here, match)


def test_a_missing_system_and_a_damaged_file_close_the_study(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(E, "verify_protocol", lambda s: {})
    planned(s)
    save_check(s, {k: dict(AGREES) for k in SYSTEMS[1:]})
    refused_everywhere(s, slurm, here, "spotiflow: logit_rms missing (missing")
    for text, match in (("{", "cannot be read"), ("[]", "is no record"), ("null", "is no record")):
        A.path(s).write_text(text)
        for sign in (False, True):
            (s.layout.stages / "latency.json").unlink(missing_ok=True)
            if sign:
                sign_check(s)
            refused_everywhere(s, slurm, here, match)


@pytest.mark.parametrize(("part", "value"), [
    (("models", "hrvmamba_s", "checkpoint_sha256"), "weights of another fit"),
    (("models", "spotiflow", "statistics_sha256"), "statistics of the training"),
    (("batch",), 4), (("batch",), True), (("batches",), [8]), (("frames", 0), "frame 39"), (("frames",), []),
    (("limits", "logit_rms"), 0.5), (("identity", "code"), "0" * 64), (("identity", "experiment_id"), "another"),
    (("comparison",), "repeat at batch 1"), (("models",), MISSING), (("batch",), MISSING)])
def test_a_signed_check_of_something_else_is_no_evidence(
        s: HRStudy, slurm: Slurm, here: dict[str, str], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
        part: tuple[Any, ...], value: Any) -> None:
    """All numbers pass, and the receipt of the changed record is valid."""
    monkeypatch.setattr(E, "verify_protocol", lambda s: {})
    planned(s)
    good = save_check(s)
    assert J.blocker(s) is None and A.require(s) == read_json(A.path(s)) and good["problems"] == []
    changed = copy.deepcopy(read_json(A.path(s)))
    inner: Any = changed
    for k in part[:-1]:
        inner = inner[k]
    if value is MISSING:
        del inner[part[-1]]
    else:
        inner[part[-1]] = value
    write_json(A.path(s), changed)
    sign_check(s)
    refused_everywhere(s, slurm, here, f"does not belong to the present study: {part[0]}")


def test_an_edit_after_the_signature_is_noticed(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """The same number of bytes, so the size alone says nothing."""
    monkeypatch.setattr(E, "verify_protocol", lambda s: {})
    planned(s)
    save_check(s)
    text = A.path(s).read_text()
    A.path(s).write_text(text.replace('"logit_rms": 0.0001', '"logit_rms": 0.0002', 1))
    assert A.path(s).stat().st_size == len(text) and receipt(s, "latency") is not None
    refused_everywhere(s, slurm, here, "changed after it was signed")


def test_an_unfinished_check_blocks_results_but_not_the_gpu_work(
        s: HRStudy, slurm: Slurm, here: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """No file yet, and the crash after a passed check was saved but before it was signed."""
    monkeypatch.setattr(E, "verify_protocol", lambda s: {})
    plan = planned(s)
    for u in P.units(s, plan["passes"], plan["cost"])[:-1]:
        write_receipt(s, u["unit"], "hr-training")
    for saved in (False, True):
        if saved:
            save_check(s, sign=False)
        assert J.blocker(s) is None and [u["unit"] for u in P.remaining(s)["units"]] == ["latency"]
        for entry in entries(s):
            with pytest.raises(Blocked, match="has not finished; the GPU work comes first"):
                entry()
        assert L.launch(s, environment=here, dry=True) == []
    # A check that belongs to statistics which were made again meanwhile is no failure; the unit repeats it.
    old = read_json(A.path(s))
    write_json(A.path(s), old | {"models": {}})
    assert J.blocker(s) is None


# -------------------------------------------------------------------------------------------------- the unit of the job


class Layer(nn.Module):
    """A detector whose logit and flow move by the mean of ``mix`` over the *other* images of the batch.

    .. code-block:: python

        Layer(0.05).eval()(x, angle, supervised=1)["flow"].shape
    """

    def __init__(self, logit: float, flow: float) -> None:
        super().__init__()
        self.norm, self.mix = nn.BatchNorm2d(1), (logit, flow)

    def forward(self, x: torch.Tensor, angle: torch.Tensor, supervised: int = 4) -> dict[str, Any]:
        alone = len(x) == 1
        flow = torch.zeros(len(x), 3, *x.shape[2:]) + 0.5
        return {"heatmaps": [self.norm(x) + (0.0 if alone else self.mix[0])], "flow": flow + (
            0.0 if alone else self.mix[1])}


@pytest.fixture
def last(s: HRStudy, slurm: Slurm, monkeypatch: pytest.MonkeyPatch) -> Callable[..., int]:  # noqa: F811
    """The job of a study in which only the last unit is left; ``last(logit=0.05)`` spoils HRFormer-Small."""
    s = replace(s, cfg=s.cfg | {"resources": s.cfg["resources"] | {"min_free_disk_gb": 0}})
    ran: list[str] = []
    frames = pd.DataFrame({"frame_id": [f"frame {i}" for i in range(40)], "alpha_mrad": np.resize([1.0, 2.0, 4.0], 40)})
    windows = np.random.default_rng(0).random((40, 256, 256), np.float32)
    monkeypatch.setattr(J, "verify_protocol", lambda s: {})
    monkeypatch.setattr(E, "verify_protocol", lambda s: {})
    monkeypatch.setattr(J, "altered", lambda s: [])
    monkeypatch.setattr(J, "decode_pool", lambda workers: nullcontext())
    monkeypatch.setattr(I, "latency_rows", lambda s, model, part, at, sizes, device: [{"batch": n} for n in sizes])
    monkeypatch.setattr(J.Job, "part", lambda self, name: SimpleNamespace(frames=frames, windows=windows))
    real = J.Job.unit
    monkeypatch.setattr(J.Job, "unit", lambda self, u: (ran.append(u["unit"]), real(self, u))[1])

    def run(logit: float = 0.0, flow: float = 0.0, predict: int = 8, crash: bool = False) -> int:
        def model(self: J.Job, system: str) -> nn.Module:
            if crash and system == "hrvmamba_s":
                raise KeyboardInterrupt
            return Layer(*((logit, flow) if system == "hrformer_s" else (0.0, 0.0))).eval()

        monkeypatch.setattr(J.Job, "model", model)
        if receipt(s, "plan") is None:
            plan = planned(s)
            write_receipt(s, "checks", "hr-schedule", [], {"passed": True, "failed": [], "strict": True})
            plan["policy"]["predict"] = predict
            choice, measured = s.layout.accounting / "schedule_choice.json", s.layout.root / "timing.json"
            timing = read_json(measured)
            timing["policies"][0]["policy"]["predict"] = predict
            write_json(measured, timing)
            write_receipt(s, "timing", "hr-schedule", [measured], {"failed": None}, after=["checks"])
            write_json(choice, plan)
            write_receipt(s, "plan", "hr-schedule", [choice], plan, after=["timing"])
            signed_models(s)
            digest = state_sha256(N.statistics(Layer(0.0, 0.0)))
            for k in SYSTEMS:
                write_receipt(s, f"normalization-{k}-s0", "hr-inference", [], {"statistics_sha256": digest})
                for x in ("proposals", "film"):
                    write_receipt(s, f"{x}-{k}-s0", "hr-inference", [], {}, after=[f"normalization-{k}-s0"])
        grant = {"start": 0.0, "deadline": 4e9, "cap": 25200, "charged_before": 0.0, "job": "1002", "token": None}
        monkeypatch.setattr(J.Job, "credit", lambda self: 25000.0)
        J.Stop.flag = False
        return J.run_gpu(s, "cpu", grant)

    run.ran, run.study = ran, s
    return run


@pytest.mark.parametrize(("spoil", "match"), [
    ({"logit": 0.05}, "hrformer_s: logit_rms 0.05"), ({"flow": 0.0051}, "hrformer_s: flow_rms 0.0051"),
    ({"logit": math.nan}, "hrformer_s: logit_rms nan (not finite")])
def test_one_model_that_depends_on_the_batch_stops_the_study(
        last: Callable[..., int], slurm: Slurm, here: dict[str, str], spoil: dict[str, float], match: str) -> None:  # noqa: F811
    """The case of the review, with the real comparison: the other two models agree exactly."""
    s = last.study  # noqa: F811
    assert last(**spoil) == J.INFEASIBLE and last.ran == ["latency"] and receipt(s, "latency") is None
    check = read_json(A.path(s))
    assert {p["system"] for p in check["problems"]} == {"hrformer_s"} and check["rows"]["spotiflow"]["logit_rms"] == 0
    assert (check["batch"], check["batches"], check["job"]) == (8, [8, 4], "1002") and len(set(check["frames"])) == 12
    refused_everywhere(s, slurm, here, match)
    # Whatever the models would give now: the saved failure is explained, and the unit does not run again.
    assert last() == J.INFEASIBLE and last.ran == ["latency"] and read_json(A.path(s)) == check
    assert all(receipt(s, f"{x}-{k}-s0") for x in ("fit", "normalization", "proposals", "film") for k in SYSTEMS)


@pytest.mark.parametrize(("predict", "batches", "comparison"), [
    (8, [8, 4], "batches of 8 and 4 frames against one frame at a time"),
    (2, [2, 1], "batches of 2 and 1 frames against one frame at a time"), (1, [1, 1], "repeat at batch 1")])
def test_a_passed_check_is_signed_and_only_the_evaluation_is_left(
        last: Callable[..., int], slurm: Slurm, here: dict[str, str], predict: int, batches: list[int],  # noqa: F811
        comparison: str) -> None:
    s = last.study  # noqa: F811
    assert last(predict=predict) == 0 and J.blocker(s) is None
    check = A.require(s)
    assert (check["batches"], check["comparison"], check["problems"]) == (batches, comparison, [])
    assert check["frames"] == A.expected(s)["frames"] and len(check["frames"]) == sum(batches)
    assert "accounting/batch_agreement.json" in receipt(s, "latency")["outputs"]
    assert last(logit=0.05) == 0 and last.ran == ["latency"]                             # finished work is not repeated
    assert L.launch(s, environment=here) == ["1001"] and slurm.sent()[0].endswith("post")
    t = A.table(check)
    assert t["passed"].all() and t["system"].tolist() == list(SYSTEMS)
    text = "\n".join(RP.agreement_text({"batch_agreement": t}, {k: k for k in SYSTEMS}))
    assert comparison in text and text.count("| passed |") == 3 and "limits of 0.005" in text


def test_a_check_that_was_cut_off_runs_again(last: Callable[..., int]) -> None:
    s = last.study  # noqa: F811
    with pytest.raises(KeyboardInterrupt):
        last(logit=0.05, crash=True)
    assert not A.path(s).exists() and J.blocker(s) is None and receipt(s, "latency") is None
    assert last() == 0 and last.ran == ["latency", "latency"] and A.require(s)["problems"] == []


def test_the_results_depend_on_the_check(s: HRStudy, tmp_path: Path) -> None:  # noqa: F811
    """Another check makes everything stale that was selected after the first one."""
    save_check(s)
    write_receipt(s, "draws", "hr-evaluation")
    write_receipt(s, "decisions", "hr-evaluation", after=["draws", "latency"])
    assert receipt(s, "decisions") is not None
    save_check(s, {k: AGREES | {"logit_rms": 2e-4} for k in SYSTEMS})
    assert receipt(s, "decisions") is None
