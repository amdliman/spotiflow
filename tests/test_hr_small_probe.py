"""What stops the GPU job before a fit, or rules out BF16: values that are not finite, missing or failed comparisons,
memory failures and a project balance that is smaller than that of the study.

The driver of the job, the choice of the policy and all receipts are the real ones. Only the parts that need a GPU or
real frames have stand-ins, and the started fits are written down instead of trained."""

from __future__ import annotations

import copy
import math
import re
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from hr_small_helpers import small_batch, tiny_data, tiny_study
from test_hr_small_plan import cost

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.hr_small import checks as C
from bragg_spotiflow.hr_small import gpu as J
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import timing as M
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, load_study, receipt, write_receipt
from bragg_spotiflow.round2.training import Stop

SLOW, FAST = cost(0.15, 0.8, 0.9), cost(0.1, 0.4, 0.5)          # 10 and at least 18 passes in seven hours
CAP = 25200
NAN, INF = math.nan, math.inf
GOOD = {"output": 0.01, "loss": 0.001, "gradient": 0.05, "cosine": 0.999, "update": 0.1}


@dataclass
class Bench:
    """The job of the production configuration with stand-ins; every field can be changed before :meth:`run`."""

    study: HRStudy
    policies: dict[str, T.Policy | None] = field(default_factory=lambda: {
        "fp32": T.Policy("fp32", 4, 1), "bf16": T.Policy("bf16", 8, 1)})
    costs: dict[str, dict[str, Any]] = field(default_factory=lambda: {"fp32": SLOW, "bf16": FAST})
    compare: Callable[..., dict[str, Any]] | None = None
    compared: list[tuple[str, T.Policy]] = field(default_factory=list)
    measured: list[str] = field(default_factory=list)
    started: list[tuple[str, str]] = field(default_factory=list)

    def run(self, cap: float = CAP, project: float | None = None) -> int:
        now = time.time()
        Stop.flag = False
        return J.run_gpu(self.study, "cpu", {"start": now, "deadline": now + 1e5, "cap": cap, "charged_before": 0.0,
                                             "job": "synthetic", "token": None, "project": project})

    @property
    def plan(self) -> dict[str, Any] | None:
        return P.chosen(self.study)


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("BRAGG_HR_SMALL_CONFIG", raising=False)
    s = load_study()
    s = replace(s, package=tmp_path / "package", cfg=s.cfg | {"resources": s.cfg["resources"] | {
        "min_free_disk_gb": 0}})
    for name in ("protocol", "schedule"):
        write_receipt(s, name, "hr-prepare", [], {"updates_per_pass": 1002, "film_panel": {"frames": 96},
                                                  "comparison_frames": list(range(16))})
    b = Bench(s)
    monkeypatch.setattr(J, "verify_protocol", lambda s: {})
    monkeypatch.setattr(J, "altered", lambda s: [])
    monkeypatch.setattr(J, "decode_pool", lambda workers: nullcontext())
    monkeypatch.setattr(J, "run_checks", lambda s, device, small: {"passed": True, "failed": [], "strict": True})
    monkeypatch.setattr(J.Job, "fit_data", SimpleNamespace(schedule=SimpleNamespace(
        positions=lambda seed, index: torch.arange(32).numpy())))

    def training_batch(s: HRStudy, data: Any, precision: str, *_: Any) -> tuple[T.Policy | None, list[dict]]:
        policy = b.policies[precision]
        return policy, [] if policy else [{"system": "hrvmamba_s", "batch": 1, "fits": False}]

    def measure(s: HRStudy, data: Any, policy: T.Policy, *_: Any) -> tuple:
        b.measured.append(policy.precision)
        price = b.costs[policy.precision]
        if isinstance(price, Exception):
            raise price
        return replace(policy, predict=8), price, {k: {"model": {"w": torch.ones(2) * i}} for i, k in
                                                   enumerate(SYSTEMS)}, []

    def compare(s: HRStudy, system: str, data: Any, state: Any, policy: T.Policy, device: str) -> dict[str, Any]:
        b.compared.append((system, policy))
        row = {"system": system, "batch": policy.batch, "save_memory": policy.save_memory, "update_index": 499,
               "learning_rate": 1e-4}
        return row | (b.compare(system, policy) if b.compare else GOOD)

    for name, f in (("training_batch", training_batch), ("measure", measure), ("compare_precisions", compare)):
        monkeypatch.setattr(M, name, f)
    monkeypatch.setattr(J.Job, "fit", lambda self, system: b.started.append((system, self.policy.precision)))
    for name in ("normalize", "predict", "film", "latency"):
        monkeypatch.setattr(J.Job, name, lambda self, *_: None)
    return b


def fits(precision: str) -> list[tuple[str, str]]:
    return [(k, precision) for k in SYSTEMS]


# ----------------------------------------------------------------------------------------------- evidence for BF16


def test_bf16_with_a_complete_passed_comparison_is_used(bench: Bench) -> None:
    assert bench.run() == 0 and bench.started == fits("bf16")
    e = bench.plan["evidence"]
    assert [r["system"] for r in e["rows"]] == list(SYSTEMS) and all(set(GOOD) <= set(r) for r in e["rows"])
    assert e["limits"] == bench.study.cfg["checks"]["bf16"] and e["batch"] == 4 and e["save_memory"] is False
    assert len(e["frames"]) == 16 and len(set(e["states"].values())) == 3
    assert all(r["state"] == e["states"][r["system"]] for r in e["rows"])
    assert bench.plan["passes"] >= 18


def test_bf16_is_never_compared_if_fp32_reaches_the_target(bench: Bench) -> None:
    bench.costs["fp32"] = FAST
    assert bench.run() == 0 and bench.started == fits("fp32")
    assert bench.compared == [] and bench.measured == ["fp32"] and bench.plan["evidence"] is None


def test_without_a_state_trained_in_fp32_bf16_is_not_available(bench: Bench) -> None:
    """The case of the review: FP32 does not fit into the memory, BF16 would."""
    bench.policies["fp32"] = None
    assert bench.run() == J.INFEASIBLE and bench.started == [] and bench.measured == []
    reason = bench.plan["reason"]
    assert bench.plan["passes"] is None and "cannot train on a single frame in fp32" in reason
    assert "bf16 is not available: no comparison with 32-bit floats exists" in reason


@pytest.mark.parametrize(("spoil", "match"), [
    ({"cosine": 0.5}, "cosine 0.5"), ({"gradient": 0.16}, "gradient 0.16"), ({"update": NAN}, "update nan"),
    ({"output": INF}, "output inf"), ({"loss": None}, "loss None"), ({"nonfinite": ["flow: NaN"]}, "flow: NaN"),
    ({"update_index": 0}, "update_index 0 instead of 499"), ({"learning_rate": 1e-5}, "learning_rate 1e-05 instead")])
def test_one_failed_system_keeps_the_affordable_fp32_plan(bench: Bench, spoil: dict[str, Any], match: str) -> None:
    bench.compare = lambda system, _: GOOD | (spoil if system == "hrformer_s" else {})
    assert bench.run() == 0 and bench.started == fits("fp32")
    assert bench.measured == ["fp32"] and 10 <= bench.plan["passes"] < 18
    assert match in bench.plan["options"][1]["reason"] and "hrformer_s" in bench.plan["options"][1]["reason"]


def test_a_missing_comparison_of_one_system_rules_bf16_out(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    real = M.precision_evidence
    monkeypatch.setattr(M, "precision_evidence", lambda *a: (e := real(*a)) | {"rows": e["rows"][:2]})
    assert bench.run() == 0 and bench.started == fits("fp32")
    assert "covers ['spotiflow', 'hrformer_s'] instead of" in bench.plan["options"][1]["reason"]


def test_the_comparison_keeps_the_memory_saving_mode_of_the_reference(bench: Bench) -> None:
    bench.policies["fp32"] = T.Policy("fp32", 1, 1, save_memory=True)
    assert bench.run() == 0 and bench.started == fits("bf16")
    assert [(k, p.batch, p.save_memory) for k, p in bench.compared] == [(k, 1, True) for k in SYSTEMS]
    assert bench.plan["evidence"]["save_memory"] is True


def test_a_comparison_without_enough_memory_keeps_the_fp32_plan(bench: Bench) -> None:
    def full(system: str, policy: T.Policy) -> dict[str, Any]:
        raise torch.OutOfMemoryError("CUDA out of memory")

    bench.compare = full
    assert bench.run() == 0 and bench.started == fits("fp32")
    assert "did not fit into the memory" in bench.plan["options"][1]["reason"]
    assert [p.batch for _, p in bench.compared] == [4, 2, 1]


def test_all_systems_are_compared_in_the_largest_batch_that_fits_all(bench: Bench) -> None:
    def tight(system: str, policy: T.Policy) -> dict[str, Any]:
        if system == "hrvmamba_s" and policy.batch > 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return GOOD

    bench.compare = tight
    assert bench.run() == 0 and bench.started == fits("bf16")
    e = bench.plan["evidence"]
    assert e["batch"] == 2 and [r["batch"] for r in e["rows"]] == [2, 2, 2]
    assert e["out_of_memory"] == [{"batch": 4, "system": "hrvmamba_s"}]


@pytest.mark.parametrize("problem", [torch.OutOfMemoryError("CUDA out of memory"),
                                     M.FailedCheck("bf16", "hrvmamba_s: gradient not finite")])
def test_a_failure_while_bf16_is_timed_keeps_the_fp32_plan(bench: Bench, problem: Exception) -> None:
    bench.costs["bf16"] = problem
    assert bench.run() == 0 and bench.started == fits("fp32") and bench.measured == ["fp32", "bf16"]


def test_without_evidence_and_without_an_affordable_fp32_plan_nothing_is_trained(bench: Bench) -> None:
    bench.costs["fp32"], bench.compare = cost(1.0, 2.0, 3.0), lambda *_: GOOD | {"cosine": 0.9}
    assert bench.run() == J.INFEASIBLE and bench.started == []
    assert "not even 10 matched passes" in J.blocker(bench.study)
    assert "cosine 0.9 (limit 0.98)" in bench.plan["options"][1]["reason"]


def spoiled(evidence: dict[str, Any], how: str) -> dict[str, Any] | None:
    e = copy.deepcopy(evidence)
    if how == "missing":
        return None
    if how == "partial":
        e["rows"].pop()
    elif how == "stale":
        e["identity"]["hr-training"] = "0" * 64
    elif how == "failed, but marked as passed":
        e["rows"][2] |= {"cosine": 0.5, "passed": True}
    elif how == "not finite":
        e["rows"][1]["update"] = NAN
    elif how == "another state":
        e["rows"][0]["state"] = "x"
    elif how == "another batch":
        e["rows"][0]["batch"] = 1
    elif how == "infinite":
        e["rows"][2]["output"] = INF
    elif how == "FP32 twice":
        e["precisions"] = ["fp32", "fp32"]
    elif how == "reversed":
        e["precisions"].reverse()
    elif how == "no frames":
        e["frames"] = []
    elif how == "too few frames":
        e["frames"].pop()
    elif how == "a frame twice":
        e["frames"][0] = e["frames"][1]
    elif how == "another frame":
        e["frames"][0] = 99
    elif how == "another strict mode":
        e["strict"] = not e["strict"]
    elif how == "another memory mode":
        e["save_memory"] = not e["save_memory"]
    elif how == "wider limits":
        e["limits"]["cosine"] = 0.5
    elif how == "no rows":
        del e["rows"]
    elif how == "a row without its system":
        del e["rows"][1]["system"]
    elif how == "a number as text":
        e["rows"][1]["loss"] = "0.001"
    elif how == "another update in one row":
        e["rows"][2]["update_index"] = 0
    elif how == "another update in all rows":
        for r in e["rows"]:
            r["update_index"] = 0
    elif how == "no update":
        del e["rows"][0]["update_index"]
    elif how == "the first learning rate":
        for r in e["rows"]:
            r["learning_rate"] = 1e-5
    elif how == "no learning rate":
        del e["rows"][1]["learning_rate"]
    elif how == "a learning rate that is not finite":
        e["rows"][1]["learning_rate"] = NAN
    elif how == "no states":
        e["states"] = None
    elif how == "a list":
        return [e]
    return e


@pytest.mark.parametrize("how", [
    "missing", "partial", "stale", "failed, but marked as passed", "not finite", "another state", "another batch",
    "infinite", "FP32 twice", "reversed", "no frames", "too few frames", "a frame twice", "another frame",
    "another strict mode", "another memory mode", "wider limits", "no rows", "a row without its system",
    "a number as text", "no states", "a list", "another update in one row", "another update in all rows", "no update",
    "the first learning rate", "no learning rate", "a learning rate that is not finite"])
def test_a_resumed_bf16_schedule_needs_its_evidence_again(bench: Bench, how: str) -> None:
    assert bench.run() == 0 and bench.started == fits("bf16")
    s, path = bench.study, bench.study.layout.stages / "plan.json"
    saved = read_json(path)
    changed = saved["record"] | {"evidence": spoiled(saved["record"]["evidence"], how)}
    write_json(path, saved | {"record": changed})
    bench.started.clear()
    assert bench.run() == J.INFEASIBLE and bench.started == [] and bench.measured == ["fp32", "bf16"]
    assert "the chosen schedule cannot be used: bf16 is not available" in J.blocker(s)
    # The planner refuses the same evidence and takes the FP32 schedule of the same measurement.
    timing = read_json(s.layout.root / "timing.json")
    assert P.choose(s, timing, 28000.0)["policy"]["precision"] == "bf16"
    timing["policies"][1]["evidence"] = changed["evidence"]
    assert P.choose(s, timing, 28000.0)["policy"]["precision"] == "fp32"
    assert "bf16" not in P.affordable(s, timing, 28000.0, 28000.0)
    # Nothing took the place of the locked schedule.
    assert read_json(path)["record"]["policy"]["precision"] == "bf16"
    write_json(path, saved)
    assert bench.run() == 0 and bench.started == fits("bf16")


@pytest.mark.parametrize(("name", "value"), [("update_index", 0), ("update_index", True), ("learning_rate", 1e-5),
                                             ("learning_rate", INF)])
def test_copies_of_the_same_wrong_update_do_not_make_it_right(bench: Bench, name: str, value: Any) -> None:
    """Measurement, choice and receipt agree with each other and are signed again: the schedule still stays closed."""
    assert bench.run() == 0 and bench.started == fits("bf16")
    s, measured = bench.study, bench.study.layout.root / "timing.json"
    timing, plan = read_json(measured), copy.deepcopy(bench.plan)
    for e in (plan["evidence"], timing["policies"][1]["evidence"]):
        for r in e["rows"]:
            r[name] = value
    write_json(measured, timing)
    write_json(s.layout.accounting / "schedule_choice.json", plan)
    write_receipt(s, "timing", "hr-schedule", [measured], {"failed": None}, after=["checks"])
    write_receipt(s, "plan", "hr-schedule", [s.layout.accounting / "schedule_choice.json"], plan,
                  after=["timing", "schedule"])
    write_json(s.layout.fit_dir("spotiflow", 0) / "fit.json", {})                           # the first fit has begun
    files = {p: p.read_bytes() for p in s.layout.root.rglob("*.json")}
    bench.started.clear()
    assert bench.run() == J.INFEASIBLE and bench.started == [] and bench.measured == ["fp32", "bf16"]
    why = J.blocker(s)
    assert "the chosen schedule cannot be used: bf16 is not available" in why
    assert all(f"{k}: {name} {value!r} instead of" in why for k in SYSTEMS)
    assert {p: p.read_bytes() for p in s.layout.root.rglob("*.json")} == files


def altered(s: HRStudy, how: str) -> None:
    """Damage the record of a chosen schedule, or one of the files it was made from."""
    receipt_, choice = s.layout.stages / "plan.json", s.layout.accounting / "schedule_choice.json"
    saved, text, measured = read_json(receipt_), choice.read_text(), s.layout.root / "timing.json"
    plan = copy.deepcopy(saved["record"])
    if how == "passes of the record":
        write_json(receipt_, saved | {"record": plan | {"passes": plan["passes"] - 1}})
    elif how == "precision of the record":
        write_json(receipt_, saved | {"record": plan | {"policy": plan["policy"] | {
            "precision": "fp32" if plan["policy"]["precision"] == "bf16" else "fp16"}}})
    elif how == "digit of the file":
        old = f'"passes": {plan["passes"]},'
        choice.write_text(text.replace(old, old.replace(str(plan["passes"]), str(plan["passes"] - 1))))
        assert choice.stat().st_size == len(text) and choice.read_text() != text
    elif how == "broken file":
        choice.write_text("x" * len(text))
    elif how == "missing file":
        choice.unlink()
    elif how == "missing measurement":
        measured.unlink()
    else:                                      # record and file agree with each other, but not with the measurement
        if how == "another valid comparison":
            plan["evidence"]["rows"][0]["cosine"] = 0.9999
        else:
            plan["cost"]["update"]["spotiflow"] /= 2
        write_json(choice, plan)
        write_receipt(s, "plan", "hr-schedule", [choice], plan, after=["timing", "schedule"])


@pytest.mark.parametrize(("precision", "how", "match"), [
    *((p, how, match) for p in ("bf16", "fp32") for how, match in (
        ("passes of the record", "its record differs from schedule_choice.json"),
        ("precision of the record", "its record differs from|the study does not know this precision"),
        ("digit of the file", "its record differs from schedule_choice.json"),
        ("broken file", "its files cannot be read"), ("other prices", "differ from timing.json"),
        ("missing file", "a fit exists, but the record"), ("missing measurement", "a fit exists, but the record"))),
    ("bf16", "another valid comparison", "differ from timing.json")])
def test_a_damaged_schedule_is_neither_resumed_nor_replaced(bench: Bench, precision: str, how: str, match: str) -> None:
    if precision == "fp32":
        bench.costs["fp32"] = FAST
    assert bench.run() == 0 and bench.started == fits(precision) and J.blocker(bench.study) is None
    s, measured = bench.study, list(bench.measured)
    write_json(s.layout.fit_dir("spotiflow", 0) / "fit.json", {})                           # the first fit has begun
    altered(s, how)
    files = {p: p.read_bytes() for d in (s.layout.stages, s.layout.accounting) for p in d.glob("*.json")}
    bench.started.clear()
    assert bench.run() == J.INFEASIBLE and bench.started == [] and bench.measured == measured
    assert re.search(match, J.blocker(s)), J.blocker(s)
    assert {p: p.read_bytes() for d in (s.layout.stages, s.layout.accounting) for p in d.glob("*.json")} == files


# ------------------------------------------------------------------------------------ the comparison itself, tiny nets


def test_the_real_comparison_uses_one_state_and_one_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    data, policy, modes, arm = tiny_data(s, 32), T.Policy("fp32", 2, 2, save_memory=True), [], T.Arm
    states = {k: M.snapshot(M.time_updates(s, k, data, policy, "cpu")[0]) for k in SYSTEMS}

    class Watched(arm):
        def __init__(self, *a: Any) -> None:
            super().__init__(*a)
            modes.append((self.system, self.policy.precision, getattr(getattr(self.model, "backbone", None),
                                                                      "save_memory", None)))

    monkeypatch.setattr(T, "Arm", Watched)
    e = M.precision_evidence(s, data, states, policy, "cpu", lambda what: None)
    assert modes == [(k, p, None if k == "spotiflow" else True) for k in SYSTEMS for p in ("fp32", "bf16")]
    assert [r["system"] for r in e["rows"]] == list(SYSTEMS) and e["batch"] == 2
    # The systems start from the recorded states, and no comparison changes them for the next one.
    assert {k: M.state_sha256(v) for k, v in states.items()} == e["states"]
    # No limit on the gradients: rounding alone changes those of a small network after two updates this much.
    assert all(math.isfinite(r[k]) for r in e["rows"] for k in GOOD) and all(0 < r["output"] < 0.05 for r in e["rows"])
    # Known answer: the same arithmetic twice, from the same weights, optimizer and frames, differs by nothing.
    with monkeypatch.context() as patch:
        patch.setattr(arm, "forward", lambda self, batch, *_: self.model(batch["img"], batch["angle"]))
        for r in M.precision_evidence(s, data, states, policy, "cpu", lambda what: None)["rows"]:
            assert r["passed"] and r["cosine"] == pytest.approx(1, abs=1e-12)
            assert [r[k] for k in ("output", "loss", "gradient", "update")] == [0, 0, 0, 0]
        # What the comparison writes is what the planner reads, also after it was saved.
        same = M.precision_evidence(s, data, states, policy, "cpu", lambda what: None)
        write_json(tmp_path / "evidence.json", same)
        assert P.evidence_problem(s, same, True) is None
        assert P.evidence_problem(s, read_json(tmp_path / "evidence.json"), True) is None
        assert {(r["update_index"], r["learning_rate"]) for r in same["rows"]} == {P.compared_update(s)}
    # Equal states have equal digests, other ones do not.
    again = copy.deepcopy(states["spotiflow"])
    assert M.state_sha256(again) == e["states"]["spotiflow"]
    next(iter(again["optimizer"]["state"].values()))["exp_avg"].flatten()[0] += 1e-6
    assert M.state_sha256(again) != e["states"]["spotiflow"]


def test_a_reference_that_is_not_finite_is_no_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    data, policy = tiny_data(s, 32), T.Policy("fp32", 2, 2)
    state = M.snapshot(T.Arm(s, "spotiflow", 10, "cpu", policy))
    forward = T.Arm.forward

    def spoil(precision: str) -> Callable[..., dict[str, Any]]:
        def run(self: T.Arm, *a: Any) -> dict[str, Any]:
            out = forward(self, *a)
            if self.policy.precision == precision:
                out["flow"] = torch.full_like(out["flow"], NAN)
            return out
        return run

    monkeypatch.setattr(T.Arm, "forward", spoil("bf16"))
    row = M.compare_precisions(s, "spotiflow", data, state, policy, "cpu")
    assert not row["passed"] and "flow (2, 3, 32, 32)" in row["nonfinite"][0] and "cosine" not in row
    monkeypatch.setattr(T.Arm, "forward", spoil("fp32"))
    with pytest.raises(M.FailedCheck, match="flow") as err:
        M.compare_precisions(s, "spotiflow", data, state, policy, "cpu")
    assert err.value.precision == "fp32"


def test_a_loaded_snapshot_stays_as_it_is(tmp_path: Path) -> None:
    """PyTorch would hand the optimizer the tensors of the snapshot itself, on a GPU still the count of the steps."""
    s, updates = tiny_study(tmp_path), []
    first = T.Arm(s, "spotiflow", 10, "cpu", T.Policy("fp32", 2, 2))
    first.step([small_batch(2, 32)], 0)
    state = M.snapshot(first)
    digest = M.state_sha256(state)
    for _ in range(2):
        arm = T.Arm(s, "spotiflow", 10, "cpu", T.Policy("fp32", 2, 2))
        M.restore(arm, state)
        arm.step([small_batch(2, 32, seed=1)], 1)
        updates.append(next(iter(arm.model.parameters())).detach().clone())
    assert M.state_sha256(state) == digest and torch.equal(*updates)


# ------------------------------------------------------------------------------------------------ values not finite


class Poison(torch.autograd.Function):
    """The identity whose gradient gets one value that is not finite."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, value: float) -> torch.Tensor:
        ctx.value = value
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad = grad.clone()
        grad.flatten()[-1] = ctx.value
        return grad, None


@pytest.mark.parametrize("value", [NAN, INF, -INF])
@pytest.mark.parametrize("trials", [(1, 2), (2,)])
def test_a_later_gradient_is_not_hidden_by_a_correct_first_one(value: float, trials: tuple[int, ...]) -> None:
    """The case of the review: finite outputs, a correct first gradient, and a second one that is not finite."""
    calls, g = [], torch.Generator().manual_seed(0)

    def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return a * (Poison.apply(b, value) if len(calls) in trials else b)

    inputs = [torch.randn(3, 4, generator=g, dtype=torch.float64) for _ in range(2)]
    row = C.compare("product", run, torch.mul, inputs, "cpu", g, ("a", "b"))
    assert row == {"check": "product", "nonfinite": [f"trial {t}, gradient of b (3, 4): 1 of 12 values not finite" for t
                                                     in trials]}
    assert C.compare("product", torch.mul, torch.mul, inputs, "cpu", g)["backward"] < 1e-6
    spoiled = C.compare("product", torch.mul, lambda a, b: a * Poison.apply(b, value), inputs, "cpu", g)
    assert spoiled["nonfinite"] == ["reference, gradient of input 1 (3, 4): 1 of 12 values not finite"]


def test_the_largest_error_does_not_depend_on_the_order() -> None:
    assert max(0.0, NAN) == 0.0                                                     # why Python's own is not used
    assert math.isnan(C.largest([0.0, NAN])) and math.isnan(C.largest([NAN, 0.0])) and C.largest([0.1, 0.3]) == 0.3


def test_a_reference_of_zeros_is_judged_by_the_plain_difference() -> None:
    s, g = load_study(), torch.Generator().manual_seed(0)
    limits, x = s.cfg["checks"], [torch.randn(4, 5, generator=g, dtype=torch.float64)]
    exact = C.compare("zeros", lambda v: 0 * v, lambda v: 0 * v, x, "cpu", g)
    assert exact == {"check": "zeros", "forward": 0.0, "backward": 0.0, "repeat": 0.0}
    near, far = (C.compare("zeros", lambda v, f=f: f * v, lambda v: 0 * v, x, "cpu", g) for f in (1e-6, 1e-1))
    assert near["forward"] == pytest.approx(1e-6 * float(x[0].abs().max()), rel=1e-4) and near["repeat"] == 0
    assert near["forward"] < limits["forward"] < limits["backward"] < far["backward"] and far["forward"] > 0.1
    # Any other reference is judged relative to its size, as before.
    assert C.distance(torch.tensor([1e-9]), torch.tensor([2e-9])) == pytest.approx(0.5)


def poisoned_scan(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    real = O.scan
    monkeypatch.setattr(O, "scan", lambda *v: real(*v[:6], Poison.apply(v[6], value)))


def poisoned_repeat(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    real, calls = O.deform, []

    def run(v: torch.Tensor, p: torch.Tensor, n: int) -> torch.Tensor:
        if v.shape == (1, 7, 5, 64):                                                  # only the first operator check
            calls.append(1)
            p = Poison.apply(p, value) if len(calls) == 2 else p
        return real(v, p, n)

    monkeypatch.setattr(O, "deform", run)


def poisoned_head(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    real = C.network_row

    def run(s: HRStudy, system: str, device: str, side: int = 128) -> dict[str, Any]:
        build = C.build_model

        def spoil(_: torch.nn.Module, __: Any, out: dict[str, Any]) -> None:
            out["heatmaps"][2] = out["heatmaps"][2].clone()
            out["heatmaps"][2][0, 0, 0, 0] = value

        def built(*a: Any) -> torch.nn.Module:
            model = build(*a)
            if system == "hrformer_s":
                model.register_forward_hook(spoil)
            return model

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(C, "build_model", built)
            return real(s, system, device, side)

    monkeypatch.setattr(C, "network_row", run)


@pytest.mark.parametrize("value", [NAN, INF])
@pytest.mark.parametrize(("spoil", "match"), [
    (poisoned_scan, "selective scan 1x7x5, 64 channels: trial 1, gradient of bias (256,)"),
    (poisoned_repeat, "DCNv4 1x7x5, 64 channels: trial 2, gradient of offsets and weights (1, 7, 5, 56)"),
    (poisoned_head, "network hrformer_s: device, heatmap 2 (2, 1, 8, 8)")])
def test_a_value_that_is_not_finite_stops_the_job_before_any_fit(
        bench: Bench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spoil: Callable[..., None], match: str,
        value: float) -> None:
    """The real checks on small networks: everything else is finite and correct."""
    tiny, checks = tiny_study(tmp_path / "tiny"), []
    spoil(monkeypatch, value)

    def run(s: HRStudy, device: str, small: bool) -> dict[str, Any]:
        checks.append(C.run_checks(tiny, device, small=True))
        return checks[-1]

    monkeypatch.setattr(J, "run_checks", run)
    assert bench.run() == J.INFEASIBLE and bench.run() == J.INFEASIBLE                  # and is not checked again
    assert bench.started == [] and bench.measured == [] and len(checks) == 1 and not checks[0]["passed"]
    assert any(match in x for x in checks[0]["failed"]), checks[0]["failed"]
    assert match in J.blocker(bench.study)
    if spoil is not poisoned_scan:                                       # the scans of all blocks are poisoned there
        assert len(checks[0]["failed"]) == (2 if spoil is poisoned_head else 1)


def test_the_checks_pass_without_a_disturbance(tmp_path: Path) -> None:
    found = C.run_checks(tiny_study(tmp_path), "cpu", small=True)
    assert found["passed"] and found["failed"] == [] and not any("nonfinite" in r for r in found["rows"])
    assert [r["check"] for r in found["rows"][-3:]] == [f"learning {k}" for k in SYSTEMS]


def test_offsets_weights_and_scans_must_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    first = C.learning_row(s, "hrvmamba_s", "cpu", 32, updates=1)["unmoved"]
    # Zero weights hide the offsets and the scan in the first update: expected, and gone a few updates later.
    assert first and not any("modulation" in x for x in first) and any("offsets" in x for x in first)
    assert C.learning_row(s, "hrvmamba_s", "cpu", 32)["unmoved"] == []
    real = O.deform
    monkeypatch.setattr(O, "deform", lambda v, p, n: real(v, torch.cat([p[..., :1].detach(), p[..., 1:]], -1), n))
    assert C.learning_row(s, "hrvmamba_s", "cpu", 32)["unmoved"] == []             # one offset of many is no part
    monkeypatch.setattr(O, "deform", lambda v, p, n: real(v, p.detach(), n))
    still = C.learning_row(s, "hrvmamba_s", "cpu", 32)["unmoved"]
    assert any(x.endswith(": offsets") for x in still) and any(x.endswith(": modulation weights") for x in still)


@pytest.mark.parametrize("value", [NAN, INF])
def test_a_throwaway_update_looks_at_its_gradients_first(tmp_path: Path, value: float) -> None:
    s = tiny_study(tmp_path)
    arm = T.Arm(s, "hrvmamba_s", 10, "cpu", T.Policy("fp32", 2, 2))
    arm.every = 250                             # as in the study: the logged norms do not see this update
    name, p = [(n, p) for n, p in arm.model.named_parameters() if n.startswith("backbone")][-1]
    before = {k: v.clone() for k, v in arm.model.named_parameters()}
    handle = p.register_hook(lambda g: g.index_fill(0, torch.tensor([0]), value))
    with pytest.raises(M.FailedCheck, match=f"throwaway update, hrvmamba_s: not finite at update 1: gradient of {name}"
                       ) as err:
        M.probe_step(arm, [small_batch(2, 32)], 1)
    assert err.value.precision == "fp32" and not arm.optimizer.state
    assert all(torch.equal(v, before[k]) for k, v in arm.model.named_parameters())
    handle.remove()
    assert math.isfinite(M.probe_step(arm, [small_batch(2, 32)], 1)["loss"]) and arm.optimizer.state


def test_a_failed_throwaway_update_in_fp32_ends_the_study(bench: Bench) -> None:
    bench.costs["fp32"] = M.FailedCheck("fp32", "hrvmamba_s, batch 4, throwaway update 2: gradient of x")
    assert bench.run() == J.INFEASIBLE and bench.run() == J.INFEASIBLE
    assert bench.started == [] and bench.measured == ["fp32"] and bench.compared == [] and bench.plan is None
    assert "failed in the throwaway updates: fp32: hrvmamba_s, batch 4" in J.blocker(bench.study)


# ------------------------------------------------------------------------------------------ the balance of the project


def test_one_hour_of_the_project_starts_no_long_fit(bench: Bench) -> None:
    """Seven hours are left in the study and one in the project."""
    s, bench.policies["bf16"] = bench.study, None
    assert bench.run(project=3600.0) == J.INFEASIBLE and bench.started == []
    choice = read_json(s.layout.accounting / "schedule_choice.json")
    assert choice["passes"] is None and choice["ledger"]["project_before"] == 3600.0
    assert 3290 < choice["seconds_left"] <= 3300 and choice["ledger"]["limit"] == CAP
    # Only the project is short, so the study is not closed, and its measurement is used again.
    assert bench.plan is None and J.blocker(s) is None and receipt(s, "timing") is not None
    assert bench.run(project=28800.0) == 0 and bench.started == fits("fp32") and bench.measured == ["fp32"]


def test_a_study_that_is_too_expensive_itself_stays_closed(bench: Bench) -> None:
    bench.costs["fp32"], bench.policies["bf16"] = cost(1.0, 2.0, 3.0), None
    assert bench.run(project=3600.0) == J.INFEASIBLE
    assert bench.plan["passes"] is None and "not even 10 matched passes" in J.blocker(bench.study)


def test_past_charges_and_the_reserve_come_off_once(bench: Bench) -> None:
    now = time.time()
    grant = {"start": now - 600, "deadline": now + 13000, "cap": CAP, "charged_before": 6400.0, "job": "1",
             "token": None}
    left = {p: J.Job(bench.study, "cpu", grant | {"project": p}) for p in (None, 7200.0, 99999.0)}
    # Ledger: 25200 - 6400 charged - 300 never requested - 600 elapsed. The project's balance has no old charges in it.
    assert [left[p].credit() for p in (None, 99999.0)] == pytest.approx([17900, 17900], abs=2)
    assert left[7200.0].credit() == pytest.approx(7200 - 300 - 600, abs=2)
    assert left[7200.0].study_credit() == pytest.approx(17900, abs=2)
    # The wall time stays that of the allocation unless the credit ends first.
    assert left[None].wall() == pytest.approx(13180, abs=2) and left[7200.0].wall() == pytest.approx(6300, abs=2)


def test_the_pace_check_knows_the_project(bench: Bench) -> None:
    s = bench.study
    assert bench.run(project=28800.0) == 0
    now = time.time()
    grant = {"start": now, "deadline": now + 14000, "cap": CAP, "charged_before": 0.0, "job": "1", "token": None}
    rich, poor = (J.Job(s, "cpu", grant | {"project": p}) for p in (28800.0, 3600.0))
    for job in (rich, poor):
        job.plan = bench.plan
    left = bench.plan["updates_per_system"]
    assert rich.guard("spotiflow-s0", left, 0.1) is None
    assert poor.guard("spotiflow-s0", left, 0.1) == "the remaining work no longer fits the GPU balance"
    bench.started.clear()
    assert bench.run(project=3600.0) == J.INFEASIBLE and bench.started == []        # a locked schedule, resumed
