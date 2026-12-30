"""The plan that Round B derives from Round A, and its launcher with stand-ins for the Slurm commands."""

from __future__ import annotations

import ast
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from roundb_helpers import tiny_roundb
from test_round6_launcher import Slurm

from bragg_spotiflow.config import PROJECT_ROOT, sha256_file, write_json
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.launch import Refused
from bragg_spotiflow.roundb import budget as B
from bragg_spotiflow.roundb import launch as L
from bragg_spotiflow.roundb import parents as PA
from bragg_spotiflow.roundb import work as W
from bragg_spotiflow.roundb.evaluate import COMPARISONS, REFERENCE, conclusion, diffusion_gate, role_of
from bragg_spotiflow.roundb.settings import (
    DEFAULT,
    RoundB,
    check_decisions,
    load_roundb,
    plan_sha256,
    receipt,
    write_receipt,
)

MIXED = PROJECT_ROOT / "configs" / "roundb_mixed.yaml"
HERE = {"GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "USER": "tester"}
ENVIRONMENT = HERE | {"GPU_QOS": "shared", "CPU_QOS": "regular"}                       # the unattended chain
ROUTES = {"candidate formation": ("supported", "weak"), "candidate ranking": ("supported", "weak"),
          "bright errors": ("unsupported", "bright"), "set detector": ("unresolved", "weak"),
          "subpixel refinement": ("supported", "localization")}
COUNTS = {"updates_per_pass": 1002, "train": 48150, "primary": 8325, "additional": 22125, "training": 288}


def round_a(b: RoundB, next_route: str | None = "candidate formation", kept: str = "Mixed") -> None:
    """A finished Round A as far as the plan reads it: two fits of Mixed, the verified package and the routes."""
    a = b.a
    for seed in b.seeds:
        folder = a.layout.fit_dir("Mixed", seed)
        folder.mkdir(parents=True, exist_ok=True)
        for j in (2, 4):
            (folder / f"pass-{j}.pt").write_text(f"weights {seed} {j}")
        write_json(folder / "done.json", {"passes": 4, "updates_per_pass": 1002})
        S7.write_receipt(a, f"fit-Mixed-s{seed}", "training", [folder / "pass-4.pt"])
    path = a.layout.root / "branches.json"
    write_json(path, {"reference": {"arm": kept}, "next_comparison": {"route": next_route}, "routes": [
        {"route": k, "status": s, "reason": "test", "primary_benefit": p} for k, (s, p) in ROUTES.items()]})
    S7.write_receipt(a, "branches", "census", [path])
    S7.write_receipt(a, "verified", "census")


def stand_ins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Numbers of the real Round A instead of its files."""
    monkeypatch.setattr(PA, "verify_protocol", lambda a: {"identity_sha256": "protocol"})
    monkeypatch.setattr(PA, "training_counts", lambda b: {"U 1": np.array([100, 400]), "Z 4": np.array([900, 1250])})
    monkeypatch.setattr(W.P7, "counts", lambda a: COUNTS)
    monkeypatch.setattr(W, "head_frames", lambda b: 7000)


@pytest.fixture
def b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RoundB:
    """Round B settings on a finished stand-in for Round A whose frames hold 100 to 1,250 sites."""
    b = tiny_roundb(tmp_path)
    stand_ins(monkeypatch)
    round_a(b)
    return b


@pytest.fixture
def mixed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RoundB:
    """``configs/roundb_mixed.yaml`` on a Round A that kept Original and supports nothing but the bright route."""
    b = tiny_roundb(tmp_path, MIXED)
    stand_ins(monkeypatch)
    with monkeypatch.context() as patch:
        for k, (_, p) in list(ROUTES.items()):
            patch.setitem(ROUTES, k, ("supported" if k == "bright errors" else "unsupported", p))
        round_a(b, "bright errors", "Original")
    for name in ("diagnostics", "diagnostics-shared", "primary"):
        S7.write_receipt(b.a, name, "census")
    loss = dict(zip(ROUTES, (0.3, 0.2, 0.0, 0.0, 0.01), strict=True))
    monkeypatch.setattr(PA.R7, "tables", lambda a, arm: {"arm": arm})
    monkeypatch.setattr(PA.R7, "routes", lambda a, t: [
        {"route": k, "status": s, "reason": f"tables of {t['arm']}", "primary_benefit": p,
         "stage": "", "comparison": "", "recoverable": [loss[k], loss[k]]} for k, (s, p) in ROUTES.items()])
    return b


@pytest.fixture
def slurm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Slurm:
    fake = Slurm(tmp_path / "slurm")
    monkeypatch.setenv("PATH", f"{fake.bin}:{os.environ['PATH']}")
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    return fake


def run(b: RoundB, stages: list[str], mode: str = "all", **more: Any) -> list[str]:
    return L.launch(b, mode, stages, environment=ENVIRONMENT, **more)


# ---------------------------------------------------------------------------------------------------- number of queries


def test_the_query_count_covers_every_group_and_keeps_spare_slots() -> None:
    counts = {"easy": np.array([10, 10]), "dense": np.array([100, 300])}
    # 250 slots, 50 of them spare: 100 + 200 of 400 sites fit in the dense group, although all easy ones do.
    out = PA.choose_queries(counts, [350, 250], 0.99, 50)
    assert out["value"] == 350 and [r["queries"] for r in out["options"]] == [250, 350]
    assert out["options"][0]["worst_ceiling"] == pytest.approx(300 / 400)
    assert out["options"][0]["worst_overflow"] == pytest.approx(0.5)
    assert PA.choose_queries(counts, [250], 0.99, 50)["value"] is None


def test_a_configured_query_count_is_used_but_judged(b: RoundB) -> None:
    assert PA.query_count(b)["value"] == 1300 and PA.query_count(b)["source"] == "capacity rule"
    b.cfg["set"]["queries"] = 900
    fixed = PA.query_count(b)
    assert (fixed["value"], fixed["meets_rule"], fixed["rule_would_choose"]) == (900, False, 1300)


# ----------------------------------------------------------------------------------------------------------------- plan


def test_the_plan_follows_round_a_and_needs_an_approval_against_it(b: RoundB) -> None:
    assert PA.suggested(b) == ["context"]
    plan = PA.resolve(b, ["context", "ranking"])
    assert plan["reference"]["arm"] == "Mixed" and plan["queries"]["value"] == 1300
    assert plan["identity"]["checkpoints"]["Mixed-s1"]["pass-2.pt"] == sha256_file(
        b.a.layout.fit_dir("Mixed", 1) / "pass-2.pt")
    for stage in ("bright", "set", "diffusion"):
        with pytest.raises(PA.NotReady, match="does not support"):
            PA.resolve(b, [stage])
    more = PA.resolve(b, ["set"], "PI, 2026-12-30: test")
    assert more["requested"]["set"]["approval"].startswith("PI") and set(more["requested"]) == {
        "context", "ranking", "set"}
    assert PA.load_plan(b) == more and more["identity_sha256"] == plan["identity_sha256"]


def test_the_exploratory_reference_uses_the_routes_of_its_own_losses(mixed: RoundB) -> None:
    before = (mixed.a.layout.root / "branches.json").read_bytes()
    assert PA.suggested(mixed) == ["context"]                                  # Round A itself recommends `bright`
    plan = PA.resolve(mixed, ["context", "refine"])
    head = plan["reference"]
    assert (head["arm"], head["round_a"]["arm"]) == ("Mixed", "Original")
    assert head["chosen_by"].startswith("PI, 2026-12-29") and "exploratory" in head["rationale"]
    assert set(plan["identity"]["checkpoints"]) == {"Mixed-s0", "Mixed-s1"}
    assert plan["requested"]["context"]["reason"] == "tables of Mixed"
    assert plan["configuration"]["experiment_id"] == "sf-bragg-roundb-mixed"
    with pytest.raises(PA.NotReady, match="with Mixed as the reference: bright"):
        PA.resolve(mixed, ["bright"])
    assert (mixed.a.layout.root / "branches.json").read_bytes() == before      # the Round A decision stays as it is


def test_without_the_choice_the_reference_is_the_one_of_round_a(mixed: RoundB) -> None:
    mixed.cfg["reference"]["arm"] = None
    known = PA.routing(mixed)
    assert known["reference"]["arm"] == "Original" and known["reference"]["chosen_by"] == "Round A"
    assert PA.suggested(mixed) == ["bright"] and "rationale" not in known["reference"]


def test_the_routes_of_another_arm_need_verified_tables(mixed: RoundB) -> None:
    (mixed.a.layout.stages / "diagnostics-shared.json").unlink()
    with pytest.raises(PA.NotReady, match="diagnostics-shared"):
        PA.suggested(mixed)
    mixed.cfg["reference"]["arm"] = None
    assert PA.suggested(mixed) == ["bright"]


def test_all_modes_name_the_same_reference(mixed: RoundB, slurm: Slurm, capsys: pytest.CaptureFixture[str]) -> None:
    run(mixed, ["auto"], "preflight")
    run(mixed, ["auto"], dry=True)
    assert len(run(mixed, ["auto"])) == 2
    text, state = capsys.readouterr().out, L.status(mixed)
    assert text.count("reference Mixed, chosen by PI, 2026-12-29; Round A decision: Original") == 3
    assert (state["reference"], state["round_a"]["decision"]) == ("Mixed", "Original")
    assert state["suggested_stages"] == ["context"] and PA.load_plan(mixed)["reference"]["arm"] == "Mixed"
    assert all(f"BRAGG_ROUNDB_CONFIG={MIXED}" in x for x in slurm.sent())       # the jobs read the same file


def test_another_reference_needs_an_identity_and_a_reason_and_brings_no_new_budget(tmp_path: Path) -> None:
    plain, chosen = load_roundb(), load_roundb(MIXED)
    assert plain.cfg["reference"]["arm"] is None and chosen.cfg["reference"]["arm"] == "Mixed"
    assert plain.root != chosen.root and plain.s.layout.budget == chosen.s.layout.budget
    changed = {k for k in plain.cfg | chosen.cfg if plain.cfg.get(k) != chosen.cfg.get(k)}
    assert changed == {"experiment_id", "reference"}
    assert chosen.cfg["reference"]["seeds"] == plain.cfg["reference"]["seeds"]
    path, own = tmp_path / "own.yaml", {"base": "configs/roundb.yaml", "reference": {"arm": "Mixed", "rationale": "x"}}
    for change, message in (({}, "experiment_id of its own"), ({"experiment_id": "sf-bragg-roundb"}, "of its own"),
                            ({"experiment_id": "other", "reference": {"arm": "Mixed"}}, "a rationale")):
        path.write_text(yaml.safe_dump(own | change))
        with pytest.raises(ValueError, match=message):
            load_roundb(path)
    cfg = plain.cfg | {"reference": plain.cfg["reference"] | {"arm": "Mixed", "rationale": "x"}}
    with pytest.raises(ValueError, match="needs its own experiment_id"):
        check_decisions(cfg)


@pytest.mark.parametrize(("block", "key", "value", "message"), [
    ("set", "encoder_start", "random", "trained reference encoder"),
    ("ranking", "arms", ["R1", "R2", "R3"], "R2 is rejected"), ("ranking", "arms", ["R2"], "R2 is rejected")])
def test_a_configuration_against_the_decisions_is_refused(tmp_path: Path, block: str, key: str, value: Any,
                                                          message: str) -> None:
    cfg = yaml.safe_load(DEFAULT.read_text())
    check_decisions(cfg)
    cfg[block][key] = value
    path = tmp_path / "other.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=message):
        load_roundb(path)


def test_only_the_evaluation_may_fit_a_lattice() -> None:
    """Models, inputs, targets, losses, training, inference and the choice of stages never import a lattice module."""
    users = set()
    for path in sorted((PROJECT_ROOT / "src" / "bragg_spotiflow" / "roundb").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [node.module or "", *(f"{node.module}.{a.name}" for a in node.names)] \
                if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] \
                if isinstance(node, ast.Import) else []
            if any(n.endswith(".lattice") for n in names):
                users.add(path.name)
    assert users == {"evaluate.py"}


def test_a_dry_plan_writes_nothing(b: RoundB) -> None:
    PA.resolve(b, ["context"], save=False)
    assert not (b.root / "plan.json").exists()


def test_the_plan_refuses_an_unfinished_or_changed_round_a(b: RoundB) -> None:
    PA.resolve(b, ["context"])
    write_receipt(b, "done-something", "context")
    fit = b.s.layout.fit_dir("conv", 0)
    fit.mkdir(parents=True)
    (fit / "fit.json").write_text("{}")
    checkpoint = b.a.layout.fit_dir("Mixed", 0) / "pass-2.pt"
    checkpoint.write_text("other weights")
    with pytest.raises(PA.NotReady, match="another plan"):                 # fits exist that used the old weights
        PA.resolve(b, ["context"])
    (b.a.layout.fit_dir("Mixed", 0) / "pass-4.pt").write_text("weights 9 9")
    with pytest.raises(PA.NotReady, match="Mixed-s0 is missing"):
        PA.resolve(b, ["context"])
    (b.a.layout.stages / "verified.json").unlink()
    with pytest.raises(PA.NotReady, match="not finished"):
        PA.resolve(b, ["context"])


def test_receipts_belong_to_one_plan(b: RoundB) -> None:
    PA.resolve(b, ["context"])
    write_receipt(b, "fit-conv-s0", "context")
    assert receipt(b, "fit-conv-s0") is not None
    write_json(b.root / "plan.json", {"identity_sha256": "another"})
    assert plan_sha256(b) == "another" and receipt(b, "fit-conv-s0") is None


def test_a_repeated_unit_makes_everything_after_it_stale(b: RoundB) -> None:
    PA.resolve(b, ["context"])
    path = b.root / "weights.txt"
    path.write_text("one")
    write_receipt(b, "fit-conv-s0", "context", [path])
    write_receipt(b, "proposals-conv-s0", "inference", after=["fit-conv-s0"])
    write_receipt(b, "scored-conv-s0", "evaluation", after=["proposals-conv-s0"])
    assert receipt(b, "scored-conv-s0") is not None
    write_receipt(b, "fit-conv-s0", "context", [path])                    # repeated with the same result: still valid
    assert receipt(b, "scored-conv-s0") is not None
    path.write_text("two")
    write_receipt(b, "fit-conv-s0", "context", [path])
    assert receipt(b, "fit-conv-s0") is not None
    assert receipt(b, "proposals-conv-s0") is None and receipt(b, "scored-conv-s0") is None
    write_receipt(b, "alone", "evaluation", after=["never-written"])
    assert receipt(b, "alone") is None


@pytest.mark.parametrize(("low", "uncovered", "loose", "opened"), [
    (-0.02, [0.05, 0.04], [0.0, 0.0], True), (-0.02, [0.0, 0.05], [0.04, 0.03], True),
    (-0.02, [0.05, 0.02], [0.05, 0.02], False), (-0.031, [0.05, 0.04], [0.05, 0.05], False)])
def test_denoising_needs_a_competitive_set_detector_with_a_residual_problem(
        b: RoundB, low: float, uncovered: list[float], loose: list[float], opened: bool) -> None:
    plan = PA.resolve(b, ["set", "diffusion"], "PI: yes, run it")
    assert plan["requested"]["diffusion"]["approval"]                      # permission alone opens nothing
    assert "have not been evaluated" in W.closed_stages(b, plan, ["diffusion"])[0]
    path = b.root / "decisions" / "set.json"
    write_json(path, {"comparisons": [{"new": "D1", "compared_with": "reference", "effect": {"low": low}}],
                      "residual": {"D1": {"uncovered": uncovered, "lost_within_1px": loose}}})
    write_receipt(b, "evaluated-set", "evaluation", [path])
    assert diffusion_gate(b, plan)["open"] is opened
    assert (W.closed_stages(b, plan, ["diffusion"]) == []) is opened
    path.write_text("{}")                                                  # changed after it was verified
    assert "something behind the evaluation changed" in W.closed_stages(b, plan, ["diffusion"])[0]


def test_an_approval_opens_denoising_neither_in_the_launcher_nor_in_the_job(b: RoundB, slurm: Slurm) -> None:
    approval, start = "PI, 2026-12-29: run D2 and D3", time.time()
    grant = {"start": start, "deadline": start + 1e6, "cap": 14400, "charged_before": 0.0, "job": "test", "token": None}
    path = b.root / "decisions" / "set.json"

    def result(low: float) -> None:
        write_json(path, {"comparisons": [{"new": "D1", "compared_with": "reference", "effect": {"low": low}}],
                          "residual": {"D1": {"uncovered": [0.05, 0.05], "lost_within_1px": [0.0, 0.0]}}})
        write_receipt(b, "evaluated-set", "evaluation", [path], after=["draws-D1-s0"])

    def refused() -> None:
        with pytest.raises(Refused, match="diffusion is closed"):
            run(b, ["diffusion"], approval=approval)
        assert slurm.sent() == [] and W.run_gpu(b, "cpu", grant, ["diffusion"]) == 76

    PA.resolve(b, ["diffusion"], approval)
    refused()                                                                                       # no D1 result
    write_receipt(b, "draws-D1-s0", "evaluation")
    result(-0.05)
    refused()                                                                                       # not competitive
    result(-0.01)
    assert W.closed_stages(b, PA.load_plan(b), ["diffusion"]) == []
    later = b.root / "draws.txt"
    later.write_text("other draws")
    write_receipt(b, "draws-D1-s0", "evaluation", [later])
    refused()                                                                                       # stale
    result(-0.01)
    assert len(run(b, ["diffusion"], approval=approval)) == 2


def test_set_detectors_need_missing_candidates_also_with_an_approval(b: RoundB, monkeypatch: pytest.MonkeyPatch
                                                                     ) -> None:
    assert W.closed_stages(b, PA.resolve(b, ["set"], "PI: yes"), ["set"]) == []                     # unresolved route
    monkeypatch.setitem(ROUTES, "set detector", ("unsupported", "weak"))
    round_a(b)
    assert "set is closed" in W.closed_stages(b, PA.resolve(b, ["set"], "PI: yes"), ["set"])[0]


# ----------------------------------------------------------------------------------- saved results in status and report


def save_stage(b: RoundB, stage: str, against_reference: str) -> None:
    """A finished evaluation: the candidate beats every control, and ``against_reference`` is the last word on Mixed."""
    rows = [{"new": n, "compared_with": c, "role": role_of(stage, n, c), "endpoint": "weak@50",
             "effect": {"delta": 0.05, "low": 0.04, "high": 0.06}, "distinct_coverage": {"delta": 0.02},
             "recommendation": {"action": against_reference if c == REFERENCE else "adopt", "reason": f"why {n} {c}"}}
            for n, c in COMPARISONS[stage]]
    path, draws = b.root / "decisions" / f"{stage}.json", b.root / f"draws-{stage}.txt"
    write_json(path, {
        "reference": {"arm": "Mixed"}, "route": {"status": "supported"}, "comparisons": rows,
        "conclusion": conclusion(stage, rows),
        "operating_points": [{"arm": "new", "scope": "ZF", "weak@50": [0.1, 0.1]}],
        "recall_targets": {"values": {"U": 0.5}, "source": "test", "not_reached": []},
        "axes_on_F": [{"arm": "new", "seed": 0, "false_positives": 0.1, "a8_sites": 0.1}],
        "residual": {"D1": {"uncovered": [0.05, 0.05], "lost_within_1px": [0.0, 0.0]}}})
    draws.write_text("first draws")
    write_receipt(b, f"draws-{stage}", "evaluation", [draws])
    write_receipt(b, f"evaluated-{stage}", "evaluation", [path], after=[f"draws-{stage}"])


def repeat_upstream(b: RoundB, stage: str) -> None:
    """The unit before the evaluation is done again, with another result."""
    (b.root / f"draws-{stage}.txt").write_text("other draws")
    write_receipt(b, f"draws-{stage}", "evaluation", [b.root / f"draws-{stage}.txt"])


def shown(b: RoundB) -> tuple[dict[str, Any], str]:
    """Decisions of the status command, which must change no file, and the combined report."""
    before = {p: p.read_bytes() for p in b.root.parent.rglob("*") if p.is_file() and "slurm" not in p.parts}
    decisions = L.status(b)["decisions"]
    assert before == {p: p.read_bytes() for p in b.root.parent.rglob("*") if p.is_file() and "slurm" not in p.parts}
    W.run_post(b, [], 1)                                                   # evaluates nothing, assembles the report
    return decisions, (b.root / "report.md").read_text()


@pytest.mark.parametrize(("against_reference", "replaced", "answer", "reason"), [
    ("keep the reference", False, "no", "attention against reference: keep reference"),
    ("adopt", True, "yes", "attention is better than conv and than reference")])
def test_status_and_report_separate_the_primary_comparison_from_the_conclusion(
        mixed: RoundB, slurm: Slurm, against_reference: str, replaced: bool, answer: str, reason: str) -> None:
    PA.resolve(mixed, ["context"])
    save_stage(mixed, "context", against_reference)
    decisions, text = shown(mixed)
    assert decisions == {"context": {
        "state": "current",
        "primary_comparison": {"comparison": "attention against conv", "recommendation": "adopt",
                               "reason": "why attention conv"},
        "stage_conclusion": {"candidate": "attention", "effective_baseline": "Mixed", "replace_reference": replaced,
                             "reason": reason}}}
    assert "Primary comparison, attention against conv: adopt (why attention conv)." in text
    assert (f"Stage conclusion, attention against the effective baseline Mixed: replace the reference: {answer} "
            f"({reason}).") in text


def test_a_result_without_a_receipt_is_pending(mixed: RoundB, slurm: Slurm) -> None:
    PA.resolve(mixed, ["context"])
    decisions, text = shown(mixed)
    assert decisions == {"context": {"state": "pending"}} and "Pending: no finished evaluation" in text
    save_stage(mixed, "context", "adopt")
    (mixed.s.layout.stages / "evaluated-context.json").unlink()             # the job stopped before its receipt
    decisions, text = shown(mixed)
    assert decisions == {"context": {"state": "pending"}} and "adopt" not in text


def test_a_result_behind_which_something_changed_is_stale_in_status_and_report(mixed: RoundB, slurm: Slurm) -> None:
    PA.resolve(mixed, ["context", "ranking"])
    save_stage(mixed, "context", "adopt")
    save_stage(mixed, "ranking", "adopt")
    repeat_upstream(mixed, "context")
    decisions, text = shown(mixed)
    assert decisions["context"] == {"state": "stale"} and decisions["ranking"]["state"] == "current"
    assert "## context\n\nStale: " in text and "attention" not in text       # nothing of the old result is left
    assert "Primary comparison, R3 against R1: adopt" in text
    assert "attention" in (mixed.root / "decisions" / "context.json").read_text()                # the file still exists


def test_no_result_is_current_without_a_valid_plan(mixed: RoundB, slurm: Slurm) -> None:
    PA.resolve(mixed, ["context"])
    save_stage(mixed, "context", "adopt")
    path = mixed.root / "plan.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"queries": {"value": 1}}))        # the same identity
    assert receipt(mixed, "evaluated-context", hashes=True) is not None
    state = L.status(mixed)
    assert "missing or stale" in state["plan"] and state["decisions"] == {"context": {"state": "stale"}}
    with pytest.raises(PA.NotReady):
        W.run_post(mixed, [], 1)


def test_the_report_shows_an_eligibility_only_with_a_current_set_evaluation(mixed: RoundB, slurm: Slurm) -> None:
    plan = PA.resolve(mixed, ["set"], "PI: yes")
    old = mixed.root / "decisions" / "diffusion_gate.json"
    write_json(old, {"open": True, "reason": "an old result"})
    decisions, text = shown(mixed)
    assert decisions == {"set": {"state": "pending"}} and "Denoising arms" not in text
    save_stage(mixed, "set", "none")
    gate = diffusion_gate(mixed, plan)
    decisions, text = shown(mixed)
    assert decisions["set"]["stage_conclusion"]["replace_reference"] is False
    assert gate["open"] and f"Denoising arms: open ({gate['reason']})." in text and "an old result" not in text
    repeat_upstream(mixed, "set")
    decisions, text = shown(mixed)
    assert decisions == {"set": {"state": "stale"}} and "Denoising arms" not in text and old.is_file()


# ------------------------------------------------------------------------------------------------ forecast and launcher


def test_one_gpu_job_serves_all_stages_and_the_head_part_only_where_needed(b: RoundB, slurm: Slurm) -> None:
    run(b, ["context"], hours=2)
    gpu, post = slurm.sent()
    assert "-A test_g -C gpu&hbm40g -q shared --gpus=1 -c 32" in gpu and "--stages context" in gpu
    assert "--dependency=afterok:1001 --kill-on-invalid-dep=yes" in post and "roundb_cpu.sbatch post" in post
    assert "-C cpu -q regular -c 128 -t 00:30:00" in post
    assert all("--no-requeue" in x and "array" not in x and "sfb7" not in x for x in (gpu, post))
    other = tiny_roundb(b.root.parent / "second")
    round_a(other)
    run(other, ["refine", "context", "ranking"], hours=4)
    prepare, gpu, post = slurm.sent()[2:]
    assert "roundb_cpu.sbatch prepare" in prepare and "--dependency=afterok:1003" in gpu
    assert "-C cpu -q regular -c 64 -t 00:45:00" in prepare
    assert "--stages refine,context,ranking" in gpu and "--dependency=afterok:1004" in post


def test_by_default_the_jobs_run_here_one_after_another(b: RoundB, slurm: Slurm) -> None:
    assert L.launch(b, "all", ["context"], environment=HERE) == ["1001", "1002"]
    gpu, post = slurm.sent()
    assert gpu.startswith("-n1 --immediate=") and "-q shared_interactive --gpus=1 -c 32" in gpu
    assert "-C cpu -q shared_interactive -c 128 -t 00:30:00" in post and "roundb_cpu.sbatch post" in post
    assert not any(x in y for x in ("--dependency", "--no-requeue", "debug") for y in (gpu, post))
    assert len((slurm.root / "tested").read_text().splitlines()) == 2
    with pytest.raises(Refused, match="must both be interactive"):
        L.foreground({"CPU_QOS": "regular"})


def test_a_failed_job_in_the_foreground_stops_the_rest(b: RoundB, slurm: Slurm) -> None:
    slurm.set("fail", "roundb_gpu")
    with pytest.raises(Refused, match="exit code 3"):
        L.launch(b, "all", ["context"], environment=HERE)
    assert len(slurm.sent()) == 1
    assert B.balance(b.s.layout.budget, 14400, B.Scheduler())["reserved"] > 0          # until Slurm accounts for it


def test_the_request_is_the_forecast_and_not_the_ceiling(b: RoundB, slurm: Slurm) -> None:
    PA.resolve(b, ["context"])
    cost, need = W.prices(b), W.forecast(b, ["context"])
    # Four fits of 4,008 updates and four pass ends each, and four passes over the primary panel.
    work = 4 * (4008 * cost["update"]["context"] + 4 * cost["pass"]) + 4 * 8325 * cost["frame"]
    assert need["work"] == pytest.approx(work)
    assert need["with_margin"] == pytest.approx(1.2 * (work + cost["setup"] + cost["finish"]) + 180)
    run(b, ["context"], hours=4)
    h, m, s = map(int, re.search(r"-t (\d+):(\d+):(\d+)", slurm.sent()[0]).groups())
    assert 0 <= 3600 * h + 60 * m + s - need["with_margin"] < 60
    assert B.balance(b.s.layout.budget, 14400, B.Scheduler())["reserved"] == 3600 * h + 60 * m + s


def test_finished_units_and_saved_updates_are_not_paid_twice(b: RoundB) -> None:
    PA.resolve(b, ["context"])
    before = W.forecast(b, ["context"])["work"]
    fits = [u for u in W.units(b, ["context"]) if "updates" in u]
    write_receipt(b, fits[0]["receipt"], "context")
    write_json(b.s.layout.fit_dir(fits[1]["arm"], fits[1]["seed"]) / "resume.json", {"update": 1002})
    assert W.forecast(b, ["context"])["work"] == pytest.approx(before - 1.25 * fits[0]["seconds"])


def test_nothing_is_sent_without_support_balance_or_with_active_jobs(
        b: RoundB, slurm: Slurm, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PA.NotReady, match="does not support"):
        run(b, ["bright"])
    with monkeypatch.context() as patch:
        patch.setitem(ROUTES, "set detector", ("supported", "weak"))
        round_a(b)
        with pytest.raises(Refused, match="diffusion is closed"):         # supported, but D0 and D1 come first
            run(b, ["diffusion"])
    round_a(b)
    with pytest.raises(Refused, match="can be requested"):
        run(b, ["context"], hours=0.5)
    with pytest.raises(B.BudgetError, match="at most at 4"):
        run(b, ["context"], hours=6)
    slurm.set("queue", "77|sfbb-gpu-abcd|RUNNING")
    with pytest.raises(Refused, match="active"):
        run(b, ["context"])
    slurm.set("queue", "64075300|sfb7-gpu-9024db4d|RUNNING")              # Round 7 runs: neither seen nor charged
    slurm.set("down", "")
    assert len(run(b, ["context"])) == 2
    assert not any("64075300" in x for x in slurm.sent())


def test_preflight_and_dry_run_change_nothing(b: RoundB, slurm: Slurm, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(b, ["auto"], "preflight") == [] and run(b, ["auto"], dry=True) == []
    text = capsys.readouterr().out
    assert "Slurm accepts all 2 requests" in text and "stages: context" in text and "dry run: nothing" in text
    assert slurm.sent() == [] and not b.root.exists() and not b.s.layout.budget.exists()


def test_a_failed_attempt_is_charged_and_the_rest_resumes(b: RoundB, slurm: Slurm) -> None:
    run(b, ["context"])
    name = re.search(r"-J (sfbb-gpu-[0-9a-f]{8})", slurm.sent()[0])[1]
    slurm.set("accounts", slurm.finish("1001", name, "FAILED", 3000) + "|0",
              slurm.finish("64075300", "sfb7-gpu-9024db4d", "COMPLETED", 9000) + "|0")
    balance = B.balance(b.s.layout.budget, 14400, B.Scheduler())
    assert (balance["charged"], balance["reserved"]) == (3000, 0)
    assert len(run(b, ["context"])) == 2


def test_names_are_translated_and_round_7_is_hidden() -> None:
    text = "1|sfb7-gpu-a|RUNNING\n2|sfbb-gpu-b|PENDING\n3|other|PENDING"
    assert B.renamed(text) == "2|sfb7-gpu-b|PENDING\n3|other|PENDING"
    for wish in ("nan", "-1", "0", "x"):
        with pytest.raises(B.BudgetError):
            B.cap_seconds(wish, 4.0)


def test_the_runner_needs_the_reservation_of_the_launcher(b: RoundB, slurm: Slurm) -> None:
    run(b, ["context"])
    token = re.search(r"-J sfbb-gpu-([0-9a-f]{8})", slurm.sent()[0])[1]
    slurm.set("queue", f"sfbb-gpu-{token}|2026-12-28T01:00:00|2099-12-28T03:00:00")
    inside = {"SLURM_JOB_ID": "1001", B.TOKEN: token}
    with pytest.raises(B.BudgetError, match=r"launch_roundb\.sh"):
        B.authorize_runner(b.s.layout.budget, 14400, B.Scheduler(), {"SLURM_JOB_ID": "1001"}, 180)
    with pytest.raises(B.BudgetError, match="no budget reservation"):
        B.authorize_runner(b.s.layout.budget, 14400, B.Scheduler(), inside | {B.TOKEN: "ffffffff"}, 180)


def test_job_scripts_use_this_checkout() -> None:
    for name in ("launch_roundb.sh", "roundb_gpu.sbatch", "roundb_cpu.sbatch"):
        text = (PROJECT_ROOT / "slurm" / name).read_text()
        assert 'PYTHONPATH="$PROJECT_DIR/src"' in text and "unset PYTHONPATH" not in text and "scancel" not in text


def test_only_stages_with_missing_fits_are_timed(b: RoundB, monkeypatch: pytest.MonkeyPatch) -> None:
    PA.resolve(b, ["context", "ranking"])
    grant = {"start": 0.0, "deadline": 1e12, "cap": 14400, "charged_before": 0.0, "job": "test", "token": None}
    timed: list[str] = []
    monkeypatch.setattr(W.Job, "measure_stage", lambda self, stage: timed.append(stage) or {"update_seconds": 0.2})
    W.Job(b, "cpu", grant, ["context", "ranking"]).time_stages()
    assert timed == ["context"] and W.prices(b)["update"]["context"] == 0.2
    (b.root / "timing.json").unlink()
    for u in W.units(b, ["context"]):
        if "updates" in u:                                                 # all fits exist, the proposals do not
            write_receipt(b, u["receipt"], "context")
    W.Job(b, "cpu", grant, ["context"]).time_stages()
    assert timed == ["context"]


def test_a_forecast_beyond_the_balance_stops_the_job_before_any_fit(b: RoundB) -> None:
    PA.resolve(b, ["context"])
    start = time.time()
    grant = {"start": start, "deadline": start + 7200, "cap": 7200, "charged_before": 0.0, "job": "test", "token": None}
    W.Job(b, "cpu", grant, ["context"]).feasible()
    write_json(b.root / "timing.json", {"context": {"update_seconds": 0.5}})           # measured slower than assumed
    with pytest.raises(W.Infeasible, match="no fit was started"):
        W.Job(b, "cpu", grant, ["context"]).feasible()
    assert W.run_gpu(b, "cpu", grant, ["ranking"]) == 76                               # not in the plan
