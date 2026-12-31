"""The launcher of the backbone comparison with stand-ins for the Slurm commands and for NERSC's accounting tool.

Nothing is submitted, and no file of a real study is opened: all output, both GPU records included, lies in the
temporary folder of the test."""

from __future__ import annotations

import ast
import math
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hr_small_helpers import save_check
from test_hr_small_plan import FP32, cost, timing
from test_round6_launcher import Slurm, slurm, walltime  # noqa: F401  (slurm is a fixture)

from bragg_spotiflow.config import PROJECT_ROOT, read_json, write_json
from bragg_spotiflow.hr_small import __main__ as M
from bragg_spotiflow.hr_small import budget as B
from bragg_spotiflow.hr_small import gpu as J
from bragg_spotiflow.hr_small import launch as L
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.settings import CODE, HRStudy, load_study, receipt, write_receipt
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused
from bragg_spotiflow.roundb import budget as BB
from bragg_spotiflow.roundb.launch import call

CAP, ROUND_B = 25200, "sf-bragg-roundb-budget"


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HRStudy:
    """The production configuration on an empty runs root; its protocol is a file that a test writes."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("BRAGG_HR_SMALL_CONFIG", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(L, "verify_protocol", lambda s: read_json(s.layout.root / "protocol.json"))
    return replace(load_study(), package=tmp_path / "package")


@pytest.fixture
def here(tmp_path: Path) -> dict[str, str]:
    """An environment whose accounting tool reports 85.5 free node-hours, that is 342 GPU-hours."""
    return {"GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "USER": "tester",
            "IRIS": iris(tmp_path, 14.5, 100, 14.5)}


def iris(folder: Path, charged: float, allocated: float, own: float, name: str = "iris") -> str:
    path = folder / name
    path.write_text("#!/bin/bash\n[[ \"$*\" == --csv ]] || exit 1\ncat <<EOF\n"
                    "Project,Charged(user),Allocated(user),Charged,Allocated\n"
                    f"test,1,100,1,100\ntest_g,{own},{allocated},{charged},{allocated}\nEOF\n")
    path.chmod(0o755)
    return str(path)


def unattended(env: dict[str, str]) -> dict[str, str]:
    return env | {"GPU_QOS": "shared", "CPU_QOS": "shared"}


def round_b(s: HRStudy, slurm: Slurm, seconds: int = 23800) -> Path:  # noqa: F811
    """The GPU record of the earlier studies with most of its eight hours charged."""
    folder = s.layout.root.parent / ROUND_B
    BB.reserve(folder, "0badcafe", 26000, 28800)
    BB.submitted(folder, "0badcafe", "77")
    slurm.set("accounts", slurm.finish("77", "sfbb-gpu-0badcafe", "COMPLETED", seconds) + "|0")
    return folder


def planned(s: HRStudy, passes: int | None = 18, update: tuple[float, float, float] = (0.1, 0.4, 0.5)
            ) -> dict[str, Any]:
    """The protocol, passed checks and a schedule, as the first GPU session leaves them."""
    write_json(s.layout.root / "protocol.json", {"identity_sha256": "x"})
    write_receipt(s, "checks", "hr-schedule", [], {"passed": True, "failed": []})
    measured, choice = s.layout.root / "timing.json", s.layout.accounting / "schedule_choice.json"
    write_json(measured, timing((FP32, cost(*update))) | {"setup": 140.0})
    write_receipt(s, "timing", "hr-schedule", [measured], {"failed": None}, after=["checks"])
    plan = P.choose(s, read_json(measured), 24600, 13000)
    assert plan["passes"] == passes
    write_json(choice, plan)
    write_receipt(s, "plan", "hr-schedule", [choice], plan, after=["timing"])
    return plan


def contents(s: HRStudy) -> dict[str, bytes]:
    root = s.layout.root.parent
    return {str(p): p.read_bytes() if p.is_file() else b"" for p in sorted(root.rglob("*"))} if root.exists() else {}


# ------------------------------------------------------------------------------------------------------------ requests


def test_the_command_runs_three_jobs_here_one_after_another(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                            capsys: pytest.CaptureFixture[str]) -> None:
    round_b(s, slurm)
    assert L.launch(s, environment=here) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    for cpu, step in ((prepare, "prepare"), (post, "post")):
        assert "-A test -C cpu -q shared_interactive -n 1 -c 128 -t 01:00:00" in cpu
        assert cpu.endswith(f"slurm/hr_small_cpu.sbatch {step}")
    assert "-A test_g -C gpu&hbm40g -q shared_interactive --gpus=1 -c 32 -t 04:00:00" in gpu
    assert f"--signal=USR1@{J.WARNING}" in gpu and gpu.endswith(
        "hr_small_gpu.sbatch --gpu-hours 7.000000 --project-seconds 1231200")
    assert re.search(r"-J sfhr-gpu-[0-9a-f]{8} ", gpu) and "-J sfhr-prepare" in prepare and "-J sfhr-post" in post
    for x in (prepare, gpu, post):
        assert f"BRAGG_HR_SMALL_CONFIG={s.config_path}" in x and x.startswith("-n1 --immediate=")
        assert "--dependency" not in x and "--array" not in x and "debug" not in x.split(" -o ")[0]
    text = capsys.readouterr().out
    assert "342.0 GPU-h left" in text and "the time for training is unknown until this job has measured it" in text


def test_an_unattended_chain_asks_for_the_whole_ceiling_in_one_job(s: HRStudy, slurm: Slurm, here: dict[str, str]  # noqa: F811
                                                                   ) -> None:
    assert L.launch(s, environment=unattended(here)) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    assert "-q shared --gpus=1" in gpu and "--signal" not in gpu and "-q shared -n 1" in prepare
    assert "--dependency=afterok:1001 --kill-on-invalid-dep=yes" in gpu and "--dependency=afterok:1002" in post
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    # The reservation stays below the seven hours, less the part of a job that Slurm may charge beyond its limit.
    assert walltime(gpu) == 24900 and balance["charged"] + balance["reserved"] <= CAP
    assert all("--no-requeue" in x for x in (prepare, gpu, post))


@pytest.mark.parametrize(("hours", "charged", "expected"), [
    (None, 14.5, 14400), (3, 14.5, 10500), (7, 14.5, 14400), (None, 99.5, 6900), (None, 98.875, 14400)])
def test_the_lowest_limit_applies(s: HRStudy, slurm: Slurm, here: dict[str, str], tmp_path: Path,  # noqa: F811
                                  hours: float | None, charged: float, expected: int) -> None:
    """Study ceiling, a lower limit of the user, the balance of the project (in node-hours) and 4 h per session.

    The part that Slurm may charge beyond the limit of a job, 300 s, comes off the smaller balance, and only once.
    """
    env = here | {"IRIS": iris(tmp_path, charged, 100, 1)}
    L.launch(s, environment=env, hours=hours)
    assert walltime(slurm.sent()[1]) == expected
    if hours:
        assert float(re.search(r"--gpu-hours (\S+)", slurm.sent()[1])[1]) == pytest.approx(hours, abs=1e-3)
    # The job learns both limits: its cumulative one of the study and what the project has left.
    assert int(slurm.sent()[1].split()[-1]) == pytest.approx((100 - charged) * 4 * 3600, abs=1)


def test_the_share_of_the_user_counts_and_an_unknown_balance_is_left_to_slurm(tmp_path: Path) -> None:
    env = {"IRIS": iris(tmp_path, 10, 100, 99)}
    assert L.project_seconds("test_g", env) == pytest.approx(4 * 3600)
    assert L.project_seconds("other_g", env) is None and L.project_seconds("test_g", {"IRIS": "/none"}) is None
    assert L.project_seconds("test_g", {"IRIS": iris(tmp_path, 120, 100, 1, "over")}) == 0


def changing(slurm: Slurm, folder: Path, hours: float, later: float, jobs: int) -> str:  # noqa: F811
    """An accounting tool that reports ``hours`` GPU-hours, and ``later`` ones once ``jobs`` jobs have been started."""
    one, two = (iris(folder, 100 - h / 4, 100, 1, f"iris-{h}") for h in (hours, later))
    path = folder / "iris-changing"
    path.write_text(f'#!/bin/bash\nif (( $(wc -l < "{slurm.root}/sent") >= {jobs} )); then exec "{two}" "$@"; fi\n'
                    f'exec "{one}" "$@"\n')
    path.chmod(0o755)
    return str(path)


def test_one_hour_of_the_project_limits_a_study_with_seven(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                           tmp_path: Path) -> None:
    poor = here | {"IRIS": iris(tmp_path, 99.75, 100, 1)}
    L.launch(s, environment=poor)                              # checks and timing fit; the job then chooses with 1 h
    gpu = slurm.sent()[1]
    assert walltime(gpu) == 3300 and gpu.endswith("--gpu-hours 7.000000 --project-seconds 3600")


@pytest.mark.parametrize("locked", [True, False])
def test_a_fit_of_hours_never_starts_on_one_hour_of_the_project(
        s: HRStudy, slurm: Slurm, here: dict[str, str], tmp_path: Path, locked: bool) -> None:  # noqa: F811
    """With a chosen schedule, and with a measurement for which the project had too little time left."""
    planned(s)
    if not locked:
        (s.layout.stages / "plan.json").unlink()
    with pytest.raises(Refused, match=r"0\.92 h can be requested\. Nothing was submitted and no GPU time was used"):
        L.launch(s, environment=here | {"IRIS": iris(tmp_path, 99.75, 100, 1, "poor")})
    assert slurm.sent() == [] and B.balance(s.layout.budget, CAP, B.Scheduler())["attempts"] == []
    assert len(L.launch(s, environment=here)) == 2                                       # with enough time it goes on


def test_the_project_is_asked_again_after_the_preparation(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                          tmp_path: Path) -> None:
    """Others may spend the balance while the CPU job waits and runs."""
    L.launch(s, environment=here | {"IRIS": changing(slurm, tmp_path, 40.0, 2.0, jobs=1)})
    gpu = slurm.sent()[1]
    assert walltime(gpu) == 6900 and gpu.endswith("--project-seconds 7200")


def test_no_gpu_job_starts_if_the_project_ran_out_meanwhile(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                            tmp_path: Path) -> None:
    with pytest.raises(Refused, match="checks and timing need about"):
        L.launch(s, environment=here | {"IRIS": changing(slurm, tmp_path, 40.0, 0.2, jobs=1)})
    assert len(slurm.sent()) == 1 and slurm.sent()[0].endswith("prepare")
    assert B.balance(s.layout.budget, CAP, B.Scheduler())["attempts"] == []


@pytest.mark.parametrize("posted", [True, False])
def test_the_last_session_comes_off_the_project_once(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                     tmp_path: Path, posted: bool) -> None:
    """NERSC may post the 14,400 s of the first session before or after the second one is requested."""
    start = 5.5                                                                                         # 19,800 s
    tool = changing(slurm, tmp_path, start, 1.5 if posted else start, jobs=2)
    sessions(s, slurm)
    L.launch(s, environment=here | {"IRIS": tool})
    second = slurm.sent()[2]
    assert walltime(second) == 5400 - 300 and second.endswith("--project-seconds 5400")


@pytest.mark.parametrize("readings", [
    (28800.0, 19800.0, 19800.0), (28800.0, 19800.0, None), (28800.0, 19800.0, 5400.0), (None, 19800.0, 28800.0),
    (19800.0, None, 28800.0), (19800.0, 28800.0, None)])
def test_the_lowest_balance_of_the_project_survives_the_next_session(
        s: HRStudy, slurm: Slurm, here: dict[str, str], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
        readings: tuple[float | None, ...]) -> None:
    """The case of the review: 5.5 h are left before the first session, which takes 4 h. The balance after it is stale,
    unknown or fresh. An earlier unknown or later higher balance changes nothing."""
    left = iter(readings)
    monkeypatch.setattr(L, "project_seconds", lambda *_: next(left))
    sessions(s, slurm)
    L.launch(s, environment=here)
    _, first, second, _ = slurm.sent()
    assert walltime(first) == 14400
    assert walltime(second) == 5100 and second.endswith("--project-seconds 5400")
    assert "--gpu-hours 7.000000" in second                                      # the ceiling of the study is another


@pytest.mark.parametrize(("done", "fits"), [(0.6, True), (0.5, False)])
def test_a_saved_plan_meets_the_lowest_balance_in_the_next_session(
        s: HRStudy, slurm: Slurm, here: dict[str, str], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
        done: float, fits: bool) -> None:
    """The first session leaves a schedule and a third fit that is 60% or 50% done; 5,100 s can be requested."""
    plan = planned(s)
    for u in P.units(s, plan["passes"], plan["cost"])[:8]:
        write_receipt(s, u["unit"], "hr-training")
    write_json(s.layout.fit_dir("hrvmamba_s", 0) / "resume.json", {"update": round(done * plan["updates_per_system"])})
    work = P.remaining(s)["work"]
    # Setup, end and exit reserve take 390 s. The margin of 20% may be cut, the work may not.
    assert (work + 390 <= 5100) is fits and work * 1.2 + 390 > 5100
    files = slurm.root / "files"
    shutil.move(s.layout.root, files)
    readings = iter([28800.0, 19800.0, None])
    monkeypatch.setattr(L, "project_seconds", lambda *_: next(readings))
    sessions(s, slurm, files=files)
    if fits:
        L.launch(s, environment=here)
        assert walltime(slurm.sent()[2]) == 5100
        return
    with pytest.raises(Refused, match=r"the 18-pass schedule needs 1\.\d+ GPU-h, but only 1\.42 h can be requested"):
        L.launch(s, environment=here)
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    assert len(slurm.sent()) == 2 and len(balance["attempts"]) == 1
    assert (balance["charged"], balance["reserved"]) == (14400, 0)


@pytest.mark.parametrize("wrong", ["nan", "inf", "-1"])
def test_the_runner_refuses_an_impossible_balance_of_the_project(s: HRStudy, wrong: str) -> None:
    with pytest.raises(B.BudgetError, match="project"):
        M.run_gpu(s, "cpu", None, float(wrong))


@pytest.mark.parametrize("wrong", [7.0001, 8, 8.01, 9, 0, -1, math.nan, math.inf, "x"])
def test_no_command_raises_the_ceiling(s: HRStudy, slurm: Slurm, here: dict[str, str], wrong: Any) -> None:  # noqa: F811
    with pytest.raises((B.BudgetError, ValueError)):
        L.launch(s, environment=here, hours=wrong)
    assert slurm.sent() == []


def test_neither_an_edited_file_nor_the_runner_restores_eight_hours(
        s: HRStudy, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The configuration, the command line, the runner of the job and its grant, each on its own."""
    text = s.config_path.read_text()
    assert text.count("gpu_hours_ceiling: 7.0") == 1
    edited = tmp_path / "edited.yaml"
    edited.write_text(text.replace("gpu_hours_ceiling: 7.0", "gpu_hours_ceiling: 8.0"))
    monkeypatch.setenv("BRAGG_HR_SMALL_CONFIG", str(edited))
    with pytest.raises(ValueError, match="at most 7 GPU-hours"):
        load_study()
    forced = replace(s, cfg=s.cfg | {"resources": s.cfg["resources"] | {"gpu_hours_ceiling": 8.0}})
    for call_ in (lambda: M.run_gpu(forced, "cpu", None), lambda: L.launch(forced, dry=True), lambda: L.status(forced)):
        with pytest.raises(ValueError, match="at most 7 GPU-hours"):
            call_()
    with pytest.raises(B.BudgetError, match="at most at 7"):
        M.run_gpu(s, "cpu", "8")
    grant = {"start": time.time(), "deadline": time.time() + 100, "cap": 28800, "charged_before": 0.0, "job": "1"}
    with pytest.raises(B.BudgetError, match="7 GPU-hours in total, not 8"):
        J.run_gpu(s, "cpu", grant)


def test_earlier_charges_count_and_retries_stay_below_seven_hours(
        s: HRStudy, slurm: Slurm, here: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    """Attempts that were charged before this revision, one of them failed, leave only the rest of the 7 h."""
    B.reserve(s.layout.budget, "0badcafe", 21000, CAP)
    B.submitted(s.layout.budget, "0badcafe", "77")
    slurm.set("accounts", slurm.finish("77", "sfhr-gpu-0badcafe", "FAILED", 20000) + "|0")
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    assert balance["charged"] == 20000 and balance["left"] == 5200
    L.launch(s, environment=here)
    assert walltime(slurm.sent()[1]) == 5200 - 300 - (5200 - 300) % 60
    assert "at most 1.35 GPU-h are used in total" in capsys.readouterr().out
    # The attempt used all of that. What is left cannot pay another start, however the launcher is asked.
    gpu = re.search(r"-J (\S+)", slurm.sent()[1])[1]
    slurm.set("accounts", slurm.finish("77", "sfhr-gpu-0badcafe", "FAILED", 20000) + "|0\n"
              + slurm.finish("1002", gpu, "FAILED", 4900) + "|0")
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    assert (balance["charged"], balance["left"]) == (24900, 300)
    count = len(slurm.sent())
    for hours in (None, 7.0):
        with pytest.raises((Refused, B.BudgetError)):
            L.launch(s, environment=here, hours=hours)
    assert len(slurm.sent()) == count


def test_a_fit_that_was_not_finite_gets_no_second_allocation(s: HRStudy, slurm: Slurm,  # noqa: F811
                                                             here: dict[str, str]) -> None:
    planned(s)
    s.layout.fit_dir("hrformer_s", 0).mkdir(parents=True)
    path = T.record_failure(s, "hrformer_s", T.NonFinite("hrformer_s", 1503, ["flow: nan"]), {
        "pass": 1, "precision": "bf16"})
    for how in ({}, {"preflight": True}, {"dry": True}):
        with pytest.raises(Refused, match=r"hrformer_s stopped at update 1503 \(pass 2, bf16\): flow: nan"):
            L.launch(s, environment=here, **how)
    assert slurm.sent() == [] and "stopped at update 1503" in L.status(s)["stopped"]
    record = read_json(path)
    assert record["experiment_id"] == s.cfg["experiment_id"] and len(record["code_sha256"]) == 64
    path.write_text("{")                                            # even a damaged record is no permission
    with pytest.raises(Refused, match="cannot be read"):
        L.launch(s, environment=here)


def test_the_status_shows_the_measured_shortfall(s: HRStudy) -> None:
    planned(s, None, (0.3, 1.5, 2.0))
    out = L.status(s)
    assert "not even 10 matched passes" in out["stopped"] and out["schedule"]["passes"] is None
    assert out["schedule"]["shortfall_h"]["fp32"] > 0
    assert [r["system"] for r in out["measured"]] == list(s.cfg["systems"])
    assert out["measured"][2]["seconds_per_update"] == 2.0 and set(out["measured"][2]["study_h"]) == {"10", "18", "22"}


@pytest.mark.parametrize("qos", ["debug", "shared_debug", "gpu_special"])
def test_production_never_runs_in_a_test_queue(s: HRStudy, slurm: Slurm, here: dict[str, str], qos: str) -> None:  # noqa: F811
    for name in ("GPU_QOS", "CPU_QOS"):
        with pytest.raises(Refused, match=r"tests only|unknown here"):
            L.launch(s, environment=here | {name: qos})
    assert slurm.sent() == []


# ---------------------------------------------------------------------------------------- what changes nothing at all


def test_a_dry_run_a_preflight_and_the_status_change_nothing(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                             capsys: pytest.CaptureFixture[str]) -> None:
    round_b(s, slurm)
    before = contents(s)
    assert L.launch(s, dry=True, environment=here) == []
    text = capsys.readouterr().out
    assert text.count("\nsrun ") == 3 and "dry run: nothing was submitted" in text
    assert L.launch(s, preflight=True, environment=here) == []
    assert "Slurm accepts all 3 requests (--test-only)" in capsys.readouterr().out
    out = L.status(s)
    assert out["finished"] == {"prepare": False, "gpu": False, "post": False} and out["stopped"] is None
    assert out["gpu_hours"] == {"cap": 7.0, "charged": 0.0, "reserved": 0.0, "left": 7.0}
    assert out["round_b_gpu_hours"]["charged"] == pytest.approx(23800 / 3600, abs=1e-3)
    assert out["round_b_gpu_hours"]["cap"] == 8.0 and out["measured"] is None         # its own limit is unchanged
    assert out["fits"] == dict.fromkeys(("spotiflow", "hrformer_s", "hrvmamba_s"), "not started")
    assert out["report"] is None and out["schedule"] is None and out["queue"] == {} and out["gpu_attempts"] == []
    assert slurm.sent() == [] and contents(s) == before


def test_the_record_of_round_b_is_neither_used_nor_changed(s: HRStudy, slurm: Slurm, here: dict[str, str]  # noqa: F811
                                                            ) -> None:
    folder = round_b(s, slurm)
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    L.launch(s, environment=here)
    assert s.layout.budget != folder and s.layout.budget.name == "sf-bragg-hr-small-budget"
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


# ----------------------------------------------------------------------------------------------------------- refusals


def test_nothing_is_sent_beside_active_jobs(s: HRStudy, slurm: Slurm, here: dict[str, str]) -> None:  # noqa: F811
    slurm.set("queue", "78|sfhr-post|PENDING")
    with pytest.raises(Refused, match="jobs of this study are active"):
        L.launch(s, environment=here)
    slurm.set("queue", "78|sfbb-gpu-0badcafe|RUNNING")                       # another study does not block this one
    assert len(L.launch(s, environment=here)) == 3


def test_a_rejected_request_stops_before_anything_is_reserved(s: HRStudy, slurm: Slurm, here: dict[str, str]  # noqa: F811
                                                              ) -> None:
    slurm.write("srun", 'if [[ "$*" == *hbm40g* ]]; then echo "invalid qos" >&2; exit 1; fi')
    with pytest.raises((Refused, RuntimeError), match="invalid qos"):
        L.launch(s, environment=here)
    assert B.balance(s.layout.budget, CAP, B.Scheduler())["attempts"] == [] and slurm.sent() == []


@pytest.mark.parametrize("checks", [False, True])
def test_a_failed_check_or_a_study_that_does_not_fit_needs_no_second_measurement(
        s: HRStudy, slurm: Slurm, here: dict[str, str], checks: bool) -> None:  # noqa: F811
    if checks:
        write_json(s.layout.root / "protocol.json", {"identity_sha256": "x"})
        write_receipt(s, "checks", "hr-schedule", [], {"passed": False, "failed": ["scan backward"]})
    else:
        planned(s, None, (0.3, 1.5, 2.0))
    with pytest.raises(Refused, match="scan backward" if checks else "not even 10 matched passes"):
        L.launch(s, environment=here)
    with pytest.raises(Refused):
        L.launch(s, environment=here, preflight=True)
    assert slurm.sent() == [] and L.status(s)["stopped"]


def test_too_little_credit_for_the_checks_is_refused(s: HRStudy, slurm: Slurm, here: dict[str, str]) -> None:  # noqa: F811
    with pytest.raises(Refused, match="checks and timing need about"):
        L.launch(s, environment=here, hours=0.3)
    assert slurm.sent() == []


def test_results_under_another_protocol_are_never_continued(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    def stale(s: HRStudy) -> None:
        raise Blocked("the code changed")

    write_json(s.layout.root / "protocol.json", {})
    monkeypatch.setattr(L, "verify_protocol", stale)
    assert L.finished(s) == {"prepare": False, "gpu": False, "post": False}         # only repeats the preparation
    write_json(s.layout.fit_dir("spotiflow", 0) / "fit.json", {})
    with pytest.raises(Refused, match="Results exist under the old protocol"):
        L.launch(s, environment=here)
    assert "Results exist" in L.status(s)["finished"]


# ----------------------------------------------------------------------------------------------- sessions and resuming


def sessions(s: HRStudy, slurm: Slurm, reason: str = "fit-hrformer_s-s0 paused: deadline",  # noqa: F811
             following: bool = True, code: int = 75, files: Path | None = None) -> None:
    """GPU sessions of 14,400 and 10,400 s; the first ends with ``code`` and leaves the note of a paused job and
    ``files`` in the folder of the study."""
    s.layout.accounting.mkdir(parents=True, exist_ok=True)
    copy = f'cp -r "{files}/." "{s.layout.root}"' if files else ":"
    write_json(slurm.root / "note.json", {"job": "1002", "reason": reason, "next_session": following})
    slurm.write("srun", f"""
if [[ "$1" == --test-only ]]; then exit 0; fi
echo "$*" >> "{slurm.root}/sent"; id=$(( 1000 + $(wc -l < "{slurm.root}/sent") ))
while [[ "$1" != bash ]]; do case "$1" in -J) name=$2 ;; -o) out=$2 ;; esac; shift; done
out=${{out/\\%x/$name}}; echo ran > "${{out/\\%j/$id}}"
if [[ "$name" == sfhr-gpu-* ]]; then
    if [[ $id == 1002 ]]; then used=14400; else used=10400; fi
    echo "$id|$name|FAILED|$used|billing=32,cpu=32,gres/gpu=1,node=1||2026-12-30T01:00:00|Unknown|0" \
        >> "{slurm.root}/accounts"
    if [[ $id == 1002 ]]; then
        {copy}; cp "{slurm.root}/note.json" "{s.layout.accounting}/{P.LAST_PAUSE}"; exit {code}
    fi
fi""")


def test_after_four_hours_the_same_command_goes_on_in_another_session(s: HRStudy, slurm: Slurm, here: dict[str, str]  # noqa: F811
                                                                      ) -> None:
    sessions(s, slurm)
    assert L.launch(s, environment=here) == ["1001", "1003", "1004"]
    _, first, second, post = slurm.sent()
    # The second reservation is a new one and holds only what the record left after the final charge of the first.
    assert walltime(first) == 14400 and 0 <= CAP - 14400 - 300 - walltime(second) < 60 and post.endswith("post")
    names = [re.search(r"-J sfhr-gpu-(\S+)", x)[1] for x in (first, second)]
    assert len(set(names)) == 2 and all(f"{B.TOKEN}={n}" in x for n, x in zip(names, (first, second), strict=True))
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    assert balance["charged"] == pytest.approx(24800, abs=1) and balance["open"] == []


@pytest.mark.parametrize(("note", "code", "match"), [
    ({"reason": "host memory", "following": False}, 75, "stopped: host memory"), ({}, 76, "exit code 76"),
    ({}, 1, "exit code 1")])
def test_no_session_follows_a_job_that_stopped_for_another_reason(
        s: HRStudy, slurm: Slurm, here: dict[str, str], note: dict[str, Any], code: int, match: str) -> None:  # noqa: F811
    sessions(s, slurm, **note, code=code)
    with pytest.raises(Refused, match=match):
        L.launch(s, environment=here)
    assert len(slurm.sent()) == 2


def test_no_session_starts_before_the_last_one_is_accounted(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(L, "ACCOUNTING", (2, 0.0))
    write_json(s.layout.accounting / P.LAST_PAUSE, {"reason": "deadline", "next_session": True})
    B.reserve(s.layout.budget, "ab12cd34", 14400, CAP)
    with pytest.raises(Refused, match="no final accounting yet"):
        L.another_session(s, B.Scheduler(), CAP)
    with pytest.raises((Refused, B.BudgetError)):
        L.launch(s, environment=here)
    assert slurm.sent() == []


def test_a_resumed_study_asks_for_its_unfinished_work_only(s: HRStudy, slurm: Slurm, here: dict[str, str]  # noqa: F811
                                                           ) -> None:
    plan = planned(s)
    units = [u["unit"] for u in P.units(s, plan["passes"], plan["cost"])]
    for name in units[:8]:                                              # two systems are complete
        write_receipt(s, name, "hr-training")
    write_json(s.layout.fit_dir("hrvmamba_s", 0) / "resume.json", {"update": 9018})        # half of 18 passes
    work = P.remaining(s)["work"]
    assert work == pytest.approx(9018 * 0.5 + 19 * 15 / 2 + 45 + 5550 * 0.02 + 5 + 4 * 96 * 0.02 + 5 + 65)
    assert L.launch(s, environment=here) == ["1001", "1002"]
    gpu, post = slurm.sent()
    assert 0 <= walltime(gpu) - (1.2 * work + 210 + 180) < 60 and post.endswith("post")


def test_the_last_updates_may_use_the_planning_margin(s: HRStudy, slurm: Slurm, here: dict[str, str]) -> None:  # noqa: F811
    plan = planned(s)
    for u in P.units(s, plan["passes"], plan["cost"])[:-3]:
        write_receipt(s, u["unit"], "hr-training")
    work = P.remaining(s)["work"]
    exact = (work + 210 + 180 + 300) / 3600                             # setup and end, exit reserve, unrequested part
    L.launch(s, environment=here, hours=exact + 60 / 3600)
    assert walltime(slurm.sent()[0]) >= work + 210 + 180 - 60
    slurm.set("accounts", slurm.finish("1001", re.search(r"-J (\S+)", slurm.sent()[0])[1], "FAILED", 0) + "|0")
    with pytest.raises(Refused, match="Nothing was submitted and no GPU time was used"):
        L.launch(s, environment=here, hours=exact - 60 / 3600)


def test_a_finished_study_needs_no_job_at_all(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                              capsys: pytest.CaptureFixture[str]) -> None:
    plan = planned(s)
    for u in P.units(s, plan["passes"], plan["cost"]):
        write_receipt(s, u["unit"], "hr-training")
    save_check(s)
    assert L.finished(s) == {"prepare": True, "gpu": True, "post": False}
    assert L.launch(s, environment=here) == ["1001"] and slurm.sent()[0].endswith("post")       # CPU only
    write_receipt(s, "report", "hr-export")
    count = len(slurm.sent())
    assert L.launch(s, environment=here) == [] and len(slurm.sent()) == count
    assert "complete:" in capsys.readouterr().out
    assert B.balance(s.layout.budget, CAP, B.Scheduler())["charged"] == 0


# ------------------------------------------------------------------------------------------------------ runner and code


def test_the_runner_needs_the_reservation_of_the_launcher(s: HRStudy, slurm: Slurm, here: dict[str, str],  # noqa: F811
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    L.launch(s, environment=unattended(here))
    token = re.search(r"-J sfhr-gpu-(\S+)", slurm.sent()[1])[1]
    slurm.set("queue", f"1002|sfhr-gpu-{token}|RUNNING")
    folder = s.layout.budget
    with pytest.raises(B.BudgetError, match="needs a Slurm allocation"):
        B.authorize_runner(folder, CAP, B.Scheduler(), {"SLURM_JOB_ID": "1002"}, 180)
    with pytest.raises(B.BudgetError, match="no budget reservation"):
        B.authorize_runner(folder, CAP, B.Scheduler(), {"SLURM_JOB_ID": "1002", B.TOKEN: "ffffffff"}, 180)
    # The command of the job itself, outside of an allocation: it stops before PyTorch looks for a GPU.
    monkeypatch.delenv(B.TOKEN, raising=False)
    assert M.main(["run", "gpu", "--device", "cuda"]) == 2


@pytest.mark.parametrize(("text", "flag", "before_limit", "following"), [
    ("x paused: deadline", False, 500, True), ("not enough job time left for latency", False, 5000, True),
    ("x paused: signal", True, 205, True), ("x paused: signal", True, 3000, False), ("host memory", False, 100, False),
    ("the remaining work no longer fits the GPU balance", False, 100, False)])
def test_only_the_end_of_the_allocation_asks_for_another_session(
        s: HRStudy, monkeypatch: pytest.MonkeyPatch, text: str, flag: bool, before_limit: float, following: bool
        ) -> None:
    class Stopped:
        def __init__(self, *_: Any) -> None:
            pass

        def run(self) -> None:
            raise J.Paused(text)

    monkeypatch.setattr(J, "Job", Stopped)
    monkeypatch.setattr(J.Stop, "flag", flag)
    grant = {"deadline": time.time() + before_limit - s.cfg["resources"]["exit_reserve_seconds"], "job": "1002"}
    assert J.run_gpu(s, "cpu", grant) == L.PAUSED
    assert read_json(s.layout.accounting / P.LAST_PAUSE)["next_session"] is following


def test_the_lock_covers_every_module_that_the_steps_import() -> None:
    """Only code that submits, keeps the GPU record, makes synthetic data or draws figures lies outside. The jobs of
    ``epochs`` run from a copy of the sources that is made before the first fit."""
    source = PROJECT_ROOT / "src" / "bragg_spotiflow"
    covered = {f for step, files in CODE.items() if step not in ("hr-export", "hr-job") for f in files}
    outside = set()
    for file in (f for f in covered if f.endswith(".py")):
        for node in ast.walk(ast.parse((source / file).read_text())):
            if file.startswith(("hr_small/", "rotated/")) and isinstance(node, ast.ImportFrom) and node.module \
                    and node.module.startswith("bragg_spotiflow"):
                parts = node.module.split(".")[1:]
                for name in (parts, *([*parts, a.name] for a in node.names)):
                    path = source.joinpath(*name).with_suffix(".py") if name else source
                    if path.is_file():
                        outside.add(str(path.relative_to(source)))
    own = {str(p.relative_to(source)) for p in (source / "hr_small").rglob("*.py")}
    # `run_post` calls the report last; it draws numbers that exist already.
    assert {f for f in outside - covered if f.startswith("hr_small/")} <= {"hr_small/report.py", "hr_small/figures.py"}
    assert own - covered == {f"hr_small/{x}.py" for x in ("__init__", "__main__", "budget", "launch", "gpu", "smoke",
                                                          "report", "figures", "epochs")}
    kernels = {str(p.relative_to(source)) for p in (source / "hr_small" / "csrc").rglob("*") if p.suffix in (
        ".cu", ".cuh", ".h", ".cpp")}
    assert kernels <= covered


def test_the_scripts_belong_to_this_checkout_and_this_study(s: HRStudy, here: dict[str, str]) -> None:
    folder = PROJECT_ROOT / "slurm"
    for name in ("hr_small_gpu.sbatch", "hr_small_cpu.sbatch", "launch_hr_small.sh"):
        text = (folder / name).read_text()
        assert subprocess.run(["bash", "-n", str(folder / name)], check=False).returncode == 0
        assert 'PYTHONPATH="$PROJECT_DIR/src"' in text and "bragg_spotiflow.hr_small" in text
        assert "scancel" not in text and "bragg_spotiflow.rotated" not in text and "roundb" not in text
    assert f"#SBATCH --signal=B:USR1@{J.WARNING}" in (folder / "hr_small_gpu.sbatch").read_text()
    # `srun ... bash script` never reads the directives of the script; `sbatch` does.
    now, batch = (shlex.join(call(L.command(s, "gpu", 3600, "ab12cd34", CAP, ("test_g", None), env, None)))
                  for env in (here, unattended(here)))
    assert now.startswith("srun") and f"--signal=USR1@{J.WARNING}" in now
    assert batch.startswith("sbatch") and "--signal" not in batch
    usage = subprocess.run(["bash", str(folder / "launch_hr_small.sh"), "confirm"], capture_output=True, text=True,
                           check=False)
    assert usage.returncode == 2 and "--gpu-hours cumulative GPU limit" in usage.stdout


def test_a_receipt_of_another_configuration_or_step_does_not_count(s: HRStudy) -> None:
    planned(s)
    renamed = replace(s, cfg=s.cfg | {"experiment_id": "sf-bragg-hr-small-s0-v2"})
    assert P.chosen(s)["passes"] == 18 and P.chosen(renamed) is None and receipt(renamed, "checks") is None
    other = replace(s, cfg=s.cfg | {"backbone": s.cfg["backbone"] | {"drop_path": 0.0}})
    assert P.chosen(other) is None
