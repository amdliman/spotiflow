"""The Round 7 launcher and its budget record with stand-ins for ``sbatch``, ``squeue`` and ``sacct``.

After every simulated submission charged, reserved and requested GPU time together stay below the ceiling.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from round7_helpers import use_real_archive
from test_round6_launcher import Inside, Slurm

from bragg_spotiflow.config import PROJECT_ROOT, sha256_file, write_json
from bragg_spotiflow.round7 import budget as B
from bragg_spotiflow.round7 import extensions as E
from bragg_spotiflow.round7 import launch as L
from bragg_spotiflow.round7 import plan as P
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.settings import Settings, load_settings, write_receipt

LAUNCHER = PROJECT_ROOT / "slurm" / "launch_round7.sh"
ENVIRONMENT = {"GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "USER": "tester"}
CAP = 21600
COUNTS = {"source": "test", "problems": [], "updates_per_pass": 1002, "train": 48150, "primary": 8325,
          "additional": 22125, "training": 288}


def finished_line(job: str, name: str, state: str, seconds: int, gpus: int = 1) -> str:
    """An accounting line with the CPU time that Round 7 also reads."""
    return Slurm.finish(None, job, name, state, seconds, gpus) + f"|{32 * seconds}"


@pytest.fixture
def slurm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Slurm:
    fake = Slurm(tmp_path / "slurm")
    monkeypatch.setenv("PATH", f"{fake.bin}:{os.environ['PATH']}")
    return fake


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The production configuration with temporary runs and package folders; the catalogs and the site are not read."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    for name in L.OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(P, "counts", lambda s: COUNTS)
    monkeypatch.setattr(L, "check_site", lambda s, counts, fits: ([], ["site checked"]))
    monkeypatch.setattr(L, "verify_protocol", lambda s: {})
    # The finished package of the real round lies in the project folder. No test may write there.
    return replace(load_settings(), package=tmp_path / "package")


def run(s: Settings, hours: float | str | None = 6, mode: str = "all", dry: bool = False, **more: Any) -> list[str]:
    return L.launch(s, mode, hours, dry, environment=ENVIRONMENT, **more)


def walltime(command: str) -> int:
    h, m, sec = map(int, re.search(r"-t (\d+):(\d+):(\d+)", command).groups())
    return 3600 * h + 60 * m + sec


def token_of(command: str) -> str:
    return re.search(r"-J sfb7-gpu-([0-9a-f]{8})", command)[1]


def within_cap(s: Settings, cap: int = CAP) -> dict[str, Any]:
    b = B.balance(s.layout.budget, cap, B.Scheduler())
    assert b["charged"] + b["reserved"] <= cap
    return b


def finish(s: Settings, *steps: str) -> None:
    """Receipts of finished steps of the chain."""
    content = write_json(s.layout.root / "protocol.json", {"identity_sha256": "x"}) or s.layout.root / "protocol.json"
    if "gpu" in steps:
        write_receipt(s, "gpu-complete", "inference", [content])
    if "post" in steps:
        write_receipt(s, "primary", "evaluation", [content])
        archive = s.package.with_suffix(".zip")
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text("package")
        write_receipt(s, "verified", "export", [content], {"zip_sha256": sha256_file(archive)})


def kinds(commands: list[str]) -> list[str]:
    return [re.search(r"-J sfb7-(prep|gpu|post|recount)", c)[1] for c in commands]


def attempt(s: Settings, slurm: Slurm, state: str | None, seconds: int = 0, requested: int = 3300, job: str = "900",
            token: str = "0000abcd") -> None:
    """An earlier GPU job of the round, with its accounting if ``state`` is given."""
    B.reserve(s.layout.budget, token, requested, CAP)
    B.submitted(s.layout.budget, token, job)
    if state:
        old = (slurm.root / "accounts").read_text().splitlines()
        slurm.set("accounts", *old, finished_line(job, f"sfb7-gpu-{token}", state, seconds))


# ------------------------------------------------------------------------------------------------------ a first launch


def test_one_command_sends_a_chain_of_three_jobs(s: Settings, slurm: Slurm) -> None:
    assert run(s) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    for command, step, limit in ((prepare, "prepare", "01:00:00"), (post, "post", "01:00:00")):
        assert f"-A test -C cpu -q shared -c 128 -t {limit}" in command and "gpu" not in command.split("--export")[0]
        assert command.endswith(f"slurm/round7_cpu.sbatch {step} --stages main")
    assert "-A test_g -C gpu&hbm40g -q shared --gpus=1 -c 32" in gpu
    assert gpu.endswith("slurm/round7_gpu.sbatch --stages main") and "BRAGG_ROUND7_GPU_HOURS=6.000000" in gpu
    assert "--dependency" not in prepare and "--dependency=afterok:1001 --kill-on-invalid-dep=yes" in gpu
    assert "--dependency=afterok:1002 --kill-on-invalid-dep=yes" in post
    for command in slurm.sent():
        assert "--no-requeue" in command and "--requeue" not in command and "array" not in command
        assert "test" not in re.sub(r"-A test\S*", "", command.split("--export")[0].replace(str(s.layout.root), ""))
    record = B.events(s.layout.budget)
    assert [e["event"] for e in record] == ["cpu", "intent", "submitted", "cpu"]
    assert record[1]["seconds"] == walltime(gpu) and record[1]["token"] == token_of(gpu) == record[2]["token"]
    # One request for the forecast with its margin, in whole minutes, far below the ceiling.
    cost = P.forecast(s, "main")
    assert cost["with_margin"] <= walltime(gpu) < cost["with_margin"] + 60 and walltime(gpu) % 60 == 0
    assert within_cap(s)["reserved"] == walltime(gpu) < 3600


def test_the_same_command_twice_adds_nothing(s: Settings, slurm: Slurm, capsys: pytest.CaptureFixture[str]) -> None:
    run(s)
    names = [("1001", "sfb7-prep"), ("1002", f"sfb7-gpu-{token_of(slurm.sent()[1])}"), ("1003", "sfb7-post")]
    for state in ("PENDING", "RUNNING"):
        slurm.set("queue", *(f"{j}|{n}|{state}" for j, n in names))
        assert run(s) == [] and len(slurm.sent()) == 3
    assert "already in the queue" in capsys.readouterr().out


def test_two_launchers_at_once_send_one_chain(s: Settings, slurm: Slurm) -> None:
    """Both start together: one holds the lock, the other is refused."""
    gate, results = threading.Barrier(2), []

    def start() -> None:
        gate.wait()
        try:
            results.append(run(s))
        except B.BudgetError as err:
            results.append(str(err))

    threads = [threading.Thread(target=start) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    refused = [r for r in results if isinstance(r, str)]
    assert len(refused) == 1 and "another Round 7 launcher" in refused[0] and len(slurm.sent()) == 3


@pytest.mark.parametrize(("mode", "dry"), [("preflight", False), ("all", True), ("preflight", True)])
def test_checks_submit_and_write_nothing(s: Settings, slurm: Slurm, mode: str, dry: bool,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    assert run(s, 6, mode, dry) == []
    out = capsys.readouterr().out
    assert not slurm.sent() and not s.layout.root.parent.exists()
    tested = (slurm.root / "tested").read_text().splitlines()
    assert len(tested) == (0 if dry else 3)
    assert out.count("\nsbatch -") == (3 if dry else 0)
    assert "dry run: nothing was submitted" in out if dry else "no job was created" in out
    assert "after: CPU preparation" in out and "h expected, at most" in out


@pytest.mark.parametrize("hours", [6.0001, 7, "11", 0, -1, "nan", "inf", "x"])
def test_an_invalid_or_higher_ceiling_is_refused(s: Settings, slurm: Slurm, hours: float | str) -> None:
    with pytest.raises(B.BudgetError):
        run(s, hours)
    assert not slurm.sent() and not s.layout.budget.exists()


def test_a_ceiling_below_the_whole_comparison_starts_nothing(s: Settings, slurm: Slurm) -> None:
    with pytest.raises(L.Refused, match=r"complete comparison needs .* no GPU time was used") as err:
        run(s, 0.8)
    assert "Not started: exploratory: both arms of seed 0 only" in str(err.value)
    assert not slurm.sent() and not B.events(s.layout.budget)


def test_problems_of_the_site_stop_the_launch(s: Settings, slurm: Slurm, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(L, "check_site", lambda s, counts, fits: (["U is not readable"], []))
    with pytest.raises(L.Refused, match="U is not readable"):
        run(s)
    assert not slurm.sent()


# --------------------------------------------------------------------------------------- failures around the submission


@pytest.mark.parametrize("word", ["sfb7-prep", "sfb7-gpu", "sfb7-post"])
def test_one_invalid_request_stops_the_whole_chain(s: Settings, slurm: Slurm, word: str) -> None:
    slurm.set("reject", word)
    with pytest.raises(L.Refused, match="test-only"):
        run(s)
    assert not slurm.sent() and not B.events(s.layout.budget)


def test_a_partial_chain_is_completed_by_the_same_command(s: Settings, slurm: Slurm) -> None:
    slurm.set("fail", "sfb7-post")
    with pytest.raises(L.Refused, match=r"jobs already sent: 1001, 1002"):
        run(s)
    slurm.set("fail")
    token = token_of(slurm.sent()[1])
    slurm.set("queue", "1001|sfb7-prep|RUNNING", f"1002|sfb7-gpu-{token}|PENDING")
    assert len(run(s)) == 1
    assert kinds(slurm.sent()) == ["prep", "gpu", "post"] and "--dependency=afterok:1002" in slurm.sent()[2]
    within_cap(s)


def test_an_unclear_gpu_submission_blocks_until_slurm_denies_it(s: Settings, slurm: Slurm,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    slurm.set("fail", "sfb7-gpu")
    with pytest.raises(L.Refused, match="socket"):
        run(s)
    slurm.set("fail")
    slurm.set("queue", "1001|sfb7-prep|RUNNING")
    with pytest.raises(L.Refused, match="no final accounting"):
        run(s)
    assert kinds(slurm.sent()) == ["prep"]
    monkeypatch.setattr(B, "SETTLE_SECONDS", 0.0)
    run(s)
    assert kinds(slurm.sent()) == ["prep", "gpu", "post"] and "afterok:1001" in slurm.sent()[1]
    states = [a["status"] for a in B.balance(s.layout.budget, CAP, B.Scheduler())["attempts"]]
    assert states[0] == "never created"


@pytest.mark.parametrize("command", ["squeue", "sacct"])
def test_an_unknown_state_is_not_an_empty_one(s: Settings, slurm: Slurm, command: str) -> None:
    slurm.set("down", command)
    with pytest.raises(B.BudgetError, match="balance is unknown"):
        run(s)
    assert not slurm.sent()


def test_surplus_or_orphaned_jobs_are_reported(s: Settings, slurm: Slurm) -> None:
    slurm.set("queue", "7|sfb7-prep|PENDING", "8|sfb7-prep|PENDING")
    with pytest.raises(L.Refused, match="several active jobs for prepare"):
        run(s)
    slurm.set("queue", "9|sfb7-post|PENDING")                    # its GPU job is gone
    with pytest.raises(L.Refused, match="waits for a step that is neither finished nor queued"):
        run(s)
    assert not slurm.sent()


# ------------------------------------------------------------------------------------------------ continuing a round


def test_only_missing_stages_are_sent(s: Settings, slurm: Slurm) -> None:
    finish(s, "prepare")
    run(s)
    assert kinds(slurm.sent()) == ["gpu", "post"] and "--dependency" not in slurm.sent()[0]


def test_a_cpu_failure_after_the_gpu_job_needs_no_gpu(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "COMPLETED", 2600)
    finish(s, "prepare", "gpu")
    run(s)
    (post,) = slurm.sent()
    assert kinds([post]) == ["post"] and not re.search(r"--dependency|--gpus|-C gpu", post)
    assert within_cap(s)["charged"] == 2600


def test_a_failed_preparation_costs_no_gpu_time(s: Settings, slurm: Slurm) -> None:
    """Slurm cancels the dependent GPU job before it starts."""
    attempt(s, slurm, "CANCELLED by 100", 0)
    run(s)
    assert kinds(slurm.sent()) == ["prep", "gpu", "post"] and within_cap(s)["charged"] == 0


@pytest.mark.parametrize("state", ["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"])
def test_a_failed_gpu_job_is_charged_and_the_rest_is_requested(s: Settings, slurm: Slurm, state: str) -> None:
    attempt(s, slurm, state, 3000)
    finish(s, "prepare")
    whole = P.forecast(s, "main")["with_margin"]
    folder = s.layout.fit_dir("Original", 0)
    write_json(folder / "resume.json", {"update": 2004})
    run(s)
    assert within_cap(s)["charged"] == 3000 and kinds(slurm.sent()) == ["gpu", "post"]
    # Half a fit is done: its updates and pass ends are not requested again.
    half = 1.2 * (2004 * 0.1128 + 2 * 6.24)
    assert whole - walltime(slurm.sent()[0]) == pytest.approx(half, abs=61)


def test_a_lost_heartbeat_costs_the_time_that_slurm_reports(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "OUT_OF_MEMORY", 2500)
    now = time.time()
    B.observe(s.layout.budget, "0000abcd", "900", now - 600)                      # killed after ten minutes
    assert within_cap(s)["charged"] == 2500


@pytest.mark.parametrize("state", [None, "RUNNING"])
def test_an_unfinished_account_keeps_the_whole_request(s: Settings, slurm: Slurm, state: str | None) -> None:
    attempt(s, slurm, state, 60)
    finish(s, "prepare")
    with pytest.raises(L.Refused, match="no final accounting"):
        run(s)
    assert within_cap(s)["reserved"] == 3300 and not slurm.sent()


def test_an_exhausted_budget_ends_the_round(s: Settings, slurm: Slurm) -> None:
    for k in range(6):
        attempt(s, slurm, "TIMEOUT", 3600, 3600, str(900 + k), f"0000000{k}")
    finish(s, "prepare")
    with pytest.raises(L.Refused, match=r"only 0\.00 h can be requested"):
        run(s)
    assert within_cap(s)["left"] == 0 and not slurm.sent()
    assert s.layout.budget.parent == s.layout.root.parent                        # a new run folder resets nothing


def test_the_round_6_record_is_not_used(s: Settings, slurm: Slurm) -> None:
    slurm.set("accounts", finished_line("5", "sfb6-gpu-0000abcd", "COMPLETED", 12000))
    assert within_cap(s)["charged"] == 0 and s.layout.budget.name == "sf-bragg-round7-budget"


def test_changed_code_after_a_fit_needs_a_new_experiment(s: Settings, slurm: Slurm,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    def stale(_: Settings) -> None:
        raise Blocked("training code changed")

    finish(s, "prepare")
    monkeypatch.setattr(L, "verify_protocol", stale)
    run(s, dry=True)
    assert L.finished(s, ["main"])["prepare"] is False                           # no fit yet: prepare again
    write_json(s.layout.fit_dir("Mixed", 1) / "fit.json", {})
    with pytest.raises(L.Refused, match="its own experiment_id"):
        run(s)
    assert not slurm.sent()


def test_a_verified_round_needs_nothing(s: Settings, slurm: Slurm, capsys: pytest.CaptureFixture[str]) -> None:
    finish(s, "prepare", "gpu", "post")
    assert run(s) == [] and not slurm.sent() and "complete and verified" in capsys.readouterr().out
    s.package.with_suffix(".zip").write_text("damaged")
    assert run(s) == ["1001"] and kinds(slurm.sent()) == ["post"]


# --------------------------------------------------------------------------------------------------------- other modes


def state(kind: str) -> Callable[[Settings], dict[str, Any]]:
    return lambda s: {"status": kind, "reason": f"because {kind}", "evidence": {}}


def test_schedule_checks_wait_for_the_result_and_their_trigger(s: Settings, slurm: Slurm,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(L.Refused, match="run `all` first"):
        run(s, mode="extensions")
    attempt(s, slurm, "COMPLETED", 2600)
    finish(s, "prepare", "gpu", "post")
    monkeypatch.setattr(E, "TRIGGERS", {E.WIDE: state("not eligible"), E.EIGHT: state("unknown")})
    assert run(s, mode="extensions") == [] and not slurm.sent()
    monkeypatch.setattr(E, "TRIGGERS", {E.WIDE: state("not eligible"), E.EIGHT: state("eligible")})
    assert len(run(s, mode="extensions")) == 2
    gpu, post = slurm.sent()
    assert gpu.endswith("--stages Eight-pass") and post.endswith("post --stages Eight-pass")
    assert "afterok:1001" in post and walltime(gpu) >= P.forecast(s, E.EIGHT)["with_margin"]
    within_cap(s)


def test_the_wide_check_prepares_its_views_first(s: Settings, slurm: Slurm, monkeypatch: pytest.MonkeyPatch) -> None:
    attempt(s, slurm, "COMPLETED", 2600)
    finish(s, "prepare", "gpu", "post")
    monkeypatch.setattr(E, "TRIGGERS", {E.WIDE: state("eligible"), E.EIGHT: state("eligible")})
    run(s, mode="extensions")
    assert kinds(slurm.sent()) == ["prep", "gpu", "post"]
    assert all(c.endswith("--stages Mixed-wide,Eight-pass") for c in slurm.sent())
    need = sum(P.forecast(s, x)["with_margin"] for x in (E.WIDE, E.EIGHT))
    assert need <= walltime(slurm.sent()[1]) <= CAP - 2600 - 300


def test_schedule_checks_beyond_the_balance_are_refused(s: Settings, slurm: Slurm, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    for k in range(5):
        attempt(s, slurm, "FAILED", 4100, 4100, str(900 + k), f"0000000{k}")
    finish(s, "prepare", "gpu", "post")
    monkeypatch.setattr(E, "TRIGGERS", {E.WIDE: state("eligible"), E.EIGHT: state("eligible")})
    assert run(s, mode="extensions") == [] and not slurm.sent()
    assert capsys.readouterr().out.count("h are left") == 2


def test_a_recount_is_one_cpu_job(s: Settings, slurm: Slurm) -> None:
    with pytest.raises(L.Refused, match="no sealed primary result"):
        run(s, mode="recount")
    finish(s, "prepare", "gpu", "post")
    options = L.recount_options(["--radius", "1.5", "--budget", "25"])
    assert run(s, mode="recount", options=options) == ["1001"]
    (job,) = slurm.sent()
    assert job.endswith("round7_cpu.sbatch recount --radius 1.5 --budget 25") and "gpu" not in job.split("--export")[0]
    assert within_cap(s)["charged"] == within_cap(s)["reserved"] == 0
    for text in (["--radius"], ["--radius", "1;rm"], ["--arm", "3"], ["--draws", "-5"]):
        with pytest.raises(L.Refused):
            L.recount_options(text)


def test_status_changes_nothing(s: Settings, slurm: Slurm) -> None:
    finish(s, "prepare")
    slurm.set("queue", "1002|sfb7-gpu-0000abcd|RUNNING")
    before = {p: p.stat().st_mtime_ns for p in s.layout.root.parent.rglob("*")}
    out = L.status(s, B.Scheduler())
    assert before == {p: p.stat().st_mtime_ns for p in s.layout.root.parent.rglob("*")} and not slurm.sent()
    assert out["finished"] == {"prepare": True, "gpu": False, "post": False}
    assert out["queue"] == {"gpu": ["1002"]} and out["next_action"] == "wait for the queued jobs"
    assert out["gpu_hours"]["reserved"] == 6                                     # a job without a record counts fully
    json.dumps(out)


# ----------------------------------------------------------------------------------------------------- inside the job


def test_the_runner_takes_the_earliest_limit(tmp_path: Path) -> None:
    now, env = time.time(), {"SLURM_JOB_ID": "1001", "BRAGG_ROUND7_TOKEN": "0000abcd"}
    B.reserve(tmp_path, "0000abcd", 3300, CAP)
    B.submitted(tmp_path, "0000abcd", "1001")
    grant = B.authorize_runner(tmp_path, CAP, Inside("sfb7-gpu-0000abcd", now - 100, now + 2000), env, 180)
    assert grant["binding_limit"] == "scheduler end" and grant["deadline"] == pytest.approx(now + 1820, abs=2)
    late = Inside("sfb7-gpu-0000abcd", now - 100, now + 50000)
    assert B.authorize_runner(tmp_path, CAP, late, env, 180)["binding_limit"] == "authorized duration"
    assert B.authorize_runner(tmp_path, 1800, late, env, 180)["binding_limit"] == "cumulative balance"
    for broken in ({}, {"SLURM_JOB_ID": "1001"}, env | {"SLURM_JOB_ID": "77"}, env | {"BRAGG_ROUND7_TOKEN": "x"}):
        with pytest.raises(B.BudgetError):
            B.authorize_runner(tmp_path, CAP, late, broken, 180)
    with pytest.raises(B.BudgetError):
        B.authorize_runner(tmp_path, CAP, Inside("interactive", now, now + 9000), env, 180)


# ------------------------------------------------------------------------------------------------ the site, for real


def test_the_site_check_names_what_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    s = load_settings()
    s.v2["paths"]["checkpoint_cache"] = str(tmp_path / "cache")
    s = replace(s, layout=replace(s.layout, lattice=tmp_path / "none"))
    monkeypatch.setattr(L, "free_space", lambda folder: (70e9, "test"))
    problems, facts = L.check_site(s, COUNTS | {"problems": ["a catalog changed"]}, 4)
    text = "\n".join(problems)
    for part in ("a catalog changed", "not cached", "lattice audit", "would stay free"):
        assert part in text
    need = L.projected_bytes(s, COUNTS, 4)
    # Each frame is stored once, whatever the number of passes and seeds.
    assert need == 262144 * 78600 + 30738 * 4 * 1300 * 130 + 4 * 0.6e9 and any("scratch" in f for f in facts)


# --------------------------------------------------------------------------------------------------- the shell scripts


def shell(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = os.environ | ENVIRONMENT | {"BRAGG_SPOTIFLOW_RUNS": str(root), "SITE_ENV": "/nonexistent"}
    return subprocess.run(["bash", str(LAUNCHER), *arguments], env=env, capture_output=True, text=True, timeout=300)


@pytest.mark.data
def test_the_documented_command_through_the_shell(slurm: Slurm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                                  ) -> None:
    use_real_archive(tmp_path / "runs", monkeypatch)
    done = shell(tmp_path / "runs", "all", "--gpu-hours", "6")
    assert done.returncode == 0, done.stderr
    assert kinds(slurm.sent()) == ["prep", "gpu", "post"]
    status = json.loads(shell(tmp_path / "runs", "status").stdout)
    assert status["gpu_hours"]["reserved"] > 0


def test_the_shell_refuses_unknown_modes_and_wrong_ceilings(slurm: Slurm, tmp_path: Path) -> None:
    done = shell(tmp_path / "runs", "gpu")
    assert done.returncode == 2 and "all --gpu-hours 6" in done.stdout
    done = shell(tmp_path / "runs", "all", "--gpu-hours", "7")
    assert done.returncode == 2 and "authorized for 6" in done.stderr
    assert not slurm.sent() and not (tmp_path / "runs").exists()


def test_job_scripts_never_requeue_or_show_a_gpu_to_cpu_steps() -> None:
    for name in ("round7_gpu.sbatch", "round7_cpu.sbatch"):
        text = (LAUNCHER.parent / name).read_text()
        assert "#SBATCH --no-requeue" in text and "scontrol" not in text and "sbatch " not in text
    assert 'CUDA_VISIBLE_DEVICES=""' in (LAUNCHER.parent / "round7_cpu.sbatch").read_text()
