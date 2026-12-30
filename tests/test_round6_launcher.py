"""The Round 6 launcher and its budget record with stand-ins for ``sbatch``, ``squeue`` and ``sacct``.

Every real submission is checked against the same rule: charged, reserved and requested GPU time never exceed the cap.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from bragg_spotiflow.config import PROJECT_ROOT, write_json
from bragg_spotiflow.round6 import budget as B
from bragg_spotiflow.round6 import launch as L
from bragg_spotiflow.round6 import plan as P
from bragg_spotiflow.round6.settings import Settings, load_settings, write_receipt

LAUNCHER = PROJECT_ROOT / "slurm" / "launch_round6.sh"
ENVIRONMENT = {"GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "USER": "tester"}


class Slurm:
    """Fake Slurm commands in a folder of their own; ``queue`` and ``accounts`` are what they report."""

    def __init__(self, root: Path) -> None:
        self.root, self.bin = root, root / "bin"
        self.bin.mkdir(parents=True)
        for name in ("sent", "tested", "queue", "accounts", "reject", "fail", "down"):
            (root / name).write_text("")
        self.write("sbatch", f"""
if [[ "$1" == --test-only ]]; then
    echo "$*" >> "{root}/tested"
    while read -r word; do if [[ "$*" == *"$word"* ]]; then echo rejected >&2; exit 1; fi; done < "{root}/reject"
    exit 0
fi
while read -r word; do if [[ "$*" == *"$word"* ]]; then echo "socket timed out" >&2; exit 1; fi; done < "{root}/fail"
echo "$*" >> "{root}/sent"
echo "$(( 1000 + $(wc -l < "{root}/sent") ))"
""")
        self.write("srun", f"""
if [[ "$1" == --test-only ]]; then echo "$*" >> "{root}/tested"; exit 0; fi
echo "$*" >> "{root}/sent"
while read -r word; do if [[ "$*" == *"$word"* ]]; then exit 3; fi; done < "{root}/fail"
while [[ "$1" != bash ]]; do case "$1" in -J) name=$2 ;; -o) out=$2 ;; esac; shift; done
out=${{out/\\%x/$name}}; echo ran > "${{out/\\%j/$(( 1000 + $(wc -l < "{root}/sent") ))}}"
""")
        self.write("squeue", f'if grep -q squeue "{root}/down"; then echo "down" >&2; exit 1; fi; cat "{root}/queue"')
        self.write("sacct", f'if grep -q sacct "{root}/down"; then echo "down" >&2; exit 1; fi; cat "{root}/accounts"')

    def write(self, name: str, body: str) -> None:
        (self.bin / name).write_text(f"#!/bin/bash\n{body}\n")
        (self.bin / name).chmod(0o755)

    def set(self, name: str, *lines: str) -> None:
        (self.root / name).write_text("".join(f"{x}\n" for x in lines))

    def sent(self) -> list[str]:
        return (self.root / "sent").read_text().splitlines()

    def finish(self, job: str, name: str, state: str, seconds: int, gpus: int = 1) -> str:
        """An accounting line of a job."""
        return f"{job}|{name}|{state}|{seconds}|billing=32,cpu=32,gres/gpu={gpus},node=1||2026-12-28T01:00:00|Unknown"


@pytest.fixture
def slurm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Slurm:
    fake = Slurm(tmp_path / "slurm")
    monkeypatch.setenv("PATH", f"{fake.bin}:{os.environ['PATH']}")
    return fake


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The production configuration on a temporary runs root, with a finished preparation that reuses seeds 0 and 1."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("BRAGG_ROUND6_CONFIG", raising=False)
    s = load_settings()
    write_json(s.layout.root / "reuse.json", {"seeds": {k: {"accepted": True, "device": "cpu"} for k in ("0", "1")}})
    write_json(s.layout.diagnostics / "resizing.json", {"path": "feature"})
    (s.layout.diagnostics / "targets.csv").write_text(
        "side,rule,mean_target,fraction_saturated,site_retention,pair_retention,mean_valley_depth\n256,x,0,0,1,1,1\n")
    for name in ("targets", "resizing", "reuse"):
        write_receipt(s, name, "prepare", [s.layout.root / "reuse.json"])
    write_receipt(s, "data", "prepare", [s.layout.root / "reuse.json"], {"frames": {
        "train": P.TRAIN_FRAMES, "validation": P.VALIDATION_FRAMES, "test": P.TEST_FRAMES}})
    return s


def run(s: Settings, hours: float | str | None = 4, mode: str = "all", dry: bool = False) -> None:
    L.launch(s, mode, hours, dry, ENVIRONMENT)


def walltime(command: str) -> int:
    h, m, sec = map(int, re.search(r"-t (\d+):(\d+):(\d+)", command).groups())
    return 3600 * h + 60 * m + sec


def token_of(command: str) -> str:
    return re.search(r"-J sfb6-gpu-([0-9a-f]{8})", command)[1]


def within_cap(s: Settings, cap: int = 14400) -> dict[str, Any]:
    """The invariant of the round, from the record itself."""
    b = B.balance(s.layout.budget, cap, B.Scheduler())
    assert b["charged"] + b["reserved"] <= cap
    return b


def frozen(s: Settings, epochs: int = 4) -> None:
    """A frozen schedule with measured prices."""
    cost = P.prior_timing("expected") | {"source": "measured", "setup_seconds": 0.0}
    write_json(s.layout.root / "timing.json", cost)
    plan = {"seeds": [0, 1, 2], "epochs": epochs, "role": "test"}
    P.freeze_plan(s, {"plan": plan, "rule": "cost"}, [0, 1], cost, "feature")
    write_receipt(s, "plan", "training", [s.layout.plan_path])


# ------------------------------------------------------------------------------------------------------ fresh launches


def test_one_command_sends_one_gpu_job_and_one_cpu_job(s: Settings, slurm: Slurm) -> None:
    run(s)
    gpu, cpu = slurm.sent()
    assert "-A test_g -C gpu -q shared --gpus=1 -c 32" in gpu and gpu.endswith("slurm/round6_gpu.sbatch")
    assert "-A test -C cpu -q shared -c 64 -t 03:00:00" in cpu and cpu.endswith("slurm/round6_cpu.sbatch")
    assert "--dependency=afterok:1001 --kill-on-invalid-dep=yes" in cpu and "gpus" not in cpu
    assert "--dependency" not in gpu and "array" not in gpu + cpu
    assert all(re.search(r"--no-requeue\b", x) and "--requeue" not in x for x in (gpu, cpu))
    assert walltime(gpu) <= 14100
    events = B.events(s.layout.budget)
    assert [e["event"] for e in events] == ["intent", "submitted", "cpu"]
    assert events[0]["seconds"] == walltime(gpu) and events[0]["token"] == token_of(gpu) == events[1]["token"]
    slurm.set("queue", f"1001|sfb6-gpu-{token_of(gpu)}|PENDING", "1002|sfb6-cpu|PENDING")
    assert within_cap(s)["reserved"] == walltime(gpu)


def test_the_fresh_maximum_is_three_hours_fifty_five(s: Settings, slurm: Slurm, monkeypatch: pytest.MonkeyPatch
                                                     ) -> None:
    monkeypatch.setitem(P.MS16_FACTOR, "conservative", 9.0)              # a forecast that asks for everything
    run(s)
    assert "-t 03:55:00" in slurm.sent()[0]
    assert B.request_seconds({"left": 14400.0}) == 14100 and B.hms(14100) == "03:55:00"


@pytest.mark.parametrize("left,seconds", [(14400.0, 14100), (14459.9, 14100), (14460.0, 14160), (359.9, 0), (360, 60),
                                          (100, 0), (7000.5, 6660)])
def test_requests_are_whole_minutes_rounded_down(left: float, seconds: int) -> None:
    assert B.request_seconds({"left": left}) == seconds and seconds <= max(0.0, left - 300)


def test_a_smaller_forecast_requests_less_but_covers_its_minutes() -> None:
    assert B.request_seconds({"left": 14400.0}, 300, 9001.0) == 9060
    assert B.request_seconds({"left": 9000.0}, 300, 9001.0) == 8700


@pytest.mark.parametrize("hours", [4.0001, 5, "11", 0, -1, "nan", "inf", "x"])
def test_an_invalid_or_higher_cap_is_refused(s: Settings, slurm: Slurm, hours: float | str) -> None:
    with pytest.raises(B.BudgetError):
        run(s, hours)
    assert not slurm.sent() and not B.events(s.layout.budget)


def test_the_configuration_cannot_raise_the_cap() -> None:
    with pytest.raises(B.BudgetError, match="authorized for 4"):
        B.cap_seconds(4, 5.0)
    assert B.cap_seconds(None, 4.0) == 14400 and B.cap_seconds("2.5") == 9000 and B.cap_seconds(4, 3.0) == 10800


def test_a_lower_cap_shrinks_the_request_or_refuses(s: Settings, slurm: Slurm) -> None:
    run(s, 2.5)
    assert walltime(slurm.sent()[0]) == 8700
    assert "BRAGG_ROUND6_GPU_HOURS=2.500000" in slurm.sent()[0]


def test_no_feasible_plan_sends_nothing(s: Settings, slurm: Slurm) -> None:
    with pytest.raises(L.Refused, match=r"smallest comparison.*no GPU time was used"):
        run(s, 0.5)
    assert not slurm.sent() and not B.events(s.layout.budget)


@pytest.mark.parametrize("mode,dry", [("preflight", False), ("all", True)])
def test_checks_never_submit(s: Settings, slurm: Slurm, mode: str, dry: bool, capsys: pytest.CaptureFixture[str],
                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(L, "report", lambda s: "table")
    run(s, 4, mode, dry)
    out = capsys.readouterr().out
    assert not slurm.sent() and not s.layout.budget.exists()
    tested = (slurm.root / "tested").read_text().splitlines()
    assert len(tested) == (0 if dry else 2)
    assert ("sbatch -A test_g" in out and "nothing was submitted" in out) if dry else "no job was created" in out


def test_status_changes_nothing(s: Settings, slurm: Slurm) -> None:
    before = sorted(p for p in s.layout.root.rglob("*"))
    out = L.status(s)
    assert out["gpu_hours"] == {"cap": 4.0, "charged": 0.0, "reserved": 0.0, "left": 4.0} and not out["gpu_complete"]
    assert before == sorted(p for p in s.layout.root.rglob("*")) and not s.layout.budget.exists() and not slurm.sent()


# ------------------------------------------------------------------------------------- failures around the submission


@pytest.mark.parametrize("word", ["sfb6-gpu", "sfb6-cpu"])
def test_one_rejected_request_stops_both(s: Settings, slurm: Slurm, word: str) -> None:
    slurm.set("reject", word)
    with pytest.raises(L.Refused, match="test-only"):
        run(s)
    assert not slurm.sent() and not B.events(s.layout.budget)


def test_the_same_command_adds_a_missing_cpu_job(s: Settings, slurm: Slurm) -> None:
    slurm.set("fail", "sfb6-cpu")
    with pytest.raises(L.Refused, match="GPU job 1001 stays queued"):
        run(s)
    (gpu,) = slurm.sent()
    slurm.set("fail")
    slurm.set("queue", f"1001|sfb6-gpu-{token_of(gpu)}|PENDING")
    run(s)
    assert len(slurm.sent()) == 2 and "--dependency=afterok:1001" in slurm.sent()[1]
    slurm.set("queue", f"1001|sfb6-gpu-{token_of(gpu)}|RUNNING", "1002|sfb6-cpu|PENDING")
    with pytest.raises(L.Refused, match="already queued"):
        run(s)
    within_cap(s)


def test_an_unclear_submission_blocks_until_slurm_denies_it(s: Settings, slurm: Slurm,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    # sbatch fails after the reservation: the job may or may not exist.
    slurm.set("fail", "sfb6-gpu")
    with pytest.raises(L.Refused, match="socket"):
        run(s)
    slurm.set("fail")
    with pytest.raises(L.Refused, match="no final accounting"):
        run(s)
    assert not slurm.sent()
    monkeypatch.setattr(B, "SETTLE_SECONDS", 0.0)
    run(s)
    b = B.balance(s.layout.budget, 14400, B.Scheduler())
    assert [a["status"] for a in b["attempts"]] == ["never created", "not accounted for yet"]
    assert len(slurm.sent()) == 2


def test_a_job_that_slurm_created_after_all_is_found_by_its_name(s: Settings, slurm: Slurm) -> None:
    slurm.set("fail", "sfb6-gpu")
    with pytest.raises(L.Refused):
        run(s)
    token = B.events(s.layout.budget)[0]["token"]
    slurm.set("fail")
    slurm.set("queue", f"555|sfb6-gpu-{token}|RUNNING")
    run(s)
    assert len(slurm.sent()) == 1 and "--dependency=afterok:555" in slurm.sent()[0]          # only the CPU job
    within_cap(s)


def test_two_launchers_cannot_run_at_once(s: Settings, slurm: Slurm) -> None:
    with B.launch_lock(s.layout.budget), pytest.raises(B.BudgetError, match="another Round 6 launcher"):
        run(s)
    assert not slurm.sent()


@pytest.mark.parametrize("command", ["squeue", "sacct"])
def test_an_unknown_state_is_not_an_empty_one(s: Settings, slurm: Slurm, command: str) -> None:
    slurm.set("down", command)
    with pytest.raises(B.BudgetError, match="balance is unknown"):
        run(s)
    assert not slurm.sent()


# --------------------------------------------------------------------------------------------- charging and resuming


def attempt(s: Settings, slurm: Slurm, state: str | None, seconds: int = 0, requested: int = 14100, job: str = "900",
            token: str = "0000abcd", gpus: int = 1) -> None:
    """An earlier job of the round, with its accounting if ``state`` is given."""
    B.reserve(s.layout.budget, token, requested, 14400)
    B.submitted(s.layout.budget, token, job)
    if state:
        old = (slurm.root / "accounts").read_text().splitlines()
        slurm.set("accounts", *old, slurm.finish(job, f"sfb6-gpu-{token}", state, seconds, gpus))


@pytest.mark.parametrize("state", ["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED by 100", "NODE_FAIL"])
def test_a_failed_job_is_charged_and_the_rest_is_requested(s: Settings, slurm: Slurm, state: str) -> None:
    attempt(s, slurm, state, 3000)
    frozen(s)
    run(s)
    b = B.balance(s.layout.budget, 14400, B.Scheduler())
    assert b["charged"] == 3000
    assert walltime(slurm.sent()[0]) <= 14400 - 3000 - 300
    within_cap(s)


def test_an_oom_job_without_a_last_heartbeat_costs_its_slurm_time(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "OUT_OF_MEMORY", 5000)
    now = time.time()
    B.observe(s.layout.budget, "0000abcd", "900", now - 1200)            # the runner was killed after 20 minutes
    assert B.balance(s.layout.budget, 14400, B.Scheduler())["charged"] == 5000


def test_a_longer_observed_span_wins(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "FAILED", 100)
    B.observe(s.layout.budget, "0000abcd", "900", time.time() - 2000)
    assert B.balance(s.layout.budget, 14400, B.Scheduler())["charged"] == pytest.approx(2000, abs=2)


def test_several_gpus_and_duplicates_count_fully(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "NODE_FAIL", 1000, gpus=2)
    old = (slurm.root / "accounts").read_text().splitlines()
    slurm.set("accounts", *old, slurm.finish("900", "sfb6-gpu-0000abcd", "FAILED", 500))
    assert B.balance(s.layout.budget, 14400, B.Scheduler())["charged"] == 2500


@pytest.mark.parametrize("state", [None, "RUNNING", "PENDING"])
def test_stale_accounting_keeps_the_whole_request_reserved(s: Settings, slurm: Slurm, state: str | None) -> None:
    attempt(s, slurm, state, 60)
    with pytest.raises(L.Refused, match="no final accounting"):
        run(s)
    assert within_cap(s)["reserved"] == 14100 and not slurm.sent()


def test_jobs_unknown_to_the_record_count_as_well(s: Settings, slurm: Slurm) -> None:
    slurm.set("accounts", slurm.finish("700", "sfb6-gpu-ffffffff", "FAILED", 4000),
              slurm.finish("901", "sfb6-cpu", "FAILED", 9000, 0), slurm.finish("902", "other", "COMPLETED", 9000))
    assert B.balance(s.layout.budget, 14400, B.Scheduler())["charged"] == 4000


def test_a_new_run_directory_does_not_reset_the_budget(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "TIMEOUT", 14100)
    assert s.layout.budget.parent == s.layout.root.parent and s.layout.root not in s.layout.budget.parents
    with pytest.raises(L.Refused, match="can be requested"):
        run(s)
    assert not slurm.sent()


def test_frozen_work_that_no_longer_fits_is_refused(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "FAILED", 10000)
    frozen(s)
    with pytest.raises(L.Refused, match="rest of the frozen schedule"):
        run(s)
    assert not slurm.sent()


def test_finished_and_started_fits_reduce_the_request(s: Settings, slurm: Slurm) -> None:
    frozen(s)
    whole = L.demand(s, 14100)["seconds"]
    write_receipt(s, "fit-MS16-s0", "training", [s.layout.plan_path])
    one = L.demand(s, 14100)["seconds"]
    write_json(s.layout.fits / "MS16-s1" / "resume.json", {"update": 5896})
    half = L.demand(s, 14100)["seconds"]
    fit = 1.2 * (4 * (P.TRAIN_FRAMES // 16) * P.UPDATE_SECONDS * 1.45 + 4 * P.EPOCH_SECONDS)
    assert whole - one == pytest.approx(fit, abs=61) and one - half == pytest.approx(fit / 2, abs=61)


def test_finished_gpu_work_requests_no_gpu(s: Settings, slurm: Slurm) -> None:
    attempt(s, slurm, "COMPLETED", 9000)
    frozen(s)
    write_receipt(s, "gpu-complete", "inference", [s.layout.plan_path])
    run(s)
    (cpu,) = slurm.sent()
    assert "sfb6-cpu" in cpu and not re.search(r"--dependency|--gpus|-C gpu|sfb6-gpu", cpu)
    assert B.balance(s.layout.budget, 14400, B.Scheduler())["charged"] == 9000


def test_a_verified_round_needs_nothing(s: Settings, slurm: Slurm, tmp_path: Path) -> None:
    from dataclasses import replace

    s = replace(s, package=tmp_path / "package")
    write_json(s.layout.lock_path, {"content_sha256": "abc"})
    write_receipt(s, "verified", "export", [], {"lock": "abc"})
    assert not L.verified(s)                                            # the archive is missing
    s.package.with_suffix(".zip").write_text("x")
    run(s)
    assert L.verified(s) and not slurm.sent()


# ---------------------------------------------------------------------------------------------------- inside the job


class Inside(B.Scheduler):
    """Scheduler answers of a running job: name, start and end."""

    def __init__(self, name: str, start: float, end: float) -> None:
        self.name, self.start, self.end = name, start, end

    def run(self, *command: str) -> str:
        stamp = [time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) for t in (self.start, self.end)]
        return f"{self.name}|{stamp[0]}|{stamp[1]}\n"

    def queue(self) -> dict[str, dict[str, str]]:
        return {"1001": {"name": self.name, "state": "RUNNING"}}

    def accounting(self) -> list[dict[str, Any]]:
        return []


def test_the_runner_takes_the_earliest_limit(tmp_path: Path) -> None:
    now, env = time.time(), {"SLURM_JOB_ID": "1001", "BRAGG_ROUND6_TOKEN": "0000abcd"}
    B.reserve(tmp_path, "0000abcd", 9000, 14400)
    B.submitted(tmp_path, "0000abcd", "1001")
    early = Inside("sfb6-gpu-0000abcd", now - 100, now + 8000)
    grant = B.authorize_runner(tmp_path, 14400, early, env, 180)
    assert grant["binding_limit"] == "scheduler end" and grant["deadline"] == pytest.approx(now + 8000 - 180, abs=2)
    late = Inside("sfb6-gpu-0000abcd", now - 100, now + 50000)
    grant = B.authorize_runner(tmp_path, 14400, late, env, 180)
    assert grant["binding_limit"] == "authorized duration"
    assert grant["deadline"] == pytest.approx(now - 100 + 9000 - 180, abs=2)
    grant = B.authorize_runner(tmp_path, 3600, late, env, 180)
    assert grant["binding_limit"] == "cumulative balance" and grant["deadline"] <= now - 100 + 3600 - 180 + 2


@pytest.mark.parametrize("env,name", [({}, "sfb6-gpu-0000abcd"), ({"SLURM_JOB_ID": "1001"}, "sfb6-gpu-0000abcd"),
                                      ({"SLURM_JOB_ID": "1001", "BRAGG_ROUND6_TOKEN": "other"}, "sfb6-gpu-other"),
                                      ({"SLURM_JOB_ID": "77", "BRAGG_ROUND6_TOKEN": "0000abcd"}, "sfb6-gpu-0000abcd"),
                                      ({"SLURM_JOB_ID": "1001", "BRAGG_ROUND6_TOKEN": "0000abcd"}, "interactive")])
def test_the_runner_refuses_without_its_reservation(tmp_path: Path, env: dict[str, str], name: str) -> None:
    now = time.time()
    B.reserve(tmp_path, "0000abcd", 9000, 14400)
    B.submitted(tmp_path, "0000abcd", "1001")
    with pytest.raises(B.BudgetError):
        B.authorize_runner(tmp_path, 14400, Inside(name, now, now + 9000), env, 180)


def test_a_damaged_record_stops_everything(tmp_path: Path) -> None:
    (tmp_path / "ledger.jsonl").write_text('{"event": "intent"')
    with pytest.raises(B.BudgetError, match="damaged"):
        B.events(tmp_path)


# ------------------------------------------------------------------------------------------------------- the schedule


def test_the_schedule_falls_back_on_cost_alone(s: Settings) -> None:
    cost = P.prior_timing("expected")
    plans, reused = s.r6["plans"], [0, 1]
    price = [P.forecast(s, cost, p, reused)["with_margin"] for p in plans]
    assert P.choose(s, cost, reused, max(price) + 1)["plan"] == plans[0]
    for k, p in enumerate(price):
        affordable = [q for q, x in zip(plans, price, strict=True) if x <= p]
        assert P.choose(s, cost, reused, p)["plan"] == affordable[0], k
    assert P.choose(s, cost, reused, min(price) - 1)["plan"] is None


def test_only_the_full_schedule_uses_archived_fits(s: Settings) -> None:
    plan = {"seeds": [0, 1], "epochs": int(s.r6["full_epochs"]) - 1, "role": "short"}
    names = [u["unit"] for u in P.units(s, P.prior_timing(), plan, [0, 1])]
    assert "fit MS4-s0" in names and "fit MS4-s1" in names
    full = [u["unit"] for u in P.units(s, P.prior_timing(), plan | {"epochs": int(s.r6["full_epochs"])}, [0, 1])]
    assert "fit MS4-s0" not in full and "fit MS16-s0" in full


def test_a_frozen_schedule_is_never_replaced(s: Settings) -> None:
    frozen(s)
    again = P.freeze_plan(s, {"plan": {"seeds": [0], "epochs": 1, "role": "x"}, "rule": "x"}, [], {}, "logit")
    assert again["seeds"] == [0, 1, 2] and again["epochs"] == 4


# --------------------------------------------------------------------------------------------------- the shell scripts


def shell(s: Settings, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = os.environ | ENVIRONMENT | {"BRAGG_SPOTIFLOW_RUNS": str(s.layout.root.parent), "SITE_ENV": "/nonexistent"}
    return subprocess.run(["bash", str(LAUNCHER), *arguments], env=env, capture_output=True, text=True, timeout=300)


def test_the_documented_command_through_the_shell(s: Settings, slurm: Slurm) -> None:
    done = shell(s, "all", "--gpu-hours", "4")
    assert done.returncode == 0, done.stderr
    assert [("sfb6-gpu" in x, "sfb6-cpu" in x) for x in slurm.sent()] == [(True, False), (False, True)]
    status = json.loads(shell(s, "status").stdout)
    assert status["gpu_hours"]["reserved"] > 0
    second = shell(s, "all", "--gpu-hours", "4")
    assert second.returncode == 2 and "no final accounting" in second.stderr and len(slurm.sent()) == 2


def test_the_shell_refuses_unknown_modes_and_scripts_never_requeue(s: Settings) -> None:
    done = shell(s, "gpu")
    assert done.returncode == 2 and "all --gpu-hours 4" in done.stdout
    for name in ("round6_gpu.sbatch", "round6_cpu.sbatch"):
        text = (LAUNCHER.parent / name).read_text()
        assert "#SBATCH --no-requeue" in text and "scontrol" not in text and "sbatch " not in text
