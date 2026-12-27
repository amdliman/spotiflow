"""The Round 5 launcher with stand-ins for ``sbatch`` and ``squeue``: two jobs, repair, resuming, ceiling, refusals."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from bragg_spotiflow.config import PROJECT_ROOT, write_json
from bragg_spotiflow.round5.accounting import prior_timing, units
from bragg_spotiflow.round5.settings import Settings, load_settings, write_receipt

LAUNCHER = PROJECT_ROOT / "slurm" / "launch_round5.sh"


def launch(tmp: Path, *args: str, reject: str = "none", fail: str = "none", queue: str = ""
           ) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run the launcher; returns the process and the submitted command line of every job (ids 1001, 1002).

    ``reject`` names a job that ``sbatch --test-only`` refuses, ``fail`` one whose real submission fails.
    """
    bin_dir, log = tmp / "bin", tmp / "submitted.txt"
    bin_dir.mkdir(exist_ok=True)
    log.write_text("")
    (bin_dir / "sbatch").write_text(f"""#!/bin/bash
if [[ "$1" == --test-only ]]; then
    if [[ "$*" == *"sfb5-{reject} "* ]]; then echo "rejected" >&2; exit 1; fi
    exit 0
fi
if [[ "$*" == *"sfb5-{fail} "* ]]; then echo "socket timed out" >&2; exit 1; fi
echo "$*" >> "{log}"
echo "$(( 1000 + $(wc -l < "{log}") ))"
""")
    (bin_dir / "squeue").write_text(f"#!/bin/bash\nif [[ -n '{queue}' ]]; then echo '{queue}'; fi\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env = os.environ | {"PATH": f"{bin_dir}:{os.environ['PATH']}", "BRAGG_SPOTIFLOW_RUNS": str(tmp / "runs"),
                        "GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "SITE_ENV": str(tmp / "none")}
    env.pop("BRAGG_ROUND5_CONFIG", None)
    res = subprocess.run(["bash", str(LAUNCHER), *args], env=env, capture_output=True, text=True, timeout=300)
    return res, {re.search(r"-J sfb5-(\S+)", x)[1]: x for x in log.read_text().splitlines()}


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The production configuration pointed at the launcher's temporary runs root and a temporary package."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("BRAGG_ROUND5_CONFIG", raising=False)
    return load_settings()


def finish(s: Settings, *names: str) -> None:
    """Valid receipts of some units, or of every GPU unit."""
    dummy = s.layout.root / "done.txt"
    dummy.parent.mkdir(parents=True, exist_ok=True)
    dummy.write_text("x")
    for name in names or [r for u in units(s, prior_timing()) for r in u["receipts"]]:
        write_receipt(s, name, "training", [dummy])


def test_one_command_submits_the_gpu_job_and_the_cpu_job(tmp_path: Path, s: Settings) -> None:
    res, sent = launch(tmp_path, "all", "--gpu-hours", "11")
    assert res.returncode == 0, res.stderr
    assert list(sent) == ["gpu", "cpu"]
    gpu, cpu = sent["gpu"], sent["cpu"]
    assert "-A test_g -C gpu -q shared --gpus=1 -c 32" in gpu and "round5_gpu.sbatch" in gpu
    assert "-C cpu -q shared -c 64" in cpu and "round5_cpu.sbatch" in cpu and "--gpus" not in cpu
    assert "--dependency=afterok:1001 --kill-on-invalid-dep=yes" in cpu and "--dependency" not in gpu
    assert "requeue" not in gpu + cpu and "--array" not in gpu + cpu
    seconds = int(re.search(r"GPU_SECONDS=(\d+)", gpu)[1])
    worst = float(re.search(r"worst case ([\d.]+)", res.stdout)[1])
    assert worst * 3600 <= seconds <= 11 * 3600
    jobs = [json.loads(x) for x in (s.layout.logs / "jobs.jsonl").read_text().splitlines()]
    assert [(j["job"], j["name"]) for j in jobs] == [("1001", "sfb5-gpu"), ("1002", "sfb5-cpu")]
    assert '"gpu_hours": 11.0' in (s.layout.root / "authorization.jsonl").read_text()


@pytest.mark.parametrize("args,queue,code,text", [
    (("all",), "77 sfb5-gpu RUNNING\n78 sfb5-cpu PENDING", 2, "already queued"),
    (("all",), "78 sfb5-cpu PENDING", 2, "already queued"), (("other",), "", 2, "launch_round5.sh all"),
    (("all", "--gpu-hours", "x"), "", 2, "number"), (("all", "--gpu-hours"), "", 2, "number"),
    (("all", "--gpu-hours", "0.5"), "", 2, "--gpu-hours"), (("preflight",), "", 0, "no job was created"),
    (("all", "--dry-run"), "", 0, "sbatch")])
def test_nothing_is_submitted(tmp_path: Path, s: Settings, args: tuple[str, ...], queue: str, code: int, text: str
                              ) -> None:
    res, sent = launch(tmp_path, *args, queue=queue)
    assert res.returncode == code and text in res.stdout + res.stderr and not sent
    assert not (s.layout.root / "authorization.jsonl").exists() and not (s.layout.logs / "jobs.jsonl").exists()


@pytest.mark.parametrize("job", ["gpu", "cpu"])
def test_one_rejected_request_stops_both(tmp_path: Path, s: Settings, job: str) -> None:
    res, sent = launch(tmp_path, "all", "--gpu-hours", "11", reject=job)
    assert res.returncode != 0 and "nothing was submitted" in res.stderr and not sent
    assert not (s.layout.root / "authorization.jsonl").exists()


def test_the_same_command_repairs_a_partial_submission(tmp_path: Path) -> None:
    res, sent = launch(tmp_path, "all", fail="cpu")
    assert res.returncode != 0 and "GPU job 1001 stays queued" in res.stderr and list(sent) == ["gpu"]
    res, sent = launch(tmp_path, "all", queue="1001 sfb5-gpu PENDING")
    assert res.returncode == 0, res.stderr
    assert list(sent) == ["cpu"] and "--dependency=afterok:1001" in sent["cpu"]


def test_a_failed_gpu_submission_leaves_no_job(tmp_path: Path, s: Settings) -> None:
    res, sent = launch(tmp_path, "all", fail="gpu")
    assert res.returncode != 0 and not sent and not (s.layout.logs / "jobs.jsonl").exists()


def test_repeating_the_command_runs_only_what_is_left(tmp_path: Path, s: Settings) -> None:
    # A ceiling that does not bind: the request then follows the remaining work.
    command = ("all", "--gpu-hours", "20")
    full = int(re.search(r"GPU_SECONDS=(\d+)", launch(tmp_path, *command)[1]["gpu"])[1])
    finish(s, "calibration", "fit-B0-s0-e4", "proposals-B0-s0-panel", "proposals-B0-s0-validation",
           "proposals-B0-s0-head")
    left = int(re.search(r"GPU_SECONDS=(\d+)", launch(tmp_path, *command)[1]["gpu"])[1])
    assert left <= full - 1800          # half an hour of finished work, in quarter hours
    finish(s)
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0, res.stderr
    assert list(sent) == ["cpu"] and "--dependency" not in sent["cpu"]


def test_a_verified_run_needs_nothing(tmp_path: Path, s: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from bragg_spotiflow.round5.__main__ import pending

    s = replace(s, package=tmp_path / "package")
    finish(s)
    write_json(s.layout.lock_path, {"content_sha256": "abc"})
    write_receipt(s, "verified", "export", [], {"lock": "abc"})
    assert pending(s) == ["cpu"]                                 # the archive is missing
    s.package.with_suffix(".zip").write_text("x")
    assert pending(s) == []
    write_json(s.layout.lock_path, {"content_sha256": "another"})
    assert pending(s) == ["cpu"]


def test_used_hours_count_against_the_ceiling(tmp_path: Path, s: Settings) -> None:
    s.layout.root.mkdir(parents=True)
    (s.layout.root / "gpu_ledger.jsonl").write_text('{"run": "a", "time": 0}\n{"run": "a", "time": 37800}\n')
    res, sent = launch(tmp_path, "all", "--gpu-hours", "11")
    assert res.returncode == 2 and "--gpu-hours" in res.stderr and not sent
    res, sent = launch(tmp_path, "all", "--gpu-hours", "14")
    assert res.returncode == 0 and list(sent) == ["gpu", "cpu"], res.stderr
    assert int(re.search(r"GPU_SECONDS=(\d+)", sent["gpu"])[1]) <= 3.5 * 3600
