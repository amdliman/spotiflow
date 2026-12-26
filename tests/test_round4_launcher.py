"""The launcher with stand-ins for ``sbatch`` and ``squeue``: two jobs, resuming, ceiling, refusals."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from bragg_spotiflow.config import PROJECT_ROOT, write_json
from bragg_spotiflow.round4.accounting import prior_timing, units
from bragg_spotiflow.round4.settings import Settings, load_settings, write_receipt

LAUNCHER = PROJECT_ROOT / "slurm" / "launch_round4.sh"


def launch(tmp: Path, *args: str, reject: str = "none", queue: str = ""
           ) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run the launcher; returns the process and the submitted command line of every job (ids 1001, 1002)."""
    bin_dir, log = tmp / "bin", tmp / "submitted.txt"
    bin_dir.mkdir(exist_ok=True)
    log.write_text("")
    (bin_dir / "sbatch").write_text(f"""#!/bin/bash
if [[ "$1" == --test-only ]]; then
    if [[ "$*" == *"sfb4-{reject} "* ]]; then echo "rejected" >&2; exit 1; fi
    exit 0
fi
echo "$*" >> "{log}"
echo "$(( 1000 + $(wc -l < "{log}") ))"
""")
    (bin_dir / "squeue").write_text(f"#!/bin/bash\nif [[ -n '{queue}' ]]; then echo '{queue}'; fi\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env = os.environ | {"PATH": f"{bin_dir}:{os.environ['PATH']}", "BRAGG_SPOTIFLOW_RUNS": str(tmp / "runs"),
                        "GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "SITE_ENV": str(tmp / "none")}
    env.pop("BRAGG_ROUND4_CONFIG", None)
    res = subprocess.run(["bash", str(LAUNCHER), *args], env=env, capture_output=True, text=True, timeout=300)
    return res, {re.search(r"-J sfb4-(\S+)", x)[1]: x for x in log.read_text().splitlines()}


def run_settings(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The production configuration pointed at the launcher's temporary runs root."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp / "runs"))
    monkeypatch.delenv("BRAGG_ROUND4_CONFIG", raising=False)
    return load_settings()


def finish_gpu(s: Settings) -> None:
    """Receipts of every GPU unit."""
    dummy = s.layout.root / "done.txt"
    dummy.parent.mkdir(parents=True, exist_ok=True)
    dummy.write_text("x")
    for unit in units(s, prior_timing(), int(s.r4["resources"]["train_frames"])):
        for name in unit["receipts"]:
            write_receipt(s, name, "training", [dummy])


def test_one_command_submits_the_gpu_job_and_the_cpu_job(tmp_path: Path) -> None:
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0, res.stderr
    assert list(sent) == ["gpu", "cpu"]
    gpu, cpu = sent["gpu"], sent["cpu"]
    assert "-A test_g -C gpu -q shared --gpus=1 -c 32" in gpu and "round4_gpu.sbatch" in gpu
    assert "-C cpu -q shared -c 64" in cpu and "round4_cpu.sbatch" in cpu and "--gpus" not in cpu
    assert "--dependency=afterok:1001 --kill-on-invalid-dep=yes" in cpu and "--dependency" not in gpu
    assert "requeue" not in gpu + cpu and "--array" not in gpu + cpu
    seconds = int(re.search(r"GPU_SECONDS=(\d+)", gpu)[1])
    worst = float(re.search(r"worst case ([\d.]+)", res.stdout)[1])
    assert worst * 3600 <= seconds <= 4 * 3600                         # never more than four GPU hours
    jobs = (tmp_path / "runs" / "sf-bragg-round4-short" / "logs" / "jobs.jsonl").read_text()
    assert '"job": "1001", "name": "sfb4-gpu"' in jobs and '"job": "1002", "name": "sfb4-cpu"' in jobs


@pytest.mark.parametrize("args,queue,code,text", [
    (("all",), "77 sfb4-gpu PENDING", 2, "already queued"), (("other",), "", 2, "launch_round4.sh all"),
    (("all", "--gpu-hours", "x"), "", 2, "number"), (("preflight",), "", 0, "no job was created"),
    (("all", "--dry-run"), "", 0, "sbatch")])
def test_nothing_is_submitted(tmp_path: Path, args: tuple[str, ...], queue: str, code: int, text: str) -> None:
    res, sent = launch(tmp_path, *args, queue=queue)
    assert res.returncode == code and text in res.stdout + res.stderr and not sent


def test_one_rejected_request_stops_both(tmp_path: Path) -> None:
    res, sent = launch(tmp_path, "all", reject="cpu")
    assert res.returncode != 0 and "nothing was submitted" in res.stderr and not sent


def test_repeating_the_command_runs_only_what_is_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = run_settings(tmp_path, monkeypatch)
    finish_gpu(s)
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0, res.stderr
    assert list(sent) == ["cpu"] and "--dependency" not in sent["cpu"]
    write_json(s.layout.lock_path, {"content_sha256": "abc"})
    write_receipt(s, "verified", "export", [], {"lock": "abc"})
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0 and "complete and verified" in res.stdout and not sent


def test_the_ceiling_changes_only_by_an_explicit_option(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = run_settings(tmp_path, monkeypatch)
    s.layout.root.mkdir(parents=True)
    (s.layout.root / "gpu_ledger.jsonl").write_text('{"run": "a", "time": 0}\n{"run": "a", "time": 12600}\n')
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 2 and "--gpu-hours" in res.stderr and not sent
    res, sent = launch(tmp_path, "all", "--gpu-hours", "8")
    assert res.returncode == 0 and list(sent) == ["gpu", "cpu"], res.stderr
    assert '"gpu_hours": 8.0' in (s.layout.root / "authorization.jsonl").read_text()
