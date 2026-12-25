"""The launcher with stand-ins for ``sbatch`` and ``squeue``: order, dependencies, resuming, ceiling, refusals."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from bragg_spotiflow.config import PROJECT_ROOT, write_json
from bragg_spotiflow.round3.settings import load_settings, round3_sha256

LAUNCHER = PROJECT_ROOT / "slurm" / "launch_round3.sh"
CHAIN = ["checks", "calibrate", "train-s0", "train-s1", "validate", "fcunet-prepare", "fcunet", "lock", "test",
         "final"]


def launch(tmp: Path, *args: str, reject: str = "none", queue: str = ""
           ) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run the launcher; returns the process and the submitted command line of every stage (id 1001, 1002, ...)."""
    bin_dir, log = tmp / "bin", tmp / "submitted.txt"
    bin_dir.mkdir(exist_ok=True)
    log.write_text("")
    (bin_dir / "sbatch").write_text(f"""#!/bin/bash
if [[ "$1" == --test-only ]]; then
    if [[ "$*" == *"sfb3-{reject} "* ]]; then echo "rejected" >&2; exit 1; fi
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
    env.pop("BRAGG_ROUND3_CONFIG", None)
    res = subprocess.run(["bash", str(LAUNCHER), *args], env=env, capture_output=True, text=True, timeout=300)
    return res, {re.search(r"sfb3-(\S+)", x)[1]: x for x in log.read_text().splitlines()}


def finish(tmp: Path, *names: str) -> Path:
    """Records of finished stages for the production configuration."""
    s = load_settings()
    root = tmp / "runs" / s.r3["experiment_id"]
    for name in names:
        write_json(root / "stages" / f"{name}.json", {"round3_sha256": round3_sha256(s)})
    return root


def parents(line: str) -> set[int]:
    """Job ids a request waits for."""
    found = re.search(r"--dependency=afterok:([\d:]+)", line)
    return {int(x) for x in found[1].split(":")} if found else set()


def test_one_command_submits_the_whole_chain(tmp_path: Path) -> None:
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0, res.stderr
    assert list(sent) == CHAIN
    job = {name: 1001 + k for k, name in enumerate(CHAIN)}
    wanted = {"checks": (), "calibrate": ("checks",), "train-s0": ("checks", "calibrate"),
              "train-s1": ("checks", "calibrate"), "validate": ("train-s0", "train-s1"), "fcunet-prepare": ("checks",),
              "fcunet": ("checks", "fcunet-prepare"), "lock": ("validate", "fcunet"), "test": ("lock",),
              "final": ("lock", "test")}
    assert {k: parents(v) for k, v in sent.items()} == {k: {job[x] for x in v} for k, v in wanted.items()}
    gpu = {"calibrate", "train-s0", "train-s1", "fcunet", "test"}
    for name, line in sent.items():
        assert ("-A test_g -C gpu" in line and "--gpus=1" in line) == (name in gpu)
        assert ("round3_gpu.sbatch" if name in gpu else "round3_cpu.sbatch") in line
        assert "requeue" not in line and "array" not in line
    # Calibration and both training jobs together stay within seven GPU-hours.
    seconds = [int(re.search(r"GPU_SECONDS=(\d+)", sent[k])[1]) for k in ("calibrate", "train-s0", "train-s1")]
    assert sum(seconds) <= 7 * 3600


@pytest.mark.parametrize("args,queue,code,text", [
    (("all",), "77 sfb3-lock PENDING", 2, "already queued"), (("other",), "", 2, "launch_round3.sh all"),
    (("all", "--gpu-hours", "x"), "", 2, "number"), (("preflight",), "", 0, "no job was created"),
    (("all", "--dry-run"), "", 0, "sbatch")])
def test_nothing_is_submitted(tmp_path: Path, args: tuple[str, ...], queue: str, code: int, text: str) -> None:
    res, sent = launch(tmp_path, *args, queue=queue)
    assert res.returncode == code and text in res.stdout + res.stderr and not sent


def test_one_rejected_request_stops_all(tmp_path: Path) -> None:
    res, sent = launch(tmp_path, "all", reject="final")
    assert res.returncode != 0 and "nothing was submitted" in res.stderr and not sent


def test_repeating_the_command_resumes(tmp_path: Path) -> None:
    root = finish(tmp_path, "checks", "calibrate", "train-s0", "fcunet-prepare", "fcunet")
    (root / "gpu_ledger.jsonl").write_text(
        '{"run": "calibration:1", "time": 0}\n{"run": "calibration:1", "time": 600}\n'
        '{"run": "train-s1:2", "time": 0}\n{"run": "train-s1:2", "time": 9000}\n')
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0, res.stderr
    assert list(sent) == ["train-s1", "validate", "lock", "test", "final"]
    assert parents(sent["train-s1"]) == set() and parents(sent["validate"]) == {1001}
    assert parents(sent["lock"]) == {1002}
    # Time already used by the paused seed is taken from its share.
    assert int(re.search(r"GPU_SECONDS=(\d+)", sent["train-s1"])[1]) <= (7 * 3600) // 2 - 9000


def test_ceiling_changes_only_by_an_explicit_option(tmp_path: Path) -> None:
    root = finish(tmp_path, "checks", "calibrate")
    write_json(root / "plan.json", {})
    (root / "gpu_ledger.jsonl").write_text('{"run": "train-s0:1", "time": 0}\n{"run": "train-s0:1", "time": 12000}\n')
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 2 and "--gpu-hours" in res.stderr and not sent
    res, sent = launch(tmp_path, "all", "--gpu-hours", "9")
    assert res.returncode == 0 and "train-s0" in sent
    assert '"gpu_hours": 9.0' in (root / "authorization.jsonl").read_text()


def test_finished_run_submits_nothing(tmp_path: Path) -> None:
    finish(tmp_path, *CHAIN)
    res, sent = launch(tmp_path, "all")
    assert res.returncode == 0 and "all stages are finished" in res.stdout and not sent
