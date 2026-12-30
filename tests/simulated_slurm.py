"""A scheduler on this machine that really runs the job scripts of the synthetic study, and time that can jump.

:class:`Simulation` puts ``srun``, ``sbatch``, ``squeue`` and ``sacct`` into a folder of their own, and a ``python``
that runs the commands of the study with the stand-ins of the tests. ``slurm/launch_rotated.sh`` and both job scripts
are the real ones. An interactive job runs at once, a batch job in :meth:`Simulation.drain`. As on the real system, the
final record of a job appears late and a script that runs through Bash gets no ``#SBATCH`` option. The clock of a job
jumps to its last minutes instead of waiting hours for them.

This is a simulation: it shows what our programs do with such answers, not that Slurm gives them.

.. code-block:: python

    slurm = Simulation(tmp_path / "slurm", {"1": {"event": "deadline", "fit": ["ordinary", 0]}}, "cpu", 8)
    slurm.launch("compare", environment)
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STATE, SESSION, END = "SIMULATED_SLURM", "SIMULATED_SESSION", "SIMULATED_END"
RESERVE, EARLY = 185, 200                          # seconds before the limit: just past our deadline; an early signal


class Simulation:
    """The fake commands, their jobs and the events of each GPU session."""

    def __init__(self, root: Path, events: Mapping[str, Mapping[str, Any]], device: str, threads: int) -> None:
        self.root = root
        (root / "bin").mkdir(parents=True)
        (root / "prefix" / "bin").mkdir(parents=True)
        self._write(root / "events.json", events)
        self._write(root / "jobs.json", [])
        for name in ("srun", "sbatch", "squeue", "sacct"):
            self._script(root / "bin" / name, f'exec "{sys.executable}" "{__file__}" {name} "$@"')
        # The scripts set PYTHONPATH to the checkout alone; the write guard and the helpers of the tests come back here.
        self._script(root / "prefix" / "bin" / "python", f"""export PYTHONPATH="{HERE / 'guard'}:{HERE}:$PYTHONPATH"
export OMP_NUM_THREADS={threads} SIMULATED_DEVICE={device}
exec "{sys.executable}" "{__file__}" python "$@\"""")

    @staticmethod
    def _write(path: Path, value: Any) -> None:
        part = path.with_suffix(".part")
        part.write_text(json.dumps(value))
        os.replace(part, path)

    @staticmethod
    def _script(path: Path, body: str) -> None:
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)

    @classmethod
    def open(cls) -> Simulation:
        """The simulation that a fake command belongs to."""
        out = cls.__new__(cls)
        out.root = Path(os.environ[STATE])
        return out

    def jobs(self) -> list[dict[str, Any]]:
        return json.loads((self.root / "jobs.json").read_text())

    def save(self, job: Mapping[str, Any]) -> None:
        jobs = [job if j["id"] == job["id"] else j for j in self.jobs()]
        self._write(self.root / "jobs.json", jobs if job in jobs else [*jobs, job])

    def launch(self, mode: str, environment: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
        """``bash slurm/launch_rotated.sh MODE`` with the fake commands in front of the PATH."""
        env = {**os.environ, STATE: str(self.root), "SPOTIFLOW_PREFIX": str(self.root / "prefix"), "SITE_ENV": "/none",
               "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test",
               **environment}
        return subprocess.run(["bash", str(HERE.parent / "slurm" / "launch_rotated.sh"), mode], env=env, text=True,
                              capture_output=True, stdin=subprocess.DEVNULL)

    # ------------------------------------------------------------------------------------------------------------ jobs

    def request(self, words: list[str]) -> dict[str, Any]:
        """Record a request: its options, its script and what the script itself asks for."""
        at = next(i for i, w in enumerate(words) if w.endswith(".sbatch"))
        text, options = " ".join(words[:at]), words[:at]
        h, m, sec = map(int, re.search(r"-t (\d+):(\d+):(\d+)", text).groups())
        job = {"id": 1001 + len(self.jobs()), "name": options[options.index("-J") + 1], "options": options,
               "script": words[at:], "limit": 3600 * h + 60 * m + sec, "state": "PENDING", "elapsed": 0, "code": None,
               "gpus": 1 if "--gpus=1" in options else 0, "out": options[options.index("-o") + 1],
               "after": (re.findall(r"--dependency=afterok:(\d+)", text) or [None])[0], "asked": 0, "listed": False,
               "directives": re.findall(r"^#SBATCH (\S+)", Path(words[at]).read_text(), re.M),
               "env": dict(x.split("=", 1) for w in options if w.startswith("--export=ALL,")
                           for x in w.removeprefix("--export=ALL,").split(","))}
        self.save(job)
        return job

    def run(self, job: dict[str, Any]) -> int:
        """Run the script of a job to its end, in a process group of its own; returns its exit code."""
        gpu, start = bool(job["gpus"]), time.time()
        session = str(sum(bool(j["gpus"]) and j["state"] != "PENDING" for j in self.jobs()) + 1)
        job |= {"state": "RUNNING", "start": int(start)}
        self.save(job)
        env = os.environ | job["env"] | {"SLURM_JOB_ID": str(job["id"]), END: str(job["start"] + job["limit"])}
        if gpu:
            env[SESSION] = session
        cpus = sorted(os.sched_getaffinity(0))
        out = job["out"].replace("%x", job["name"]).replace("%j", str(job["id"]))
        with open(out, "a") as fh:
            script = subprocess.Popen(["bash", *job["script"]], env=env, stdout=fh, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True,
                                      # A CPU job sizes its pool by its CPUs; a login node is not all ours.
                                      preexec_fn=None if gpu else lambda: os.sched_setaffinity(0, cpus[:16]))
            code = script.wait()
        # Slurm ends whatever a job leaves behind; the pool of a crashed job would otherwise keep its memory for good.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(script.pid, signal.SIGKILL)
        jumped = self.root / f"jump-{session}"
        extra = float(jumped.read_text()) if gpu and jumped.is_file() else 0.0
        job |= {"state": "COMPLETED" if code == 0 else "FAILED", "code": code,
                "elapsed": min(int(time.time() - start + extra) + 1, job["limit"])}
        self.save(job)
        return code

    def drain(self) -> None:
        """Run all batch jobs in order; one whose dependency failed never starts."""
        for job in self.jobs():
            if job["state"] == "PENDING":
                before = next((j for j in self.jobs() if str(j["id"]) == job["after"]), None)
                if before is not None and before["code"] != 0:
                    self.save(job | {"state": "CANCELLED"})
                else:
                    saved = json.loads((self.root / f"env-{job['id']}.json").read_text())
                    old = dict(os.environ)
                    os.environ.update(saved)
                    try:
                        self.run(job)
                    finally:
                        os.environ.clear()
                        os.environ.update(old)


# ---------------------------------------------------------------------------------------------------------------------
# The fake commands
# ---------------------------------------------------------------------------------------------------------------------


def stamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds).strftime("%Y-%m-%dT%H:%M:%S")


def squeue(words: list[str]) -> int:
    """The first question after the end of a GPU job still finds it completing."""
    slurm = Simulation.open()
    for j in slurm.jobs():
        ending = j["code"] is not None and bool(j["gpus"]) and not j["listed"]
        live = j["state"] in ("PENDING", "RUNNING") or ending
        if "-j" in words and str(j["id"]) == words[words.index("-j") + 1]:
            print(f"{j['name']}|{stamp(j['start'])}|{stamp(j['start'] + j['limit'])}")
        elif "-j" not in words and live:
            print(f"{j['id']}|{j['name']}|{'COMPLETING' if ending else j['state']}")
            if ending:
                slurm.save(j | {"listed": True})
    return 0


def sacct(words: list[str]) -> int:
    """The final record of a GPU job is missing the first time that somebody asks after its end."""
    slurm = Simulation.open()
    for j in slurm.jobs():
        if j["state"] in ("PENDING", "CANCELLED"):
            continue
        late = bool(j["gpus"]) and j["code"] is not None and j["asked"] < 1
        state, elapsed = ("RUNNING", 60) if late or j["code"] is None else (j["state"], j["elapsed"])
        print(f"{j['id']}|{j['name']}|{state}|{elapsed}|cpu=32,gres/gpu={j['gpus']},node=1||{stamp(j['start'])}|"
              f"{'Unknown' if state == 'RUNNING' else stamp(j['start'] + elapsed)}|0")
        if late:
            slurm.save(j | {"asked": 1})
    return 0


def srun(words: list[str]) -> int:
    if "--test-only" in words:
        return 0
    slurm = Simulation.open()
    return slurm.run(slurm.request(words))


def sbatch(words: list[str]) -> int:
    if "--test-only" in words:
        return 0
    slurm = Simulation.open()
    job = slurm.request(words)
    slurm._write(slurm.root / f"env-{job['id']}.json", dict(os.environ))
    print(job["id"])
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# The python of the jobs
# ---------------------------------------------------------------------------------------------------------------------


def jumping_clock(event: Mapping[str, Any], session: str) -> None:
    """Let the time of this process jump near the end of its job once the named fit has saved its first state."""
    from bragg_spotiflow.rotated.settings import load_study

    saved, real, moved = load_study().layout.fit_dir(*event["fit"]) / "resume.json", time.time, [0.0]

    def now() -> float:
        if not moved[0] and saved.is_file():
            if event["event"] == "crash":
                os._exit(1)
            left = EARLY if event["event"] == "signal" else RESERVE
            moved[0] = float(os.environ[END]) - left - real()
            (Path(os.environ[STATE]) / f"jump-{session}").write_text(str(moved[0]))
            if event["event"] == "signal":
                # Slurm signals the shell; the harder case is that it reaches every process of the job.
                os.killpg(os.getpgid(0), signal.SIGUSR1)
        return real() + moved[0]

    time.time = now


def python(words: list[str]) -> int:
    """``python -c CODE`` or ``python -m bragg_spotiflow.rotated ...`` with the stand-ins of the tests."""
    if words[0] == "-c":
        exec(words[1], {"__name__": "__main__"})
        return 0
    if words[:2] != ["-m", "bragg_spotiflow.rotated"]:
        raise SystemExit(f"unexpected command {words}")
    import pytest
    from rotated_helpers import stand_in

    import bragg_spotiflow.rotated.__main__ as commands

    stand_in(pytest.MonkeyPatch())
    words, session = words[2:], os.environ.get(SESSION)
    if words[:2] == ["run", "gpu"]:
        device = os.environ["SIMULATED_DEVICE"]
        words = [device if w == "cuda" else w for w in words]
        if device == "cuda":
            import torch

            torch.cuda.set_per_process_memory_fraction(0.2)              # the GPU of a login node is shared
        event = json.loads((Path(os.environ[STATE]) / "events.json").read_text()).get(session)
        if event:
            jumping_clock(event, session)
    return commands.main(words)


if __name__ == "__main__":
    raise SystemExit({"srun": srun, "sbatch": sbatch, "squeue": squeue, "sacct": sacct, "python": python}[sys.argv[1]](
        sys.argv[2:]))
