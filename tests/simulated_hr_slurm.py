"""The simulated scheduler of :mod:`simulated_slurm` for the backbone comparison.

``slurm/launch_hr_small.sh`` and both job scripts are the real ones. Only the scheduler, the clock of a job and the
number of repeats of the latency measurement are replaced.

.. code-block:: python

    slurm = HRSimulation(tmp_path / "slurm", {"1": {"event": "deadline", "fit": ["hrformer_s", 0]}}, 8)
    slurm.launch("compare", environment)
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from simulated_slurm import EARLY, END, HERE, RESERVE, SESSION, STATE, Simulation

REPEATS = 2                                       # of the latency measurement; 30 on the GPU


class HRSimulation(Simulation):
    """The fake commands with a ``python`` for the commands of this study, on the CPU only."""

    def __init__(self, root: Path, events: Mapping[str, Mapping[str, Any]], threads: int) -> None:
        super().__init__(root, events, "cpu", threads)
        self._script(root / "prefix" / "bin" / "python", f"""export PYTHONPATH="{HERE / 'guard'}:{HERE}:$PYTHONPATH"
export OMP_NUM_THREADS={threads} CUDA_VISIBLE_DEVICES=""
exec "{sys.executable}" "{__file__}" "$@\"""")

    def launch(self, mode: str, environment: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
        """``bash slurm/launch_hr_small.sh MODE`` with the fake commands in front of the PATH."""
        env = {**os.environ, STATE: str(self.root), "SPOTIFLOW_PREFIX": str(self.root / "prefix"), "SITE_ENV": "/none",
               "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}", "GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test",
               "IRIS": "/none", **environment}
        return subprocess.run(["bash", str(HERE.parent / "slurm" / "launch_hr_small.sh"), mode], env=env, text=True,
                              capture_output=True, stdin=subprocess.DEVNULL, check=False)


def jumping_clock(event: Mapping[str, Any], session: str) -> None:
    """Let the time of this process jump near the end of its job once the named fit has saved a state of this job, or
    another ``file`` of the event."""
    from bragg_spotiflow.hr_small.settings import load_study

    saved, real, moved = load_study().layout.fit_dir(*event["fit"]) / event.get("file", "resume.json"), time.time, [0.0]
    before = saved.stat().st_mtime_ns if saved.is_file() else None

    def now() -> float:
        if not moved[0] and saved.is_file() and saved.stat().st_mtime_ns != before:
            if event["event"] == "crash":
                os._exit(1)
            left = EARLY if event["event"] == "signal" else RESERVE
            moved[0] = float(os.environ[END]) - left - real()
            (Path(os.environ[STATE]) / f"jump-{session}").write_text(str(moved[0]))
            if event["event"] == "signal":
                os.killpg(os.getpgid(0), signal.SIGUSR1)                 # the harder case: every process gets it
        return real() + moved[0]

    time.time = now


def few_repeats() -> None:
    """Measure latencies with few repeats; a CPU needs seconds for one frame.

    .. code-block:: python

        few_repeats()
    """
    from functools import partial

    from bragg_spotiflow.hr_small import predict

    predict.latency_rows = partial(predict.latency_rows, repeats=REPEATS)


def python(words: list[str]) -> int:
    """``python -c CODE`` or ``python -m bragg_spotiflow.hr_small ...`` with the stand-ins of the tests."""
    if words[0] == "-c":
        exec(words[1], {"__name__": "__main__"})
        return 0
    if words[:2] != ["-m", "bragg_spotiflow.hr_small"]:
        raise SystemExit(f"unexpected command {words}")
    import bragg_spotiflow.hr_small.__main__ as commands

    words, session = words[2:], os.environ.get(SESSION)
    if words[:2] == ["run", "gpu"]:
        few_repeats()
        words = ["cpu" if w == "cuda" else w for w in words]
        event = json.loads((Path(os.environ[STATE]) / "events.json").read_text()).get(session)
        if event:
            jumping_clock(event, session)
    return commands.main(words)


if __name__ == "__main__":
    raise SystemExit(python(sys.argv[1:]))
