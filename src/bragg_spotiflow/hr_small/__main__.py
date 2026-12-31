"""Commands of the study. ``slurm/launch_hr_small.sh`` calls ``launch``; its jobs call ``run``.

.. code-block:: bash

    python -m bragg_spotiflow.hr_small launch status
    python -m bragg_spotiflow.hr_small run post --workers 64
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from bragg_spotiflow.hr_small.settings import HRStudy, gpu_limit, load_study
from bragg_spotiflow.rotated.guard import ClosedData
from bragg_spotiflow.round7.budget import BudgetError
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused


def run_gpu(s: HRStudy, device: str, hours: str | None, project: float | None = None) -> int:
    """The GPU job. It needs the reservation of the launcher; only the synthetic study works without one.

    ``project`` holds the GPU-seconds that the project had left when the job was requested, if they are known.

    .. code-block:: python

        run_gpu(load_study(), "cuda", "7", 14400.0)
    """
    from bragg_spotiflow.hr_small import budget as B

    cap = B.cap_seconds(hours, gpu_limit(s.cfg["resources"]["gpu_hours_ceiling"]))
    if project is not None and not (math.isfinite(project) and project >= 0):
        raise BudgetError(f"--project-seconds must be a number of seconds, not {project}")
    if s.cfg.get("smoke") and not os.environ.get(B.TOKEN):
        start = time.time()
        grant = {"start": start, "deadline": start + cap, "cap": cap, "charged_before": 0.0, "job": "synthetic",
                 "token": None}
    else:
        grant = B.authorize_runner(s.layout.budget, cap, B.Scheduler(), os.environ,
                                   float(s.cfg["resources"]["exit_reserve_seconds"]))
    from bragg_spotiflow.hr_small import gpu

    return gpu.run_gpu(s, device, grant | {"project": project})


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run one command.

    .. code-block:: python

        main(["launch", "compare", "--dry-run"])
    """
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.hr_small")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("mode", choices=("compare", "status"))
    start.add_argument("--preflight", action="store_true")
    start.add_argument("--dry-run", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("step", choices=("prepare", "gpu", "post"))
    run.add_argument("--workers", type=int, default=None)
    run.add_argument("--device", default="cuda")
    run.add_argument("--project-seconds", type=float, default=None)
    for p in (start, run):
        p.add_argument("--gpu-hours", default=None)
    args = parser.parse_args(argv)
    try:
        s = load_study()
        if args.command == "launch":
            from bragg_spotiflow.hr_small import launch

            if args.mode == "status":
                print(json.dumps(launch.status(s), indent=2))
            else:
                launch.launch(s, args.preflight, args.dry_run, args.gpu_hours)
            return 0
        if args.step == "gpu":
            return run_gpu(s, args.device, args.gpu_hours, args.project_seconds)
        # One process per physical core of the allocation.
        workers = args.workers or max(1, len(os.sched_getaffinity(0)) // 2)
        if args.step == "prepare":
            from bragg_spotiflow.hr_small.prepare import run_prepare

            print(json.dumps(run_prepare(s, workers)))
        else:
            from bragg_spotiflow.hr_small.evaluate import run_post

            run_post(s, workers)
            print((s.package / "report.md").read_text())
    except (Refused, Blocked, BudgetError, ClosedData) as err:
        print(err, file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
