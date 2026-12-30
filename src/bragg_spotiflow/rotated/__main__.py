"""Commands of the rotated study. ``slurm/launch_rotated.sh`` calls ``launch``; its jobs call ``run``.

.. code-block:: bash

    python -m bragg_spotiflow.rotated launch status
    python -m bragg_spotiflow.rotated run post --mode compare --workers 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from bragg_spotiflow.rotated.guard import ClosedData
from bragg_spotiflow.rotated.settings import MODES, Study, gpu_limit, load_study
from bragg_spotiflow.round7.budget import BudgetError
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused


def run_gpu(s: Study, device: str, hours: str | None) -> int:
    """The GPU job. It needs the reservation of the launcher; only the synthetic run works without one.

    .. code-block:: python

        run_gpu(load_study(), "cuda", "8")
    """
    from bragg_spotiflow.roundb import budget as B

    cap = B.cap_seconds(hours, gpu_limit(s.cfg["resources"]["gpu_hours_ceiling"]))
    if s.cfg.get("smoke") and not os.environ.get(B.TOKEN):
        start = time.time()
        grant = {"start": start, "deadline": start + cap, "cap": cap, "charged_before": 0.0, "job": "synthetic",
                 "token": None}
    else:
        grant = B.authorize_runner(s.layout.budget, cap, B.Scheduler(), os.environ,
                                   float(s.cfg["resources"]["exit_reserve_seconds"]))
    from bragg_spotiflow.rotated import gpu

    return gpu.run_gpu(s, device, grant)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run one command.

    .. code-block:: python

        main(["launch", "compare", "--dry-run"])
    """
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.rotated")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("mode", choices=(*MODES, "status"))
    start.add_argument("--preflight", action="store_true")
    start.add_argument("--dry-run", action="store_true")
    start.add_argument("--authorize", default="", metavar="PHRASE", help="opens the test families for the confirmation")
    run = sub.add_parser("run")
    run.add_argument("step", choices=("prepare", "gpu", "post"))
    run.add_argument("--mode", choices=MODES, default="compare")
    run.add_argument("--workers", type=int, default=None)
    run.add_argument("--device", default="cuda")
    for p in (start, run):
        p.add_argument("--gpu-hours", default=None)
    args = parser.parse_args(argv)
    try:
        if args.command == "launch":
            from bragg_spotiflow.rotated import launch

            if args.mode == "status":
                print(json.dumps(launch.status(load_study()), indent=2))
            else:
                launch.launch(load_study(mode=args.mode), args.preflight, args.dry_run, args.authorize, args.gpu_hours)
            return 0
        s = load_study(mode=args.mode)
        if args.step == "gpu":
            return run_gpu(s, args.device, args.gpu_hours)
        # A whole node: one process per physical core.
        workers = args.workers or max(1, len(os.sched_getaffinity(0)) // 2)
        if args.step == "prepare":
            from bragg_spotiflow.rotated.prepare import run_prepare

            print(json.dumps(run_prepare(s, workers)))
        else:
            from bragg_spotiflow.rotated.evaluate import run_post

            run_post(s, workers)
            print((s.package / "report.md").read_text())
    except (Refused, Blocked, BudgetError, ClosedData) as err:
        print(err, file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
