"""Commands of Round B. ``slurm/launch_roundb.sh`` calls ``launch``; its jobs call ``run``.

.. code-block:: bash

    python -m bragg_spotiflow.roundb launch status
    python -m bragg_spotiflow.roundb run post --stages context --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.roundb.parents import NotReady
from bragg_spotiflow.roundb.settings import DEFAULT, RoundB, load_roundb


def run_gpu(b: RoundB, device: str, hours: str | None, stages: list[str]) -> int:
    """The GPU job. It needs the reservation of the launcher; only the synthetic run works without one, on the CPU.

    .. code-block:: python

        run_gpu(load_roundb(), "cuda", "3", ["context"])
    """
    from bragg_spotiflow.roundb import budget as B
    from bragg_spotiflow.roundb import work

    cap = B.cap_seconds(hours, float(b.cfg["resources"]["gpu_hours_ceiling"]))
    if b.a.r7.get("smoke") and device == "cpu":
        start = time.time()
        grant = {"start": start, "deadline": start + cap, "cap": cap, "charged_before": 0.0, "job": "miniature",
                 "token": None}
    else:
        grant = B.authorize_runner(b.s.layout.budget, cap, B.Scheduler(), os.environ,
                                   float(b.cfg["resources"]["exit_reserve_seconds"]))
    return work.run_gpu(b, device, grant, stages)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run one command.

    .. code-block:: python

        main(["launch", "all", "--stages", "ranking,refine", "--dry-run"])
    """
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.roundb")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("mode", choices=("all", "preflight", "status"))
    start.add_argument("--dry-run", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("step", choices=("plan", "prepare", "gpu", "post"))
    run.add_argument("--workers", type=int, default=None)
    run.add_argument("--device", default="cuda")
    for p in (start, run):
        p.add_argument("--stages", type=lambda x: x.split(","), default=["auto"])
        p.add_argument("--gpu-hours", default=None)
        p.add_argument("--approve", default="", help="the PI's reason to run a stage that Round A does not support")
        p.add_argument("--config", type=Path, default=None, help="default: BRAGG_ROUNDB_CONFIG or configs/roundb.yaml")
    small = sub.add_parser("make-smoke")
    small.add_argument("folder", type=Path)
    small.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args(argv)
    if args.command == "make-smoke":
        from bragg_spotiflow.roundb.smoke import make_smoke

        for key, value in make_smoke(args.folder, args.config).items():
            print(f"export {key}={value}")
        return 0
    from bragg_spotiflow.round7.budget import BudgetError
    from bragg_spotiflow.round7.launch import Refused

    b = load_roundb(args.config)
    try:
        if args.command == "launch":
            from bragg_spotiflow.roundb import launch

            if args.mode == "status":
                print(json.dumps(launch.status(b), indent=2))
            else:
                launch.launch(b, args.mode, args.stages, args.gpu_hours, args.dry_run, args.approve)
            return 0
        from bragg_spotiflow.roundb import work

        if args.step == "gpu":
            return run_gpu(b, args.device, args.gpu_hours, args.stages)
        workers = args.workers or work.cpu_workers()
        if args.step == "plan":
            from bragg_spotiflow.roundb.parents import resolve

            print(json.dumps(resolve(b, args.stages, args.approve)["requested"], indent=2))
        elif args.step == "prepare":
            print(json.dumps(work.run_prepare(b, workers), default=str))
        else:
            work.run_post(b, args.stages, workers)
            print((b.root / "report.md").read_text())
    except (Refused, NotReady, Blocked, BudgetError) as err:
        print(err, file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
