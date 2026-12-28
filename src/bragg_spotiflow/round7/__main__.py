"""Commands of Round 7. ``slurm/launch_round7.sh`` calls ``launch``; its jobs call ``run``.

.. code-block:: bash

    python -m bragg_spotiflow.round7 launch status
    python -m bragg_spotiflow.round7 run recount --radius 1.5 --draws 0 --workers 8      # needs no GPU
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from bragg_spotiflow.round7.settings import Settings, load_settings


def run_gpu(s: Settings, device: str, hours: float | None, stages: list[str]) -> int:
    """The GPU job. It needs the allocation and the reservation of the launcher; only the miniature runs freely.

    Returns 0, 75 (paused, resumable) or 76 (the complete comparison does not fit the balance).

    .. code-block:: python

        run_gpu(load_settings(), "cuda", 6, ["main"])
    """
    from bragg_spotiflow.round7 import budget as B
    from bragg_spotiflow.round7 import gpu

    cap = B.cap_seconds(hours, float(s.r7["resources"]["gpu_hours_ceiling"]))
    if s.r7.get("smoke") and device == "cpu":
        start = time.time()
        grant = {"start": start, "deadline": start + cap, "cap": cap, "charged_before": 0.0, "job": "miniature",
                 "token": None}
    else:
        grant = B.authorize_runner(s.layout.budget, cap, B.Scheduler(), os.environ,
                                   float(s.r7["resources"]["exit_reserve_seconds"]))
    return gpu.run_gpu(s, device, grant, stages)


def run_cpu(s: Settings, step: str, workers: int, args: argparse.Namespace) -> int:
    """The CPU jobs: ``prepare``, ``post`` and ``recount``.

    .. code-block:: python

        run_cpu(load_settings(), "post", 60, args)
    """
    if step == "recount":
        from bragg_spotiflow.round7.recount import recount

        table = recount(s, workers, args.radius, args.budget, args.draws)
        print(table[table["scope"] == "ZF"].to_string(index=False))
        return 0
    if step == "prepare":
        from bragg_spotiflow.round7.prepare import run_prepare

        print(json.dumps(run_prepare(s, workers)))
        if "Mixed-wide" in args.stages:
            from bragg_spotiflow.round7.extensions import prepare_wide

            print(json.dumps(prepare_wide(s, workers), default=str))
        return 0
    from bragg_spotiflow.round7.post import run_post

    return 0 if run_post(s, workers, args.stages)["verified"] else 1


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run one command.

    .. code-block:: python

        main(["launch", "preflight", "--gpu-hours", "6"])
    """
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.round7")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("mode", choices=("all", "preflight", "status", "recount", "extensions"))
    start.add_argument("--gpu-hours", default=None)
    start.add_argument("--dry-run", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("step", choices=("prepare", "gpu", "post", "recount"))
    run.add_argument("--stages", type=lambda x: x.split(","), default=["main"])
    run.add_argument("--workers", type=int, default=None)
    run.add_argument("--device", default="cuda")
    run.add_argument("--gpu-hours", default=None)
    for name, kind in (("--radius", float), ("--budget", float), ("--draws", int)):
        run.add_argument(name, type=kind, default=None)
    sub.add_parser("make-smoke").add_argument("folder", type=Path)
    sub.add_parser("check-smoke")
    args, rest = parser.parse_known_args(argv)
    if rest and not (args.command == "launch" and args.mode == "recount"):
        parser.error(f"unknown arguments: {' '.join(rest)}")
    if args.command == "make-smoke":
        from bragg_spotiflow.round7.smoke import make_smoke

        for key, value in make_smoke(args.folder).items():
            print(f"export {key}={value}")
        return 0
    from bragg_spotiflow.round7.census import Blocked

    s = load_settings()
    if args.command == "launch":
        from bragg_spotiflow.round7 import budget, launch

        try:
            if args.mode == "status":
                print(json.dumps(launch.status(s), indent=2))
            else:
                launch.launch(s, args.mode, args.gpu_hours, args.dry_run, launch.recount_options(rest))
        except (launch.Refused, budget.BudgetError, Blocked) as err:
            print(err, file=sys.stderr)
            return 2
    elif args.command == "run":
        try:
            if args.step == "gpu":
                return run_gpu(s, args.device, args.gpu_hours, args.stages)
            # Half of the hardware threads: one process per physical core.
            workers = args.workers or max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) // 2)
            return run_cpu(s, args.step, workers, args)
        except Blocked as err:
            print(f"blocked: {err}", file=sys.stderr, flush=True)
            return 3
    else:
        from bragg_spotiflow.round7.smoke import check_smoke

        print(json.dumps(check_smoke(s), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
