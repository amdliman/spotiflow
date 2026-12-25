"""Round 3 command line: ``python -m bragg_spotiflow.round3 ACTION`` (wrapped by ``slurm/launch_round3.sh``).

Stages: ``checks``, ``calibrate``, ``train``, ``validate``, ``fcunet-prepare``, ``fcunet``, ``lock``, ``test``,
``final``. Others: ``env``, ``pending``, ``limits``, ``status``, ``authorize``, ``make-smoke``.

Exit codes: 75 training paused (resumable), 76 the GPU ceiling cannot pay for the matched fits, 77 the FCU-Net
benchmark is blocked (Spotiflow stages are not affected).

.. code-block:: bash

    python -m bragg_spotiflow.round3 checks --workers 64
    python -m bragg_spotiflow.round3 train --seed 0 --device cuda --job-start 1767000000 --job-end 1767011700
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time

from bragg_spotiflow.config import write_json
from bragg_spotiflow.round3 import stages
from bragg_spotiflow.round3.settings import load_settings, utc

EXIT_PAUSED, EXIT_INFEASIBLE, EXIT_BLOCKED = 75, 76, 77
STAGES = ("checks", "calibrate", "train", "validate", "fcunet-prepare", "fcunet", "lock", "test", "final")


def main(argv: list[str] | None = None) -> int:
    """Run one action and return its exit code.

    .. code-block:: python

        main(["status"])
    """
    p = argparse.ArgumentParser(prog="bragg_spotiflow.round3")
    p.add_argument("action", choices=[*STAGES, "env", "pending", "limits", "status", "authorize", "make-smoke"])
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 2) // 2)))
    p.add_argument("--cpus", type=int, default=None, help="hardware threads for TensorFlow processes")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--job-start", type=float, default=None, help="Unix time at which the GPU was allocated")
    p.add_argument("--job-end", type=float, default=None, help="Unix time at which the allocation ends")
    p.add_argument("--gpu-hours", type=float, default=None, help="authorize: ceiling of calibration plus six fits")
    a = p.parse_args(argv)
    s = load_settings(a.config)
    s.layout.root.mkdir(parents=True, exist_ok=True)
    cpus, start = a.cpus or a.workers, a.job_start or time.time()

    if a.action == "env":
        from bragg_spotiflow.prepare import environment_report

        rep = environment_report(s.v2)
        write_json(s.layout.root / "logs" / "environment" / f"env_{os.environ.get('SLURM_JOB_ID', 'local')}.json", rep)
        print(json.dumps(rep, indent=2))
    elif a.action == "make-smoke":
        from bragg_spotiflow.round3.smoke import make_smoke

        for k, v in make_smoke(s).items():
            print(f"export {k}={v}")
    elif a.action == "pending":
        print(" ".join(stages.pending(s)))
    elif a.action == "limits":
        # For the launcher: seconds of the calibration job and of one training job.
        from bragg_spotiflow.round3.plan import gpu_ceiling, ledger_seconds

        calibration = 60 * int(s.r3["budget"]["calibration_minutes"])
        used = max(calibration, ledger_seconds(s, "calibration")) if not s.layout.plan_path.is_file() else (
            ledger_seconds(s, "calibration"))
        cap = (3600 * gpu_ceiling(s) - used) / int(s.r3["budget"]["jobs"])
        print(calibration, *(int(max(0, cap - ledger_seconds(s, f"train-s{k}"))) for k in s.r3["seeds"]))
    elif a.action == "status":
        print(json.dumps(stages.summary(s), indent=2, default=str))
    elif a.action == "authorize":
        if not a.gpu_hours or a.gpu_hours <= 0:
            p.error("authorize needs --gpu-hours H (ceiling of calibration plus all six fits)")
        with open(s.layout.root / "authorization.jsonl", "a") as fh:
            fh.write(json.dumps({"utc": utc(), "gpu_hours": a.gpu_hours, "user": getpass.getuser()}) + "\n")
        print(f"GPU ceiling of calibration and training: {a.gpu_hours} h")
    else:
        return run_stage(s, a, cpus, start)
    return 0


def run_stage(s: "stages.Settings", a: argparse.Namespace, cpus: int, start: float) -> int:
    """Run one stage of the chain and print its record.

    .. code-block:: python

        run_stage(s, args, cpus=128, start=time.time())
    """
    from bragg_spotiflow.round3 import fcunet, plan
    from bragg_spotiflow.train import decode_pool

    try:
        if a.action == "checks":
            out = stages.checks(s, a.workers)
        elif a.action == "calibrate":
            plan.run_calibration(s, a.device, start, a.workers)
            out = stages.mark(s, "calibrate")
        elif a.action == "train":
            out = plan.run_training(s, a.seed, a.device, start, a.job_end or start + 86_400, a.workers)
            if out["status"] != "complete":
                print(json.dumps(out, indent=2))
                return EXIT_PAUSED
            stages.mark(s, f"train-s{a.seed}")
        elif a.action == "validate":
            out = stages.validate_spotiflow(s, a.workers)
        elif a.action == "fcunet-prepare":
            fcunet.prepare(s, cpus)
            out = stages.mark(s, "fcunet-prepare")
        elif a.action == "fcunet":
            with plan.gpu_time(s, "fcunet", start), decode_pool(a.workers) as pool:
                fcunet.accept(s, a.device, pool)
                if fcunet.route(s) == "gpu":
                    fcunet.infer(s, "validation", a.device, pool)
            out = stages.mark(s, "fcunet", route=fcunet.route(s))
        elif a.action == "lock":
            out = stages.lock_stage(s, a.workers, cpus)
        elif a.action == "test":
            with plan.gpu_time(s, "test", start):
                out = stages.test_inference(s, a.device, a.workers)
        else:
            out = stages.final(s, a.workers, cpus)
    except fcunet.Blocked as exc:
        print(f"FCU-Net benchmark blocked: {exc}\nSpotiflow stages are not affected; repair the comparator and run the "
              "launcher again.", file=sys.stderr)
        return EXIT_BLOCKED
    except plan.InfeasibleBudget as exc:
        print(exc, file=sys.stderr)
        return EXIT_INFEASIBLE
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
