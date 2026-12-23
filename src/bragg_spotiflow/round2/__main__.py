"""Round 2 command line: ``python -m bragg_spotiflow.round2 ACTION`` (wrapped by ``slurm/launch_round2.sh``).

Actions: ``env``, ``audit``, ``train``, ``evaluate``, ``report``, ``status``, ``budget``, ``authorize``,
``make-smoke``.

.. code-block:: bash

    python -m bragg_spotiflow.round2 audit --workers 64
    python -m bragg_spotiflow.round2 train --device cuda --job-start 1767000000 --job-end 1767010800
    python -m bragg_spotiflow.round2 evaluate --device cpu --workers 64
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time

from bragg_spotiflow.config import write_json
from bragg_spotiflow.round2.settings import load_settings

EXIT_PAUSED, EXIT_INFEASIBLE = 75, 76


def main(argv: list[str] | None = None) -> int:
    """Run one action; exit code 75 = training paused (resumable), 76 = the budget cannot pay for the comparison.

    .. code-block:: python

        main(["status"])
    """
    p = argparse.ArgumentParser(prog="bragg_spotiflow.round2")
    p.add_argument("action", choices=["env", "audit", "train", "evaluate", "report", "status", "budget", "authorize",
                                      "make-smoke"])
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=max(1, min(32, (os.cpu_count() or 2) - 1)))
    p.add_argument("--device", default="cpu")
    p.add_argument("--job-start", type=float, default=None, help="train: Unix time at which the GPU was allocated")
    p.add_argument("--job-end", type=float, default=None, help="train: Unix time at which the allocation ends")
    p.add_argument("--gpu-hours", type=float, default=None, help="authorize: total GPU cap of this round")
    p.add_argument("--sample", type=int, default=None, help="audit: check only about this many stacks per run")
    p.add_argument("--notebook", action="store_true", help="report: also execute the results notebook")
    a = p.parse_args(argv)
    s = load_settings(a.config)
    s.layout.root.mkdir(parents=True, exist_ok=True)

    if a.action == "env":
        from bragg_spotiflow.prepare import environment_report

        rep = environment_report(s.v2)
        write_json(s.layout.logs / "environment" / f"env_{os.environ.get('SLURM_JOB_ID', 'local')}.json", rep)
        print(json.dumps(rep, indent=2))
    elif a.action == "make-smoke":
        from bragg_spotiflow.round2.smoke import make_smoke

        for k, v in make_smoke(s).items():
            print(f"export {k}={v}")
    elif a.action == "authorize":
        from bragg_spotiflow.round2.ledger import used_seconds, utc

        if not a.gpu_hours or a.gpu_hours <= 0:
            p.error("authorize needs --gpu-hours H (total GPU cap of this round)")
        with open(s.layout.root / "authorization.jsonl", "a") as fh:
            fh.write(json.dumps({"utc": utc(), "gpu_hours": a.gpu_hours, "user": getpass.getuser(),
                                 "used_seconds": used_seconds(s)}) + "\n")
        print(f"GPU cap of this round: {a.gpu_hours} h")
    elif a.action == "budget":
        from bragg_spotiflow.round2.ledger import authorized_hours, used_seconds

        cap = authorized_hours(s)
        # One line for the launcher: seconds left, cap in hours, stage reached.
        stage = "locked" if s.layout.lock_path.is_file() else "trained" if (
            s.layout.root / "training.json").is_file() else "planned" if s.layout.plan_path.is_file() else "new"
        print(int(max(0, 3600 * cap - used_seconds(s))), cap, stage)
    elif a.action == "audit":
        from bragg_spotiflow.round2.evaluate import audit_stage

        rec = audit_stage(s, a.workers, a.sample)
        print(json.dumps({k: rec[k] for k in ("sources", "strength_scale", "v2_baseline")}, indent=2, default=str))
    elif a.action == "train":
        from bragg_spotiflow.prepare import environment_report
        from bragg_spotiflow.round2.ledger import authorized_hours
        from bragg_spotiflow.round2.plan import InfeasibleBudget, run_gpu_job

        environment_report(s.v2)
        start = a.job_start or time.time()
        try:
            rec = run_gpu_job(s, a.device, start, a.job_end or start + 3600 * authorized_hours(s), a.workers)
        except InfeasibleBudget as exc:
            print(exc, file=sys.stderr)
            return EXIT_INFEASIBLE
        print(json.dumps(rec, indent=2, default=str))
        return EXIT_PAUSED if rec["status"] == "paused" else 0
    elif a.action == "evaluate":
        from bragg_spotiflow.round2.evaluate import evaluate_stage

        for line in evaluate_stage(s, a.device, a.workers):
            print(time.strftime("%H:%M:%S"), "done:", line, flush=True)
    elif a.action == "report":
        from bragg_spotiflow.round2.report import build_report

        print(build_report(s, execute_notebook=a.notebook))
    elif a.action == "status":
        from bragg_spotiflow.round2.report import status_text

        print(status_text(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
