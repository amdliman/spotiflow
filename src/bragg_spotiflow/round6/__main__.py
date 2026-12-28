"""Commands of Round 6. ``slurm/launch_round6.sh`` calls ``launch``; the two jobs call ``run-gpu`` and ``run-cpu``.

.. code-block:: bash

    python -m bragg_spotiflow.round6 launch status
    python -m bragg_spotiflow.round6 score --system MS16 --seed 0 --workers 6      # validation, without a GPU
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

from bragg_spotiflow.config import write_json
from bragg_spotiflow.round6 import budget, launch
from bragg_spotiflow.round6.settings import Settings, fit_name, load_settings, receipt, utc, write_receipt


def score(s: Settings, system: str, seed: int, workers: int) -> None:
    """Match a fit on validation: the ranked points and the cutoff that the lock needs.

    .. code-block:: python

        score(s, "MS4", 0, 6)
    """
    from bragg_spotiflow.round6 import scoring
    from bragg_spotiflow.train import decode_pool

    unit = f"events-{fit_name(system, seed)}-validation"
    if receipt(s, unit) is not None:
        return
    if receipt(s, f"proposals-{fit_name(system, seed)}-validation", hashes=True) is None:
        raise RuntimeError(f"{fit_name(system, seed)} has no valid validation proposals")
    with decode_pool(workers) as pool:
        scoring.score_events(s, system, seed, scoring.context(s, "validation", pool), pool)
    folder = scoring.result_folder(s, system, seed, "validation")
    write_receipt(s, unit, "evaluation", [folder / "events.parquet", folder / "points.json"])


def run_gpu(s: Settings, device: str, hours: float | None) -> int:
    """The GPU job. Production needs the allocation and the reservation of the launcher; only the miniature runs freely.

    Returns 0, 75 (paused, resumable) or 76 (no complete comparison fits).
    """
    from bragg_spotiflow.round6.gpu import INFEASIBLE, PAUSED, GpuJob, Infeasible, Paused

    cap = budget.cap_seconds(hours, float(s.r6["resources"]["gpu_hours_ceiling"]))
    if s.r6.get("smoke") and device == "cpu":
        start = time.time()
        grant: dict[str, Any] = {"start": start, "deadline": start + cap, "cap": cap, "charged_before": 0.0,
                                 "job": "miniature", "token": None}
    else:
        grant = budget.authorize_runner(s.layout.budget, cap, budget.Scheduler(), os.environ,
                                        float(s.r6["resources"]["exit_reserve_seconds"]))
    try:
        GpuJob(s, device, grant).run()
    except Paused as pause:
        print(f"paused: {pause}. The launch command resumes from here within the remaining balance", flush=True)
        return PAUSED
    except Infeasible as blocked:
        print(f"not feasible: {blocked}", flush=True)
        return INFEASIBLE
    return 0


def run_cpu(s: Settings, workers: int) -> dict[str, Any]:
    """Everything after the lock: test labels, scoring, decision, figures, package, independent recount.

    .. code-block:: python

        run_cpu(load_settings(), 6)["verified"]
    """
    from bragg_spotiflow.round6 import evaluate, export
    from bragg_spotiflow.round6.lock import verify_lock
    from bragg_spotiflow.round6.recount import recount

    s.layout.logs.mkdir(parents=True, exist_ok=True)

    def stage(text: str) -> None:
        print(f"[{utc()}] {text}", flush=True)
        with open(s.layout.logs / "cpu_stages.jsonl", "a") as fh:
            fh.write(json.dumps({"utc": utc(), "time": time.time(), "stage": text,
                                 "job": os.environ.get("SLURM_JOB_ID")}) + "\n")

    lock = verify_lock(s)
    if receipt(s, "gpu-complete", hashes=True) is None:
        raise RuntimeError("the GPU work is not complete; an incomplete comparison is not evaluated")
    s.layout.statistics.mkdir(parents=True, exist_ok=True)
    stage("test labels")
    write_json(s.layout.statistics / "test_labels.json", evaluate.open_test_labels(
        s, int(s.r6["resources"]["cpu_cpus"]) // 2))
    stage("scoring and bootstrap")
    evaluate.score_all(s, lock, workers)
    stage("paired comparison and decision")
    evaluate.analyze(s, lock, workers)
    stage("heatmap diagnostics")
    export.diagnostics(s, lock, workers)
    stage("examples, figures and package")
    package = export.export(s, workers)
    stage("independent recount")
    result = recount(s, package, workers)
    record = export.mark_verified(s, package, result)
    write_json(s.layout.statistics / "verification.json", record)
    if record["verified"]:
        write_receipt(s, "verified", "export", [s.layout.statistics / "verification.json"],
                      {"lock": lock["content_sha256"]})
    stage(f"{'verified' if record['verified'] else 'NOT verified'}: {record['folder']} and {record['zip']}")
    for problem in record["problems"]:
        print(f"  problem: {problem}", flush=True)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.round6")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("launch")
    start.add_argument("mode", choices=launch.MODES)
    start.add_argument("--gpu-hours", default=None)
    start.add_argument("--dry-run", action="store_true")
    gpu = sub.add_parser("run-gpu")
    gpu.add_argument("--device", default="cuda")
    gpu.add_argument("--gpu-hours", default=None)
    sub.add_parser("run-cpu").add_argument("--workers", type=int, default=None)
    one = sub.add_parser("score")
    one.add_argument("--system", required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--workers", type=int, default=4)
    sub.add_parser("make-smoke")
    sub.add_parser("check-smoke")
    args = parser.parse_args(argv)
    s = load_settings()
    if args.command == "launch":
        if args.mode == "status":
            print(json.dumps(launch.status(s), indent=2))
            return 0
        try:
            launch.launch(s, args.mode, args.gpu_hours, args.dry_run)
        except (launch.Refused, budget.BudgetError) as err:
            print(err, file=sys.stderr)
            return 2
    elif args.command == "run-gpu":
        return run_gpu(s, args.device, args.gpu_hours)
    elif args.command == "run-cpu":
        return 0 if run_cpu(s, args.workers or int(s.r6["resources"]["test_processes"]))["verified"] else 1
    elif args.command == "score":
        score(s, args.system, args.seed, args.workers)
    elif args.command == "make-smoke":
        from bragg_spotiflow.round6.smoke import make_smoke
        for key, value in make_smoke(s).items():
            print(f"export {key}={value}")
    else:
        from bragg_spotiflow.round6.smoke import check_smoke
        print(json.dumps(check_smoke(s), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
