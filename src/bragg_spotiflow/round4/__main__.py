"""Commands of Round 4. The launcher uses ``pending``, ``request``, ``run-gpu``, ``run-cpu`` and ``account``.

.. code-block:: bash

    python -m bragg_spotiflow.round4 plan                 # forecast of GPU hours per unit
    python -m bragg_spotiflow.round4 status
    python -m bragg_spotiflow.round4 make-smoke           # prints the environment of an isolated end-to-end run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round4 import accounting
from bragg_spotiflow.round4.settings import Settings, load_settings, receipt, utc, write_receipt

PAUSED, INFEASIBLE = 75, 76


def verified(s: Settings) -> bool:
    """Whether the handoff was built, recounted and marked under the present lock."""
    record = receipt(s, "verified")
    if record is None or not s.layout.lock_path.is_file():
        return False
    return record["record"].get("lock") == read_json(s.layout.lock_path)["content_sha256"]


def pending(s: Settings) -> list[str]:
    """Allocations still needed: ``gpu`` and/or ``cpu``.

    .. code-block:: python

        pending(load_settings())      # ['gpu', 'cpu'] before anything ran
    """
    out = ["gpu"] if accounting.remaining(s)["worst"] > 0 else []
    return out + ([] if verified(s) else ["cpu"])


def run_cpu(s: Settings, workers: int) -> dict[str, Any]:
    """Test labels, matching, bootstrap, decisions, export, independent recount and verification.

    .. code-block:: python

        run_cpu(load_settings(), 24)["verified"]
    """
    from bragg_spotiflow.round4 import evaluate, export
    from bragg_spotiflow.round4.lock import verify_lock
    from bragg_spotiflow.round4.recount import recount

    def stage(text: str) -> None:
        print(f"[{utc()}] {text}", flush=True)

    lock = verify_lock(s)
    folder = evaluate.statistics_folder(s)
    folder.mkdir(parents=True, exist_ok=True)
    stage("test labels")
    write_json(folder / "test_labels.json", evaluate.open_test_labels(s, workers))
    stage("matching")
    evaluate.score_tests(s, lock, workers)
    stage("bootstrap")
    evaluate.bootstrap(s, lock, workers)
    stage("decisions")
    evaluate.analyze(s, lock, workers)
    stage("export")
    package = export.export(s)
    stage("independent recount")
    result = recount(s, min(workers, 8))
    write_json(folder / "recount.json", result)
    record = export.mark_verified(s, package, result)
    write_json(folder / "verification.json", record)
    write_receipt(s, "verified", "export", [folder / "verification.json"],
                  {"lock": lock["content_sha256"], "verified": record["verified"]})
    stage(f"{'verified' if record['verified'] else 'NOT verified'}: {record['folder']} and {record['zip']}")
    return record


def status(s: Settings) -> dict[str, Any]:
    """Finished units, remaining hours and the decision if there is one."""
    stages = sorted(p.stem for p in s.layout.stages.glob("*.json")) if s.layout.stages.is_dir() else []
    analysis = s.layout.evaluation / "statistics" / "analysis.json"
    out: dict[str, Any] = {"root": str(s.layout.root), "finished_units": len(stages),
                           "gpu_hours": accounting.request_seconds(s), "pending": pending(s),
                           "handoff": str(s.package) if s.package.is_dir() else None}
    for name, path, key in (("parent", s.layout.parent_path, "parent"),
                            ("challenger", s.layout.selection_path, "challenger")):
        out[name] = read_json(path)[key] if path.is_file() else None
    if analysis.is_file():
        out["decision"] = read_json(analysis)["decision"]["decision"]
    out["fits_paused"] = sorted(p.parent.name for p in s.layout.fits.glob("*/status.json"))
    return out


def plan(s: Settings) -> None:
    """Print the forecast and the walltime the launcher would request now."""
    path = s.layout.root / "preflight.json"
    timing = read_json(path)["timing"] if path.is_file() else accounting.prior_timing()
    f = accounting.forecast(s, timing, int(s.r4["resources"]["train_frames"]))
    request = accounting.request_seconds(s)
    print(f"timing: {timing.get('source', 'measured in the first GPU job')}")
    for unit in f["units"]:
        print(f"  {unit['unit']:<28} {unit['hours']:6.2f} h{'  (conditional)' if unit['conditional'] else ''}")
    print(f"expected {f['expected_gpu_hours']:.1f} GPU-h, worst case {f['worst_gpu_hours']:.1f} GPU-h, "
          f"ceiling {f['ceiling_gpu_hours']:.0f} GPU-h; next GPU request {request['seconds'] / 3600:.2f} h "
          f"(used so far {request['used_hours']:.2f} h)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.round4")
    sub = parser.add_subparsers(dest="command", required=True)
    gpu = sub.add_parser("run-gpu")
    gpu.add_argument("--device", default="cuda")
    gpu.add_argument("--job-start", type=float, default=None)
    gpu.add_argument("--job-end", type=float, default=None)
    gpu.add_argument("--workers", type=int, default=None)
    cpu = sub.add_parser("run-cpu")
    cpu.add_argument("--workers", type=int, default=None)
    coverage = sub.add_parser("coverage")
    coverage.add_argument("--split", choices=("train", "validation"), required=True)
    score = sub.add_parser("score")
    score.add_argument("--arm", required=True)
    score.add_argument("--seed", type=int, required=True)
    score.add_argument("--split", choices=("screen", "validation"), default="validation")
    score.add_argument("--workers", type=int, default=None)
    record = sub.add_parser("record-job")
    record.add_argument("--job", required=True)
    record.add_argument("--name", required=True)
    authorize = sub.add_parser("authorize")
    authorize.add_argument("--gpu-hours", type=float, required=True)
    sub.add_parser("make-smoke").add_argument("--device", default="cpu")
    for name in ("request", "pending", "plan", "status", "account", "env", "check-smoke"):
        sub.add_parser(name)
    args = parser.parse_args(argv)

    if args.command == "make-smoke":
        from bragg_spotiflow.round4.smoke import make_smoke
        for key, value in make_smoke(load_settings(), args.device).items():
            print(f"export {key}={value}")
        return 0
    s = load_settings()
    if args.command == "run-gpu":
        from bragg_spotiflow.round4.gpu import GpuJob, Infeasible, Paused
        start = args.job_start or time.time()
        end = args.job_end or start + 3600.0 * float(s.r4["resources"]["max_job_hours"])
        try:
            GpuJob(s, args.device, start, end, args.workers).run()
        except Paused as pause:
            print(f"paused: {pause}. The same launch command resumes from here.", flush=True)
            return PAUSED
        except Infeasible as blocked:
            print(f"not feasible: {blocked}", flush=True)
            return INFEASIBLE
    elif args.command == "run-cpu":
        return 0 if run_cpu(s, args.workers or int(s.r4["resources"]["cpu_score_workers"]))["verified"] else 1
    elif args.command == "coverage":
        from bragg_spotiflow.round4.assets import Assets
        from bragg_spotiflow.train import decode_pool
        with decode_pool(int(s.r4["resources"]["background_workers"])) as pool:
            Assets(s).coverage(args.split, pool)
    elif args.command == "score":
        from bragg_spotiflow.round4.steps import score_validation
        score_validation(s, args.arm, args.seed, args.workers or int(s.r4["resources"]["background_workers"]),
                         args.split)
    elif args.command == "record-job":
        s.layout.logs.mkdir(parents=True, exist_ok=True)
        with open(s.layout.logs / "jobs.jsonl", "a") as fh:
            fh.write(json.dumps({"job": args.job, "name": args.name, "utc": utc()}) + "\n")
    elif args.command == "authorize":
        s.layout.root.mkdir(parents=True, exist_ok=True)
        with open(s.layout.root / "authorization.jsonl", "a") as fh:
            fh.write(json.dumps({"gpu_hours": args.gpu_hours, "utc": utc(), "command": sys.argv}) + "\n")
    elif args.command == "request":
        r = accounting.request_seconds(s)
        print(r["seconds"], f"{r['used_hours']:.2f}", f"{r['ceiling_hours']:.0f}", f"{r['expected']:.2f}",
              f"{r['worst']:.2f}")
    elif args.command == "pending":
        print(" ".join(pending(s)))
    elif args.command == "plan":
        plan(s)
    elif args.command == "status":
        print(json.dumps(status(s), indent=2))
    elif args.command == "account":
        from bragg_spotiflow.round4.export import refresh_accounting
        for job in refresh_accounting(s):
            print(f"  {job['job']} {job['name']}: {job['state']} gpuHours={job['gpuHours']} cpuHours="
                  f"{job['cpuHours']} idle={job['idle']}")
    elif args.command == "env":
        from bragg_spotiflow.prepare import environment_report
        print(json.dumps(environment_report(s.v2), indent=2, default=str))
    elif args.command == "check-smoke":
        from bragg_spotiflow.round4.smoke import check_smoke
        print(json.dumps(check_smoke(s), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
