"""Commands of Round 5. The launcher uses ``pending``, ``request``, ``run-gpu``, ``run-cpu`` and ``account``.

.. code-block:: bash

    python -m bragg_spotiflow.round5 plan                          # forecast of GPU hours per unit
    python -m bragg_spotiflow.round5 status
    python -m bragg_spotiflow.round5 make-smoke --variant skip     # prints the environment of an isolated run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round5 import accounting
from bragg_spotiflow.round5.settings import Settings, load_settings, receipt, utc, write_receipt

PAUSED, INFEASIBLE = 75, 76


def verified(s: Settings) -> bool:
    """Whether the package was built, recounted and marked under the present lock."""
    record = receipt(s, "verified")
    if record is None or not s.layout.lock_path.is_file() or not s.package.with_suffix(".zip").is_file():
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
    """Test labels, scoring, bootstrap, contrasts, export, independent recount and verification.

    .. code-block:: python

        run_cpu(load_settings(), 10)["verified"]
    """
    from bragg_spotiflow.round5 import evaluate, export
    from bragg_spotiflow.round5.lock import verify_lock
    from bragg_spotiflow.round5.recount import recount

    def stage(text: str) -> None:
        print(f"[{utc()}] {text}", flush=True)
        with open(s.layout.logs / "cpu_stages.jsonl", "a") as fh:
            fh.write(json.dumps({"utc": utc(), "time": time.time(), "stage": text}) + "\n")

    s.layout.logs.mkdir(parents=True, exist_ok=True)
    lock = verify_lock(s)
    folder = evaluate.statistics_folder(s)
    folder.mkdir(parents=True, exist_ok=True)
    cpus = int(s.r5["resources"]["cpu_cpus"])
    stage("test labels")
    write_json(folder / "test_labels.json", evaluate.open_test_labels(s, cpus // 2))
    stage("scoring and bootstrap")
    evaluate.score_all(s, lock, workers)
    stage("contrasts and verdicts")
    evaluate.analyze(s, lock, workers)
    stage("export")
    package = export.export(s, workers)
    stage("independent recount")
    result = recount(s, package, workers)
    write_json(folder / "recount.json", result)
    record = export.mark_verified(s, package, result)
    write_json(folder / "verification.json", record)
    if record["verified"]:
        write_receipt(s, "verified", "export", [folder / "verification.json"], {"lock": lock["content_sha256"]})
    stage(f"{'verified' if record['verified'] else 'NOT verified'}: {record['folder']} and {record['zip']}")
    for problem in record["problems"]:
        print(f"  problem: {problem}", flush=True)
    return record


def status(s: Settings) -> dict[str, Any]:
    """Finished units, remaining hours, decisions and paused fits."""
    stages = sorted(p.stem for p in s.layout.stages.glob("*.json")) if s.layout.stages.is_dir() else []
    out: dict[str, Any] = {"root": str(s.layout.root), "finished_units": len(stages),
                           "gpu_hours": accounting.request_seconds(s), "pending": pending(s),
                           "package": str(s.package) if s.package.is_dir() else None, "decisions": {}}
    for name, key in (("gate", "passed"), ("penalty", "runs"), ("width", "selected"), ("recall_target", "value"),
                      ("combination", "kind")):
        path = s.layout.decisions / f"{name}.json"
        out["decisions"][name] = read_json(path)[key] if path.is_file() else "not made yet"
    analysis = s.layout.evaluation / "statistics" / "analysis.json"
    if analysis.is_file():
        out["verdicts"] = {k: v["verdict"] for k, v in read_json(analysis)["verdicts"].items()}
    out["fits_paused"] = sorted(p.parent.name for p in s.layout.fits.glob("*/status.json"))
    log = s.layout.logs / "units.jsonl"
    if log.is_file():
        out["last_unit"] = json.loads(log.read_text().splitlines()[-1])
    return out


def plan(s: Settings) -> None:
    """Print the forecast, the layouts compared and the walltime the launcher would request now."""
    cost = accounting.timing(s)
    f, epochs = accounting.forecast(s, cost), accounting.detector_epochs(s)
    request = accounting.request_seconds(s)
    print(f"timing: {cost['source']}")
    for unit in f["units"]:
        note = "" if unit["condition"] == "always" else f"  (if: {unit['condition']})"
        print(f"  {unit['unit']:<34} {unit['hours']:6.2f} h{note}")
    print("detector epochs: " + ", ".join(f"{k} {v}" for k, v in epochs.items()))
    print(f"GPU hours: mandatory {f['mandatory_gpu_hours']:.1f}, expected {f['expected_gpu_hours']:.1f}, with the "
          f"penalty arms {f['with_penalty_gpu_hours']:.1f}, worst case {f['worst_gpu_hours']:.1f}; ceiling "
          f"{f['ceiling_gpu_hours']:.1f}")
    for row in f["layouts"]:
        print(f"  worst case on {row['gpus']} GPU(s): {row['wall_hours']:.1f} h wall, {row['allocated_gpu_hours']:.1f} "
              f"GPU-h allocated, {100 * row['busy_fraction']:.0f} % busy")
    print(f"next GPU request {request['seconds'] / 3600:.2f} h (used so far {request['used_hours']:.2f} h)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.round5")
    sub = parser.add_subparsers(dest="command", required=True)
    gpu = sub.add_parser("run-gpu")
    gpu.add_argument("--device", default="cuda")
    gpu.add_argument("--job-start", type=float, default=None)
    gpu.add_argument("--job-end", type=float, default=None)
    sub.add_parser("run-cpu").add_argument("--workers", type=int, default=None)
    step = sub.add_parser("step")
    step.add_argument("kind", choices=("measure", "stability", "targets", "gate", "events", "matched", "labels"))
    step.add_argument("--system", default=None)
    step.add_argument("--seed", type=int, default=None)
    step.add_argument("--workers", type=int, default=4)
    record = sub.add_parser("record-job")
    record.add_argument("--job", required=True)
    record.add_argument("--name", required=True)
    sub.add_parser("authorize").add_argument("--gpu-hours", type=float, required=True)
    request = sub.add_parser("request")
    request.add_argument("--gpu-hours", type=float, default=None)
    sub.add_parser("make-smoke").add_argument("--variant", default="context")
    for name in ("pending", "plan", "status", "account", "check-smoke"):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    s = load_settings()

    if args.command == "make-smoke":
        from bragg_spotiflow.round5.smoke import make_smoke
        for key, value in make_smoke(s, args.variant).items():
            print(f"export {key}={value}")
    elif args.command == "run-gpu":
        from bragg_spotiflow.round5.gpu import GpuJob, Infeasible, Paused
        start = args.job_start or time.time()
        end = args.job_end or start + 3600.0 * float(s.r5["resources"]["max_job_hours"])
        try:
            GpuJob(s, args.device, start, end).run()
        except Paused as pause:
            print(f"paused: {pause}. The same launch command resumes from here.", flush=True)
            return PAUSED
        except Infeasible as blocked:
            print(f"not feasible: {blocked}", flush=True)
            return INFEASIBLE
    elif args.command == "run-cpu":
        return 0 if run_cpu(s, args.workers or int(s.r5["resources"]["test_processes"]))["verified"] else 1
    elif args.command == "step":
        from bragg_spotiflow.round5.steps import run_step
        run_step(s, args.kind, args.system, args.seed, args.workers)
    elif args.command == "record-job":
        s.layout.logs.mkdir(parents=True, exist_ok=True)
        with open(s.layout.logs / "jobs.jsonl", "a") as fh:
            fh.write(json.dumps({"job": args.job, "name": args.name, "utc": utc()}) + "\n")
    elif args.command == "authorize":
        s.layout.root.mkdir(parents=True, exist_ok=True)
        with open(s.layout.root / "authorization.jsonl", "a") as fh:
            fh.write(json.dumps({"gpu_hours": args.gpu_hours, "utc": utc(), "command": sys.argv}) + "\n")
    elif args.command == "request":
        r = accounting.request_seconds(s, args.gpu_hours)
        print(r["seconds"], f"{r['used_hours']:.2f}", f"{r['ceiling_hours']:g}", f"{r['expected']:.2f}",
              f"{r['worst']:.2f}")
    elif args.command == "pending":
        print(" ".join(pending(s)))
    elif args.command == "plan":
        plan(s)
    elif args.command == "status":
        print(json.dumps(status(s), indent=2))
    elif args.command == "account":
        from bragg_spotiflow.round5.export import refresh_accounting
        for job in refresh_accounting(s):
            print(f"  {job['job']} {job['name']}: {job['state']} gpuHours={job['gpuHours']} cpuHours="
                  f"{job['cpuHours']} idle={job['idle']}")
    elif args.command == "check-smoke":
        from bragg_spotiflow.round5.smoke import check_smoke
        print(json.dumps(check_smoke(s), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
