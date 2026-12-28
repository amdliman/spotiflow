"""The launcher behind ``slurm/launch_round6.sh``: preparation, the GPU balance, two checked requests, two jobs.

At most one GPU job and one CPU job exist at a time. The GPU request is reserved in the budget record before ``sbatch``
sees it, so charged, reserved and requested time together never exceed the ceiling. Nothing is requeued or repeated
automatically; the same command resumes.

.. code-block:: bash

    bash slurm/launch_round6.sh all --gpu-hours 4 --dry-run
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round6 import budget as B
from bragg_spotiflow.round6 import plan as P
from bragg_spotiflow.round6.prepare import prepare, prepared, report
from bragg_spotiflow.round6.settings import Settings, receipt

MODES = ("all", "prepare", "preflight", "status")


class Refused(RuntimeError):
    """Nothing was submitted; the message says why."""


def verified(s: Settings) -> bool:
    """Whether the package was built, recounted and marked under the present lock.

    .. code-block:: python

        verified(load_settings())
    """
    record = receipt(s, "verified")
    if record is None or not s.layout.lock_path.is_file() or not s.package.with_suffix(".zip").is_file():
        return False
    return record["record"]["lock"] == read_json(s.layout.lock_path)["content_sha256"]


def demand(s: Settings, most: int) -> dict[str, Any]:
    """Seconds to request for the unfinished GPU work, at most ``most``.

    A frozen schedule must fit with its present prices. Before that, the smallest schedule must fit at the lowest price
    of MS16; the job decides with measured prices.

    Raises
    ------
    Refused
        If the balance cannot hold a complete comparison, so no GPU time is spent on one.

    .. code-block:: python

        demand(s, 14100)["seconds"]
    """
    reserve, frozen = float(s.r6["resources"]["exit_reserve_seconds"]), P.frozen_plan(s)
    if frozen is not None:
        rows = {"measured": P.forecast(s, P.timing(s), frozen, frozen["archived"])}
        least = rows["measured"]["seconds"] + reserve
        wanted, what = rows["measured"]["with_margin"], "the rest of the frozen schedule"
    else:
        reused, measured = P.reused_seeds(s), (s.layout.root / "timing.json").is_file()
        rows = {case: P.forecast(s, P.timing(s, case), s.r6["plans"][0], reused) for case in P.MS16_FACTOR}
        smallest = P.forecast(s, P.timing(s, "optimistic"), s.r6["plans"][-1], reused)
        # Once measured, the job applies its margin; a request that it must refuse would only waste GPU time.
        least = smallest["with_margin"] if measured else smallest["seconds"] + reserve
        wanted, what = rows["conservative"]["with_margin"], "even the smallest comparison"
    if least > most:
        raise Refused(f"{what} needs at least {least / 3600:.2f} GPU-h, but only {most / 3600:.2f} h can be requested. "
                      "Nothing was submitted and no GPU time was used")
    return {"seconds": B.request_seconds({"left": float(most)}, 0.0, wanted), "forecasts": rows}


def accounts(environment: Mapping[str, str], scheduler: B.Scheduler) -> tuple[str, str | None]:
    """GPU account and optional CPU account; GPU time is charged to the project's ``_g`` account.

    .. code-block:: python

        accounts({"SBATCH_ACCOUNT": "m0000"}, Scheduler())      # ('m0000_g', 'm0000')
    """
    base = environment.get("SBATCH_ACCOUNT") or None
    if environment.get("GPU_ACCOUNT"):
        return environment["GPU_ACCOUNT"], base
    name = base or scheduler.run("sacctmgr", "-nP", "show", "user", environment["USER"], "format=defaultaccount")
    name = name.strip().splitlines()[0] if name.strip() else ""
    if not name:
        raise Refused("cannot determine the GPU account; set GPU_ACCOUNT in slurm/site.env")
    return f"{name.removesuffix('_g')}_g", base


def gpu_command(s: Settings, seconds: int, token: str, account: str, cap: int, qos: str) -> list[str]:
    """Arguments of ``sbatch`` for the GPU job: one shared A100, never requeued."""
    logs = s.layout.logs / "slurm"
    return ["-A", account, "-C", "gpu", "-q", qos, "--gpus=1", "-c", str(s.r6["resources"]["gpu_cpus"]), "-t",
            B.hms(seconds), "-J", f"{B.JOB_NAME}-{token}", "-o", f"{logs}/%x-%j.out", "--no-requeue",
            f"--export=ALL,BRAGG_ROUND6_TOKEN={token},BRAGG_ROUND6_GPU_HOURS={cap / 3600:.6f}",
            str(s.layout.project / "slurm" / "round6_gpu.sbatch")]


def cpu_command(s: Settings, after: str | None, account: str | None, qos: str) -> list[str]:
    """Arguments of ``sbatch`` for the CPU job, behind the GPU job ``after`` if there is one."""
    r, logs = s.r6["resources"], s.layout.logs / "slurm"
    return [*(["-A", account] if account else []), "-C", "cpu", "-q", qos, "-c", str(r["cpu_cpus"]), "-t",
            str(r["cpu_walltime"]), "-J", B.CPU_NAME, "-o", f"{logs}/%x-%j.out", "--no-requeue",
            *([f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"] if after else []), "--export=ALL",
            str(s.layout.project / "slurm" / "round6_cpu.sbatch")]


def sbatch(arguments: Sequence[str], *, test: bool) -> str:
    """Submit, or only validate, one request; returns the job id.

    Raises
    ------
    Refused
        If Slurm rejects the request.
    """
    done = subprocess.run(["sbatch", "--test-only" if test else "--parsable", *arguments], capture_output=True,
                          text=True, timeout=180)
    if done.returncode:
        raise Refused(f"sbatch {'--test-only ' if test else ''}failed: {(done.stderr or done.stdout).strip()}")
    return "" if test else done.stdout.strip().split(";")[0]


def show(s: Settings, need: Mapping[str, Any] | None, b: Mapping[str, Any]) -> None:
    """Preparation results, forecast and balance for the terminal."""
    if not prepared(s):
        print(report(s))
    for case, row in (need or {"forecasts": {}})["forecasts"].items():
        print(f"forecast, {case} price of the new fits: {row['hours']:.2f} GPU-h, {row['with_margin'] / 3600:.2f} h "
              f"with the margin ({sum('updates' in u for u in row['units'])} fits to train)")
    print(B.summary(b))


def launch(s: Settings, mode: str, hours: float | str | None, dry: bool, environment: Mapping[str, str] = os.environ,
           scheduler: B.Scheduler | None = None) -> None:
    """Run one mode of the launcher. Only ``all`` without ``dry`` submits or records anything about the budget.

    Raises
    ------
    Refused, BudgetError
        If nothing may be submitted.

    .. code-block:: python

        launch(load_settings(), "preflight", 4, dry=False)
    """
    cap = B.cap_seconds(hours, float(s.r6["resources"]["gpu_hours_ceiling"]))
    scheduler, folder = scheduler or B.Scheduler(), s.layout.budget
    if mode == "prepare":
        prepare(s, int(s.r6["resources"]["decode_workers"]))
        print(report(s))
        return
    if verified(s):
        print(f"Round 6 is complete and verified: {s.package} and {s.package.with_suffix('.zip')}")
        return
    if mode == "preflight" or dry:
        if prepared(s):
            print(f"still to be prepared on the CPU by `all` or `prepare`: {', '.join(prepared(s))}")
        submit(s, cap, scheduler, environment, "print" if dry else "test")
        return
    with B.launch_lock(folder):
        submit(s, cap, scheduler, environment, "submit")


def submit(s: Settings, cap: int, scheduler: B.Scheduler, environment: Mapping[str, str], kind: str) -> None:
    """Reconcile, size, validate and (``kind="submit"``) send the missing jobs."""
    folder, unrequested = s.layout.budget, float(s.r6["resources"]["unrequested_seconds"])
    b, queue = B.balance(folder, cap, scheduler), scheduler.queue()
    own = {j: q["name"] for j, q in queue.items() if q["name"].startswith((B.JOB_NAME, B.CPU_NAME))}
    active = [j for j, name in own.items() if name.startswith(B.JOB_NAME)]
    if any(name.startswith(B.CPU_NAME) for name in own.values()):
        raise Refused(f"Round 6 jobs are already queued or running: {own}")
    if b["open"] and not active:
        raise Refused(f"{B.summary(b)}\nan earlier GPU attempt has no final accounting yet: {b['open']}. Its time "
                      "stays reserved; run the command again in a few minutes")
    need, finished = None, receipt(s, "gpu-complete") is not None
    if active:
        print(f"GPU job {active[0]} is already in the queue; only the CPU job behind it is added")
    elif not finished:
        if kind == "submit" and prepared(s):
            print("preparation on this node (CPU only, no allocation):", flush=True)
            prepare(s, int(s.r6["resources"]["decode_workers"]))
        # Asked again: the preparation took minutes, and the decision must rest on the present state.
        b = B.balance(folder, cap, scheduler)
        if b["open"]:
            raise Refused(f"{B.summary(b)}\nanother GPU attempt appeared: {b['open']}")
        need = demand(s, B.request_seconds(b, unrequested))
    else:
        print("all GPU work is finished; only a CPU job is needed (0 GPUs)")
    show(s, need, b)
    gpu_account, cpu_account = accounts(environment, scheduler)
    gpu_qos, cpu_qos = environment.get("GPU_QOS", "shared"), environment.get("CPU_QOS", "shared")
    token = secrets.token_hex(4)
    gpu = gpu_command(s, need["seconds"], token, gpu_account, cap, gpu_qos) if need else None
    if kind == "print":
        for command in ([gpu] if gpu else []) + [cpu_command(s, active[0] if active else "GPU_JOB" if gpu else None,
                                                             cpu_account, cpu_qos)]:
            print(shlex.join(["sbatch", *command]))
        print("dry run: nothing was submitted or recorded")
        return
    (s.layout.logs / "slurm").mkdir(parents=True, exist_ok=True)
    # Both requests are validated first, so a rejected one cannot leave half a chain. The dependency has no id yet.
    for command in ([gpu] if gpu else []) + [cpu_command(s, None, cpu_account, cpu_qos)]:
        sbatch(command, test=True)
    print(f"requests accepted by Slurm: {f'1 GPU for {B.hms(need["seconds"])}, then ' if need else ''}"
          f"{s.r6['resources']['cpu_cpus']} CPU threads for up to {s.r6['resources']['cpu_walltime']}")
    if kind == "test":
        print("preflight only: no job was created")
        return
    after = active[0] if active else None
    if gpu:
        if b["charged"] + b["reserved"] + need["seconds"] > cap:
            raise Refused("the request would exceed the ceiling")
        B.reserve(folder, token, need["seconds"], cap)
        after = sbatch(gpu, test=False)
        B.submitted(folder, token, after)
        print(f"submitted {after}  {B.JOB_NAME}-{token}  ({B.hms(need['seconds'])}, 1 GPU, shared)")
    try:
        job = sbatch(cpu_command(s, after, cpu_account, cpu_qos), test=False)
    except Refused as err:
        raise Refused(f"{err}\nthe CPU job was not accepted" + (
            f"; GPU job {after} stays queued. The same command adds the CPU job" if after else "")) from err
    B.record_cpu(folder, job)
    print(f"submitted {job}  {B.CPU_NAME}  ({s.r6['resources']['cpu_walltime']}, CPU only"
          f"{f', after {after}' if after else ''})")
    print(f"progress: bash {s.layout.project / 'slurm' / 'launch_round6.sh'} status    logs: {s.layout.logs}/slurm")
    print(f"result:   {s.package} and {s.package.with_suffix('.zip')} (written by the CPU job)")


def status(s: Settings, scheduler: B.Scheduler | None = None) -> dict[str, Any]:
    """Finished units, frozen schedule, balance, paused fits, the last unit and the verdict. Changes nothing.

    .. code-block:: python

        status(load_settings())["plan"]
    """
    cap = B.cap_seconds(None, float(s.r6["resources"]["gpu_hours_ceiling"]))
    frozen, analysis = P.frozen_plan(s), s.layout.statistics / "analysis.json"
    out: dict[str, Any] = {
        "root": str(s.layout.root), "unprepared": prepared(s),
        "plan": {k: frozen[k] for k in ("seeds", "epochs", "role", "archived")} if frozen else "not frozen yet",
        "finished_units": sorted(p.stem for p in s.layout.stages.glob("*.json") if receipt(s, p.stem)),
        "paused_fits": {p.parent.name: read_json(p) for p in sorted(s.layout.fits.glob("*/status.json"))},
        "gpu_complete": receipt(s, "gpu-complete") is not None, "verified": verified(s),
        "verdict": read_json(analysis)["decision"]["verdict"] if analysis.is_file() else None}
    log = s.layout.logs / "units.jsonl"
    if log.is_file():
        out["last_unit"] = json.loads(log.read_text().splitlines()[-1])
    try:
        b = B.balance(s.layout.budget, cap, scheduler or B.Scheduler())
        out["gpu_hours"] = {k: round(b[k] / 3600, 3) for k in ("cap", "charged", "reserved", "left")}
        out["jobs"] = [{k: a[k] for k in ("job", "status", "state", "requested")} for a in b["attempts"]]
    except B.BudgetError as err:
        out["gpu_hours"] = f"unknown: {err}"
    return out


__all__ = ["MODES", "Refused", "accounts", "demand", "launch", "status", "submit", "verified"]
