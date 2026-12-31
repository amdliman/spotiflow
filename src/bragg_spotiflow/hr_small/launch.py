"""The launcher behind ``slurm/launch_hr_small.sh``: CPU preparation, one GPU for everything that needs it, CPU scoring.

Each job starts only if the one before succeeded, and finished jobs are never submitted again. No forecast exists for
the new networks. So the first GPU session asks for the longest allowed allocation, runs the numerical checks, measures
memory and time, and chooses the passes; if the checks fail or no allowed schedule fits, it ends before any fit. Time
that is not used is not charged. Later sessions ask only for what the unfinished work needs.

Two balances limit every request: that of this study and that of the project. Both are read again right before each GPU
session, because the preparation or an earlier session took its time. NERSC may post a charge late or not answer, so the
lowest balance of the project seen so far counts, less what the study was charged since. The job receives this balance
and keeps to the smaller of the two in its choice of the passes and in every check of its pace.

The jobs run one after another in this terminal (interactive QOS, short queues), so it must stay open (``tmux``). An
interactive allocation lasts at most four hours. If the GPU work needs more, the same command starts another session
from the saved state, once the ledger has the final charge of the one before. ``GPU_QOS=shared CPU_QOS=shared`` in
front of the command submits an unattended chain with one GPU job instead.

.. code-block:: bash

    bash slurm/launch_hr_small.sh compare --dry-run
"""

from __future__ import annotations

import csv
import math
import os
import secrets
import shlex
import subprocess
import time
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.hr_small import budget as B
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small.gpu import blocker
from bragg_spotiflow.hr_small.prepare import verify_protocol
from bragg_spotiflow.hr_small.settings import HRStudy, gpu_limit, minutes, receipt
from bragg_spotiflow.rotated.gpu import WARNING
from bragg_spotiflow.rotated.launch import ACCOUNTING, ORDER, PAUSED, wall_limit
from bragg_spotiflow.rotated.settings import GPU_HOURS as ROUND_B_HOURS
from bragg_spotiflow.rotated.settings import RotatedLayout
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused, accounts, free_space
from bragg_spotiflow.roundb import budget as BB
from bragg_spotiflow.roundb.launch import JobFailed, active_jobs, call, foreground, send

TITLE = {"prepare": "operators, data, labels, calibration, protocol (CPU)",
         "gpu": "checks, timing, training and inference (one shared A100)",
         "post": "scores, decisions, recount, report (CPU)"}
QOS = "shared_interactive"
IRIS = "/opt/nersc/pe/bin/iris"
GPUS_PER_NODE = 4                                # the project is charged in node-hours


def prepared(s: HRStudy) -> bool:
    """Whether the frozen protocol exists and still describes configuration, data and code.

    Raises
    ------
    Refused
        If it does not although a fit exists: old fits must not be mixed with a changed protocol.

    .. code-block:: python

        prepared(load_study())
    """
    if not (s.layout.root / "protocol.json").is_file():
        return False
    try:
        verify_protocol(s)
    except Blocked as err:
        if any(s.layout.fits.glob("*/*/fit.json")) or any(s.layout.proposals.glob("*.parquet")):
            raise Refused(f"{err}. Results exist under the old protocol; restore the code and configuration, or give "
                          "the changed experiment its own experiment_id") from err
        return False
    return True


def finished(s: HRStudy) -> dict[str, bool]:
    """Which jobs have nothing left to do.

    .. code-block:: python

        finished(load_study())        # {'prepare': True, 'gpu': False, 'post': False}
    """
    ready = prepared(s)
    plan = P.chosen(s) if ready else None
    gpu = plan is not None and plan["passes"] is not None and not P.unfinished(s, plan["passes"], plan["cost"])
    return {"prepare": ready, "gpu": gpu, "post": gpu and receipt(s, "report") is not None}


def project_seconds(account: str, environment: Mapping[str, str]) -> float | None:
    """GPU-seconds that the project and the user's share of it still allow; ``None`` if NERSC's tool does not answer.

    .. code-block:: python

        project_seconds("m5483_g", os.environ)        # 1231200.0
    """
    tool = environment.get("IRIS", IRIS)
    try:
        text = subprocess.run([tool, "--csv"], capture_output=True, text=True, timeout=60, check=True).stdout
        row = next(r for r in csv.DictReader(text.splitlines()) if r["Project"].strip() == account)
        left = min(float(row["Allocated"]) - float(row["Charged"]),
                   float(row["Allocated(user)"]) - float(row["Charged(user)"]))
    except (OSError, subprocess.SubprocessError, StopIteration, KeyError, ValueError):
        return None
    return max(0.0, left) * GPUS_PER_NODE * 3600


def gpu_seconds(s: HRStudy, most: int, wall: int) -> dict[str, Any]:
    """The walltime to request within ``most`` seconds of credit and ``wall`` seconds per job, and why.

    Raises
    ------
    Refused
        If the work that is left does not fit the credit. No smaller study is substituted.

    .. code-block:: python

        gpu_seconds(s, 24900, 14400)["request"]        # 14400
    """
    reserve, plan = float(s.cfg["resources"]["exit_reserve_seconds"]), P.chosen(s)
    measured = receipt(s, "timing", hashes=True) is not None
    if plan is None and measured:
        # An earlier job measured everything but found too little time: try the choice here, before a GPU is used.
        setup = P.fixed(s)["setup"]
        trial = P.choose(s, read_json(s.layout.root / "timing.json"), most - setup, min(most, wall) - setup)
        if trial["passes"] is None:
            raise Refused(f"{trial['reason']}: {most / 3600:.2f} h can be requested. Nothing was submitted and no GPU "
                          "time was used")
        need, sessions, wish = trial["needed"] + setup, trial["sessions"], float(most)
        text = f"the {trial['passes']}-pass schedule needs"
    elif plan is None:
        # Nothing about the new networks is known before this job has measured them.
        need = sum(P.fixed(s).values()) + reserve
        sessions, wish, text = 1, float(most), "checks and timing need about"
    else:
        # The margin protected the choice of a schedule; it must not strand a study whose last updates still fit.
        f, extra = P.fixed(s), P.fixed(s)["setup"] + P.fixed(s)["finish"]
        work = P.remaining(s)["work"]
        need, sessions = P.with_sessions(s, work + extra, wall)
        wish = P.with_sessions(s, work * float(s.cfg["resources"]["margin"]) + f["setup"] + f["finish"], wall)[0]
        text = f"the unfinished work of the {plan['passes']}-pass schedule needs"
    if need > most:
        raise Refused(f"{text} {need / 3600:.2f} GPU-h, but only {most / 3600:.2f} h can be requested. Nothing was "
                      "submitted and no GPU time was used")
    return {"need": need, "text": text, "sessions": sessions, "measured": measured or plan is not None,
            "request": B.request_seconds({"left": float(most)}, 0.0, min(max(need, wish), most, wall))}


def another_session(s: HRStudy, scheduler: B.Scheduler, cap: int) -> dict[str, Any]:
    """The balance after a GPU session that ended only because its allocation did, with the final charge of it.

    Raises
    ------
    Refused
        If the job stopped for another reason, or Slurm does not give the final charge within some minutes.

    .. code-block:: python

        another_session(s, B.Scheduler(), 25200)["left"]
    """
    path = s.layout.accounting / P.LAST_PAUSE
    pause = read_json(path) if path.is_file() else {"next_session": False, "reason": "unknown"}
    if not pause["next_session"]:
        raise Refused(f"the GPU job saved its state and stopped: {pause['reason']}. The same command resumes")
    for _ in range(ACCOUNTING[0]):
        balance = B.balance(s.layout.budget, cap, scheduler)
        if not balance["open"]:
            return balance
        time.sleep(ACCOUNTING[1])
    raise Refused(f"the last GPU session has no final accounting yet: {balance['open']}. Run the same command later")


def command(s: HRStudy, job: str, seconds: int, token: str, cap: int, account: tuple[str, str | None],
            environment: Mapping[str, str], after: str | None, project: float | None = None) -> list[str]:
    """Slurm arguments of one job; ``after`` is the job of a chain that must succeed first.

    ``project`` holds the GPU-seconds that the project has left, this job included, if they are known.

    .. code-block:: python

        command(s, "gpu", 14400, "ab12cd34", 25200, ("m0000_g", None), {}, None)
    """
    r, scripts = s.cfg["resources"], s.layout.project / "slurm"
    config = f"BRAGG_HR_SMALL_CONFIG={s.config_path}"                 # the jobs must read the same configuration
    common = ["-J", f"{B.PREFIX}gpu-{token}" if job == "gpu" else B.PREFIX + job, "-o",
              f"{s.layout.logs}/slurm/%x-%j.out", "--no-requeue",
              *([f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"] if after else [])]
    if job == "gpu":
        qos = environment.get("GPU_QOS", QOS)
        # `srun ... bash script` never reads the #SBATCH lines, so the signal before the limit is an option there.
        warning = [f"--signal=USR1@{WARNING}"] if "interactive" in qos else []
        return ["-A", account[0], "-C", "gpu&hbm40g", "-q", qos,
                "--gpus=1", "-c", str(r["gpu_cpus"]), "-t", B.hms(seconds), *warning, *common,
                f"--export=ALL,{config},{B.TOKEN}={token}", str(scripts / "hr_small_gpu.sbatch"),
                # Half a second more, so that rounding cannot take a whole one from the limit that was agreed on.
                "--gpu-hours", f"{min(cap / 3600 + 0.5 / 3600, r['gpu_hours_ceiling']):.6f}",
                *([] if project is None else ["--project-seconds", str(math.floor(project))])]
    # srun binds the step to the CPUs it names, and the number of workers follows from them.
    return ["-A", account[1] or account[0].removesuffix("_g"), "-C", "cpu", "-q", environment.get("CPU_QOS", QOS),
            "-n", "1", "-c", str(r["cpu_threads"]), "-t", str(r["cpu_walltime"]), *common, f"--export=ALL,{config}",
            str(scripts / "hr_small_cpu.sbatch"), job]


def with_account(s: HRStudy, environment: Mapping[str, str]) -> dict[str, str]:
    """The environment with the project of the configuration, unless the user names another one.

    .. code-block:: python

        with_account(s, {})["SBATCH_ACCOUNT"]        # 'm5483'
    """
    return {"SBATCH_ACCOUNT": str(s.cfg["resources"]["account"]), **{k: v for k, v in environment.items() if v}}


def launch(s: HRStudy, preflight: bool = False, dry: bool = False, hours: float | str | None = None,
           environment: Mapping[str, str] | None = None, scheduler: B.Scheduler | None = None) -> list[str]:
    """Submit, validate (``preflight``) or print (``dry``) the missing jobs; returns the new job ids.

    Raises
    ------
    Refused, Blocked, BudgetError
        If an earlier part is stale, a recorded check or schedule failed, or the work does not fit the balance.

    .. code-block:: python

        launch(load_study(), dry=True)
    """
    environment = with_account(s, os.environ if environment is None else environment)
    scheduler = scheduler or B.Scheduler()
    r, folder, real = s.cfg["resources"], s.layout.budget, not (preflight or dry)
    cap = B.cap_seconds(hours, gpu_limit(r["gpu_hours_ceiling"]))
    wall = wall_limit(s, environment.get("GPU_QOS", QOS))
    if wall_limit(s, environment.get("CPU_QOS", QOS)) < 60 * minutes(r["cpu_walltime"]):
        raise Refused(f"the CPU QOS does not allow {r['cpu_walltime']}")
    with B.launch_lock(folder) if real else nullcontext():
        active = active_jobs(scheduler)
        if active:
            raise Refused(f"jobs of this study are active: {active}; wait for them, then run the same command again")
        balance, done, why = B.balance(folder, cap, scheduler), finished(s), blocker(s)
        missing = [j for j in ORDER if not done[j]]
        print(f"{s.cfg['experiment_id']}\n  {B.summary(balance)}")
        if why:                                  # also if only CPU work is left, or none
            raise Refused(f"{why}. Nothing is submitted and no further GPU time is used for an unchanged study")
        if not missing:
            print(f"complete: {s.package / 'report.md'}")
            return []
        account, here = accounts(environment, scheduler), foreground(environment)
        seconds, project, known = 0, None, None

        def most(left: Mapping[str, Any]) -> int:
            """Longest walltime in whole minutes that both the ledger and the project allow; keeps ``project``."""
            nonlocal project, known
            project = project_seconds(account[0], environment)
            if known is not None:
                # NERSC may post a charge late. What this study was charged since the last look is gone in any case.
                held = max(0.0, known[0] - max(0.0, left["charged"] - known[1]))
                project = held if project is None else min(project, held)
            if project is not None:
                known = project, left["charged"]
            print(f"  project {account[0]}: " + ("balance unknown, Slurm decides" if project is None else
                                                 f"{project / 3600:.1f} GPU-h left"))
            usable = P.usable_credit(s, left["left"] if project is None else min(left["left"], project))
            return B.request_seconds({"left": usable}, 0.0)

        if "gpu" in missing:
            if balance["open"]:
                raise Refused(f"an earlier GPU attempt has no final accounting yet: {balance['open']}")
            limit = most(balance)
            g = gpu_seconds(s, limit, wall)
            seconds = g["request"]
            print(f"  GPU: {g['text']} {g['need'] / 3600:.2f} h; {limit / 3600:.2f} h can be used; walltime "
                  f"{B.hms(seconds)}, unused time is not charged")
            if not g["measured"]:
                print("  the time for training is unknown until this job has measured it; at most "
                      f"{limit / 3600:.2f} GPU-h are used in total, in sessions of at most {wall / 3600:g} h")
        free = free_space(s.layout.root)[0]
        if free < float(r["min_free_disk_gb"]) * 1e9:
            raise Refused(f"only {free / 1e9:.0f} GB are free below {s.layout.root}")
        token = secrets.token_hex(4)

        def request(job: str, after: str | None) -> list[str]:
            return command(s, job, seconds, token, cap, account, environment, after, project)

        if dry:
            for i, job in enumerate(missing):
                print(shlex.join(call(request(job, f"<{missing[i - 1]}>" if i and not here else None))))
            print("dry run: nothing was submitted, recorded or written")
            return []
        for job in missing:
            send(request(job, None), test=True)
        print(f"Slurm accepts all {len(missing)} requests (--test-only)")
        if preflight:
            return []
        (s.layout.logs / "slurm").mkdir(parents=True, exist_ok=True)
        new: list[str] = []
        for job in missing:
            if job == "gpu" and here and new:                    # the preparation took its time; look once more
                seconds = gpu_seconds(s, most(B.balance(folder, cap, scheduler)), wall)["request"]
            while job == "gpu":
                B.reserve(folder, token, seconds, cap)
                try:
                    new.append(send(request(job, new[-1] if new and not here else None), test=False))
                    B.submitted(folder, token, new[-1])
                    break
                except JobFailed as err:
                    if err.code != PAUSED:
                        raise
                    # `request` reads these names, so the next session has its own reservation and walltime.
                    seconds = gpu_seconds(s, most(another_session(s, scheduler, cap)), wall)["request"]
                    token = secrets.token_hex(4)
                    print(f"the allocation ended before the work; next session: walltime {B.hms(seconds)}", flush=True)
            if job != "gpu":
                new.append(send(request(job, new[-1] if new and not here else None), test=False))
                B.record_job(folder, job, new[-1])
            print(f"{'finished' if here else 'submitted'} {new[-1]}  {TITLE[job]}", flush=True)
        return new


def _hours(balance: Mapping[str, Any]) -> dict[str, float]:
    return {k: round(balance[k] / 3600, 3) for k in ("cap", "charged", "reserved", "left")}


def status(s: HRStudy, scheduler: B.Scheduler | None = None, earlier: BB.Scheduler | None = None) -> dict[str, Any]:
    """Finished jobs, checks, schedule, progress of the fits, result, queue and GPU balance. Changes nothing.

    .. code-block:: python

        status(load_study())["gpu_hours"]["left"]
    """
    out: dict[str, Any] = {"experiment": s.cfg["experiment_id"], "root": str(s.layout.root), "report": None}
    try:
        out["finished"] = finished(s)
        out["stopped"] = blocker(s)
    except (Refused, Blocked) as err:
        out["finished"] = str(err)
    plan = P.chosen(s)
    out["schedule"] = None if plan is None else {k: plan.get(k) for k in (
        "passes", "policy", "reason", "sessions", "needed", "limited_evidence", "affordable")} | {
            "shortfall_h": P.shortfall(plan)}
    # Stays available after a refusal: what an update cost, and what 10, 18 and 22 passes would take.
    out["measured"] = P.measurements(s, read_json(s.layout.root / "timing.json")) \
        if receipt(s, "timing", hashes=True) is not None else None
    out["fits"] = {k: f"complete, {read_json(p.with_name('done.json'))['update']} updates" if
                   p.with_name("done.json").is_file() else f"saved at update {read_json(p)['update']}"
                   if p.is_file() else "not started" for k, p in (
                       (k, s.layout.fit_dir(k, s.seed) / "resume.json") for k in s.cfg["systems"])}
    path = s.layout.root / "decisions.json"
    if path.is_file() and receipt(s, "report") is not None:
        d = read_json(path)
        out |= {"report": str(s.package / "report.md"), "recommendation": d["selection"]["reason"],
                "verdicts": {k: v["verdict"] for k, v in d["comparisons"].items()}}
    limit = gpu_limit(s.cfg["resources"]["gpu_hours_ceiling"])
    try:
        scheduler = scheduler or B.Scheduler()
        balance = B.balance(s.layout.budget, B.cap_seconds(None, limit), scheduler)
        out["gpu_hours"], out["queue"] = _hours(balance), active_jobs(scheduler)
        out["gpu_attempts"] = [{k: a[k] for k in ("job", "state", "requested", "charged", "status")} for a in
                               balance["attempts"]]
    except (B.BudgetError, Refused) as err:
        out["gpu_hours"] = f"unknown: {err}"
    try:                                        # the record of the earlier studies is only shown, never written
        before = RotatedLayout.budget.fget(s.layout)
        out["round_b_gpu_hours"] = _hours(BB.balance(before, BB.cap_seconds(None, ROUND_B_HOURS), earlier or
                                                     BB.Scheduler())) if Path(before).is_dir() else None
    except B.BudgetError as err:
        out["round_b_gpu_hours"] = f"unknown: {err}"
    return out


__all__ = ["ORDER", "another_session", "command", "finished", "gpu_seconds", "launch", "prepared",
           "project_seconds", "status", "wall_limit", "with_account"]
