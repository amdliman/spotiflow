"""The launcher behind ``slurm/launch_rotated.sh``: CPU, GPU and CPU jobs on the cumulative GPU ledger of Round B.

A run is CPU preparation, one shared A100 for everything that needs it, and CPU evaluation; each job starts only if the
one before succeeded, and finished jobs are never submitted again. Run 1 asks for the whole GPU balance, because the
schedule is chosen inside the allocation; time that is not used is not charged. ``confirm`` opens the test families
only with the phrase of the PI, after the size of Run 2 was locked by its cost.

The jobs run one after another in this terminal (interactive QOS, almost no waiting), so it must stay open (``tmux``).
An interactive allocation lasts at most four hours. If the GPU work needs more, the same command starts another session
that goes on from the saved state, once the ledger has the final charge of the one before.
``GPU_QOS=shared CPU_QOS=regular`` in front of the command submits an unattended chain with one GPU job instead.

.. code-block:: bash

    bash slurm/launch_rotated.sh compare --dry-run
"""

from __future__ import annotations

import os
import secrets
import shlex
import time
from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.frozen import lock, unchanged
from bragg_spotiflow.rotated.gpu import WARNING
from bragg_spotiflow.rotated.guard import AUTHORIZATION, ClosedData, authorize, authorized
from bragg_spotiflow.rotated.prepare import verify_protocol
from bragg_spotiflow.rotated.settings import Study, gpu_limit, minutes, receipt
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused, accounts, free_space
from bragg_spotiflow.roundb import budget as B
from bragg_spotiflow.roundb.launch import JobFailed, active_jobs, call, foreground, send

ORDER = ("prepare", "gpu", "post")
TITLE = {"prepare": "data, labels, calibration, protocol (CPU)", "gpu": "training and inference (one shared A100)",
         "post": "scores, decisions, recount, report (CPU)"}
PAUSED = 75                                      # exit code of a GPU job that saved its state and can go on
BATCH_HOURS = {"shared": 48, "regular": 48, "preempt": 48, "premium": 48}                     # Slurm limits, 2026-12-29
ACCOUNTING = (20, 15.0)                          # questions to the ledger after a session, and seconds between them


def wall_limit(s: Study, qos: str) -> int:
    """Longest allocation of a QOS in seconds. ``debug`` is refused: NERSC forbids production runs there.

    .. code-block:: python

        wall_limit(s, "shared_interactive")        # 14400
    """
    if "debug" in qos:
        raise Refused(f"QOS {qos} is for tests only; production runs are not allowed there")
    if "interactive" in qos:
        return int(3600 * float(s.cfg["resources"]["session_hours"]))
    if qos not in BATCH_HOURS:
        raise Refused(f"QOS {qos} is unknown here; use {', '.join(BATCH_HOURS)} or an interactive one")
    return 3600 * BATCH_HOURS[qos]


def prepared(s: Study) -> bool:
    """Whether the frozen protocol exists and still describes configuration, data and code.

    Raises
    ------
    Refused
        If it does not although fits or predictions exist: they must not be mixed with a changed protocol.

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


def finished(s: Study) -> dict[str, bool]:
    """Which jobs of a run have nothing left to do.

    .. code-block:: python

        finished(load_study())        # {'prepare': True, 'gpu': False, 'post': False}
    """
    ready, plan = prepared(s), P.chosen_plan(s)
    gpu = ready and plan is not None and all(receipt(s, u["unit"]) is not None for u in P.units(s, plan))
    return {"prepare": ready, "gpu": gpu, "post": gpu and receipt(s, "report") is not None}


def requestable(s: Study, balance: Mapping[str, Any]) -> int:
    """Longest walltime that the usable credit of a balance allows, in whole minutes.

    .. code-block:: python

        requestable(s, {"left": 26512.0})        # 26160
    """
    return B.request_seconds({"left": P.usable_credit(s, balance["left"])}, 0.0)


def gpu_seconds(s: Study, most: int, locked: Mapping[str, Any] | None, wall: int) -> dict[str, Any]:
    """What the GPU work needs, and the walltime to request within ``most`` seconds of credit and ``wall`` per job.

    Raises
    ------
    Refused
        If the leanest allowed work does not fit the credit. Nothing smaller is substituted.

    .. code-block:: python

        gpu_seconds(s, 26212, None, 14400)["request"]        # 14400
    """
    plan, reserve = P.chosen_plan(s), float(s.cfg["resources"]["exit_reserve_seconds"])
    if s.mode == "confirm":
        need, text = float(locked["needed_seconds"]), f"{locked['kind']} confirmation of {', '.join(locked['systems'])}"
    elif plan is None:
        need, text = P.forecast(s, P.schedules(s)[-1])["with_margin"], "the leanest schedule"
    else:
        # The margin protects the choice of a schedule; it must not strand a study whose last updates still fit.
        need, text = P.forecast(s, plan)["expected"] + reserve, "the unfinished work"
    need, sessions = P.with_sessions(s, need - reserve, wall)
    if need > most:
        raise Refused(f"{text} needs {need / 3600:.2f} GPU-h, but only {most / 3600:.2f} h can be requested. Nothing "
                      "was submitted and no GPU time was used")
    # Before the schedule is chosen the job needs the whole balance; later its margin is enough.
    wish = float(most) if plan is None and s.mode == "compare" else \
        max(need, P.forecast(s, plan or (0, 0))["with_margin"])
    return {"need": need, "text": text, "request": B.request_seconds({"left": float(most)}, 0.0, min(wish, most, wall)),
            "sessions": sessions}


def another_session(s: Study, scheduler: B.Scheduler, cap: int) -> dict[str, Any]:
    """The balance after a GPU session that ended only because its allocation did, with the final charge of it.

    Raises
    ------
    Refused
        If the job stopped for another reason, or Slurm does not give the final charge within some minutes.

    .. code-block:: python

        another_session(s, B.Scheduler(), 28800)["left"]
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


def command(s: Study, job: str, seconds: int, token: str, cap: int, account: tuple[str, str | None],
            environment: Mapping[str, str], after: str | None) -> list[str]:
    """Slurm arguments of one job; ``after`` is the job of a chain that must succeed first.

    .. code-block:: python

        command(s, "gpu", 14400, "ab12cd34", 28800, ("m0000_g", None), {}, None)
    """
    r, scripts = s.cfg["resources"], s.layout.project / "slurm"
    config = f"BRAGG_ROTATED_CONFIG={s.config_path}"                  # the jobs must read the same configuration
    common = ["-J", f"{B.PREFIX}gpu-{token}" if job == "gpu" else B.PREFIX + job, "-o",
              f"{s.layout.logs}/slurm/%x-%j.out", "--no-requeue",
              *([f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"] if after else [])]
    if job == "gpu":
        qos = environment.get("GPU_QOS", "shared_interactive")
        # `srun ... bash script` never reads the #SBATCH lines, so the signal before the limit is an option there.
        warning = [f"--signal=USR1@{WARNING}"] if "interactive" in qos else []
        return ["-A", account[0], "-C", "gpu&hbm40g", "-q", qos,
                "--gpus=1", "-c", str(r["gpu_cpus"]), "-t", B.hms(seconds), *warning, *common,
                f"--export=ALL,{config},{B.TOKEN}={token}", str(scripts / "rotated_gpu.sbatch"),
                # Half a second more, so that rounding cannot take a whole one from the limit that was agreed on.
                "--mode", s.mode, "--gpu-hours", f"{min(cap / 3600 + 0.5 / 3600, r['gpu_hours_ceiling']):.6f}"]
    # One whole node. srun binds the step to the CPUs it names, and the number of workers follows from them.
    return ["-A", account[1] or account[0].removesuffix("_g"), "-C", "cpu", "-q",
            environment.get("CPU_QOS", "interactive"), "-N", "1", "-c", "256", "-t", str(r["cpu_walltime"]), *common,
            f"--export=ALL,{config}", str(scripts / "rotated_cpu.sbatch"), job, "--mode", s.mode]


def launch(s: Study, preflight: bool = False, dry: bool = False, phrase: str = "", hours: float | str | None = None,
           environment: Mapping[str, str] | None = None, scheduler: B.Scheduler | None = None) -> list[str]:
    """Submit, validate (``preflight``) or print (``dry``) the missing jobs of a run; returns the new job ids.

    Raises
    ------
    Refused, Blocked, ClosedData, BudgetError
        If an earlier part is stale, the work does not fit the balance, or the confirmation is not authorized.

    .. code-block:: python

        launch(load_study(), dry=True)
    """
    environment, scheduler = os.environ if environment is None else environment, scheduler or B.Scheduler()
    r, folder, real = s.cfg["resources"], s.layout.budget, not (preflight or dry)
    cap = B.cap_seconds(hours, gpu_limit(r["gpu_hours_ceiling"]))
    wall = wall_limit(s, environment.get("GPU_QOS", "shared_interactive"))
    if wall_limit(s, environment.get("CPU_QOS", "interactive")) < 60 * minutes(r["cpu_walltime"]):
        raise Refused(f"the CPU QOS does not allow {r['cpu_walltime']}")
    with B.launch_lock(folder) if real else nullcontext():
        active = active_jobs(scheduler)
        if active:
            raise Refused(f"jobs on this ledger are active: {active}; wait for them, then run the same command again")
        if s.mode == "confirm":
            unchanged(s)
        balance, done = B.balance(folder, cap, scheduler), finished(s)
        missing = [j for j in ORDER if not done[j]]
        print(f"{s.cfg['experiment_id']}, {s.mode}\n  {B.summary(balance)}")
        if not missing:
            print(f"complete: {s.package / 'report.md'}")
            return []
        seconds, locked = 0, None
        most = requestable(s, balance) if "gpu" in missing else 0
        if s.mode == "confirm":
            # A confirmation keeps the size that was locked before its first test array was read, whatever the balance
            # is now. What is left of it needs no margin again.
            locked = lock(s, most) if not (s.layout.root / AUTHORIZATION).is_file() else authorized(s)["locked"] | {
                "needed_seconds": P.forecast(s, (0, 0))["expected"] + float(r["exit_reserve_seconds"])}
            if real:
                locked = authorize(s, phrase, locked)["locked"] | {"needed_seconds": locked["needed_seconds"]}
        if "gpu" in missing:
            if balance["open"]:
                raise Refused(f"an earlier GPU attempt has no final accounting yet: {balance['open']}")
            g = gpu_seconds(s, most, locked, wall)
            seconds = g["request"]
            print(f"  GPU: {g['text']} needs {g['need'] / 3600:.2f} h (prices {P.prices(s)['source']}); "
                  f"{most / 3600:.2f} h can be used; walltime {B.hms(seconds)}, unused time is not charged")
            if seconds < most and P.chosen_plan(s) is None and s.mode == "compare":
                print(f"  one allocation lasts at most {wall / 3600:g} h; longer work goes on in further sessions")
        free = free_space(s.layout.root)[0]
        if free < float(r["min_free_disk_gb"]) * 1e9:
            raise Refused(f"only {free / 1e9:.0f} GB are free below {s.layout.root}")
        token, account, here = secrets.token_hex(4), accounts(environment, scheduler), foreground(environment)

        def request(job: str, after: str | None) -> list[str]:
            return command(s, job, seconds, token, cap, account, environment, after)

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
            while job == "gpu":
                B.reserve(folder, token, seconds, cap)
                try:
                    new.append(send(request(job, new[-1] if new and not here else None), test=False))
                    B.submitted(folder, token, new[-1])
                    break
                except JobFailed as err:
                    if err.code != PAUSED:
                        raise
                    most = requestable(s, another_session(s, scheduler, cap))
                    # `request` reads these names, so the next session has its own reservation and walltime.
                    seconds, token = gpu_seconds(s, most, locked, wall)["request"], secrets.token_hex(4)
                    print(f"the allocation ended before the work; next session: walltime {B.hms(seconds)}", flush=True)
            if job != "gpu":
                new.append(send(request(job, new[-1] if new and not here else None), test=False))
                B.record_job(folder, job, new[-1])
            print(f"{'finished' if here else 'submitted'} {new[-1]}  {TITLE[job]}", flush=True)
        return new


def status(s: Study, scheduler: B.Scheduler | None = None) -> dict[str, Any]:
    """Finished jobs of both runs, the schedule, the decision, the queue and the GPU balance. Changes nothing.

    .. code-block:: python

        status(load_study())["gpu_hours"]["left"]
    """
    out: dict[str, Any] = {"experiment": s.cfg["experiment_id"], "root": str(s.first.layout.root)}
    for name, x in (("run_1", s.first), ("run_2", s.confirmation)):
        try:
            out[name] = finished(x)
        except (Refused, Blocked, ClosedData) as err:
            out[name] = str(err)
        path = x.layout.root / "decisions.json"
        if path.is_file():
            d = read_json(path)
            out[f"{name}_result"] = {"selected": d["selected"], "verdicts": {k: v["verdict"] for k, v in
                                                                            d["comparisons"].items()}}
    out["schedule"] = P.chosen_plan(s.first)
    try:
        scheduler = scheduler or B.Scheduler()
        balance = B.balance(s.layout.budget, B.cap_seconds(None, gpu_limit(s.cfg["resources"]["gpu_hours_ceiling"])),
                            scheduler)
        out["gpu_hours"] = {k: round(balance[k] / 3600, 3) for k in ("cap", "charged", "reserved", "left")}
        out["queue"] = active_jobs(scheduler)
    except (B.BudgetError, Refused) as err:
        out["gpu_hours"] = f"unknown: {err}"
    return out


__all__ = ["ORDER", "another_session", "command", "finished", "gpu_seconds", "launch", "prepared", "requestable",
           "status", "wall_limit"]
