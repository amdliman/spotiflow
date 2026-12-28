"""The six GPU-hours of Round 7: a record of its own, reconciled with Slurm before anything is requested.

The record lives in ``<runs>/sf-bragg-round7-budget``, outside the experiment folder, and is append-only: a restart, a
code change or a new run directory never resets it. The rules are those of Round 6. Before ``sbatch`` an *intent*
reserves the whole request under a token that is part of the job name. A finished job is charged with its allocated
GPU-seconds from ``sacct`` or with the longer span its runner reported. While a job is pending, running or not accounted
for, its whole request stays reserved. The Round 6 record is never read or written.

.. code-block:: python

    b = balance(folder, cap_seconds(6), Scheduler())
    b["charged"], b["reserved"], request_seconds(b)
"""

from __future__ import annotations

import fcntl
import math
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round6 import budget as B6
from bragg_spotiflow.round6.budget import (
    FINAL,
    SETTLE_SECONDS,
    BudgetError,
    events,
    gpu_count,
    hms,
    observe,
    request_seconds,
    reserve,
    submitted,
    summary,
)

CEILING_HOURS = 6.0                     # authorized for the whole round, extensions included
PREFIX = "sfb7-"
GPU_JOB, PREPARE_JOB, POST_JOB = "sfb7-gpu", "sfb7-prep", "sfb7-post"
FIRST_DAY = "2026-12-27"                # no Round 7 job can be older


def cap_seconds(hours: float | str | None, configured: float = CEILING_HOURS) -> int:
    """GPU-seconds allowed in total: the smaller of the wish, the configuration and the authorized six hours.

    Raises
    ------
    BudgetError
        If a value is not a positive finite number or exceeds six hours.

    .. code-block:: python

        cap_seconds(6), cap_seconds("2.5")       # (21600, 9000)
    """
    values = []
    for name, value in (("resources.gpu_hours_ceiling", configured), ("--gpu-hours", hours)):
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise BudgetError(f"{name} is not a number: {value!r}") from None
        if not math.isfinite(number) or number <= 0:
            raise BudgetError(f"{name} must be a positive number of hours, not {value}")
        if number > CEILING_HOURS:
            raise BudgetError(f"{name} is {number:g}; Round 7 is authorized for {CEILING_HOURS:g} GPU-hours in total")
        values.append(number)
    return math.floor(min(values) * 3600)


class Scheduler(B6.Scheduler):
    """The Slurm queries of Round 6 for the jobs of this round. A failed query raises: unknown is never "no job".

    .. code-block:: python

        Scheduler().accounting()       # every allocation named sfb7-*
    """

    def accounting(self) -> list[dict[str, Any]]:
        text = self.run("sacct", "-X", "-n", "-P", "--duplicates", "-S", FIRST_DAY, "-o",
                        "JobID,JobName%60,State,ElapsedRaw,AllocTRES,ReqTRES,Start,End,CPUTimeRAW")
        rows = []
        for line in text.splitlines():
            job, name, state, elapsed, allocated, requested, start, end, cpu = line.split("|")
            if name.startswith(PREFIX):
                rows.append({"job": job, "name": name, "state": state.split()[0] if state else "UNKNOWN",
                             "elapsed": int(elapsed or 0), "gpus": gpu_count(allocated or requested),
                             "start": start, "end": end, "cpu_seconds": int(cpu or 0)})
        return rows


@contextmanager
def launch_lock(folder: Path) -> Iterator[None]:
    """One launcher at a time.

    Raises
    ------
    BudgetError
        If another launcher holds the lock.

    .. code-block:: python

        with launch_lock(folder): ...
    """
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "launch.lock", "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise BudgetError("another Round 7 launcher is running") from None
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def record_job(folder: Path, kind: str, job: str) -> None:
    """Record a CPU job. It costs no GPU time and appears in the accounting only.

    .. code-block:: python

        record_job(folder, "prepare", "123")
    """
    B6._append(folder, {"event": "cpu", "kind": kind, "job": str(job)})


def balance(folder: Path, cap: int, scheduler: Scheduler, now: float | None = None) -> dict[str, Any]:
    """Charged and reserved GPU-seconds of the round, one row per attempt.

    An attempt without a job is dropped only if ``squeue`` and ``sacct`` both do not know its token and it is older than
    two minutes. A job of this round that the record does not know counts with the whole ceiling until it is accounted.

    Returns
    -------
    dict[str, Any]
        ``cap``, ``charged``, ``reserved``, ``left`` (never negative), ``open`` (attempts that block another
        submission) and ``attempts``.

    .. code-block:: python

        balance(folder, 21600, Scheduler())["left"]
    """
    now = time.time() if now is None else now
    queue, accounts = scheduler.queue(), [r for r in scheduler.accounting() if r["name"].startswith(GPU_JOB)]
    attempts: dict[str, dict[str, Any]] = {}
    for e in events(folder):
        if e["event"] == "intent":
            attempts[e["token"]] = {"token": e["token"], "requested": int(e["seconds"]), "cap": e["cap"],
                                    "intent": e["time"], "job": None}
        elif e["event"] == "submitted":
            attempts[e["token"]]["job"] = e["job"]
    seen_jobs = [(r["job"], r["name"]) for r in accounts]
    seen_jobs += [(j, q["name"]) for j, q in queue.items() if q["name"].startswith(GPU_JOB)]
    for job, name in seen_jobs:
        token = name.removeprefix(f"{GPU_JOB}-")
        if token not in attempts:
            token = next((t for t, a in attempts.items() if a["job"] == job), f"unrecorded-{job}")
            attempts.setdefault(token, {"token": token, "requested": cap, "cap": cap, "intent": 0.0, "job": None})
        attempts[token]["job"] = attempts[token]["job"] or job
    charged = reserved = 0.0
    waiting = []
    for token, a in attempts.items():
        path = folder / "observed" / f"{token}.json"
        observed = read_json(path) if path.is_file() else None
        a["job"] = a["job"] or (observed or {}).get("job")
        own = [r for r in accounts if r["job"] == a["job"]]
        span = max(0.0, observed["last"] - observed["start"]) if observed else 0.0
        slurm = float(sum(r["elapsed"] * max(r["gpus"], 1) for r in own))
        a |= {"slurm_seconds": slurm, "observed_seconds": span, "state": own[-1]["state"] if own else None,
              "start": own[-1]["start"] if own else None, "end": own[-1]["end"] if own else None,
              "charged": 0.0, "reserved": 0.0}
        if own and all(r["state"] in FINAL for r in own) and a["job"] not in queue:
            a["charged"], a["status"] = max(slurm, span), "charged"
        elif a["job"] is None and now - a["intent"] > SETTLE_SECONDS:
            a["status"] = "never created"
        else:
            a["reserved"] = max(float(a["requested"]), slurm, span)
            a["status"] = "active" if a["job"] in queue else "not accounted for yet"
            waiting.append(token)
        charged, reserved = charged + a["charged"], reserved + a["reserved"]
    return {"cap": int(cap), "charged": charged, "reserved": reserved, "left": max(0.0, cap - charged - reserved),
            "open": waiting, "attempts": list(attempts.values())}


def authorize_runner(folder: Path, cap: int, scheduler: Scheduler, environment: Mapping[str, str],
                     exit_reserve: float) -> dict[str, Any]:
    """Check that this process is the recorded GPU job and return its start and its last allowed second.

    The deadline is the earliest of the scheduler's end, the authorized duration after the start of the allocation and
    the cumulative balance, minus ``exit_reserve``.

    Raises
    ------
    BudgetError
        Without an allocation, without a matching reservation, or if the balance is used up.

    .. code-block:: python

        authorize_runner(folder, 21600, Scheduler(), os.environ, 180)["deadline"]
    """
    job, token = environment.get("SLURM_JOB_ID"), environment.get("BRAGG_ROUND7_TOKEN")
    if not job or not token:
        raise BudgetError("the GPU runner needs a Slurm allocation made by slurm/launch_round7.sh")
    record = [e for e in events(folder) if e.get("token") == token]
    intent = next((e for e in record if e["event"] == "intent"), None)
    if intent is None:
        raise BudgetError(f"no budget reservation exists for token {token}")
    jobs = {e["job"] for e in record if e["event"] == "submitted"}
    if jobs - {job}:
        raise BudgetError(f"the reservation {token} belongs to job {jobs}, not to {job}")
    line = scheduler.run("squeue", "-h", "-j", job, "-o", "%j|%S|%e").strip().split("|")
    if len(line) != 3 or line[0] != f"{GPU_JOB}-{token}":
        raise BudgetError(f"job {job} is not the one that was reserved as {token}")
    start, end = B6._epoch(line[1]), B6._epoch(line[2])
    if start is None or end is None:
        raise BudgetError(f"Slurm gives no start or end for job {job}")
    cap = min(int(cap), int(intent["cap"]))
    others = [a for a in balance(folder, cap, scheduler)["attempts"] if a["token"] != token]
    left = cap - sum(a["charged"] + a["reserved"] for a in others)
    limits = {"scheduler end": end, "authorized duration": start + float(intent["seconds"]),
              "cumulative balance": start + left}
    first = min(limits, key=limits.get)
    if limits[first] - exit_reserve <= time.time():
        raise BudgetError(f"no time is left ({first})")
    observe(folder, token, job, start)
    return {"token": token, "job": job, "start": start, "limits": limits, "binding_limit": first,
            "deadline": limits[first] - exit_reserve, "cap": cap, "charged_before": cap - left}


__all__ = ["CEILING_HOURS", "GPU_JOB", "POST_JOB", "PREPARE_JOB", "BudgetError", "Scheduler", "authorize_runner",
           "balance", "cap_seconds", "events", "hms", "launch_lock", "observe", "record_job", "request_seconds",
           "reserve", "submitted", "summary"]
