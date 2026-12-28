"""The four GPU-hours of Round 6: one record of every job, reconciled with Slurm before anything is requested.

The record lives in ``<runs>/sf-bragg-round6-budget``, outside the experiment folder, and is append-only: a restart, a
code change or a new run directory never resets it. Before ``sbatch`` an *intent* reserves the full requested time
under a token that is also part of the job name. A job is charged with its allocated GPU-seconds from ``sacct`` (top
level, all duplicates), or with the longer span its runner reported. As long as a job is pending, running or not
accounted for, its whole request stays reserved and nothing else can be submitted.

.. code-block:: python

    b = balance(folder, cap_seconds(4), Scheduler())
    b["charged"], b["reserved"], request_seconds(b)
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import read_json, write_json

CEILING_HOURS = 4.0                     # authorized for the whole round; no option can exceed it
JOB_NAME = "sfb6-gpu"
CPU_NAME = "sfb6-cpu"
FIRST_DAY = "2026-12-27"                # no Round 6 job can be older
SETTLE_SECONDS = 120.0                  # Slurm may need this long to show a job that sbatch just created
FINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE",
         "PREEMPTED", "REVOKED")


class BudgetError(RuntimeError):
    """The balance is exhausted, uncertain or does not cover this process."""


def cap_seconds(hours: float | str | None, configured: float = CEILING_HOURS) -> int:
    """GPU-seconds allowed in total: the smaller of the wish, the configuration and the authorized four hours.

    Raises
    ------
    BudgetError
        If a value is not a positive finite number or exceeds four hours.

    .. code-block:: python

        cap_seconds(4), cap_seconds("2.5")       # (14400, 9000)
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
            raise BudgetError(f"{name} is {number:g}; Round 6 is authorized for {CEILING_HOURS:g} GPU-hours in total")
        values.append(number)
    return math.floor(min(values) * 3600)


class Scheduler:
    """The three Slurm queries. A failed query raises, so an unknown state is never read as "no job".

    .. code-block:: python

        Scheduler().queue()       # {'123': {'name': 'sfb6-gpu-ab12cd34', 'state': 'PENDING'}}
    """

    def run(self, *command: str) -> str:
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=90)
        except (OSError, subprocess.TimeoutExpired) as err:
            raise BudgetError(f"{command[0]} is not available ({err}); the balance is unknown") from err
        if done.returncode:
            raise BudgetError(f"{command[0]} failed ({done.stderr.strip()[:200]}); the balance is unknown")
        return done.stdout

    def queue(self) -> dict[str, dict[str, str]]:
        """Jobs of this user that Slurm still holds."""
        out = {}
        for line in self.run("squeue", "--me", "-h", "-o", "%i|%j|%T").splitlines():
            job, name, state = line.strip().split("|")
            out[job] = {"name": name, "state": state}
        return out

    def accounting(self) -> list[dict[str, Any]]:
        """Every allocation named after this round, duplicates of requeued jobs included."""
        text = self.run("sacct", "-X", "-n", "-P", "--duplicates", "-S", FIRST_DAY, "-o",
                        "JobID,JobName%60,State,ElapsedRaw,AllocTRES,ReqTRES,Start,End")
        rows = []
        for line in text.splitlines():
            job, name, state, elapsed, allocated, requested, start, end = line.split("|")
            if name.startswith((JOB_NAME, CPU_NAME)):
                rows.append({"job": job, "name": name, "state": state.split()[0] if state else "UNKNOWN",
                             "elapsed": int(elapsed or 0), "gpus": gpu_count(allocated or requested),
                             "start": start, "end": end})
        return rows


def gpu_count(tres: str) -> int:
    """GPUs in a Slurm TRES list.

    .. code-block:: python

        gpu_count("billing=32,cpu=32,gres/gpu:a100=1,gres/gpu=1,mem=57472M,node=1")      # 1
    """
    plain = re.search(r"gres/gpu=(\d+)", tres)
    if plain:
        return int(plain.group(1))
    return sum(int(n) for n in re.findall(r"gres/gpu:[^=,]+=(\d+)", tres))


# ---------------------------------------------------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------------------------------------------------


def _append(folder: Path, row: Mapping[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "ledger.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.time(), **row}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def events(folder: Path) -> list[dict[str, Any]]:
    """All lines of the record.

    Raises
    ------
    BudgetError
        If a line cannot be read: a damaged record leaves the balance uncertain.

    .. code-block:: python

        [e["event"] for e in events(folder)]       # ['intent', 'submitted', ...]
    """
    path = folder / "ledger.jsonl"
    if not path.is_file():
        return []
    try:
        return [json.loads(line) for line in path.read_text().splitlines()]
    except json.JSONDecodeError as err:
        raise BudgetError(f"{path} is damaged ({err}); the balance is unknown") from err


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
            raise BudgetError("another Round 6 launcher is running") from None
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def reserve(folder: Path, token: str, seconds: int, cap: int) -> None:
    """Record a request before ``sbatch`` sees it.

    .. code-block:: python

        reserve(folder, "ab12cd34", 14100, 14400)
    """
    _append(folder, {"event": "intent", "token": token, "seconds": int(seconds), "cap": int(cap)})


def submitted(folder: Path, token: str, job: str) -> None:
    """Record the job that ``sbatch`` created for a token."""
    _append(folder, {"event": "submitted", "token": token, "job": str(job)})


def record_cpu(folder: Path, job: str) -> None:
    """Record a CPU job; it costs no GPU time and only appears in the accounting."""
    _append(folder, {"event": "cpu", "job": str(job)})


def observe(folder: Path, token: str, job: str, start: float, **extra: Any) -> None:
    """Report from inside the job that it is alive; kept per token in a file of its own.

    .. code-block:: python

        observe(folder, token, os.environ["SLURM_JOB_ID"], job_start)
    """
    path = folder / "observed" / f"{token}.json"
    old = read_json(path) if path.is_file() else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, old | {"token": token, "job": str(job), "start": min(start, old.get("start", start)),
                            "last": time.time(), **extra})


def balance(folder: Path, cap: int, scheduler: Scheduler, now: float | None = None) -> dict[str, Any]:
    """Charged and reserved GPU-seconds of the round, one row per attempt.

    An attempt without a job is dropped only if ``squeue`` and ``sacct`` both do not know its token and it is older than
    two minutes. A finished job is charged with the larger of its Slurm time and the span its runner saw.

    Returns
    -------
    dict[str, Any]
        ``cap``, ``charged``, ``reserved``, ``left`` (never negative), ``open`` (attempts that block another
        submission) and ``attempts``.

    .. code-block:: python

        balance(folder, 14400, Scheduler())["left"]
    """
    now = time.time() if now is None else now
    queue, accounts = scheduler.queue(), scheduler.accounting()
    attempts: dict[str, dict[str, Any]] = {}
    for e in events(folder):
        if e["event"] == "intent":
            attempts[e["token"]] = {"token": e["token"], "requested": int(e["seconds"]), "cap": e["cap"],
                                    "intent": e["time"], "job": None}
        elif e["event"] == "submitted":
            attempts[e["token"]]["job"] = e["job"]
    by_name = {f"{JOB_NAME}-{t}": t for t in attempts}
    gpu_rows = [r for r in accounts if r["name"].startswith(JOB_NAME)]
    # A job of this round that the record does not know, for example after its folder was lost, counts as well.
    for job, name in [(r["job"], r["name"]) for r in gpu_rows] + [
            (j, q["name"]) for j, q in queue.items() if q["name"].startswith(JOB_NAME)]:
        token = by_name.get(name)
        if token is None:
            token = next((t for t, a in attempts.items() if a["job"] == job), None) or f"unrecorded-{job}"
        attempts.setdefault(token, {"token": token, "requested": cap, "cap": cap, "intent": 0.0, "job": None})
        attempts[token]["job"] = attempts[token]["job"] or job
    charged = reserved = 0.0
    waiting = []
    for token, a in attempts.items():
        seen = folder / "observed" / f"{token}.json"
        observed = read_json(seen) if seen.is_file() else None
        a["job"] = a["job"] or (observed or {}).get("job")
        own = [r for r in gpu_rows if r["job"] == a["job"]]
        span = max(0.0, observed["last"] - observed["start"]) if observed else 0.0
        slurm = float(sum(r["elapsed"] * max(r["gpus"], 1) for r in own))
        a |= {"slurm_seconds": slurm, "observed_seconds": span, "state": own[-1]["state"] if own else None,
              "start": own[-1]["start"] if own else None, "end": own[-1]["end"] if own else None}
        final = bool(own) and all(r["state"] in FINAL for r in own) and a["job"] not in queue
        if final:
            a["charged"], a["reserved"], a["status"] = max(slurm, span), 0.0, "charged"
        elif a["job"] is None and now - a["intent"] > SETTLE_SECONDS:
            a["charged"], a["reserved"], a["status"] = 0.0, 0.0, "never created"
        else:
            a["charged"], a["reserved"] = 0.0, max(float(a["requested"]), slurm, span)
            a["status"] = "active" if a["job"] in queue else "not accounted for yet"
            waiting.append(token)
        charged, reserved = charged + a["charged"], reserved + a["reserved"]
    return {"cap": int(cap), "charged": charged, "reserved": reserved, "left": max(0.0, cap - charged - reserved),
            "open": waiting, "attempts": list(attempts.values())}


def request_seconds(b: Mapping[str, Any], unrequested: float = 300.0, wanted: float | None = None) -> int:
    """Largest allowed walltime in whole minutes, or less if ``wanted`` is smaller (rounded up to a minute).

    .. code-block:: python

        request_seconds({"left": 14400.0}) / 3600       # 3.9167: 03:55:00
    """
    most = max(0, math.floor((b["left"] - unrequested) / 60.0)) * 60
    return most if wanted is None else min(most, math.ceil(wanted / 60.0) * 60)


def hms(seconds: float) -> str:
    """Slurm walltime of a number of seconds.

    .. code-block:: python

        hms(14100)       # '03:55:00'
    """
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


# ---------------------------------------------------------------------------------------------------------------------
# Inside the job
# ---------------------------------------------------------------------------------------------------------------------


def _epoch(text: str) -> float | None:
    try:
        return datetime.fromisoformat(text.strip()).timestamp()
    except ValueError:
        return None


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

        authorize_runner(folder, 14400, Scheduler(), os.environ, 180)["deadline"]
    """
    job, token = environment.get("SLURM_JOB_ID"), environment.get("BRAGG_ROUND6_TOKEN")
    if not job or not token:
        raise BudgetError("the GPU runner needs a Slurm allocation made by slurm/launch_round6.sh")
    record = [e for e in events(folder) if e.get("token") == token]
    intent = next((e for e in record if e["event"] == "intent"), None)
    if intent is None:
        raise BudgetError(f"no budget reservation exists for token {token}")
    jobs = {e["job"] for e in record if e["event"] == "submitted"}
    if jobs - {job}:
        raise BudgetError(f"the reservation {token} belongs to job {jobs}, not to {job}")
    line = scheduler.run("squeue", "-h", "-j", job, "-o", "%j|%S|%e").strip().split("|")
    if len(line) != 3 or line[0] != f"{JOB_NAME}-{token}":
        raise BudgetError(f"job {job} is not the one that was reserved as {token}")
    start, end = _epoch(line[1]), _epoch(line[2])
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


def summary(b: Mapping[str, Any]) -> str:
    """One line for the terminal.

    .. code-block:: python

        summary(balance(folder, 14400, Scheduler()))
    """
    text = (f"GPU budget: {b['cap'] / 3600:.2f} h; used {b['charged'] / 3600:.2f} h, reserved "
            f"{b['reserved'] / 3600:.2f} h, left {b['left'] / 3600:.2f} h")
    return text + "".join(f"\n  {a['job'] or a['token']}: {a['status']}, {a['state'] or 'no accounting'}, "
                          f"{(a['charged'] or a['reserved']) / 3600:.2f} h" for a in b["attempts"])


__all__ = ["BudgetError", "Scheduler", "authorize_runner", "balance", "cap_seconds", "hms", "launch_lock", "observe",
           "record_cpu", "request_seconds", "reserve", "submitted"]
