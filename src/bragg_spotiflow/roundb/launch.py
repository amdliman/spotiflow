"""Launcher of Round B: one command, at most three jobs, all requested stages in one GPU allocation.

``all`` settles the plan from the finished Round A, computes the walltime of the unfinished work and submits what is
missing: a CPU job only if a stage needs the head part, one shared A100, one CPU job for the decision. Every request is
validated first. ``preflight`` and ``--dry-run`` create no job. No mode reads or changes a job of Round 7.

The jobs run one after another with ``srun`` in the interactive QOS, which start at once, so the launcher must stay open
(``tmux``). ``GPU_QOS=shared CPU_QOS=regular`` submits an unattended chain with ``sbatch`` instead.

.. code-block:: python

    launch(load_roundb(), "all", ["ranking", "refine"], hours=2, dry=True)
"""

from __future__ import annotations

import os
import secrets
import shlex
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.launch import Refused, accounts, free_space, sbatch
from bragg_spotiflow.roundb import budget as B
from bragg_spotiflow.roundb import work as W
from bragg_spotiflow.roundb.parents import NotReady, load_plan, resolve, routing, suggested
from bragg_spotiflow.roundb.report import stage_results, verdict
from bragg_spotiflow.roundb.settings import RoundB, receipt

ORDER = ("prepare", "gpu", "post")
PATIENCE = 1800        # seconds that an interactive request may wait for a free node
TITLE = {"prepare": "head families (CPU)", "gpu": "training and inference (one shared A100)",
         "post": "scores and decision (CPU)"}


def finished(b: RoundB, stages: Sequence[str]) -> dict[str, bool]:
    """Which jobs have nothing left to do for some stages.

    .. code-block:: python

        finished(b, ["context"])        # {'prepare': True, 'gpu': False, 'post': False}
    """
    ready = not set(stages) & set(W.FROZEN) or receipt(b, "head-part") is not None
    gpu = ready and all(receipt(b, u["receipt"]) is not None for u in W.units(b, stages))
    return {"prepare": ready, "gpu": gpu, "post": gpu and all(receipt(b, f"evaluated-{s}") is not None
                                                              for s in stages)}


def foreground(environment: Mapping[str, str]) -> bool:
    """Whether the jobs run in this terminal (interactive QOS) or as an unattended chain.

    Raises
    ------
    Refused
        If only one of ``GPU_QOS`` and ``CPU_QOS`` is interactive: the order of the jobs would be lost.

    .. code-block:: python

        foreground({"GPU_QOS": "shared", "CPU_QOS": "regular"})        # False
    """
    kinds = {"interactive" in environment.get(k, "interactive") for k in ("GPU_QOS", "CPU_QOS")}
    if len(kinds) > 1:
        raise Refused("GPU_QOS and CPU_QOS must both be interactive or both be batch QOS")
    return kinds.pop()


def call(arguments: Sequence[str], test: bool = False) -> list[str]:
    """The complete command of a request: ``srun`` for an interactive QOS, which refuses ``sbatch``, else ``sbatch``.

    .. code-block:: python

        call(["-q", "shared_interactive", "-c", "128", "job.sbatch", "post"])[:2]        # ['srun', '-n1']
    """
    if "interactive" not in arguments[arguments.index("-q") + 1]:
        return ["sbatch", *(["--test-only"] if test else []), *arguments]
    script = next(i for i, x in enumerate(arguments) if x.endswith(".sbatch"))
    options = [x for x in arguments[:script] if x != "--no-requeue"]           # unknown to srun, which never requeues
    return ["srun", *(["--test-only"] if test else []), "-n1", f"--immediate={PATIENCE}", *options, "bash",
            *arguments[script:]]


class JobFailed(Refused):
    """A job in this terminal ended with the exit code ``code``.

    .. code-block:: python

        JobFailed("sfbb-gpu ended with exit code 75", 75).code        # 75
    """

    def __init__(self, text: str, code: int) -> None:
        super().__init__(text)
        self.code = code


def send(arguments: Sequence[str], *, test: bool) -> str:
    """Validate a request, submit it, or run it to its end in this terminal; returns the job id.

    Raises
    ------
    Refused
        If Slurm rejects the request or a job in the foreground does not succeed (:class:`JobFailed`). Later jobs are
        then not started.

    .. code-block:: python

        send(command(b, "post", ["context"], 0, "", 0, ("m0000_g", None), {}, None), test=True)
    """
    line = call(arguments, test)
    if line[0] == "sbatch":
        return sbatch(arguments, test=test)
    if test:
        done = subprocess.run(line, capture_output=True, text=True, timeout=180)
        if done.returncode:
            raise Refused(f"srun --test-only failed: {(done.stderr or done.stdout).strip()}")
        return ""
    log = Path(arguments[arguments.index("-o") + 1])
    name = arguments[arguments.index("-J") + 1]
    print(f"running {name}; output: {log.parent}/{name}-<job id>.out", flush=True)
    code = subprocess.run(line, stdin=subprocess.DEVNULL).returncode
    if code:
        raise JobFailed(f"{name} ended with exit code {code}; see its output. Later jobs were not started; the same "
                        "command resumes", code)
    # srun does not return the job id; the newest output file of this name carries it.
    return max(log.parent.glob(f"{name}-*.out"), key=lambda p: p.stat().st_mtime).stem.rsplit("-", 1)[1]


def command(b: RoundB, job: str, stages: Sequence[str], seconds: int, token: str, cap: int,
            account: tuple[str, str | None], environment: Mapping[str, str], after: str | None) -> list[str]:
    """Slurm arguments of one job; ``after`` is the job of a chain that must succeed first.

    .. code-block:: python

        command(b, "gpu", ["context"], 3600, "ab12cd34", 14400, ("m0000_g", None), {}, None)
    """
    r, scripts = b.cfg["resources"], b.s.layout.project / "slurm"
    name = f"{B.PREFIX}gpu-{token}" if job == "gpu" else B.PREFIX + job
    config = f"BRAGG_ROUNDB_CONFIG={b.path}"                  # the jobs must read the configuration of this plan
    common = ["-t", B.hms(seconds) if job == "gpu" else str(r[f"{job}_walltime"]), "-J", name,
              "-o", f"{b.s.layout.logs}/slurm/%x-%j.out", "--no-requeue",
              *([f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"] if after else [])]
    if job == "gpu":
        return ["-A", account[0], "-C", "gpu&hbm40g", "-q", environment.get("GPU_QOS", "shared_interactive"),
                "--gpus=1", "-c", str(r["gpu_cpus"]), *common, f"--export=ALL,{config},{B.TOKEN}={token}",
                str(scripts / "roundb_gpu.sbatch"), "--stages", ",".join(stages), "--gpu-hours", f"{cap / 3600:.6f}"]
    # Not debug, where NERSC forbids production runs, and not shared, where CPU jobs waited hours for minutes of work.
    return [*(["-A", account[1]] if account[1] else []), "-C", "cpu", "-q",
            environment.get("CPU_QOS", "shared_interactive"), "-c", str(r[f"{job}_cpus"]), *common,
            f"--export=ALL,{config}", str(scripts / "roundb_cpu.sbatch"), job, "--stages", ",".join(stages)]


def active_jobs(scheduler: B.Scheduler) -> dict[str, str]:
    """Queued or running job of every step of this round.

    .. code-block:: python

        active_jobs(Scheduler())        # {'gpu': '124', 'post': '125'}
    """
    out: dict[str, str] = {}
    for number, q in scheduler.queue().items():
        step = q["name"].removeprefix("sfb7-").split("-")[0]
        if q["name"].startswith("sfb7-") and step in ORDER:
            if step in out:
                raise Refused(f"two active jobs for {TITLE[step]}: {out[step]} and {number}; cancel one first")
            out[step] = number
    return out


def launch(b: RoundB, mode: str, stages: Sequence[str], hours: float | str | None = None, dry: bool = False,
           approval: str = "", environment: Mapping[str, str] | None = None, scheduler: B.Scheduler | None = None
           ) -> list[str]:
    """Submit (``all``), validate (``preflight``) or print (``dry``) the missing jobs; returns the new job ids.

    Raises
    ------
    Refused, NotReady, Blocked, BudgetError
        If Round A is unfinished or does not support a stage, the forecast exceeds the balance, or anything is unclear.

    .. code-block:: python

        launch(b, "all", ["auto"], hours=3)
    """
    environment, scheduler = os.environ if environment is None else environment, scheduler or B.Scheduler()
    r, folder, kind = b.cfg["resources"], b.s.layout.budget, "print" if dry else mode
    cap = B.cap_seconds(hours, float(r["gpu_hours_ceiling"]))
    stages = suggested(b) if list(stages) == ["auto"] else list(stages)
    if not stages:
        raise Refused("the routes recommend no further comparison; name the stages and an approval to run one anyway")
    with B.launch_lock(folder) if kind == "all" else nullcontext():
        active = active_jobs(scheduler)
        if active:
            # Neither the plan nor the stages of a job may change after it was sent.
            raise Refused(f"jobs of this round are active: {active}; wait for them, then run the same command again")
        plan = resolve(b, stages, approval, save=kind == "all")
        closed = W.closed_stages(b, plan, stages)
        if closed:
            raise Refused("; ".join(closed))
        print(describe(plan))
        return _chain(b, kind, stages, cap, environment, scheduler)


def describe(plan: Mapping[str, Any]) -> str:
    """The reference arm, who chose it and the routes that follow from it, in the words of every mode.

    .. code-block:: python

        describe(load_plan(b))
    """
    head, own = plan["reference"], plan["configuration"]
    return (f"{own['experiment_id']} ({own['file']}, fingerprint {own['science_sha256'][:12]}): reference "
            f"{head['arm']}, chosen by {head['chosen_by']}; Round A decision: {head['round_a']['arm']}\n"
            f"  next comparison: {plan['next_comparison']}; routes: "
            + ", ".join(f"{k} {v}" for k, v in plan["routes"].items()))


def _chain(b: RoundB, kind: str, stages: Sequence[str], cap: int, environment: Mapping[str, str],
           scheduler: B.Scheduler) -> list[str]:
    r, folder = b.cfg["resources"], b.s.layout.budget
    done, balance = finished(b, stages), B.balance(folder, cap, scheduler)
    missing = [j for j in ORDER if not done[j]]
    if not missing:
        print(f"complete: {b.root / 'report.md'}")
        return []
    seconds = 0
    print(f"Round B ({b.cfg['experiment_id']}), stages: {', '.join(stages)}\n  {B.summary(balance)}")
    if "gpu" in missing:
        if balance["open"]:
            raise Refused(f"an earlier GPU attempt has no final accounting yet: {balance['open']}")
        need, most = W.forecast(b, stages), B.request_seconds(balance, float(r["unrequested_seconds"]))
        print(f"  GPU time: {need['expected'] / 3600:.2f} h expected, {need['with_margin'] / 3600:.2f} h with margin "
              f"(prices: {need['prices']})")
        if need["with_margin"] > most:
            raise Refused(f"only {most / 3600:.2f} h can be requested; nothing was submitted. Request fewer stages")
        seconds = B.request_seconds(balance, float(r["unrequested_seconds"]), need["with_margin"])
    free = free_space(b.root)[0]
    if free < float(r["min_free_disk_gb"]) * 1e9:
        raise Refused(f"only {free / 1e9:.0f} GB are free below {b.root}")
    token, account, before = secrets.token_hex(4), accounts(environment, scheduler), None
    here = foreground(environment)

    def request(job: str, after: str | None) -> list[str]:
        return command(b, job, stages, seconds, token, cap, account, environment, after)

    if kind == "print":
        for i, job in enumerate(missing):
            print(shlex.join(call(request(job, f"<{missing[i - 1]}>" if i and not here else None))))
        print("dry run: nothing was submitted, recorded or written")
        return []
    for job in missing:
        send(request(job, None), test=True)
    print(f"Slurm accepts all {len(missing)} requests (--test-only)")
    if kind == "preflight":
        return []
    (b.s.layout.logs / "slurm").mkdir(parents=True, exist_ok=True)
    new: list[str] = []
    for job in missing:
        if job == "gpu":
            B.reserve(folder, token, seconds, cap)
        before = send(request(job, None if here else before), test=False)
        if job == "gpu":
            B.submitted(folder, token, before)
        else:
            B.record_job(folder, job, before)
        new.append(before)
        print(f"{'finished' if here else 'submitted'} {before}  {TITLE[job]}")
    return new


def status(b: RoundB, scheduler: B.Scheduler | None = None) -> dict[str, Any]:
    """Plan, finished units, open jobs, GPU balance and the current decisions. Changes nothing.

    .. code-block:: python

        status(load_roundb())["round_a"]
    """
    out: dict[str, Any] = {"experiment": b.cfg["experiment_id"], "configuration": str(b.path), "root": str(b.root)}
    try:
        known = routing(b)
        out["round_a"] = {"finished": True, "decision": known["reference"]["round_a"]["arm"]}
        out["reference"] = known["reference"]["arm"]
        out["routes"] = {r["route"]: r["status"] for r in known["routes"]}
        out["suggested_stages"] = suggested(b)
    except (NotReady, Blocked) as err:
        return out | {"round_a": {"finished": False, "reason": str(err)}}
    plan = None
    try:
        plan = load_plan(b)
        out["plan"] = {"reference": plan["reference"]["arm"], "queries": plan["queries"]["value"],
                       "stages": {k: v["status"] for k, v in plan["requested"].items()}}
        out["jobs_finished"] = {k: finished(b, [k]) for k in plan["requested"]}
    except NotReady as err:
        out["plan"] = str(err)
    out["decisions"] = {k: {"state": r["state"]} | (verdict(r["content"]) if r["state"] == "current" else {})
                        for k, r in stage_results(b, plan, W.ORDER).items()}
    try:
        scheduler = scheduler or B.Scheduler()
        balance = B.balance(b.s.layout.budget, B.cap_seconds(None, float(b.cfg["resources"]["gpu_hours_ceiling"])),
                            scheduler)
        out["gpu_hours"] = {k: round(balance[k] / 3600, 3) for k in ("cap", "charged", "reserved", "left")}
        out["queue"] = active_jobs(scheduler)
    except (B.BudgetError, Refused) as err:
        out["gpu_hours"] = f"unknown: {err}"
    return out


__all__ = ["ORDER", "active_jobs", "call", "command", "describe", "finished", "foreground", "launch", "send", "status"]
