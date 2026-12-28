"""The launcher behind ``slurm/launch_round7.sh``: what is finished, what is queued, and the jobs that are missing.

The chain is CPU preparation -> one shared GPU -> CPU evaluation. Every job starts only if the one before succeeded, and
Slurm removes a job whose dependency failed. Finished stages are recognized by their receipts and never queued again.
The GPU request is reserved in the budget record before ``sbatch`` sees it. Nothing is requeued automatically; the same
command continues.

.. code-block:: bash

    bash slurm/launch_round7.sh all --gpu-hours 6 --dry-run
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import code_revision, read_json, sha256_file
from bragg_spotiflow.round7 import budget as B
from bragg_spotiflow.round7 import plan as P
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.prepare import STEPS, architecture_file, verify_protocol
from bragg_spotiflow.round7.settings import Settings, receipt

MODES = ("all", "preflight", "status", "recount", "extensions")
ORDER = ("prepare", "gpu", "post")
TITLE = {"prepare": "CPU preparation", "gpu": "GPU: fits and inference", "post": "CPU evaluation and package",
         "recount": "CPU recount"}
JOB = {"prepare": B.PREPARE_JOB, "gpu": B.GPU_JOB, "post": B.POST_JOB, "recount": "sfb7-recount"}
PLANE_BYTES = 256 * 256 * 4
# Sizes of the synthetic run per raw maximum (proposals, matches at 2 and 1 px, diagnostics), and of one fit.
BYTES_PER_MAXIMUM, MAXIMA_PER_FRAME, FIT_BYTES = 130, 1300, 0.6e9
OVERRIDES = ("BRAGG_ROUND7_CONFIG", "BRAGG_ROUND7_DATA", "BRAGG_ROUND7_LATTICE")


class Refused(RuntimeError):
    """Nothing more was submitted; the message says why."""


# ---------------------------------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------------------------------


def prepared(s: Settings) -> bool:
    """Whether the frozen protocol exists and still describes the present configuration, data and code.

    Raises
    ------
    Refused
        If it does not, and fits already exist: they must not be mixed with a changed protocol.

    .. code-block:: python

        prepared(load_settings())
    """
    if not (s.layout.root / "protocol.json").is_file():
        return False
    try:
        verify_protocol(s)
    except Blocked as err:
        if any(s.layout.fits.glob("*/*/fit.json")):
            raise Refused(f"{err}. Fits exist under the old protocol; restore the code and configuration, or give the "
                          "changed experiment its own experiment_id") from err
        return False
    return True


def published(s: Settings, stages: Sequence[str]) -> bool:
    """Whether the package was recounted and sealed after the last of these GPU stages, and its ZIP is intact.

    .. code-block:: python

        published(load_settings(), ["main"])
    """
    done, archive = receipt(s, "verified"), s.package.with_suffix(".zip")
    if done is None or not archive.is_file() or sha256_file(archive) != done["record"]["zip_sha256"]:
        return False
    return all(x == P.MAIN or receipt(s, f"compared-{x}") is not None for x in stages)


def finished(s: Settings, stages: Sequence[str]) -> dict[str, bool]:
    """Which jobs of the chain have nothing left to do.

    .. code-block:: python

        finished(s, ["main"])        # {'prepare': True, 'gpu': False, 'post': False}
    """
    ready = prepared(s)
    if ready and "Mixed-wide" in stages:
        ready = receipt(s, "wide") is not None
    gpu = ready and all(receipt(s, P.complete_name(x)) is not None for x in stages)
    return {"prepare": ready, "gpu": gpu, "post": gpu and published(s, stages)}


def queued(queue: Mapping[str, Mapping[str, str]]) -> dict[str, list[str]]:
    """Active jobs of this round per stage.

    .. code-block:: python

        queued(Scheduler().queue())        # {'prepare': ['123'], 'gpu': ['124'], 'post': []}
    """
    out = {k: [j for j, q in queue.items() if q["name"] == JOB[k] or (k == "gpu" and q["name"].startswith(JOB[k]))]
           for k in ORDER}
    many = [k for k, jobs in out.items() if len(jobs) > 1]
    if many:
        raise Refused(f"several active jobs for {', '.join(many)}: {out}. Cancel the surplus ones first")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Checks on this node
# ---------------------------------------------------------------------------------------------------------------------


def projected_bytes(s: Settings, counts: Mapping[str, Any], fits: int) -> int:
    """Scratch space of the whole run from the frames in use; repeated exposures and seeds need no extra inputs.

    .. code-block:: python

        projected_bytes(s, P.counts(s), 4) / 1e9
    """
    inputs = PLANE_BYTES * sum(counts[k] for k in ("train", "primary", "additional"))
    inferred = sum(counts[k] for k in P.PARTS_INFERRED) * fits
    return int(inputs + inferred * MAXIMA_PER_FRAME * BYTES_PER_MAXIMUM + fits * FIT_BYTES)


def free_space(folder: Path) -> tuple[float, str]:
    """Free bytes for this user: the smaller of the file system and the quota, with the source of the number.

    .. code-block:: python

        free_space(Path("/pscratch/sd/i/iman"))
    """
    while not folder.exists():
        folder = folder.parent
    free, source = float(shutil.disk_usage(folder).free), "file system"
    if shutil.which("showquota") and str(folder).startswith("/pscratch"):
        try:
            text = subprocess.run(["showquota", "--json"], capture_output=True, text=True, timeout=30).stdout
            row = next(r for r in json.loads(text) if r["fs"] == "pscratch")
            size = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "TiB": 2**40, "PiB": 2**50}
            quota, used = (float(row[k][:-3]) * size[row[k][-3:]] for k in ("space_quota", "space_used"))
            return min(free, quota - used), "quota"
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, StopIteration):
            source = "file system; the quota could not be read"
    return free, source


def check_site(s: Settings, counts: Mapping[str, Any], fits: int) -> tuple[list[str], list[str]]:
    """Problems that would stop a job, and the facts to show: paths, versions, permissions and space.

    Reads catalogs and folder names only; opens no stack, writes nothing and allocates nothing.

    .. code-block:: python

        problems, facts = check_site(s, P.counts(s), 4)
    """
    from bragg_spotiflow.prepare import environment_report

    problems, facts = [str(p) for p in counts.get("problems", [])], []
    try:
        versions = environment_report(s.v2)["versions"]
        facts.append(f"environment: spotiflow {versions['spotiflow']}, torch {versions['torch']}, "
                     f"NumPy {versions['numpy']}")
    except RuntimeError as err:
        problems.append(str(err))
    try:
        architecture_file(s)
    except Blocked as err:
        problems.append(str(err))
    for name, path in {**{k: s.root(k) for k in s.r7["data"]["roots"]}, "lattice audit": s.layout.lattice,
                       "archived A8 labels": s.a8_root}.items():
        if not os.access(path, os.R_OK | os.X_OK):
            problems.append(f"{name}: {path} is not readable")
    for path in (s.layout.root, s.layout.budget, s.package):
        parent = next(p for p in (path, *path.parents) if p.exists())
        if not os.access(parent, os.W_OK | os.X_OK):
            problems.append(f"{parent} is not writable")
    marker = s.package / "metadata" / "package.json"
    if s.package.exists() and (not marker.is_file() or read_json(marker)["experiment_id"] != s.r7["experiment_id"]):
        problems.append(f"{s.package} exists and was not written by this experiment")
    need = projected_bytes(s, counts, fits)
    used = sum(p.stat().st_size for p in s.layout.root.rglob("*") if p.is_file()) if s.layout.root.exists() else 0
    (free, source), least = free_space(s.layout.root), float(s.r7["resources"]["min_free_disk_gb"]) * 1e9
    after = free - max(0, need - used)
    facts.append(f"scratch: about {need / 1e9:.0f} GB for the whole run, {used / 1e9:.0f} GB of it present; "
                 f"{free / 1e12:.2f} TB free now ({source}), {after / 1e12:.2f} TB after the run")
    if after < least:
        problems.append(f"less than {least / 1e9:.0f} GB would stay free")
    return problems, facts


# ---------------------------------------------------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------------------------------------------------


def gpu_request(s: Settings, stages: Sequence[str], b: Mapping[str, Any]) -> dict[str, Any]:
    """Walltime for the unfinished GPU work: its forecast with margin and exit reserve, in whole minutes.

    Raises
    ------
    Refused
        If the balance cannot hold the complete comparison with its margin. Nothing smaller is substituted.

    .. code-block:: python

        gpu_request(s, ["main"], balance(...))["seconds"]
    """
    rows = [P.forecast(s, x) for x in stages]
    most = B.request_seconds(b, float(s.r7["resources"]["unrequested_seconds"]))
    need = sum(r["with_margin"] for r in rows)
    if need > most:
        text = (f"the complete comparison needs {need / 3600:.2f} GPU-h with its margin, but only {most / 3600:.2f} h "
                "can be requested. Nothing was submitted and no GPU time was used")
        if P.MAIN in stages:
            other = P.alternative(s, P.timing(s), rows[0]["counts"], float(most))
            text += (f".\nNot started: {other['description']}, "
                     f"{other['seconds_with_margin'] / 3600:.2f} GPU-h with margin; {other['limitation']}")
        raise Refused(text)
    return {"seconds": B.request_seconds({"left": float(most)}, 0.0, need),
            "expected": sum(r["expected"] for r in rows), "source": rows[0]["timing"],
            "counts": rows[0]["counts"]["source"]}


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


class Requests:
    """The ``sbatch`` arguments of every job of the round.

    .. code-block:: python

        Requests(s, os.environ, Scheduler(), cap, ["main"]).command("post", after="124")
    """

    def __init__(self, s: Settings, environment: Mapping[str, str], scheduler: B.Scheduler, cap: int,
                 stages: Sequence[str]) -> None:
        self.s, self.cap, self.stages = s, cap, list(stages)
        self.gpu_account, self.cpu_account = accounts(environment, scheduler)
        self.gpu_qos, self.cpu_qos = environment.get("GPU_QOS", "shared"), environment.get("CPU_QOS", "shared")
        self.token, self.seconds = secrets.token_hex(4), 0

    def walltime(self, kind: str) -> str:
        """Slurm time limit of a job."""
        return B.hms(self.seconds) if kind == "gpu" else str(self.s.r7["resources"][
            f"{'prepare' if kind == 'prepare' else 'post'}_walltime"])

    def threads(self, kind: str) -> int:
        """Hardware threads of a CPU job."""
        return int(self.s.r7["resources"]["prepare_cpus" if kind == "prepare" else "post_cpus"])

    def describe(self, kind: str) -> str:
        """Size, limit and queue of a job in words."""
        size = "1 A100 (40 GB)" if kind == "gpu" else f"{self.threads(kind)} CPU threads"
        return f"{size}, up to {self.walltime(kind)}, {self.gpu_qos if kind == 'gpu' else self.cpu_qos}"

    def command(self, kind: str, after: str | None = None, more: Sequence[str] = ()) -> list[str]:
        """Arguments of ``sbatch``; ``after`` is the job that must succeed first."""
        s, name = self.s, f"{JOB[kind]}-{self.token}" if kind == "gpu" else JOB[kind]
        common = ["-t", self.walltime(kind), "-J", name, "-o", f"{s.layout.logs}/slurm/%x-%j.out", "--no-requeue",
                  *([f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"] if after else [])]
        stages = ",".join(self.stages)
        if kind == "gpu":
            variables = f"BRAGG_ROUND7_TOKEN={self.token},BRAGG_ROUND7_GPU_HOURS={self.cap / 3600:.6f}"
            return ["-A", self.gpu_account, "-C", "gpu&hbm40g", "-q", self.gpu_qos, "--gpus=1", "-c",
                    str(s.r7["resources"]["gpu_cpus"]), *common, f"--export=ALL,{variables}",
                    str(s.layout.project / "slurm" / "round7_gpu.sbatch"), "--stages", stages]
        return [*(["-A", self.cpu_account] if self.cpu_account else []), "-C", "cpu", "-q", self.cpu_qos, "-c",
                str(self.threads(kind)), *common, "--export=ALL",
                str(s.layout.project / "slurm" / "round7_cpu.sbatch"), kind,
                *(more if kind == "recount" else ("--stages", stages))]


def sbatch(arguments: Sequence[str], *, test: bool) -> str:
    """Submit, or only validate, one request; returns the job id.

    Raises
    ------
    Refused
        If Slurm rejects the request.

    .. code-block:: python

        sbatch(requests.command("post"), test=True)
    """
    done = subprocess.run(["sbatch", "--test-only" if test else "--parsable", *arguments], capture_output=True,
                          text=True, timeout=180)
    if done.returncode:
        raise Refused(f"sbatch {'--test-only ' if test else ''}failed: {(done.stderr or done.stdout).strip()}")
    return "" if test else done.stdout.strip().split(";")[0]


# ---------------------------------------------------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------------------------------------------------


def chain(s: Settings, stages: Sequence[str], cap: int, kind: str, environment: Mapping[str, str],
          scheduler: B.Scheduler) -> list[str]:
    """Submit the missing jobs of the chain (``kind="submit"``), validate them (``"test"``) or show them (``"print"``).

    Returns the new job ids. All requests are validated before the first one is sent, so that a rejected request cannot
    leave half a chain.

    Raises
    ------
    Refused, BudgetError
        If the state is unclear, the balance is too small or a check fails.

    .. code-block:: python

        chain(s, ["main"], 21600, "test", os.environ, Scheduler())
    """
    folder, done = s.layout.budget, finished(s, stages)
    b, active = B.balance(folder, cap, scheduler), queued(scheduler.queue())
    if all(done.values()):
        print(f"complete and verified: {s.package} and {s.package.with_suffix('.zip')}")
        return []
    missing, before = [], None
    for i, job in enumerate(ORDER):
        if done[job]:
            continue
        if active[job]:
            before = active[job][0]
            continue
        late = [active[x][0] for x in ORDER[i + 1:] if active[x]]
        if late:
            raise Refused(f"job {', '.join(late)} waits for a step that is neither finished nor queued ({TITLE[job]}). "
                          "Slurm removes such a job after a short time; then run the same command again")
        missing.append(job)
    problems, facts = check_site(s, P.counts(s), sum(len(P.stage_fits(s, x)) for x in stages))
    requests, need = Requests(s, environment, scheduler, cap, stages), None
    if "gpu" in missing:
        if b["open"]:
            raise Refused(f"{B.summary(b)}\nan earlier GPU attempt has no final accounting yet: {b['open']}. Its time "
                          "stays reserved; run the same command again in a few minutes")
        need = gpu_request(s, stages, b)
        requests.seconds = need["seconds"]
    report(s, requests, done, active, missing, need, b, facts)
    if problems:
        raise Refused("nothing was submitted:\n" + "\n".join(f"  {p}" for p in problems))
    if not missing:
        print("every missing step is already in the queue; nothing was added")
        return []
    if kind == "print":
        for i, job in enumerate(missing):
            after = f"<{JOB[missing[i - 1]]}>" if i else before
            print(shlex.join(["sbatch", *requests.command(job, after)]))
        print("dry run: nothing was submitted, recorded or written")
        return []
    for job in missing:
        sbatch(requests.command(job), test=True)
    print(f"Slurm accepts {len(missing)} request{'s' if len(missing) > 1 else ''} (--test-only)")
    if kind == "test":
        print("preflight only: no job was created and nothing was written")
        return []
    (s.layout.logs / "slurm").mkdir(parents=True, exist_ok=True)
    new: list[str] = []
    for job in missing:
        if job == "gpu":
            B.reserve(folder, requests.token, requests.seconds, cap)
        try:
            before = sbatch(requests.command(job, before), test=False)
        except Refused as err:
            raise Refused(f"{err}\n{TITLE[job]} was not accepted; jobs already sent: {', '.join(new) or 'none'}. The "
                          "same command adds what is missing") from err
        if job == "gpu":
            B.submitted(folder, requests.token, before)
        else:
            B.record_job(folder, job, before)
        new.append(before)
        print(f"submitted {before}  {TITLE[job]}")
    print(f"progress: bash {s.layout.project / 'slurm' / 'launch_round7.sh'} status    logs: {s.layout.logs / 'slurm'}")
    return new


def report(s: Settings, requests: Requests, done: Mapping[str, bool], active: Mapping[str, Sequence[str]],
           missing: Sequence[str], need: Mapping[str, Any] | None, b: Mapping[str, Any], facts: Sequence[str]) -> None:
    """The plan for the terminal: jobs with their dependencies, costs, balance, space and outputs.

    .. code-block:: python

        report(s, requests, done, active, ["post"], None, b, facts)
    """
    revision = code_revision(s.layout.project)
    changed = len([x for x in str(revision["status"]).splitlines() if x])
    print(f"Round 7 ({s.r7['experiment_id']}), stages: {', '.join(requests.stages)}; code "
          f"{str(revision['commit'])[:10]} with {changed} uncommitted entries")
    for name in OVERRIDES:
        if os.environ.get(name):
            print(f"  override: {name}={os.environ[name]}")
    before = None
    for job in ORDER:
        state = "finished" if done[job] else f"in the queue as {active[job][0]}" if active[job] else \
            f"{requests.describe(job)}{f', after: {TITLE[before]}' if before else ''}"
        print(f"  {TITLE[job]}: {state}")
        before = None if done[job] else job
    if need is not None:
        print(f"  GPU time: {need['expected'] / 3600:.2f} h expected, at most {need['seconds'] / 3600:.2f} h requested "
              f"(prices: {need['source']}; counts: {need['counts']})")
    print("\n".join(f"  {x}" for x in (B.summary(b), *facts)))
    print(f"  outputs: {s.layout.root}\n  package: {s.package} and {s.package.with_suffix('.zip')}")


def extensions(s: Settings, cap: int, kind: str, environment: Mapping[str, str], scheduler: B.Scheduler) -> list[str]:
    """Submit the supported schedule checks that fit the rest of the balance, in their fixed order, or say why not.

    .. code-block:: python

        extensions(s, 21600, "print", os.environ, Scheduler())
    """
    from bragg_spotiflow.round7.extensions import resolve

    if not finished(s, [P.MAIN])["post"]:
        raise Refused("the main comparison is not complete and verified; run `all` first")
    b = B.balance(s.layout.budget, cap, scheduler)
    left = float(B.request_seconds(b, float(s.r7["resources"]["unrequested_seconds"])))
    chosen = []
    for r in resolve(s, left):
        print(f"{r['stage']}: {r['decision']} ({r['decision_reason']}); {r['incremental_gpu_hours']:.2f} GPU-h "
              f"expected, {r['with_margin_gpu_hours']:.2f} h with margin")
        if r["decision"] == "run":
            chosen.append(r["stage"])
    waiting = [x for x in s.r7["extensions"] if receipt(s, P.complete_name(x)) is not None
               and receipt(s, f"compared-{x}") is None and x not in chosen]
    if not chosen and not waiting:
        print(f"{B.summary(b)}\nno schedule check runs; no job was created")
        return []
    return chain(s, [*waiting, *chosen], cap, kind, environment, scheduler)


def recount_job(s: Settings, options: Sequence[str], cap: int, kind: str, environment: Mapping[str, str],
                scheduler: B.Scheduler) -> list[str]:
    """One CPU job that repeats scores, effects and decisions from the saved tables, for example at another tolerance.

    .. code-block:: python

        recount_job(s, ["--radius", "1.5"], 21600, "print", os.environ, Scheduler())
    """
    if receipt(s, "primary") is None:
        raise Refused("there is no sealed primary result to recount")
    requests = Requests(s, environment, scheduler, cap, [P.MAIN])
    command = requests.command("recount", more=options)
    print(f"{TITLE['recount']}: {requests.describe('recount')}; no GPU, no network inference")
    if kind == "print":
        print(shlex.join(["sbatch", *command]))
        return []
    sbatch(command, test=True)
    if kind == "test":
        return []
    (s.layout.logs / "slurm").mkdir(parents=True, exist_ok=True)
    job = sbatch(command, test=False)
    B.record_job(s.layout.budget, "recount", job)
    print(f"submitted {job}; results: {s.layout.root / 'recount'}")
    return [job]


def launch(s: Settings, mode: str, hours: float | str | None = None, dry: bool = False, options: Sequence[str] = (),
           environment: Mapping[str, str] | None = None, scheduler: B.Scheduler | None = None) -> list[str]:
    """Run one mode of the launcher and return the ids of the jobs it created.

    ``preflight`` and every mode with ``dry`` create no job and write nothing.

    Raises
    ------
    Refused, BudgetError
        If nothing may be submitted.

    .. code-block:: python

        launch(load_settings(), "preflight", 6)
    """
    environment, scheduler = os.environ if environment is None else environment, scheduler or B.Scheduler()
    cap = B.cap_seconds(hours, float(s.r7["resources"]["gpu_hours_ceiling"]))
    if s.r7.get("smoke"):
        raise Refused("this is the miniature configuration; it runs without Slurm (see round7/smoke.py)")
    kind = "print" if dry else "test" if mode == "preflight" else "submit"
    if mode == "recount":
        return recount_job(s, options, cap, kind, environment, scheduler)
    action = (lambda: extensions(s, cap, kind, environment, scheduler)) if mode == "extensions" else \
        (lambda: chain(s, [P.MAIN], cap, kind, environment, scheduler))
    if kind != "submit":
        return action()
    with B.launch_lock(s.layout.budget):
        return action()


def status(s: Settings, scheduler: B.Scheduler | None = None) -> dict[str, Any]:
    """Finished steps, the running unit, jobs, balance, decision and what to do next. Changes nothing.

    .. code-block:: python

        status(load_settings())["next_action"]
    """
    from bragg_spotiflow.round7.gpu import attempts

    root, scheduler = s.layout.root, scheduler or B.Scheduler()
    out: dict[str, Any] = {"experiment": s.r7["experiment_id"], "root": str(root)}
    try:
        done = finished(s, [P.MAIN])
    except Refused as err:
        return out | {"next_action": str(err)}
    names = [p.stem for p in sorted(s.layout.stages.glob("*.json"))]
    valid = [n for n in names if receipt(s, n) is not None]
    out |= {"finished": done, "preparation": {k: k in valid for k in STEPS}, "receipts": len(valid),
            "stale_receipts": [n for n in names if n not in valid],
            "paused_fits": {f"{p.parent.parent.name}-{p.parent.name}": read_json(p)["reason"]
                            for p in sorted(s.layout.fits.glob("*/*/status.json"))}}
    units = attempts(s.layout.accounting)
    out["last_gpu_unit"] = {k: units[-1][k] for k in ("utc", "unit", "state", "job")} if units else None
    decision = root / "decisions.json"
    out["decision"] = read_json(decision)["primary"]["recommendation"] if decision.is_file() else None
    checks = root / "checks.json"
    out["problems"] = read_json(checks)["problems"] if checks.is_file() else []
    try:
        cap = B.cap_seconds(None, float(s.r7["resources"]["gpu_hours_ceiling"]))
        b, active = B.balance(s.layout.budget, cap, scheduler), queued(scheduler.queue())
        out["gpu_hours"] = {k: round(b[k] / 3600, 3) for k in ("cap", "charged", "reserved", "left")}
        out["gpu_attempts"] = [{k: a[k] for k in ("job", "status", "state", "requested")} for a in b["attempts"]]
        out["queue"] = {k: v for k, v in active.items() if v}
    except (B.BudgetError, Refused) as err:
        out["gpu_hours"], active = f"unknown: {err}", {}
    open_steps = [k for k in ORDER if not done[k]]
    out["next_action"] = f"none; see {s.package / 'summary.md'}" if not open_steps else \
        "wait for the queued jobs" if any(active.values()) else \
        f"run the launch command; missing: {', '.join(TITLE[k] for k in open_steps)}"
    return out


def recount_options(text: Sequence[str]) -> list[str]:
    """Accept only the numeric options of the recount, because they are passed on to a job.

    .. code-block:: python

        recount_options(["--radius", "1.5"])        # ['--radius', '1.5']
    """
    if len(text) % 2 or any(k not in ("--radius", "--budget", "--draws") for k in text[::2]) \
            or any(not re.fullmatch(r"\d+(\.\d+)?", v) for v in text[1::2]):
        raise Refused(f"recount takes --radius, --budget and --draws with numbers, not {' '.join(text)}")
    return list(text)


__all__ = ["MODES", "Refused", "Requests", "accounts", "chain", "check_site", "extensions", "finished", "free_space",
           "gpu_request", "launch", "prepared", "projected_bytes", "published", "queued", "recount_options", "sbatch",
           "status"]
