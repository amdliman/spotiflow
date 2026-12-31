"""The three fits of the study for a fixed number of epochs, each in a batch job of its own.

The prepared data and the passed numerical checks of the study are used as they are: the folder of this run holds links
to them, and everything that is new is written beside the links. Training, statistics and predictions are the functions
of the study. New are only the number of passes, the best weights that are kept, and one job per model.

The jobs run from a copy of the sources in the folder of the run. A later change of the repository can therefore not
reach a job that still waits, or the second job of a model.

Every job hashes the large input arrays before its first update. The check that needs all three final models is made
by one job at a time. A failure of either is recorded, and no job goes on until someone has decided.

.. code-block:: bash

    python -m bragg_spotiflow.hr_small.epochs prepare                   # links, plan and sources; once, without a GPU
    python -m bragg_spotiflow.hr_small.epochs check                     # before the jobs are submitted; changes nothing
    python -m bragg_spotiflow.hr_small.epochs train hrformer_s --end 1767225600      # called by the batch job
    python -m bragg_spotiflow.hr_small.epochs table                     # the three models at equal epochs so far
    python -m bragg_spotiflow.hr_small.epochs evaluate --workers 64     # scores and report, on a CPU node
"""

from __future__ import annotations

import argparse
import fcntl
import math
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from bragg_spotiflow.config import PROJECT_ROOT, code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.evaluate import run_post
from bragg_spotiflow.hr_small.gpu import INFEASIBLE, PAUSED, Infeasible, Job, Paused
from bragg_spotiflow.hr_small.prepare import LARGE, altered, source_files, verify_protocol
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, finished, load_study, receipt, utc, write_receipt
from bragg_spotiflow.rotated.gpu import decode_pool
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.gpu import GpuJob

CONFIG = PROJECT_ROOT / "configs" / "hr_small_5_epochs.yaml"
LINKED = ("analysis", "cache", "calibration", "manifest", "pairs", "planes", "references", "receipts", "checks.json",
          "protocol.json", "source.zip", "timing.json")
OWN = ("plan.json",)                              # receipts that this run writes itself
CHANGED = "inputs_changed.json"                   # in `accounting`: input arrays that lost their recorded hashes
POLL = 5.0                                        # seconds between two attempts to get the lock of the final check


def load_run(path: str | Path | None = None) -> tuple[HRStudy, dict[str, Any]]:
    """The study with the output folder of this run, and the settings of the run (or of ``BRAGG_HR_SMALL_RUN``).

    .. code-block:: python

        s, run = load_run()
        s.layout.root.name        # 'sf-bragg-hr-small-5ep-s0-v1'
    """
    run = yaml.safe_load(Path(path or os.environ.get("BRAGG_HR_SMALL_RUN") or CONFIG).read_text())
    s = load_study()
    return replace(s, layout=replace(s.layout, root=s.layout.root.with_name(run["run_id"])),
                   package=s.package.with_name(run["run_id"])), run


# ---------------------------------------------------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------------------------------------------------


def link_prepared(source: Path, target: Path) -> int:
    """Link every prepared file into real folders, so that a file written later never lands in the first study.

    .. code-block:: python

        link_prepared(study.layout.root, s.layout.root)        # 4500
    """
    files = [f for name in LINKED for f in ([source / name] if (source / name).is_file() else
                                            sorted((source / name).rglob("*"))) if f.is_file()]
    files = [f for f in files if not (f.parent.name == "receipts" and f.name in OWN)]
    for f in files:
        link = target / f.relative_to(source)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(f)
    return len(files)


def shown(data: T.FitData, passes: int, per_epoch: int) -> list[dict[str, int]]:
    """How many different training frames a model has seen after each epoch, and how often the most frequent one.

    .. code-block:: python

        shown(data, 50, 10)[0]        # {'epoch': 1, 'frames': 160320, 'different': 160173, 'most_often': 2}
    """
    times, out = np.zeros(len(data.part.frames), np.int64), []
    for index in range(passes):
        times += np.bincount(data.schedule.shown(index).reshape(-1), minlength=len(times))
        if (index + 1) % per_epoch == 0:
            out.append({"epoch": (index + 1) // per_epoch, "frames": int(times.sum()),
                        "different": int((times > 0).sum()), "most_often": int(times.max())})
    return out


def prepare_run(s: HRStudy, run: Mapping[str, Any], study: HRStudy) -> dict[str, Any]:
    """Links, the locked plan, a copy of the sources and ``run.json``; needs no GPU. Repeating it is harmless until a
    fit exists.

    Raises
    ------
    Blocked
        If the first study is stale, its numerical checks did not pass, or a fit of this run has started.

    .. code-block:: python

        prepare_run(*load_run(), load_study())["plan"]["passes"]        # 50
    """
    if any(s.layout.fits.glob("*/*/fit.json")):
        raise Blocked(f"a fit exists in {s.layout.root}; its plan and sources stay as they are")
    verify_protocol(study)
    checks, timing = finished(study, "checks")["record"], finished(study, "timing", hashes=True)
    if not checks["passed"] or timing["record"]["failed"]:
        raise Blocked("the numerical checks of the study did not pass")
    links = link_prepared(study.layout.root, s.layout.root)
    protocol = verify_protocol(s)                                             # the links hold what was frozen
    measured, passes = read_json(s.layout.root / "timing.json")["policies"][0], run["epochs"] * run["passes_per_epoch"]
    policy = T.Policy(T.FP32, int(run["batch"]), int(measured["policy"]["predict"]), False, checks["strict"])
    cost = measured["cost"] | {"update": dict(run["update_seconds"])}
    units = P.units(s, passes, cost)
    plan = {"passes": passes, "epochs": run["epochs"], "policy": vars(policy), "cost": cost, "evidence": None,
            "options": [], "sessions": None, "ledger": None, "needed": sum(u["seconds"] for u in units),
            "limited_evidence": False, "target_passes": passes,
            "updates_per_system": passes * P.counts(s)["updates_per_pass"],
            "hours": {k: sum(u["seconds"] for u in units if u.get("system") == k) / 3600 for k in SYSTEMS},
            "reason": f"{run['epochs']} epochs for every model, decided by the PI before any fit"}
    path = s.layout.accounting / "schedule_choice.json"
    write_json(path, plan)
    write_receipt(s, "plan", "hr-schedule", [path], plan, after=["timing", "schedule"])
    code, sources = s.layout.root / "code", source_files()
    shutil.rmtree(code, ignore_errors=True)
    for f in sources:
        (code / f.relative_to(PROJECT_ROOT)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, code / f.relative_to(PROJECT_ROOT))
    (s.layout.logs / "slurm").mkdir(parents=True, exist_ok=True)
    data = T.fit_data(s)
    record = {"run": dict(run), "created_utc": utc(), "prepared_by": str(study.layout.root), "links": links,
              "protocol": protocol["identity_sha256"], "plan": plan, "revision": code_revision(PROJECT_ROOT),
              "sources": {str(f.relative_to(PROJECT_ROOT)): sha256_file(f) for f in sources},
              "shown": shown(data, passes, run["passes_per_epoch"]),
              "order_sha256": json_sha256([data.schedule.digest(s.seed, k) for k in range(passes)])}
    write_json(s.layout.root / "run.json", record)
    return record


def ready(s: HRStudy) -> dict[str, Any]:
    """Whether the jobs of the run can be submitted: protocol, plan, copied sources, input arrays and space.

    Changes nothing. Called from the repository, it also compares the copy that the jobs use with the repository.

    Raises
    ------
    Blocked, RuntimeError
        If the protocol or the plan is missing or stale.

    .. code-block:: python

        ready(s)["problems"]        # []
    """
    verify_protocol(s)
    finished(s, "plan", hashes=True)
    code, record, now = s.layout.root / "code", read_json(s.layout.root / "run.json"), code_revision(PROJECT_ROOT)
    copied = {str(f.relative_to(code)): sha256_file(f) for f in code.rglob("*") if f.is_file()}
    here = {str(f.relative_to(PROJECT_ROOT)): sha256_file(f) for f in source_files()}
    started, changed = time.time(), altered(s)
    problems = [text for text, bad in {
        "the copy of the sources differs from run.json": copied != record["sources"],
        "the copy of the sources differs from this repository": copied != here,
        "the copy was made from changes that are not committed": bool(record["revision"]["status"]),
        f"{', '.join(changed)} differ from their receipts": bool(changed)}.items() if bad]
    if wrong := refusal(s):
        problems.append(wrong)
    return {"problems": problems, "sources": len(copied), "copied_from": record["revision"]["commit"],
            "repository": now["commit"], "hashing_seconds": round(time.time() - started), "writable_gb": round(
                writable(s) / 1e9), "fits": sorted(f.parent.parent.name for f in s.layout.fits.glob("*/*/fit.json"))}


# ---------------------------------------------------------------------------------------------------------------------
# The best weights of a fit
# ---------------------------------------------------------------------------------------------------------------------


def write_ranking(folder: Path, by: str, keep: int, ranked: Sequence[Mapping[str, Any]]) -> None:
    """Write ``best.json``: the checks whose weights are saved, and the ``keep`` best of them; the earlier wins a tie.

    .. code-block:: python

        write_ranking(folder / "best", "val_all50", 3, rows)
    """
    best = sorted(ranked, key=lambda r: (-r["value"], r["pass"]))[:keep]
    write_json(folder / "best.json", {"by": by, "best": best, "ranked": sorted(ranked, key=lambda r: r["pass"])})


def settle(s: HRStudy, system: str, keep: int) -> None:
    """Bring the saved weights of the checks in line with the saved state of the fit.

    Checks after the last committed update are dropped: the fit repeats them, and their scores may differ. Only a
    finished fit gives up the weights that are not among the best, so an interrupted save can never lose one of them.

    .. code-block:: python

        settle(s, "hrformer_s", 3)
    """
    fit = s.layout.fit_dir(system, s.seed)
    folder, state = fit / "best", fit / "resume.json"
    if not (folder / "best.json").is_file():
        return
    record = read_json(folder / "best.json")
    if (fit / "done.json").is_file():
        ranked = record["best"]
    else:
        committed = read_json(state)["update"] if state.is_file() else 0
        ranked = [r for r in record["ranked"] if r["update"] <= committed]
    write_ranking(folder, record["by"], keep, ranked)
    for f in folder.glob("pass-*.pt"):
        if f.name not in {r["file"] for r in ranked}:
            f.unlink()


class BestWeights(T.Progress):
    """The progress panel of the study, which also keeps the weights of the best checks of a fit.

    A check is ranked in the background while the training goes on, so its weights wait in host memory until then. The
    files lie in ``best`` beside the final weights, and ``best.json`` lists them. A check without a value is left out.
    All ranked weights stay until :func:`settle` finds the fit finished (35 to 55 MB each).
    The final comparison does not use them: they were picked on validation frames that it counts as well.

    .. code-block:: python

        BestWeights(s, 4, "cuda", pool, part, keep=3, by="val_all50")
        torch.load(folder / "best" / "pass-030.pt")["model"]
    """

    def __init__(self, *args: Any, keep: int, by: str) -> None:
        super().__init__(*args)
        self.keep, self.by = int(keep), by
        self.held: dict[int, tuple[str, dict[str, torch.Tensor]]] = {}

    def start(self, arm: T.Arm, row: dict[str, Any], angles: bool = False) -> None:
        if row.get("pass"):                                      # neither the random start nor other comparisons
            self.held[row["pass"]] = arm.system, {k: v.detach().cpu().clone() for k, v in
                                                  arm.model.state_dict().items()}
        super().start(arm, row, angles)

    def finish(self) -> list[dict[str, Any]]:
        rows = super().finish()
        for row in rows:
            if row.get("pass") in self.held:
                self.offer(*self.held.pop(row["pass"]), row)
        return rows

    def offer(self, system: str, weights: Mapping[str, torch.Tensor], row: Mapping[str, Any]) -> None:
        """Save the weights and rank them. A repeated check replaces its own entry, also if it has no value now."""
        folder = self.s.layout.fit_dir(system, self.s.seed) / "best"
        new = {"pass": int(row["pass"]), "update": int(row["update"]), "value": float(row[self.by]),
               "file": f"pass-{int(row['pass']):03d}.pt"}
        ranked = read_json(folder / "best.json")["ranked"] if (folder / "best.json").is_file() else []
        ranked = [r for r in ranked if r["pass"] != new["pass"]]
        if math.isfinite(new["value"]):
            folder.mkdir(parents=True, exist_ok=True)
            torch.save({"system": system, "by": self.by, **new, "model": dict(weights)}, folder / "draft.tmp")
            os.replace(folder / "draft.tmp", folder / new["file"])
            ranked.append(new)
        write_ranking(folder, self.by, self.keep, ranked)


# ---------------------------------------------------------------------------------------------------------------------
# What must hold before a job goes on
# ---------------------------------------------------------------------------------------------------------------------


def writable(s: HRStudy) -> float:
    """Bytes that may still be written: free space of the file system, or less if the user's Lustre quota ends first.

    .. code-block:: python

        writable(s) / 1e9        # 20073.1
    """
    free = float(shutil.disk_usage(s.layout.root).free)
    try:
        text = subprocess.run(["lfs", "quota", "-q", "-u", str(os.getuid()), str(s.layout.root)], capture_output=True,
                              text=True, timeout=60).stdout
        used, quota = (1024.0 * int(x.strip("*")) for x in text.split()[1:3])
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return free                                                             # another file system
    return min(free, quota - used) if quota else free


def refusal(s: HRStudy) -> str | None:
    """Why no job of this run may go on before someone has decided, or ``None``.

    The reasons are changed input arrays, too little space, a failed final check, and a passed one whose files changed.
    :func:`bragg_spotiflow.hr_small.gpu.blocker` is not asked: it compares the plan with the measurement of the first
    study, and the PI chose another batch and other costs for this run.

    .. code-block:: python

        refusal(s)        # None
    """
    changed, least = s.layout.accounting / CHANGED, float(s.cfg["resources"]["min_free_disk_gb"])
    if changed.is_file():
        r = read_json(changed)
        return (f"job {r['job']} found that {', '.join(r['changed'])} differ from their receipts. States saved before "
                f"({r['saved_updates']}) may come from changed inputs. Restore the inputs, decide about these fits, "
                f"then remove {changed}")
    if writable(s) < least * 1e9:
        return f"only {writable(s) / 1e9:.0f} GB may still be written below {s.layout.root}, not {least:g}"
    wrong = A.problem(s)
    if wrong is None and (s.layout.stages / f"{A.UNIT}.json").is_file() and receipt(s, A.UNIT, hashes=True) is None:
        wrong = f"the final check was signed, but what it signed or used has changed; see {A.path(s)}"
    return wrong


def stamps(s: HRStudy) -> dict[str, tuple[int, ...] | None]:
    """Identity, size and times of every large input file, ``None`` for a missing one. Any write changes them, so equal
    stamps save a new hash.

    .. code-block:: python

        stamps(s)["planes/meas.npy"]
    """
    files = [x for k in LARGE for x in read_json(s.layout.stages / f"{k}.json")["outputs"]]
    found = {x: (s.layout.root / x).stat() if (s.layout.root / x).is_file() else None for x in files}
    return {x: f and (f.st_ino, f.st_size, f.st_mtime_ns, f.st_ctime_ns) for x, f in found.items()}


@contextmanager
def alone(path: Path, wait: Callable[[], None]) -> Iterator[None]:
    """Hold a lock that all jobs of the run share. The file system frees it when its holder ends, however that happens.

    ``wait`` is called before every further attempt and may raise.

    .. code-block:: python

        with alone(s.layout.accounting / "final.lock", lambda: None): ...
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                wait()
                time.sleep(POLL)
        yield


# ---------------------------------------------------------------------------------------------------------------------
# The job of one model
# ---------------------------------------------------------------------------------------------------------------------


class EpochJob(Job):
    """The units of one model: fit, final statistics, predictions and angle diagnostic. The job that finds the final
    weights of all three models also measures the latency and checks the batched prediction.

    .. code-block:: python

        EpochJob(s, run, "hrformer_s", "cuda", end=time.time() + 26 * 3600).run()
    """

    def __init__(self, s: HRStudy, run: Mapping[str, Any], system: str, device: str, end: float) -> None:
        reserve = float(s.cfg["resources"]["exit_reserve_seconds"])
        GpuJob.__init__(self, s, device, {"start": time.time(), "deadline": end - reserve, "job": os.environ.get(
            "SLURM_JOB_ID", "local"), "token": None}, ["compare"])
        self.r, self.run_settings, self.system = s.cfg["resources"], run, system
        self._fit_data, self._panel, self._stamps = None, None, None

    @property
    def panel(self) -> T.Progress:
        """The progress panel, which keeps the best weights."""
        if self._panel is None:
            self._panel = BestWeights(self.s, self.policy.predict, self.device, self.pool, self.part("primary"),
                                      keep=self.run_settings["keep_best"], by=self.run_settings["best_by"])
        return self._panel

    def guard(self, name: str, left: int, pace: float) -> str | None:
        """Reason to pause the fit, asked every hundred updates; Slurm's limit is the only limit of this job."""
        if Stop.flag:
            return "signal"
        ask = int(self.r["pace_check_updates"])
        return self.monitor.alarm or ("deadline" if time.time() + min(left, ask) * pace + 60.0 > self.deadline
                                      else None)

    def intact(self) -> None:
        """Hash the large input arrays, again only if a file was written since. Asked before the first update of every
        job and before any result is accepted.

        Raises
        ------
        Infeasible
            If one differs from its receipt. This is recorded, because a state saved earlier may come from such inputs.
        """
        now, started = stamps(self.s), time.time()
        if now == self._stamps:
            return
        changed = altered(self.s)
        if changed:
            states = {k: self.s.layout.fit_dir(k, self.s.seed) / "resume.json" for k in SYSTEMS}
            write_json(self.s.layout.accounting / CHANGED, {
                "utc": utc(), "job": self.grant["job"], "system": self.system, "changed": changed,
                "saved_updates": {k: read_json(f)["update"] for k, f in states.items() if f.is_file()}})
            raise Infeasible(refusal(self.s))
        self._stamps = now
        self.log("inputs", "verified", seconds=round(time.time() - started, 1))

    def fit(self, system: str) -> None:
        """Train the fit, then keep only its best weights beside the final ones."""
        super().fit(system)
        settle(self.s, system, self.run_settings["keep_best"])

    def final(self, u: Mapping[str, Any]) -> None:
        """Latency and batched prediction of the three final models, if all exist; one job of the run does it, once.

        The lock is held until the result is signed. A job that had to wait finds the result of the other one. A check
        that was cut off left neither a failure nor a receipt, so the next job repeats it.
        """
        s, needed = self.s, [f"normalization-{self.name(k)}" for k in SYSTEMS]
        if not all(receipt(s, k) for k in needed):
            return                                                        # the job that finishes last does it
        with alone(s.layout.accounting / "final.lock", lambda: self.check(u["seconds"], "the final check")):
            if wrong := refusal(s):
                raise Infeasible(wrong)
            if receipt(s, A.UNIT) is None:
                for k in needed:
                    finished(s, k, hashes=True)
                self.unit(u)

    def run(self) -> None:
        """Run what this model still lacks; raises ``Paused`` or ``Infeasible`` when it must stop early."""
        s = self.s
        Stop.install()
        self.log("job", "start", system=self.system, deadline=self.deadline)
        try:
            with self.monitor, decode_pool(int(self.r["decode_workers"])) as pool:
                self.pool, self.protocol, self.plan = pool, verify_protocol(s), finished(s, "plan")["record"]
                self.policy = T.Policy(**self.plan["policy"])
                if (s.layout.fit_dir(self.system, s.seed) / T.FAILURE).is_file():
                    raise Infeasible(f"{self.system} met a value that is not finite; an unchanged fit is not repeated")
                if wrong := refusal(s):
                    raise Infeasible(wrong)
                self.intact()
                if self.device.startswith("cuda"):
                    O.load(s)
                T.configure(s, self.policy.strict)
                settle(s, self.system, self.run_settings["keep_best"])
                units = P.units(s, self.plan["passes"], self.plan["cost"])
                for u in units:
                    if u.get("system") == self.system and receipt(s, u["unit"]) is None:
                        self.unit(u)
                self.final(units[-1])
        finally:
            self.log("job", "end", memory_alarm=self.monitor.alarm)


def train(s: HRStudy, run: Mapping[str, Any], system: str, device: str, end: float) -> int:
    """Run the job of one model: 0 complete, 75 saved and paused, 76 stopped for a reason that needs a decision.

    .. code-block:: python

        train(*load_run(), "spotiflow", "cuda", time.time() + 14400)
    """
    try:
        EpochJob(s, run, system, device, end).run()
    except Paused as pause:
        print(f"paused: {pause}. The same job continues from the saved state", flush=True)
        return PAUSED
    except Infeasible as blocked:
        print(f"stopped: {blocked}", flush=True)
        return INFEASIBLE
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------------------------------------------------


def progress_table(s: HRStudy, run: Mapping[str, Any]) -> str:
    """The saved progress of all models at equal epochs, every half epoch, and the state of each fit.

    Found and weak are the shares of all and of the weak sites found at 50 false positives per frame, in percent; the
    loss is that of the same small validation panel. ``-`` means not reached, or not ranked yet.

    .. code-block:: python

        print(progress_table(*load_run()))
    """
    per, names = int(run["passes_per_epoch"]), {k: s.cfg["systems"][k]["name"] for k in SYSTEMS}
    files = {k: s.layout.fit_dir(k, s.seed) / "history.csv" for k in SYSTEMS}
    seen = {k: pd.read_csv(f).set_index("pass") for k, f in files.items() if f.is_file()}
    columns = {"found": lambda r: 100 * r["val_all50"], "weak": lambda r: 100 * r["val_weak50"],
               "loss": lambda r: (r["val_loss_Z"] + r["val_loss_F"]) / 2}
    rows = sorted({p for h in seen.values() for p in h.index if p % max(1, per // 2) == 0 or p == h.index[-1]})

    def cell(system: str, index: int, name: str) -> str:
        row = seen[system].loc[index].to_dict() if system in seen and index in seen[system].index else {}
        value = columns[name](row) if {"val_all50", "val_loss_Z"} <= set(row) else math.nan
        return f"{value:.2f}" if math.isfinite(value) else "-"

    def line(cells: Sequence[str]) -> str:
        return f"| {' | '.join(cells)} |"

    head = ["Epoch", *(f"{names[k]} {c}" for c in columns for k in SYSTEMS)]
    out = [line(head), "|---" * len(head) + "|",
           *(line([f"{p / per:g}", *(cell(k, p, c) for c in columns for k in SYSTEMS)]) for p in rows), ""]
    for k in SYSTEMS:
        ranked = seen[k]["val_all50"].dropna().drop(index=0, errors="ignore") if k in seen and "val_all50" in seen[
            k] else pd.Series(dtype=float)
        if ranked.empty:
            out.append(f"- {names[k]}: no check yet")
            continue
        last, before = ranked.index[-1], ranked.get(ranked.index[-1] - per)
        hours = seen[k]["train_seconds"].loc[last] / 3600
        out.append(f"- {names[k]}: {last / per:g} of {run['epochs']} epochs, {hours:.1f} h of training, about "
                   f"{hours * (run['epochs'] * per / last - 1):.1f} h left; best {100 * ranked.max():.2f} at epoch "
                   f"{ranked.idxmax() / per:g}; change over the last epoch "
                   + ("-" if before is None else f"{100 * (ranked.iloc[-1] - before):+.2f}"))
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run one command.

    .. code-block:: python

        main(["table"])
    """
    parser = argparse.ArgumentParser(prog="bragg_spotiflow.hr_small.epochs")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "check", "table"):
        sub.add_parser(name)
    sub.add_parser("evaluate").add_argument("--workers", type=int, required=True)
    job = sub.add_parser("train")
    job.add_argument("system", choices=SYSTEMS)
    job.add_argument("--device", default="cuda")
    job.add_argument("--end", type=float, required=True, help="end of the allocation, seconds since 1970")
    args = parser.parse_args(argv)
    s, run = load_run()
    if args.command == "train":
        return train(s, run, args.system, args.device, args.end)
    if args.command == "prepare":
        record = prepare_run(s, run, load_study())
        print(yaml.safe_dump({k: record[k] for k in ("links", "shown")} | {"hours": record["plan"]["hours"]}))
    elif args.command == "check":
        found = ready(s)
        print(yaml.safe_dump(found, sort_keys=False))
        return 1 if found["problems"] else 0
    elif args.command == "evaluate":
        run_post(s, args.workers)
        print(s.package / "report.md")
    else:
        print(progress_table(s, run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CHANGED", "BestWeights", "EpochJob", "alone", "link_prepared", "load_run", "prepare_run", "progress_table",
           "ready", "refusal", "settle", "shown", "stamps", "train", "writable", "write_ranking"]
