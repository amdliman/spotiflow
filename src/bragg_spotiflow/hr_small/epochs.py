"""The three fits of the study for a fixed number of epochs, each in a batch job of its own.

The prepared data and the passed numerical checks of the study are used as they are: the folder of this run holds links
to them, and everything that is new is written beside the links. Training, statistics and predictions are the functions
of the study. New are only the number of passes, the best weights that are kept, and one job per model.

The jobs run from a copy of the sources in the folder of the run. A later change of the repository can therefore not
reach a job that still waits, or the second job of a model.

.. code-block:: bash

    python -m bragg_spotiflow.hr_small.epochs prepare                   # links, plan and sources; once, without a GPU
    python -m bragg_spotiflow.hr_small.epochs train hrformer_s --end 1767225600      # called by the batch job
    python -m bragg_spotiflow.hr_small.epochs table                     # the three models at equal epochs so far
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from bragg_spotiflow.config import PROJECT_ROOT, code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.gpu import INFEASIBLE, PAUSED, Infeasible, Job, Paused
from bragg_spotiflow.hr_small.prepare import altered, source_files, verify_protocol
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, finished, load_study, receipt, utc, write_receipt
from bragg_spotiflow.rotated.gpu import decode_pool
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.gpu import GpuJob

CONFIG = PROJECT_ROOT / "configs" / "hr_small_5_epochs.yaml"
LINKED = ("analysis", "cache", "calibration", "manifest", "pairs", "planes", "references", "receipts", "checks.json",
          "protocol.json", "source.zip", "timing.json")
OWN = ("plan.json",)                              # receipts that this run writes itself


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


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------


class BestWeights(T.Progress):
    """The progress panel of the study, which also keeps the weights of the best checks of a fit.

    A check is ranked in the background while the training goes on, so its weights wait in host memory until then. The
    files lie in ``best`` beside the final weights, and ``best.json`` lists them. A check without a value is left out.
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
        """Keep the weights if they are among the best so far; the earlier check wins a tie."""
        if not math.isfinite(row[self.by]):
            return
        folder = self.s.layout.fit_dir(system, self.s.seed) / "best"
        listed = folder / "best.json"
        new = {"pass": int(row["pass"]), "update": int(row["update"]), "value": float(row[self.by]),
               "file": f"pass-{int(row['pass']):03d}.pt"}
        # A pass that is repeated after a crash replaces its own entry.
        old = [r for r in read_json(listed)["best"] if r["pass"] != new["pass"]] if listed.is_file() else []
        best = sorted([*old, new], key=lambda r: (-r["value"], r["pass"]))[:self.keep]
        if new in best:
            folder.mkdir(parents=True, exist_ok=True)
            torch.save({"system": system, "by": self.by, **new, "model": dict(weights)}, folder / "draft.tmp")
            os.replace(folder / "draft.tmp", folder / new["file"])
            write_json(listed, {"by": self.by, "best": best})
            for f in folder.glob("pass-*.pt"):
                if f.name not in {r["file"] for r in best}:
                    f.unlink()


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
        self.side, self._fit_data, self._panel = ThreadPoolExecutor(1), None, None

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
                if self.device.startswith("cuda"):
                    O.load(s)
                T.configure(s, self.policy.strict)
                self.hashing = self.side.submit(altered, s)
                units = P.units(s, self.plan["passes"], self.plan["cost"])
                for u in units:
                    if u.get("system") == self.system and receipt(s, u["unit"]) is None:
                        self.unit(u)
                if all(receipt(s, f"normalization-{self.name(k)}") for k in SYSTEMS) and not receipt(s, "latency"):
                    self.unit(units[-1])
        finally:
            self.side.shutdown(wait=True, cancel_futures=True)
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
    sub.add_parser("prepare")
    sub.add_parser("table")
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
    else:
        print(progress_table(s, run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["BestWeights", "EpochJob", "link_prepared", "load_run", "prepare_run", "progress_table", "shown", "train"]
