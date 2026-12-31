"""The GPU job: numerical checks, memory and timing, the choice of the passes, then three fits and their predictions.

Nothing is matched, scored or drawn here. Finished units are skipped from their receipts, so the same command resumes
and a completed study spends no more GPU time. The job ends itself at its deadline, on the signal before the limit, or
if host memory runs out; the running fit is saved first (exit 75). If a check fails, or not even the shortest schedule
fits, no production fit is started (exit 76). A system is never dropped and no fit is shortened. A value that is not
finite in a fit ends the job as well (exit 76), and an unchanged study does not try it again. The same holds if the
final models do not predict in batches what they predict frame by frame.

.. code-block:: python

    run_gpu(s, "cuda", authorize_runner(...))        # 0 complete, 75 paused, 76 stopped before any fit
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.checks import run_checks
from bragg_spotiflow.hr_small.prepare import altered, verify_protocol
from bragg_spotiflow.hr_small.settings import GPU_HOURS, SYSTEMS, HRStudy, receipt, write_receipt
from bragg_spotiflow.hr_small.timing import clean, latency_frames, measure_all
from bragg_spotiflow.rotated.arrays import load_part
from bragg_spotiflow.rotated.gpu import EARLY, WARNING, decode_pool
from bragg_spotiflow.round2.training import Stop, atomic_parquet
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.budget import BudgetError
from bragg_spotiflow.round7.gpu import INFEASIBLE, PAUSED, GpuJob, Infeasible, Paused
from bragg_spotiflow.round7.settings import fit_name


def blocker(s: HRStudy) -> str | None:
    """Why no further GPU time may be used: failed checks, a fit that met a value that is not finite, final models that
    predict something else in batches, a schedule that does not fit, a precision without valid evidence, or a locked
    schedule whose record is damaged. ``None`` if nothing does.

    The outcome stays until configuration or code changes, so an unchanged plan is not calibrated a second time. Once
    a fit exists, no other schedule is chosen either.

    .. code-block:: python

        blocker(s)        # None
    """
    checks, timing, plan = receipt(s, "checks"), receipt(s, "timing"), P.chosen(s)
    if checks is not None and not checks["record"]["passed"]:
        return "numerical checks failed on the GPU: " + "; ".join(checks["record"]["failed"])
    if timing is not None and timing["record"].get("failed"):
        return "numerical checks failed in the throwaway updates: " + "; ".join(timing["record"]["failed"])
    failed = T.failures(s)
    if failed:
        return "a fit met a value that is not finite: " + " | ".join(failed)
    apart = A.problem(s)
    if apart:
        return apart
    if plan is not None and plan["passes"] is None:
        return f"{plan['reason']}; see {s.layout.accounting / 'schedule_choice.json'}"
    if plan is not None:
        problem = P.lock_problem(s, plan)
        return f"the chosen schedule cannot be used: {problem}" if problem else None
    if any(s.layout.fits.glob("*/*/fit.json")):
        return "a fit exists, but the record of its schedule or measurement is missing or damaged. Restore it"
    return None


class Job(GpuJob):
    """All GPU units in one allocation; time keeping and the memory alarm are those of Round 7.

    .. code-block:: python

        Job(s, "cuda", grant).run()
    """

    def __init__(self, s: HRStudy, device: str, grant: Mapping[str, Any]) -> None:
        if not 0 < float(grant["cap"]) <= 3600 * GPU_HOURS:
            raise BudgetError(f"this study has {GPU_HOURS:g} GPU-hours in total, not {float(grant['cap']) / 3600:g}")
        super().__init__(s, device, grant, ["compare"])
        self.r = s.cfg["resources"]
        # The allocation never outlasts the credit, not even if other charges appeared after its request.
        self.deadline = min(self.deadline, time.time() + self.credit() - float(self.r["exit_reserve_seconds"]))
        self.side = ThreadPoolExecutor(1)                      # hashing beside the GPU
        self._fit_data: T.FitData | None = None
        self._panel: T.Progress | None = None

    # ------------------------------------------------------------------------------------------------------- driver

    def run(self) -> None:
        """Run every unfinished unit; raises ``Paused`` or ``Infeasible`` when it must stop early."""
        Stop.install()
        self.log("job", "start", limits=self.grant.get("limits"), deadline=self.deadline)
        try:
            with self.monitor, decode_pool(int(self.r["decode_workers"])) as pool:
                self.pool = pool
                self.protocol = verify_protocol(self.s)
                free = shutil.disk_usage(self.s.layout.root).free
                if free < float(self.r["min_free_disk_gb"]) * 1e9:
                    raise Infeasible(f"only {free / 1e9:.0f} GB free below {self.s.layout.root}")
                self.hashing = self.side.submit(altered, self.s)
                self.settle()
                for u in P.units(self.s, self.plan["passes"], self.plan["cost"]):
                    if receipt(self.s, u["unit"]) is None:
                        self.unit(u)
        finally:
            self.side.shutdown(wait=True, cancel_futures=True)
            self.log("job", "end", memory_alarm=self.monitor.alarm)

    def unit(self, u: Mapping[str, Any]) -> None:
        """One unit with its log lines."""
        name, started = u["unit"], time.time()
        self.check(min(u["seconds"], 60.0) if "updates" in u else u["seconds"], name)
        self.log(name, "start")
        clean(self.device)
        if name == "latency":
            self.latency()
        elif "updates" in u:
            self.fit(u["system"])
        elif name.startswith("normalization-"):
            self.normalize(u["system"])
        elif name.startswith("film-"):
            self.film(u["system"])
        else:
            self.predict(u["system"])
        self.log(name, "complete", seconds=round(time.time() - started, 1))

    def intact(self) -> None:
        """Raise if a large input array changed since the preparation; asked before any result is accepted."""
        if self.hashing.result():
            raise RuntimeError(f"outputs of {self.hashing.result()} differ from their receipts")

    # ------------------------------------------------------------------------------------------------- time and money

    def study_credit(self) -> float:
        """Seconds that the ledger of this study still allows from now on, exit reserve included."""
        return P.usable_credit(self.s, self.grant["cap"] - self.grant["charged_before"],
                               time.time() - float(self.grant["start"]))

    def credit(self) -> float:
        """Seconds that may be used from now on: the smaller of the balances of this study and of the project.

        The balance of the project was read when this allocation was requested. Earlier charges are no longer in it, so
        only the time since the start comes off, and the part that is never requested.
        """
        project = self.grant.get("project")
        own = self.study_credit()
        return own if project is None else min(own, P.usable_credit(self.s, project, time.time() - float(
            self.grant["start"])))

    def wall(self) -> float:
        """Seconds from now to the end of this allocation, exit reserve included."""
        return self.deadline + float(self.r["exit_reserve_seconds"]) - time.time()

    def settle(self) -> None:
        """Checks, timing and the choice of the passes, each once for the whole study.

        Raises
        ------
        Infeasible
            If a check fails or no allowed schedule fits. The evidence is saved and nothing is trained. The choice stays
            open if only the present balance of the project is too small.
        """
        s, cuda = self.s, self.device.startswith("cuda")
        if blocker(s):
            raise Infeasible(blocker(s))
        if cuda:
            O.load(s)
        T.configure(s)
        root, job = s.layout.root, {"job": self.grant["job"]}
        if receipt(s, "checks") is None:
            self.log("checks", "start")
            found = run_checks(s, self.device, small=not cuda) | job
            write_json(root / "checks.json", found)
            write_receipt(s, "checks", "hr-schedule", [root / "checks.json"], found, after=["protocol"])
            self.log("checks", "passed" if found["passed"] else "failed", failed=found["failed"],
                     strict=found["strict"])
        if blocker(s):
            raise Infeasible(blocker(s))
        strict = receipt(s, "checks")["record"]["strict"]
        self.numerics = T.configure(s, strict)
        # The file is read again only to choose a schedule; a chosen one carries its own evidence.
        if receipt(s, "timing", hashes=P.chosen(s) is None) is None:
            self.log("timing", "start")
            cost = measure_all(s, self.fit_data, self.device, self.pool, setup=time.time() - float(self.grant["start"]),
                               source=f"measured in job {self.grant['job']}", strict=strict,
                               ask=lambda what: self.check(60.0, what), seconds=lambda: (self.credit(), self.wall()))
            write_json(root / "timing.json", cost)
            write_receipt(s, "timing", "hr-schedule", [root / "timing.json"], job | {"failed": cost["failed"]},
                          after=["checks"])
            self.log("timing", "complete", seconds=round(cost["seconds"]), policies=[
                {**p["policy"], "usable": p["usable"], "update": p.get("cost", {}).get("update")} for p in
                cost["policies"]], failed=cost["failed"])
        if blocker(s):
            raise Infeasible(blocker(s))
        if P.chosen(s) is None:
            timing, project = read_json(root / "timing.json"), self.grant.get("project")
            choice = P.choose(s, timing, self.credit(), self.wall()) | {"ledger": {
                "limit": self.grant["cap"], "charged_or_reserved_before": self.grant["charged_before"],
                "project_before": project, "never_requested": self.r["unrequested_seconds"],
                "elapsed": time.time() - float(self.grant["start"])}}
            write_json(s.layout.accounting / "schedule_choice.json", choice)
            if choice["passes"] is None and project is not None \
                    and P.choose(s, timing, self.study_credit())["passes"] is not None:
                # The project may get more time; the measurements stay valid and the launcher tries them for free.
                raise Infeasible(f"{choice['reason']}: the project has {self.credit() / 3600:.2f} usable GPU-h left, "
                                 f"this study would allow {self.study_credit() / 3600:.2f}. Nothing was trained")
            write_receipt(s, "plan", "hr-schedule", [s.layout.accounting / "schedule_choice.json"], choice,
                          after=["timing", "schedule"])
        if blocker(s):
            raise Infeasible(blocker(s))
        self.plan = P.chosen(s)
        self.policy = T.Policy(**self.plan["policy"])
        # The margin protected the choice. It is locked now, and must not strand work that still fits.
        work = P.remaining(s)["work"]
        need, sessions = self.needs(work)
        if need > self.credit():
            raise Infeasible(f"the remaining work needs {need / 3600:.2f} GPU-h with its reserves, but only "
                             f"{self.credit() / 3600:.2f} h are left")
        self.log("forecast", "fits", passes=self.plan["passes"], policy=self.plan["policy"],
                 expected_seconds=round(work), sessions=sessions, left_seconds=round(self.credit()),
                 wall_seconds=round(self.wall()))

    def needs(self, work: float) -> tuple[float, int]:
        """Credit and allocations that ``work`` seconds of the locked plan and the end of the job still take."""
        return P.with_sessions(self.s, work + P.fixed(self.s)["finish"], self.wall())

    def guard(self, name: str, left: int, pace: float) -> str | None:
        """Reason to pause the running fit, asked every hundred updates."""
        if Stop.flag:
            return "signal"
        if self.monitor.alarm:
            return self.monitor.alarm
        ask = int(self.r["pace_check_updates"])
        # The ends of the passes that this fit still has are part of its price.
        plan, per_pass = self.plan, P.counts(self.s)["updates_per_pass"]
        system = next(u["system"] for u in P.units(self.s, plan["passes"], plan["cost"]) if u["unit"] == f"fit-{name}")
        ends = (left / per_pass + 1) * plan["cost"]["pass_end"][system]
        later = sum(u["seconds"] for u in P.remaining(self.s)["units"] if u["unit"] != f"fit-{name}")
        if self.needs(left * pace + ends + later)[0] > self.credit():
            return "the remaining work no longer fits the GPU balance"
        return "deadline" if time.time() + min(left, ask) * pace + 30.0 > self.deadline else None

    # ---------------------------------------------------------------------------------------------------------- units

    @property
    def fit_data(self) -> T.FitData:
        """Training frames and their order, opened once."""
        if self._fit_data is None:
            self._fit_data = T.fit_data(self.s)
        return self._fit_data

    @property
    def panel(self) -> T.Progress:
        """The progress panel of validation frames; it exists only after the schedule is fixed."""
        if self._panel is None:
            self._panel = T.Progress(self.s, self.policy.predict, self.device, self.pool, self.part("primary"))
        return self._panel

    def part(self, name: str) -> Part:
        if name not in self.parts:
            self.parts[name] = load_part(self.s, name)
        return self.parts[name]

    def name(self, system: str) -> str:
        return fit_name(system, int(self.s.cfg["training"]["seeds"][0]))

    def fit(self, system: str) -> None:
        """Train one fit to the end of the common schedule."""
        s, name = self.s, self.name(system)
        try:
            r = T.run_fit(s, system, self.plan["passes"], self.policy, self.fit_data, self.device,
                          initial={k: self.protocol["initial"][system][k] for k in (
                              "state_sha256", "matched", "backbone_seed")},
                          progress=self.panel, guard=lambda left, pace: self.guard(name, left, pace))
        except T.NonFinite as err:
            self.log(f"fit-{name}", "not finite", update=err.update, quantities=err.quantities[:3])
            raise Infeasible(blocker(s) or str(err)) from err
        if r["status"] != "complete":
            self.log(f"fit-{name}", "paused", reason=r["reason"], update=r["update"])
            raise Paused(f"{name} paused at update {r['update']}: {r['reason']}")
        self.intact()
        folder = s.layout.fit_dir(system, int(s.cfg["training"]["seeds"][0]))
        write_receipt(s, f"fit-{name}", "hr-training", [folder / x for x in (
            r["checkpoint"]["path"], "done.json", "history.csv", "trace.parquet")], {
            "system": system, "passes": r["passes"], "updates": r["update"], "train_seconds": r["train_seconds"],
            "checkpoint_sha256": r["checkpoint"]["sha256"]}, after=["plan"])

    def finished_fit(self, system: str) -> None:
        """Raise unless the files of a finished fit still have their recorded hashes."""
        if receipt(self.s, f"fit-{self.name(system)}", hashes=True) is None:
            raise RuntimeError(f"fit-{self.name(system)} is missing or its files changed")

    def normalize(self, system: str) -> None:
        """The final statistics of batch normalization from the frozen training panel, and what they change."""
        self.finished_fit(system)
        found = N.calibrate(self.s, system, self.fit_data.part, self.policy, self.device, self.panel)
        self.intact()
        self.log(f"normalization-{self.name(system)}", "measured", batch=found["batch"], change=found["change"])

    def model(self, system: str) -> torch.nn.Module:
        """The final weights of a finished fit with its recalibrated statistics; both files are verified. Every final
        list, diagnostic, batch check and latency uses this model."""
        self.finished_fit(system)
        return N.final_model(self.s, system, self.device)

    def predict(self, system: str) -> None:
        """All candidates of a finished fit on every validation frame, exactly once, and the maps of the examples."""
        s, name, path, started = self.s, self.name(system), I.table_path(self.s, system), time.time()
        model, part, shown = self.model(system), self.part("primary"), path.with_name(f"{name}_examples.npz")
        found = I.write_predictions(s, model, part, self.policy.predict, self.device, self.pool, path)
        few = pd.read_parquet(s.layout.manifest / "examples.parquet")["frame"].to_numpy(np.int64)
        np.savez_compressed(shown, **I.example_maps(s, model, part, few, self.device))
        self.intact()
        write_receipt(s, f"proposals-{name}", "hr-inference", [path, shown], {
            "system": system, "batch": self.policy.predict, "statistics": found, "seconds": time.time() - started},
            after=[f"normalization-{name}"])

    def film(self, system: str) -> None:
        """The angle diagnostic on its frozen panel; it never influences weights or cutoffs."""
        s, name = self.s, self.name(system)
        positions = pd.read_parquet(s.layout.manifest / "film.parquet")["frame"].to_numpy(np.int64)
        found = I.film_tables(s, self.model(system), self.part("primary"), positions, self.policy.predict, self.device,
                              self.pool)
        paths = [s.layout.proposals / f"{name}_{k}.parquet" for k in ("film", "film_changes")]
        for table, path in zip(found, paths, strict=True):
            atomic_parquet(table, path)
        write_receipt(s, f"film-{name}", "hr-inference", paths, {"system": system, "frames": len(positions)},
                      after=[f"normalization-{name}"])

    def latency(self) -> None:
        """Synchronized time per frame of all systems, and the agreement of batched with single-frame prediction.

        Raises
        ------
        Infeasible
            If one final model misses a limit of the agreement. The numbers are saved, and the unit gets no receipt.
        """
        s, part, size = self.s, self.part("primary"), self.policy.predict
        positions, rows, found, models = latency_frames(part, size), [], {}, {}
        alphas, few = part.frames["alpha_mrad"].to_numpy(np.float64), A.positions(part.frames, size)
        for system in SYSTEMS:
            model = self.model(system)
            rows += [{"system": system, **x} for x in I.latency_rows(s, model, part, positions, sorted({1, size}),
                                                                     self.device)]
            found[system] = I.batch_agreement(s, model, part.windows[few], alphas[few], size, self.device)
            models[system] = A.model_identity(s, system, model)
            del model
            clean(self.device)
        path = s.layout.accounting / "latency.parquet"
        pd.DataFrame(rows).to_parquet(path)
        check = A.save(s, found, models, part.frames["frame_id"].iloc[few].tolist(), self.grant["job"])
        self.log("batch-agreement", "failed" if check["problems"] else "passed", comparison=check["comparison"],
                 problems=check["problems"])
        if check["problems"]:
            raise Infeasible(A.problem(s))
        write_receipt(s, "latency", "hr-inference", [path, A.path(s)], {
            "device": torch.cuda.get_device_name() if self.device.startswith("cuda") else "cpu",
            "frames": part.frames["frame_id"].iloc[positions].tolist(),
            "boundary": "measured plane in memory to maps in host memory, and to the ranked list; reading files and "
                        "loading weights are excluded"},
            after=[f"normalization-{self.name(k)}" for k in SYSTEMS])


def run_gpu(s: HRStudy, device: str, grant: Mapping[str, Any]) -> int:
    """Run the job and translate its outcome into the exit code of the Slurm script.

    .. code-block:: python

        run_gpu(s, "cuda", grant)
    """
    try:
        Job(s, device, grant).run()
    except Paused as pause:
        # Only the end of the allocation calls for another session at once; every other reason needs a look first.
        # The signal means that end if it came when Slurm sends it; the exit reserve lies between deadline and limit.
        limit = float(grant["deadline"]) + float(s.cfg["resources"]["exit_reserve_seconds"])
        session = time.time() >= limit - WARNING - EARLY if Stop.flag else \
            any(x in str(pause) for x in ("deadline", "not enough job time"))
        write_json(s.layout.accounting / P.LAST_PAUSE, {"job": str(grant["job"]), "reason": str(pause),
                                                      "next_session": session})
        print(f"paused: {pause}. The launch command resumes from here within the remaining balance", flush=True)
        return PAUSED
    except Infeasible as blocked:
        print(f"stopped before further GPU work: {blocked}", flush=True)
        return INFEASIBLE
    return 0


__all__ = ["Job", "blocker", "run_gpu"]
