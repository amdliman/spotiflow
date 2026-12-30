"""The one GPU job of a run: timing with throwaway models, the choice of the schedule, all fits and all predictions.

Nothing is matched, bootstrapped or drawn here. Finished units are skipped from their receipts, so the same command
resumes and a completed run spends no more GPU time. The job ends itself at its deadline, on the signal before the
limit, or if host memory runs out; the running fit is saved first (exit 75). The balance may allow more than one
allocation lasts: then the launcher starts another session, and the schedule is chosen for the balance. If not even the
leanest schedule fits the balance, no production fit is started (exit 76). Seeds and systems are never dropped.

.. code-block:: python

    run_gpu(s, "cuda", authorize_runner(...))        # 0 complete, 75 paused, 76 does not fit the balance
"""

from __future__ import annotations

import multiprocessing
import signal
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import write_json
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated import predict as I
from bragg_spotiflow.rotated import training as T
from bragg_spotiflow.rotated.arrays import load_part
from bragg_spotiflow.rotated.frozen import verify_frozen
from bragg_spotiflow.rotated.prepare import altered, verify_protocol
from bragg_spotiflow.rotated.settings import FITTED, SHARED, Study, receipt, write_receipt
from bragg_spotiflow.rotated.timing import measure
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.gpu import INFEASIBLE, PAUSED, GpuJob, Infeasible, Paused
from bragg_spotiflow.round7.settings import fit_name

WARNING = 150                       # seconds before the limit at which Slurm sends USR1, as in slurm/rotated_gpu.sbatch
EARLY = 60                          # Slurm may send it this much earlier


def decode_pool(workers: int) -> ProcessPoolExecutor:
    """Decoding workers that survive the signal before the limit, should it reach the whole job and not only its shell.

    .. code-block:: python

        with decode_pool(16) as pool: ...
    """
    return ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn"),
                               initializer=signal.signal, initargs=(signal.SIGUSR1, signal.SIG_IGN))


class Job(GpuJob):
    """All GPU units of a run in one allocation; time keeping and the memory alarm are those of Round 7.

    .. code-block:: python

        Job(s, "cuda", grant).run()
    """

    def __init__(self, s: Study, device: str, grant: Mapping[str, Any]) -> None:
        super().__init__(s, device, grant, [s.mode])
        self.r, self.plan = s.cfg["resources"], P.chosen_plan(s)
        # The allocation never outlasts the credit, not even if other charges appeared after its request.
        self.deadline = min(self.deadline, time.time() + self.credit() - float(self.r["exit_reserve_seconds"]))
        self._data: T.FitData | None = None
        self._progress: T.Progress | None = None
        self.side = ThreadPoolExecutor(1)                      # hashing beside the GPU

    # ------------------------------------------------------------------------------------------------------- driver

    def run(self) -> None:
        """Run every unfinished unit; raises ``Paused`` or ``Infeasible`` when it must stop early."""
        Stop.install()
        self.log("job", "start", mode=self.s.mode, limits=self.grant.get("limits"), deadline=self.deadline)
        try:
            with self.monitor, decode_pool(int(self.r["decode_workers"])) as pool:
                self.pool = pool
                if self.s.mode == "confirm":
                    verify_frozen(self.s)
                verify_protocol(self.s)
                T.configure(self.s)
                self.hashing = self.side.submit(altered, self.s)
                if self.s.mode == "compare":
                    self.settle()
                else:
                    self.affordable()
                for u in P.units(self.s, self.plan):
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
        if name == "fcunet-maps":
            F.port_maps(self.s, self.device)
        elif name == "latency":
            self.latency()
        elif "updates" in u:
            self.fit(u["system"], u["seed"])
        else:
            self.predict(u["system"], u["seed"])
        self.log(name, "complete", seconds=round(time.time() - started, 1))

    def intact(self) -> None:
        """Raise if a large input array changed since the preparation; asked before any result is accepted."""
        if self.hashing.result():
            raise RuntimeError(f"outputs of {self.hashing.result()} differ from their receipts")

    # ------------------------------------------------------------------------------------------------- time and money

    def credit(self) -> float:
        """Seconds of the cumulative balance that are usable from now on, exit reserve included."""
        return P.usable_credit(self.s, self.grant["cap"] - self.grant["charged_before"],
                               time.time() - float(self.grant["start"]))

    def wall(self) -> float:
        """Seconds from now to the end of this allocation, exit reserve included."""
        return self.deadline + float(self.r["exit_reserve_seconds"]) - time.time()

    def settle(self) -> None:
        """Measure prices once with throwaway models, then fix the schedule for the whole study.

        Raises
        ------
        Infeasible
            If no allowed schedule fits. The forecast is saved and nothing is trained.
        """
        s = self.s
        if receipt(s, "timing") is None:
            self.log("timing", "start")
            cost = self.measure()
            write_json(s.layout.root / "timing.json", cost)
            write_receipt(s, "timing", "schedule", [s.layout.root / "timing.json"], {"job": self.grant["job"]})
            self.log("timing", "complete", **cost["update"], **{f"frame_{k}": v for k, v in cost["frame"].items()})
        if self.plan is None:
            choice = P.choose_schedule(s, self.credit(), self.wall()) | {"ledger": {
                "limit": self.grant["cap"], "others_charged_or_reserved": self.grant["charged_before"],
                "never_requested": self.r["unrequested_seconds"], "elapsed": time.time() - float(self.grant["start"])}}
            write_json(s.layout.accounting / "schedule_choice.json", choice)
            if choice["plan"] is None:
                raise Infeasible(f"the leanest schedule needs {choice['shortfall_seconds'] / 3600:.2f} GPU-h more than "
                                 f"the {self.credit() / 3600:.2f} h that are left; no production fit was started")
            write_receipt(s, "plan", "schedule", [s.layout.accounting / "schedule_choice.json"], choice,
                          after=["timing", "schedule", "capacity"])
            self.plan = P.chosen_plan(s)
        self.affordable()

    def affordable(self) -> None:
        """Compare the unfinished work with the credit before anything of it starts.

        The margin protected the choice of the schedule or of the confirmation. Both are locked by now, and it must not
        strand work that still fits.
        """
        f = P.forecast(self.s, self.plan or (0, 0))
        need, sessions = self.needs(f["work"])
        if need > self.credit():
            raise Infeasible(f"the remaining work needs {need / 3600:.2f} GPU-h with its reserves, but only "
                             f"{self.credit() / 3600:.2f} h are left")
        self.log("forecast", "fits", plan=list(self.plan or ()), expected_seconds=round(f["work"]), sessions=sessions,
                 left_seconds=round(self.credit()), wall_seconds=round(self.wall()))

    def needs(self, work: float) -> tuple[float, int]:
        """Credit and allocations that ``work`` seconds of a locked plan and the end of the job still take."""
        return P.with_sessions(self.s, work + P.prices(self.s)["finish"], self.wall())

    def guard(self, name: str, left: int, pace: float) -> str | None:
        """Reason to pause the running fit, asked every hundred updates."""
        if Stop.flag:
            return "signal"
        if self.monitor.alarm:
            return self.monitor.alarm
        now, ask = time.time(), int(self.r["pace_check_updates"])
        later = sum(u["seconds"] for u in P.forecast(self.s, self.plan)["units"] if u["unit"] != f"fit-{name}")
        if self.needs(left * pace + later)[0] > self.credit():
            return "the remaining work no longer fits the GPU balance"
        return "deadline" if now + min(left, ask) * pace + 20.0 > self.deadline else None

    # -------------------------------------------------------------------------------------------------------- timing

    @property
    def data(self) -> T.FitData:
        if self._data is None:
            self._data = T.fit_data(self.s)
        return self._data

    @property
    def progress(self) -> T.Progress:
        if self._progress is None:
            self._progress = T.Progress(self.s, self.device, self.pool, self.part("primary"))
        return self._progress

    def part(self, name: str) -> Part:
        if name not in self.parts:
            self.parts[name] = load_part(self.s, name)
        return self.parts[name]

    def measure(self) -> dict[str, Any]:
        """The prices of this allocation (:func:`bragg_spotiflow.rotated.timing.measure`), from training frames."""
        began = time.time()
        return measure(self.s, self.data, self.device, self.pool, setup=began - float(self.grant["start"]),
                       source=f"measured in job {self.grant['job']}")

    # ---------------------------------------------------------------------------------------------------------- units

    def fit(self, system: str, seed: int) -> None:
        """Train one fit to the end of its schedule."""
        s, name = self.s, fit_name(system, seed)
        r = T.run_fit(s, system, seed, self.plan, self.data, self.device, progress=self.progress,
                      guard=lambda left, pace: self.guard(name, left, pace))
        if r["status"] != "complete":
            self.log(f"fit-{name}", "paused", reason=r["reason"], update=r["update"])
            raise Paused(f"{name} paused at update {r['update']}: {r['reason']}")
        self.intact()
        folder = s.layout.fit_dir(system, seed)
        write_receipt(s, f"fit-{name}", "training", [folder / x for x in (
            r["checkpoint"]["path"], "done.json", "history.csv", "trace.parquet")], {
            "system": system, "seed": seed, "plan": r["plan"], "updates": r["update"], "passes": r["passes"],
            "train_seconds": r["train_seconds"], "checkpoint_sha256": r["checkpoint"]["sha256"]},
            after=["plan", *([] if system == SHARED else [f"fit-{fit_name(SHARED, seed)}"])])

    def predict(self, system: str, seed: int) -> None:
        """All proposals of a finished fit on the scored frames; in Run 1 also the spread over the start centers."""
        s, name = self.s, fit_name(system, seed)
        if receipt(s.first, f"fit-{name}", hashes=True) is None:
            raise RuntimeError(f"fit-{name} is missing or its files changed")
        arm, path = I.load_arm(s, system, seed, self.device), I.proposals_path(s, system, seed, "primary")
        outputs, started = [path], time.time()
        statistics = I.write_predictions(s, arm, self.part("primary"), self.device, self.pool, path)
        record = {"system": system, "seed": seed, "statistics": statistics, "seconds": time.time() - started}
        if s.mode == "compare" and getattr(arm, "denoise", False):
            rows = []
            for draw in range(int(s.cfg["set"]["diffusion"]["start_draws"])):
                self.progress.start(arm, {"draw": draw}, draw)
                rows += self.progress.finish()
            arm.model.eval()
            outputs.append(path.with_name(f"{name}_start_draws.csv"))
            pd.DataFrame(rows).to_csv(outputs[-1], index=False)
        self.intact()
        write_receipt(s, f"proposals-{name}", "inference", outputs, record,
                      after=[f"fit-{name}"] if s.mode == "compare" else ["protocol"])

    def latency(self) -> None:
        """Network and decoder time per frame of all systems at one frame and at a production batch."""
        s, rounds, batches = self.s, 5, [1, 32]
        positions = np.linspace(0, len(self.part("primary").frames) - 1, max(batches)).astype(int)
        rows = []
        for system in FITTED:
            arm = I.load_arm(s, system, s.seeds[0], self.device)
            rows += [{"system": system, **x} for x in I.fitted_latency(s, arm, self.part("primary"), self.device,
                                                                       positions, batches, rounds)]
        if P.uses_fcunet(s):
            rows += [{"system": "fcunet", **x} for x in F.latency(s, self.device, batches, rounds)]
        path = s.layout.accounting / "latency.parquet"
        pd.DataFrame(rows).to_parquet(path)
        write_receipt(s, "latency", "inference", [path], {
            "device": torch.cuda.get_device_name() if self.device.startswith("cuda") else "cpu",
            "boundary": "measured planes in memory to the ranked list; reading files and loading weights excluded",
            "passes_fcunet": int(s.r3["fcunet"]["passes"])})


def run_gpu(s: Study, device: str, grant: Mapping[str, Any]) -> int:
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
        print(f"not feasible: {blocked}", flush=True)
        return INFEASIBLE
    return 0


__all__ = ["Job", "run_gpu"]
