"""The one GPU job of a run: timing with throwaway models, the choice of the schedule, all fits and all predictions.

Nothing is matched, bootstrapped or drawn here. Finished units are skipped from their receipts, so the same command
resumes and a completed run spends no more GPU time. The job ends itself at its deadline, on the signal before the
limit, or if host memory runs out; the running fit is saved first (exit 75). If not even the leanest schedule fits the
balance, no production fit is started (exit 76). Seeds and systems are never dropped.

.. code-block:: python

    run_gpu(s, "cuda", authorize_runner(...))        # 0 complete, 75 paused, 76 does not fit the balance
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import sha256_file, write_json
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated import predict as I
from bragg_spotiflow.rotated import training as T
from bragg_spotiflow.rotated.arms import make_arm
from bragg_spotiflow.rotated.arrays import load_part, sites_per_frame
from bragg_spotiflow.rotated.frozen import verify_frozen
from bragg_spotiflow.rotated.prepare import altered, verify_protocol
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, SHARED, Study, receipt, write_receipt
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.gpu import INFEASIBLE, PAUSED, GpuJob, Infeasible, Paused
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.train import decode_pool


class Job(GpuJob):
    """All GPU units of a run in one allocation; time keeping and the memory alarm are those of Round 7.

    .. code-block:: python

        Job(s, "cuda", grant).run()
    """

    def __init__(self, s: Study, device: str, grant: Mapping[str, Any]) -> None:
        super().__init__(s, device, grant, [s.mode])
        self.r, self.plan = s.cfg["resources"], P.chosen_plan(s)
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
                verify_protocol(self.s)
                if self.s.mode == "confirm":
                    verify_frozen(self.s)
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

    def left(self) -> float:
        """Seconds from now to the last second that the balance and this job allow, exit reserve included."""
        return min(self.balance_end(), self.deadline) + float(self.r["exit_reserve_seconds"]) - time.time()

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
            write_receipt(s, "timing", "training", [s.layout.root / "timing.json"], {"job": self.grant["job"]})
            self.log("timing", "complete", **cost["update"], **{f"frame_{k}": v for k, v in cost["frame"].items()})
        if self.plan is None:
            choice = P.choose_schedule(s, self.left())
            write_json(s.layout.accounting / "schedule_choice.json", choice)
            if choice["plan"] is None:
                raise Infeasible(f"the leanest schedule needs {choice['shortfall_seconds'] / 3600:.2f} GPU-h more than "
                                 f"the {self.left() / 3600:.2f} h that are left; no production fit was started")
            write_receipt(s, "plan", "training", [s.layout.accounting / "schedule_choice.json"], choice,
                          after=["timing", "schedule", "capacity"])
            self.plan = P.chosen_plan(s)
        self.affordable()

    def affordable(self) -> None:
        """Compare the unfinished work with the balance before anything of it starts."""
        f = P.forecast(self.s, self.plan or (0, 0))
        need = f["work"] * float(self.r["margin"]) + float(self.r["exit_reserve_seconds"])
        # A resumed job only finishes what an earlier one began, so the margin does not stop its last updates.
        begun = receipt(self.s, "plan") is not None and any(self.s.layout.fits.glob("*/*/fit.json"))
        if (f["work"] if begun else need) > self.left():
            raise Infeasible(f"the remaining work needs {need / 3600:.2f} GPU-h with its margin, but only "
                             f"{self.left() / 3600:.2f} h are left")
        self.log("forecast", "fits", plan=list(self.plan or ()), expected_seconds=round(f["work"]),
                 left_seconds=round(self.left()))

    def guard(self, name: str, left: int, pace: float) -> str | None:
        """Reason to pause the running fit, asked every hundred updates."""
        if Stop.flag:
            return "signal"
        if self.monitor.alarm:
            return self.monitor.alarm
        now, ask = time.time(), int(self.r["pace_check_updates"])
        later = sum(u["seconds"] for u in P.forecast(self.s, self.plan)["units"] if u["unit"] != f"fit-{name}")
        if now + left * pace + later > self.balance_end():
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

    def crowded(self) -> np.ndarray:
        """The training frames with the most sites, for the worst case of memory and assignment."""
        n = int(self.s.cfg["panels"]["crowded"])
        return np.argsort(-sum(sites_per_frame(self.data.part)), kind="stable")[:n]

    def measure(self) -> dict[str, Any]:
        """Seconds per update, pass end and frame of every system, and peak memory, with throwaway models.

        All states start from random weights and are discarded; the random state is restored. The first step is made
        twice from the same start and must give the same loss. Repeated on the most crowded training frames, the step
        shows the largest memory. Predictions are timed on training frames.
        """
        began, s, data, saved = time.time(), self.s, self.data, _rng_state()
        size, warm = int(s.v2["train"]["effective_batch"]), int(self.r["warmup_updates"])
        steps, cuda = max(1, int(self.r["timed_updates"]) // len(FITTED)), self.device.startswith("cuda")
        order, crowded = np.resize(data.schedule.positions(s.seeds[0], 0), size * (steps + warm)), self.crowded()
        names = data.part.frames["frame_id"].to_numpy(object)
        n = min(256, len(data.part.frames))
        few = replace(data.part, frames=data.part.frames.iloc[:n])
        out: dict[str, Any] = {"source": f"measured in job {self.grant['job']}", "updates": steps, "systems": {},
                               "update": {}, "frame": {}, "device": torch.cuda.get_device_name() if cuda else "cpu"}
        random = make_arm(s, SHARED, s.seeds[0], 1, "cpu").model.state_dict()
        scratch, table, ends = s.layout.root / "timing.pt", s.layout.root / "timing.parquet", []
        for system in FITTED:
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            examples, losses = data.examples(system), []
            for updates in (1, warm + steps):
                arm = make_arm(s, system, s.seeds[0], 1000, self.device, T.queries(s) if system in CENTERS else None,
                               random, names)
                batches = iter(loader(s, examples, order[:size * updates].tolist(), self.device))
                for k in range(updates):
                    if k == warm:
                        start = self.sync()
                    group = [next(batches) for _ in range(size // int(s.v2["train"]["microbatch"]))]
                    logs = arm.step(group, k)
                    if k == 0:
                        losses.append(logs["loss"])
            seconds = (self.sync() - start) / steps
            start = self.sync()
            batches = iter(loader(s, examples, np.resize(crowded, 2 * size).tolist(), self.device))
            for k in range(2):
                arm.step([next(batches) for _ in range(size // int(s.v2["train"]["microbatch"]))], k)
            worst = (self.sync() - start) / 2
            # What ends a pass: the panel, two files with their hashes, and the start of a loader.
            start = self.sync()
            self.progress.start(arm, {"pass": 0})
            for _ in range(2):
                atomic_torch_save({"model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict()}, scratch)
                sha256_file(scratch)
            ends.append(1.5 * (self.sync() - start))
            self.progress.finish()
            kind = "centers" if system in CENTERS else "maps"
            if kind not in out["frame"]:
                for _ in range(2):                                     # the first pass starts the workers
                    start = self.sync()
                    I.write_predictions(s, arm, few, self.device, self.pool, table)
                out["frame"][kind] = (self.sync() - start) / n
            out["update"][system] = seconds
            out["systems"][system] = {
                "update_seconds": seconds, "crowded_update_seconds": worst, "pass_end_seconds": ends[-1],
                "repeated_first_step_identical": losses[0] == losses[1],
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if cuda else None}
            if losses[0] != losses[1]:
                raise RuntimeError(f"{system}: the same first step gave the losses {losses}")
            del arm
        for path in (scratch, table):
            path.unlink(missing_ok=True)
        if P.uses_fcunet(s):
            F.port_maps(s, self.device, F.BATCH)
            out["frame"]["fcunet"] = F.port_maps(s, self.device, 4 * F.BATCH)["seconds_per_frame"]
        else:
            out["frame"]["fcunet"] = 0.0
        _set_rng_state(saved)
        return out | {"pass_end": max(ends), "setup": began - float(self.grant["start"])}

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
        print(f"paused: {pause}. The launch command resumes from here within the remaining balance", flush=True)
        return PAUSED
    except Infeasible as blocked:
        print(f"not feasible: {blocked}", flush=True)
        return INFEASIBLE
    return 0


__all__ = ["Job", "run_gpu"]
