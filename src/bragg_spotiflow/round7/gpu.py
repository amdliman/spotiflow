"""The one GPU job: checks, timing with throwaway models, the forecast, every fit and one inference pass per part.

Nothing is scored here: matching, bootstrap and figures belong to the CPU job behind it, so the GPU never waits for
them. Finished units are skipped from their receipts, so the same command resumes. The job ends itself at its deadline,
on the signal before the limit, or if host memory runs out; the running fit is saved first (exit 75). If the frozen
comparison cannot fit the balance, no fit is started or shortened (exit 76).

.. code-block:: python

    GpuJob(s, "cuda", authorize_runner(...), ["main"]).run()
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round5.training import capture, loader
from bragg_spotiflow.round6.gpu import Monitor, cgroup_memory
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.round7 import plan as P
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.predict import decode_frame, load_model, proposals_path, write_proposals
from bragg_spotiflow.round7.prepare import verify_protocol
from bragg_spotiflow.round7.settings import Settings, fit_name, receipt, utc, write_receipt
from bragg_spotiflow.round7.training import SYSTEM, FitData, Progress, fit_data, load_state, run_fit, snapshot_frames
from bragg_spotiflow.train import configure_determinism, decode_pool

PAUSED, INFEASIBLE = 75, 76


class Paused(RuntimeError):
    """Stop cleanly; the same command resumes if the balance allows it."""


class Infeasible(RuntimeError):
    """The complete comparison does not fit the budget; nothing is shortened or removed."""


class GpuJob:
    """All GPU units of one or several stages within one allocation.

    ``grant`` comes from :func:`~bragg_spotiflow.round7.budget.authorize_runner`: ``start``, ``deadline``, ``cap``,
    ``charged_before``, ``job`` and ``token``.

    .. code-block:: python

        GpuJob(s, "cuda", grant, ["main"]).run()
    """

    def __init__(self, s: Settings, device: str, grant: Mapping[str, Any], stages: Sequence[str]) -> None:
        self.s, self.device, self.grant, self.stages = s, device, grant, list(stages)
        self.deadline, self.r = float(grant["deadline"]), s.r7["resources"]
        self.pool, self.monitor = None, Monitor(s, grant)
        self.parts: dict[str, Part] = {}
        self._data: FitData | None = None
        self._progress: Progress | None = None
        self.stage = self.stages[0]

    # ------------------------------------------------------------------------------------------------ time and logs

    def log(self, unit: str, state: str, **extra: Any) -> None:
        """One line per unit with its time, for the cost record."""
        row = {"utc": utc(), "time": time.time(), "unit": unit, "state": state, "job": self.grant["job"], **extra}
        self.s.layout.accounting.mkdir(parents=True, exist_ok=True)
        with open(self.s.layout.accounting / "gpu_units.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        print(f"[{row['utc']}] {unit}: {state} {extra if extra else ''}", flush=True)

    def balance_end(self) -> float:
        """The last second that the cumulative budget allows, whatever this job requested."""
        return self.grant["start"] + self.grant["cap"] - self.grant["charged_before"] \
            - float(self.r["exit_reserve_seconds"])

    def check(self, seconds: float, what: str) -> None:
        """Pause before a unit that would not finish in time."""
        reason = "stop signal received" if Stop.flag else self.monitor.alarm
        if not reason and time.time() + seconds > self.deadline:
            reason = f"not enough job time left for {what}"
        if reason:
            raise Paused(reason)

    def guard(self, name: str, left: int, pace: float) -> str | None:
        """Reason to pause the running fit, asked every hundred updates."""
        if Stop.flag:
            return "signal"
        if self.monitor.alarm:
            return self.monitor.alarm
        now = time.time()
        later = sum(u["seconds"] for u in P.forecast(self.s, self.stage)["units"] if u["receipt"] != f"fit-{name}")
        if now + left * pace + later > self.balance_end():
            return "the remaining work no longer fits the GPU balance"
        ask = int(self.r["pace_check_updates"])
        return "deadline" if now + min(left, ask) * pace + 20.0 > self.deadline else None

    def sync(self) -> float:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    # ------------------------------------------------------------------------------------------------------- driver

    def run(self) -> None:
        """Run every unfinished unit; raises :class:`Paused` or :class:`Infeasible` when it must stop early."""
        Stop.install()
        self.log("job", "start", stages=self.stages, limits=self.grant.get("limits"), deadline=self.deadline)
        try:
            with self.monitor, decode_pool(int(self.r["decode_workers"])) as pool:
                self.pool = pool
                self.preflight()
                for stage in self.stages:
                    self.stage = stage
                    if receipt(self.s, P.complete_name(stage)) is None:
                        self.run_stage()
        finally:
            self.log("job", "end", memory_alarm=self.monitor.alarm, host=cgroup_memory())

    def preflight(self) -> None:
        """The frozen protocol, disk space and deterministic settings.

        The labels and inputs are hashed again beside the timing and the first fit: that costs no GPU time and loads
        the frames into the file cache.
        """
        s = self.s
        verify_protocol(s, hashes=True)
        self.hashing = ThreadPoolExecutor(1).submit(lambda: [k for k in ("labels", "inputs")
                                                             if receipt(s, k, hashes=True) is None])
        configure_determinism(s.v2)
        free = shutil.disk_usage(s.layout.root).free
        if free < float(self.r["min_free_disk_gb"]) * 1e9:
            raise Infeasible(f"only {free / 1e9:.0f} GB free below {s.layout.root}")

    def run_stage(self) -> None:
        """Timing and forecast, then the fits and the inference of the present stage."""
        s, stage = self.s, self.stage
        self._data = None
        if stage == P.MAIN and receipt(s, "timing") is None:
            self.log("timing", "start")
            cost = self.measure()
            write_json(s.layout.root / "timing.json", cost)
            write_receipt(s, "timing", "training", [s.layout.root / "timing.json"])
            self.log("timing", "complete", update_seconds=cost["update_seconds"], frame_seconds=cost["frame_seconds"])
        self.feasible()
        fits = P.stage_fits(s, stage)
        for arm, seed, passes in fits:
            self.fit(arm, seed, passes)
            for part in P.PARTS_INFERRED if stage == P.MAIN else ("primary",):
                self.proposals(arm, seed, passes, part)
        if stage == P.MAIN:
            for arm, seed, passes in fits:
                self.panel_maps(arm, seed, passes)
            self.latency(*fits[-1])
        write_receipt(s, P.complete_name(stage), "inference", [], {
            "fits": [[a, k, p] for a, k, p in fits], "protocol": read_json(s.layout.root / "protocol.json")[
                "identity_sha256"], "job": self.grant["job"]})
        self.log(f"stage {stage}", "complete")

    def feasible(self) -> None:
        """Compare the forecast at measured prices with the balance before the next fit starts.

        Raises
        ------
        Infeasible
            If the rest of the stage with its margin exceeds the balance. Forecast, shortfall and an exploratory
            alternative are saved, and nothing is trained.
        """
        s, now = self.s, time.time()
        f = P.forecast(s, self.stage)
        balance = self.balance_end() + float(self.r["exit_reserve_seconds"]) - now
        record = f | {"utc": utc(), "balance_seconds": balance, "job_seconds": self.deadline - now,
                      "fits_balance": f["with_margin"] <= balance, "fits_job": now + f["expected"] <= self.deadline}
        if not record["fits_balance"]:
            record |= {"shortfall_seconds": f["with_margin"] - balance,
                       "alternative": P.alternative(s, P.timing(s), f["counts"], balance)}
        path = s.layout.accounting / f"forecast_{self.stage}.json"
        write_json(path, record)
        if not record["fits_balance"]:
            raise Infeasible(f"{self.stage} still needs {f['with_margin'] / 3600:.2f} GPU-h with its margin, but only "
                             f"{balance / 3600:.2f} h are left; no fit was started, see {path}")
        if self.stage == P.MAIN and receipt(s, "plan") is None:
            write_receipt(s, "plan", "training", [], {"expected": f["expected"], "with_margin": f["with_margin"]})
        self.log("forecast", "fits the balance", expected_seconds=round(f["expected"]),
                 finishes_in_this_job=record["fits_job"])

    # ------------------------------------------------------------------------------------------------ data and timing

    def part(self, name: str) -> Part:
        if name not in self.parts:
            self.parts[name] = load_part(self.s, name)
        return self.parts[name]

    @property
    def data(self) -> FitData:
        """Training frames and schedule of the present stage."""
        if self._data is None:
            if self.stage == P.MAIN:
                self._data = fit_data(self.s)
            else:
                from bragg_spotiflow.round7.extensions import extension_data

                self._data = extension_data(self.s, self.stage)
        return self._data

    @property
    def progress(self) -> Progress:
        if self._progress is None:
            self._progress = Progress(self.s, self.device, self.pool, self.part("primary"))
        return self._progress

    def measure(self) -> dict[str, Any]:
        """Seconds per update on the frames of both arms, per pass end and per inferred frame.

        The timed updates are divided between the arms. The models are throwaway copies and the random state is
        restored, so nothing here reaches a fit. The first step is made twice and must give the same loss.
        """
        s, data, state = self.s, self.data, _rng_state()
        eff, micro = int(s.v2["train"]["effective_batch"]), int(s.v2["train"]["microbatch"])
        arms, warm = s.r7["training"]["arms"], int(self.r["warmup_updates"])
        steps = max(1, int(self.r["timed_updates"]) // len(arms))
        progress, cuda = self.progress, self.device.startswith("cuda")
        out: dict[str, Any] = {"source": f"measured in job {self.grant['job']}", "timed_updates": steps * len(arms),
                               "warmup_updates": warm, "utc": utc(),
                               "device": torch.cuda.get_device_name() if cuda else "cpu", "arms": {}}
        scratch = s.layout.root / "timing.pt"
        for name in arms:
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            order = np.resize(data.schedule.positions(name, 0, 0), eff * (steps + warm))
            first = []
            for updates in (1, warm + steps):
                arm = GridArm(s, SYSTEM, 0, 10 * (steps + warm), self.device)
                batches = iter(loader(s, data.examples, order[:eff * updates].tolist(), self.device))
                for k in range(updates):
                    if k == warm:
                        start, waited = self.sync(), 0.0
                    before = time.perf_counter()
                    chunk = [next(batches) for _ in range(eff // micro)]
                    waited = waited + time.perf_counter() - before if k >= warm else 0.0
                    logs = arm.step(chunk, k)
                    if k == 0:
                        first.append(logs["loss"])
            seconds = (self.sync() - start) / steps
            out["arms"][name] = {"update_seconds": seconds, "data_wait_seconds": waited / steps,
                                 "repeated_first_step_identical": first[0] == first[1],
                                 "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
                                 "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if cuda else None}
        # What ends a pass: panel losses, two checkpoint files and the example maps.
        start = self.sync()
        progress.start(arm, {"pass": 0})
        for _ in range(2):
            atomic_torch_save({"model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict()}, scratch)
            sha256_file(scratch)
        capture(s, arm, snapshot_frames(s, self.part("primary")), scratch.with_suffix(".npz"))
        # Two more resume files per pass and the start of the loader are added at this price.
        out["pass_seconds"] = 1.5 * (self.sync() - start)
        progress.finish()
        for extra in (scratch, scratch.with_suffix(".npz")):
            extra.unlink(missing_ok=True)
        part = self.part("primary")
        alphas, n = part.frames["alpha_mrad"].to_numpy(np.float64), min(512, len(part.frames))
        table = s.layout.root / "timing.parquet"
        for count in (min(64, n), n):                      # the first pass starts the workers
            start = self.sync()
            write_proposals(s, arm.model, part.windows, alphas, self.device, self.pool, table, np.arange(count))
            out["frame_seconds"] = (self.sync() - start) / count
        table.unlink()
        _set_rng_state(state)
        # Untrained networks give more maxima than trained ones, so the frame price is on the safe side.
        return out | {"update_seconds": max(a["update_seconds"] for a in out["arms"].values()),
                      "setup_seconds": time.time() - float(self.grant["start"]),
                      "finish_seconds": P.PRIOR["finish_seconds"]}

    # ------------------------------------------------------------------------------------------------ fits and maps

    def fit(self, arm: str, seed: int, passes: int) -> None:
        """Train one fit to the end of its schedule."""
        s, name = self.s, fit_name(arm, seed)
        if receipt(s, f"fit-{name}") is not None:
            return
        self.check(60.0, f"training {name}")
        self.log(f"fit-{name}", "start")
        started = time.time()
        record = run_fit(s, arm, seed, self.data, self.device, passes=passes, progress=self.progress,
                         snapshots=snapshot_frames(s, self.part("primary")),
                         guard=lambda left, pace: self.guard(name, left, pace))
        if record["status"] != "complete":
            self.log(f"fit-{name}", "paused", reason=record["reason"], update=record["update"])
            raise Paused(f"{name} paused at update {record['update']}: {record['reason']}")
        if self.hashing.result():
            raise RuntimeError(f"{self.hashing.result()} differ from their receipts; {name} is not accepted")
        folder = s.layout.fit_dir(arm, seed)
        kept = [folder / f"pass-{j}.pt" for j in sorted({*map(int, s.r7["training"]["keep_passes"]), passes})]
        write_receipt(s, f"fit-{name}", "training", [*kept, folder / "done.json", folder / "history.csv",
                                                     folder / "trace.parquet"], {
            "arm": arm, "seed": seed, "passes": passes, "updates": record["update"],
            "train_seconds": record["train_seconds"], "checkpoint_sha256": record["checkpoint"]["sha256"]})
        self.log(f"fit-{name}", "complete", train_seconds=round(record["train_seconds"]),
                 seconds=round(time.time() - started))

    def model(self, arm: str, seed: int, passes: int) -> torch.nn.Module:
        return load_model(self.s, load_state(self.s, arm, seed, passes), seed, self.device)

    def proposals(self, arm: str, seed: int, passes: int, part: str) -> None:
        """All raw maxima of a final checkpoint on a part (``training``: the fixed panel of training frames)."""
        s, unit = self.s, f"proposals-{fit_name(arm, seed)}-{part}"
        if receipt(s, unit) is not None:
            return
        source = self.part("train" if part == "training" else part)
        positions = pd.read_parquet(s.layout.manifest / "training.parquet")["frame"].to_numpy(np.int64) \
            if part == "training" else np.arange(len(source.frames))
        self.check(len(positions) * P.timing(s)["frame_seconds"], unit)
        self.log(unit, "start")
        started, path = time.time(), proposals_path(s, arm, seed, part)
        statistics = write_proposals(s, self.model(arm, seed, passes), source.windows,
                                     source.frames["alpha_mrad"].to_numpy(np.float64), self.device, self.pool, path,
                                     positions)
        write_receipt(s, unit, "inference", [path], {
            "arm": arm, "seed": seed, "part": part, "frames": len(source.frames), "statistics": statistics,
            "checkpoint_sha256": receipt(s, f"fit-{fit_name(arm, seed)}")["record"]["checkpoint_sha256"],
            "seconds": time.time() - started, "device": self.device})
        self.log(unit, "complete", seconds=round(time.time() - started, 1), maxima=statistics["total"])

    @torch.no_grad()
    def panel_maps(self, arm: str, seed: int, passes: int) -> None:
        """Finest logits on the fixed diagnostic panel, for the depth of the valley between two peaks."""
        s, unit = self.s, f"maps-{fit_name(arm, seed)}"
        if receipt(s, unit) is not None:
            return
        self.check(30.0, unit)
        part = self.part("primary")
        positions = pd.read_parquet(s.layout.manifest / "diagnostic.parquet")["frame"].to_numpy(np.int64)
        alphas, model, maps = part.frames["alpha_mrad"].to_numpy(np.float32), self.model(arm, seed, passes), []
        for a in range(0, len(positions), 32):
            rows = positions[a:a + 32]
            x = torch.from_numpy(np.array(part.windows[rows], np.float32))[:, None].to(self.device)
            out = model(x, torch.as_tensor(alphas[rows], device=self.device), None, supervised=1)[0]
            maps.append(out["heatmaps"][0][:, 0].float().cpu().numpy())
        path = s.layout.diagnostics / f"maps_{fit_name(arm, seed)}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, positions=positions, logits=np.concatenate(maps))
        write_receipt(s, unit, "inference", [path])

    @torch.no_grad()
    def latency(self, arm: str, seed: int, passes: int) -> None:
        """Milliseconds per frame with one frame at a time: network, decoder on one core, and raw frame to list."""
        s = self.s
        if receipt(s, "latency") is not None:
            return
        self.check(60.0, "latency")
        part, model, c = self.part("primary"), self.model(arm, seed, passes), s.v2["inputs"]
        at = np.linspace(0, len(part.frames) - 1, min(48, len(part.frames))).astype(int)
        alphas = part.frames["alpha_mrad"].to_numpy(np.float64)[at]
        # The window is inverted to the measured fractions, so that its own cost is part of the end-to-end time.
        raw = np.float32(c["log_offset"]) * np.expm1(np.array(part.windows[at], np.float32)
                                                     * np.log1p(np.float32(c["log_ceiling"] / c["log_offset"])))
        sigma, limit, rows = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"]), []
        for r in range(4):                                 # the first round warms up
            for k, alpha in enumerate(alphas):
                t0 = self.sync()
                window = log_window(raw[k:k + 1], c["log_offset"], c["log_ceiling"])
                x = torch.from_numpy(np.ascontiguousarray(window)).to(self.device)[:, None]
                angle = torch.tensor([alpha], dtype=torch.float32, device=self.device)
                t1 = self.sync()
                out = model(x, angle, None, supervised=1)[0]
                t2 = self.sync()
                maps = torch.cat([out["heatmaps"][0], out["flow"]], dim=1)[0].float().cpu().numpy()
                t3 = time.perf_counter()
                found = decode_frame(maps, alpha, sigma, limit)
                t4 = time.perf_counter()
                if r:
                    rows.append({"alpha_mrad": alpha, "network_ms": 1e3 * (t2 - t1), "decoder_ms": 1e3 * (t4 - t3),
                                 "end_to_end_ms": 1e3 * (t4 - t0), "maxima": len(found["score"])})
        path = s.layout.accounting / "latency.parquet"
        pd.DataFrame(rows).to_parquet(path)
        write_receipt(s, "latency", "inference", [path], {
            "batch_size": 1, "device": torch.cuda.get_device_name() if self.device.startswith("cuda") else "cpu",
            "fit": fit_name(arm, seed)})
        self.log("latency", "complete")


def run_gpu(s: Settings, device: str, grant: Mapping[str, Any], stages: Sequence[str]) -> int:
    """Run the job and translate its outcome into the exit code of the Slurm script.

    .. code-block:: python

        run_gpu(s, "cuda", grant, ["main"])       # 0 complete, 75 paused, 76 does not fit the balance
    """
    try:
        GpuJob(s, device, grant, stages).run()
    except Paused as pause:
        print(f"paused: {pause}. The launch command resumes from here within the remaining balance", flush=True)
        return PAUSED
    except Infeasible as blocked:
        print(f"not feasible: {blocked}", flush=True)
        return INFEASIBLE
    return 0


def attempts(folder: Path) -> list[dict[str, Any]]:
    """The recorded units of all GPU jobs in time order.

    .. code-block:: python

        attempts(s.layout.accounting)[-1]["unit"]
    """
    path = folder / "gpu_units.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


__all__ = ["INFEASIBLE", "PAUSED", "GpuJob", "Infeasible", "Paused", "attempts", "run_gpu"]
