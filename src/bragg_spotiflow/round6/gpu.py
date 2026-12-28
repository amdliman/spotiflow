"""The one GPU job: checks and timing, the frozen schedule, the fits, validation, the lock and one test pass per fit.

Finished units are skipped from their receipts, so the same command resumes. The job ends itself: at its deadline, on
the signal before the limit, if host memory runs out, or if the frozen schedule no longer fits the GPU balance. The
running fit is saved first (exit 75). Validation scoring runs on the CPU beside the fits.

.. code-block:: python

    GpuJob(s, "cuda", authorize_runner(...)).run()
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round3.diagnosis import fixed_frames
from bragg_spotiflow.round3.frames import load_manifest, split_frames
from bragg_spotiflow.round3.maxima import spotiflow_maxima
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.training import FitData, Panel, capture, loader
from bragg_spotiflow.round6 import plan as P
from bragg_spotiflow.round6.budget import observe
from bragg_spotiflow.round6.diagnostics import gradient_table
from bragg_spotiflow.round6.grids import Grids, coefficients
from bragg_spotiflow.round6.lock import verify_lock, write_lock
from bragg_spotiflow.round6.network import predict_grids
from bragg_spotiflow.round6.predict import checkpoint, dense_maps, load_model, write_proposals
from bragg_spotiflow.round6.prepare import check_reuse, prepared
from bragg_spotiflow.round6.reuse import adopt
from bragg_spotiflow.round6.scoring import proposals_path, result_folder
from bragg_spotiflow.round6.settings import Settings, archive_settings, fit_name, receipt, utc, write_receipt
from bragg_spotiflow.round6.training import GridArm, grid_data, run_fit
from bragg_spotiflow.train import configure_determinism, decode_pool, epoch_order

PAUSED, INFEASIBLE = 75, 76


class Paused(RuntimeError):
    """Stop cleanly; the same command resumes if the balance allows it."""


class Infeasible(RuntimeError):
    """No complete comparison fits the budget; nothing is shortened or removed."""


# ---------------------------------------------------------------------------------------------------------------------
# Host memory
# ---------------------------------------------------------------------------------------------------------------------


def cgroup_memory(root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc/self/cgroup")) -> dict[str, int | None]:
    """Memory of this job: ``limit``, ``current``, ``working`` (without file cache) and ``peak`` in bytes.

    Values are ``None`` where cgroup v2 does not give them. The smallest limit on the way to the root counts.

    .. code-block:: python

        cgroup_memory()["limit"]
    """
    out: dict[str, int | None] = dict.fromkeys(("limit", "current", "working", "peak"))
    try:
        line = next(x for x in proc.read_text().splitlines() if x.startswith("0::"))
    except (OSError, StopIteration):
        return out
    folder, best = root / line[3:].lstrip("/"), None
    while folder != root.parent:
        limit = folder / "memory.max"
        text = limit.read_text().strip() if limit.is_file() else "max"
        if text != "max" and (out["limit"] is None or int(text) < out["limit"]):
            out["limit"], best = int(text), folder
        folder = folder.parent
    if best is None:
        return out
    out["current"] = int((best / "memory.current").read_text())
    stat = dict(x.split() for x in (best / "memory.stat").read_text().splitlines())
    out["working"] = out["current"] - int(stat.get("file", 0)) + int(stat.get("shmem", 0))
    if (best / "memory.peak").is_file():
        out["peak"] = int((best / "memory.peak").read_text())
    return out


class Monitor:
    """Reports to the budget record every 20 s, samples memory and raises the alarm near the limit.

    .. code-block:: python

        with Monitor(s, grant) as m: m.alarm
    """

    def __init__(self, s: Settings, grant: Mapping[str, Any], seconds: float = 20.0) -> None:
        self.s, self.grant, self.seconds, self.alarm = s, grant, seconds, ""
        self.path = s.layout.logs / f"memory_{grant['job']}.csv"
        self.stop, self.thread = threading.Event(), threading.Thread(target=self._loop, daemon=True)

    def sample(self) -> None:
        memory = cgroup_memory()
        gpu = torch.cuda.max_memory_reserved() if torch.cuda.is_available() and torch.cuda.is_initialized() else 0
        with open(self.path, "a") as fh:
            fh.write(",".join(str(v) for v in (time.time(), *(memory[k] or "" for k in (
                "limit", "current", "working", "peak")), gpu)) + "\n")
        if self.grant.get("token"):
            observe(self.s.layout.budget, self.grant["token"], self.grant["job"], self.grant["start"],
                    host_peak_bytes=memory["peak"])
        limit = float(self.s.r6["resources"]["max_memory_fraction"])
        if memory["limit"] and memory["working"] > limit * memory["limit"]:
            self.alarm = f"host memory {memory['working'] / 1e9:.1f} of {memory['limit'] / 1e9:.1f} GB"

    def _loop(self) -> None:
        while not self.stop.wait(self.seconds):
            self.sample()

    def __enter__(self) -> Monitor:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()
        self.sample()


# ---------------------------------------------------------------------------------------------------------------------
# Validation scoring beside the GPU
# ---------------------------------------------------------------------------------------------------------------------


class Scorer:
    """Validation scoring of finished fits, one after another, each in a process of its own.

    .. code-block:: python

        q = Scorer(s); q.submit("MS4", 0); q.wait(); q.close()
    """

    def __init__(self, s: Settings) -> None:
        self.s, self.queue, self.running = s, [], None
        self.logs = s.layout.logs / "scoring"

    def submit(self, system: str, seed: int) -> None:
        name = f"events-{fit_name(system, seed)}-validation"
        if receipt(self.s, name) is None:
            self.queue.append((name, system, seed))
        self.poll()

    def poll(self) -> None:
        """Start the next one if none runs; a failed one ends the job at its next checkpoint."""
        if self.running is not None:
            name, process, handle = self.running
            if process.poll() is None:
                return
            handle.close()
            self.running = None
            if process.returncode:
                raise RuntimeError(f"{name} failed with code {process.returncode}; see {self.logs / name}.log")
        if self.queue:
            name, system, seed = self.queue.pop(0)
            self.logs.mkdir(parents=True, exist_ok=True)
            handle = open(self.logs / f"{name}.log", "a")
            environment = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                        "BRAGG_ROUND6_CONFIG": str(self.s.config_path)}
            command = [sys.executable, "-m", "bragg_spotiflow.round6", "score", "--system", system, "--seed", str(seed),
                       "--workers", str(self.s.r6["resources"]["background_workers"])]
            self.running = name, subprocess.Popen(command, env=environment, stdout=handle,
                                                  stderr=subprocess.STDOUT), handle

    def wait(self) -> None:
        while self.queue or self.running:
            self.poll()
            if Stop.flag:
                raise Paused("stop signal received")
            time.sleep(0.2)

    def close(self) -> None:
        """End the process this job started; the scoring repeats on resume."""
        if self.running is not None:
            self.running[1].terminate()
            self.running[1].wait()
            self.running[2].close()


# ---------------------------------------------------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------------------------------------------------


class GpuJob:
    """All GPU units of the round within one allocation.

    ``grant`` comes from :func:`~bragg_spotiflow.round6.budget.authorize_runner`: ``start``, ``deadline``, ``cap``,
    ``charged_before``, ``job`` and ``token``.

    .. code-block:: python

        GpuJob(s, "cuda", grant).run()
    """

    def __init__(self, s: Settings, device: str, grant: Mapping[str, Any]) -> None:
        self.s, self.device, self.grant = s, device, grant
        self.deadline, self.r = float(grant["deadline"]), s.r6["resources"]
        self.scorer, self.pool, self.monitor = Scorer(s), None, Monitor(s, grant)
        self.assets = Assets(s)
        self._data: FitData | None = None
        self._panel: Panel | None = None

    # ------------------------------------------------------------------------------------------------ time and logs

    def log(self, unit: str, state: str, **extra: Any) -> None:
        """One line per unit with its time, for the cost record."""
        row = {"utc": utc(), "time": time.time(), "unit": unit, "state": state, "job": self.grant["job"], **extra}
        self.s.layout.logs.mkdir(parents=True, exist_ok=True)
        with open(self.s.layout.logs / "units.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{row['utc']}] {unit}: {state} {extra if extra else ''}", flush=True)

    def balance_end(self) -> float:
        """The last second that the cumulative budget allows, whatever this job requested."""
        reserve = float(self.r["exit_reserve_seconds"])
        return self.grant["start"] + self.grant["cap"] - self.grant["charged_before"] - reserve

    def check(self, seconds: float, what: str) -> None:
        """Pause before a unit that would not finish in time."""
        self.scorer.poll()
        reason = "stop signal received" if Stop.flag else self.monitor.alarm
        if not reason and time.time() + seconds > self.deadline:
            reason = f"not enough job time left for {what}"
        if reason:
            raise Paused(reason)

    def work_left(self, fit: str = "", seconds: float = 0.0) -> float:
        """Seconds that the frozen schedule still needs; ``seconds`` replaces the forecast of the running ``fit``."""
        frozen = P.frozen_plan(self.s)
        rows = P.remaining(self.s, P.units(self.s, P.timing(self.s), frozen, frozen["archived"]))
        return seconds + sum(u["seconds"] for u in rows if u["receipt"] != f"fit-{fit}")

    def guard(self, fit: str, left: int, pace: float) -> str | None:
        """Reason to pause the running fit, asked every hundred updates."""
        self.scorer.poll()
        if Stop.flag:
            return "signal"
        if self.monitor.alarm:
            return self.monitor.alarm
        now = time.time()
        if now + self.work_left(fit, left * pace) > self.balance_end():
            return "the frozen schedule no longer fits the GPU balance"
        ask = int(self.r["pace_check_updates"])
        return "deadline" if now + min(left, ask) * pace + 20.0 > self.deadline else None

    # ------------------------------------------------------------------------------------------------------- driver

    def run(self) -> None:
        """Run every unfinished unit; raises :class:`Paused` or :class:`Infeasible` when it must stop early."""
        Stop.install()
        self.log("job", "start", limits=self.grant.get("limits"), deadline=self.deadline)
        try:
            with self.monitor, decode_pool(int(self.r["decode_workers"])) as pool:
                self.pool = pool
                self.experiment()
        finally:
            self.scorer.close()
            self.log("job", "end", memory_alarm=self.monitor.alarm, host=cgroup_memory())

    def experiment(self) -> None:
        """All units in order; every line is skipped if its receipt is valid."""
        s = self.s
        self.preflight()
        frozen = self.freeze()
        epochs = int(frozen["epochs"])
        for seed in frozen["archived"]:
            self.adopt(seed)
            self.validate("MS4", seed, epochs)
        for system, seed in P.fit_order(frozen, frozen["archived"]):
            self.fit(system, seed, epochs)
            self.validate(system, seed, epochs)
        fits = [(n, k) for k in frozen["seeds"] for n in P.SYSTEMS]
        self.latency(frozen["seeds"][0], epochs)
        self.panel_maps(fits, epochs)
        self.scorer.wait()
        self.lock(frozen, fits)
        for system, seed in fits:
            self.proposals(system, seed, "test", epochs)
        write_receipt(s, "gpu-complete", "inference", [s.layout.lock_path], {
            "lock": read_json(s.layout.lock_path)["content_sha256"], "fits": fits})
        self.log("gpu", "complete")

    # -------------------------------------------------------------------------------------------- checks and timing

    @property
    def data(self) -> FitData:
        if self._data is None:
            self._data = grid_data(self.s, self.assets)
        return self._data

    @property
    def panel(self) -> Panel:
        if self._panel is None:
            self._panel = Panel(self.s, self.data, self.device, self.pool)
        return self._panel

    def sync(self) -> float:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def preflight(self) -> None:
        """Receipts of the CPU preparation, disk space, reuse on this GPU, gradients at the initialization, timing."""
        s = self.s
        missing = prepared(s)
        if missing:
            raise RuntimeError(f"run `slurm/launch_round6.sh prepare` first; missing: {missing}")
        if s.layout.lock_path.is_file():
            verify_lock(s)
        configure_determinism(s.v2)
        free = shutil.disk_usage(s.layout.root).free
        if free < float(self.r["min_free_disk_gb"]) * 1e9:
            raise Infeasible(f"only {free / 1e9:.0f} GB free below {s.layout.root}")
        if receipt(s, "reuse_gpu") is None:
            self.log("reuse", "start")
            record = check_reuse(s, self.pool, self.device, "reuse_gpu")
            self.log("reuse", "complete", accepted={k: v["accepted"] for k, v in record["seeds"].items()})
        if receipt(s, "gradients-initial") is None:
            self.log("gradients", "start")
            self.gradients()
            self.log("gradients", "complete")
        if receipt(s, "timing") is None:
            self.log("timing", "start")
            cost = self.measure()
            write_json(s.layout.root / "timing.json", cost)
            write_receipt(s, "timing", "training", [s.layout.root / "timing.json"])
            self.log("timing", "complete", update_seconds=cost["update_seconds"])

    def gradients(self) -> None:
        """Gradients of all sixteen terms on the shared decoder at the common initialization, on fixed batches."""
        s = self.s
        size, count = int(s.v2["train"]["microbatch"]), int(s.r6["diagnostics"]["gradient_batches"])
        order = epoch_order(s.v2, 0, 0, len(self.data.train))[:size * count]
        batches = list(loader(s, self.data.train, order, self.device, workers=0))
        arm = GridArm(s, "MS16", 0, 1, self.device, self.path)
        weights = {k: coefficients(s.r6, k) for k in P.SYSTEMS}
        path = s.layout.diagnostics / "gradients_initial.csv"
        pd.DataFrame(gradient_table(arm, batches, weights)).assign(weights="initial", seed=0, epoch=0).to_csv(
            path, index=False)
        write_receipt(s, "gradients-initial", "prepare", [path])

    @property
    def path(self) -> str:
        return read_json(self.s.layout.diagnostics / "resizing.json")["path"]

    def measure(self) -> dict[str, Any]:
        """Seconds per update of both systems on the same batches, per epoch end and per inferred frame.

        The models are throwaway copies and the random state is restored, so nothing here reaches a fit.
        """
        s, data, state = self.s, self.data, _rng_state()
        eff, micro = int(s.v2["train"]["effective_batch"]), int(s.v2["train"]["microbatch"])
        steps, warm = int(self.r["timed_updates"]), 5
        steps = min(steps, len(data.train) // eff - warm)
        order = epoch_order(s.v2, 0, 0, len(data.train))[:eff * (steps + warm)]
        panel = self.panel
        out: dict[str, Any] = {"source": "measured in the GPU job", "timed_updates": steps, "utc": utc(),
                               "device": torch.cuda.get_device_name() if self.device.startswith("cuda") else "cpu",
                               "update_seconds": {}, "data_wait_seconds": {}, "epoch_seconds": {},
                               "peak_allocated_bytes": {}, "peak_reserved_bytes": {}, "repeated_step_identical": {}}
        scratch = s.layout.root / "timing.pt"
        for system in P.SYSTEMS:
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            first = []
            for updates in (1, warm + steps):
                arm = GridArm(s, system, 0, 10 * (steps + warm), self.device, self.path)
                batches = iter(loader(s, data.train, order[:eff * updates], self.device))
                waited = 0.0
                for k in range(updates):
                    if k == warm:
                        start, waited = self.sync(), 0.0
                    before = time.perf_counter()
                    chunk = [next(batches) for _ in range(eff // micro)]
                    waited += time.perf_counter() - before
                    logs = arm.step(chunk, k)
                    if k == 0:
                        first.append(logs["loss"])
            out["update_seconds"][system] = (self.sync() - start) / steps
            out["data_wait_seconds"][system] = waited / steps
            out["repeated_step_identical"][system] = first[0] == first[1]
            if self.device.startswith("cuda"):
                out["peak_allocated_bytes"][system] = int(torch.cuda.max_memory_allocated())
                out["peak_reserved_bytes"][system] = int(torch.cuda.max_memory_reserved())
            # What ends an epoch: panel losses, a resume file, a kept checkpoint and the captured maps.
            start = self.sync()
            panel.start(arm, {"epoch": 0})
            for _ in range(2):
                atomic_torch_save({"model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict()}, scratch)
                sha256_file(scratch)
            capture(s, arm, data.development, scratch.with_suffix(".npz"))
            # Four more resume files per epoch and the start of the loader are added at their measured price.
            out["epoch_seconds"][system] = 2.0 * (self.sync() - start)
            panel.finish()
        for extra in (scratch, scratch.with_suffix(".npz")):
            extra.unlink(missing_ok=True)
        inputs = self.assets.inputs("validation")
        alphas = self.assets.frames("validation")["alpha_mrad"].to_numpy(np.float64)
        n = min(512, len(alphas))
        proposals = s.layout.root / "timing.parquet"
        for count in (min(64, n), n):                      # the first pass starts the workers
            start = self.sync()
            write_proposals(s, arm.model, inputs, alphas, self.device, self.pool, proposals, np.arange(count))
            out["frame_seconds"] = (self.sync() - start) / count
        proposals.unlink()
        _set_rng_state(state)
        # An untrained network gives more maxima than a trained one, so the frame price is on the safe side.
        return out | {"setup_seconds": 0.0, "finish_seconds": P.prior_timing()["finish_seconds"]}

    def freeze(self) -> dict[str, Any]:
        """Choose and freeze the schedule, or check that the frozen one still fits the balance."""
        s, frozen = self.s, P.frozen_plan(self.s)
        now = time.time()
        if frozen is None:
            checked = read_json(s.layout.root / "reuse_gpu.json")["seeds"]
            accepted = [int(k) for k, v in checked.items() if v["accepted"]]
            cost = read_json(s.layout.root / "timing.json")
            reserve = float(self.r["exit_reserve_seconds"])
            choice = P.choose(s, cost, accepted, min(self.deadline, self.balance_end()) + reserve - now)
            write_json(s.layout.root / "forecast.json", choice | {"accepted_archives": accepted, "timing": cost})
            if choice["plan"] is None:
                raise Infeasible("no schedule fits the remaining GPU time; the diagnostics and the forecast are saved "
                                 f"and no fit was started: {choice['options']}")
            frozen = P.freeze_plan(s, choice, accepted, cost, self.path)
            write_receipt(s, "plan", "training", [s.layout.plan_path, s.layout.root / "forecast.json"])
            self.log("plan", "frozen", seeds=frozen["seeds"], epochs=frozen["epochs"], archived=frozen["archived"])
        elif now + self.work_left() > self.balance_end():
            raise Infeasible(f"the frozen schedule still needs {self.work_left() / 3600:.2f} GPU-h, more than the "
                             "balance; the comparison stays incomplete")
        return frozen

    # ------------------------------------------------------------------------------------------------ fits and maps

    def adopt(self, seed: int) -> None:
        """Register an accepted archived fit as MS4."""
        s, unit = self.s, f"fit-{fit_name('MS4', seed)}"
        if receipt(s, unit) is not None:
            return
        path = adopt(s, archive_settings(s), seed, read_json(s.layout.root / "reuse_gpu.json")["seeds"][str(seed)])
        done = read_json(path.parent.parent / "done.json")
        write_receipt(s, unit, "training", [path, path.with_suffix(".json"), path.parent.parent / "history.csv"], {
            "system": "MS4", "seed": seed, "epoch": done["epochs"], "updates": done["update"],
            "train_seconds": done["train_seconds"], "archived": done["archived"]})
        self.log(unit, "adopted from Round 5")

    def fit(self, system: str, seed: int, epochs: int) -> None:
        """Train one fit to the end of the frozen schedule."""
        s, name = self.s, fit_name(system, seed)
        if receipt(s, f"fit-{name}") is not None:
            return
        self.check(60.0, f"training {name}")
        self.log(f"fit-{name}", "start")
        started = time.time()
        record = run_fit(s, system, seed, epochs, self.data, self.device, panel=self.panel, path=self.path,
                         guard=lambda left, pace: self.guard(name, left, pace))
        if record["status"] != "complete":
            self.log(f"fit-{name}", "paused", reason=record["reason"], update=record["update"])
            raise Paused(f"{name} paused at update {record['update']}: {record['reason']}")
        path = checkpoint(s, system, seed, epochs)
        write_receipt(s, f"fit-{name}", "training", [path, path.with_suffix(".json"),
                                                     s.layout.fits / name / "history.csv"], {
            "system": system, "seed": seed, "epoch": epochs, "updates": record["update"],
            "train_seconds": record["train_seconds"], "archived": None})
        self.log(f"fit-{name}", "complete", train_seconds=round(record["train_seconds"]),
                 seconds=round(time.time() - started))

    def proposals(self, system: str, seed: int, split: str, epochs: int) -> None:
        """One label-free pass of a final checkpoint over a split; test needs the lock and records it."""
        s, unit = self.s, f"proposals-{fit_name(system, seed)}-{split}"
        lock = verify_lock(s)["content_sha256"] if split == "test" else None
        done = receipt(s, unit)
        if done is not None and done["record"]["lock"] == lock:
            return
        n = P.frame_counts(s)[split]
        self.check(n * P.timing(s)["frame_seconds"], unit)
        self.log(unit, "start")
        started = time.time()
        frames = split_frames(load_manifest(s), split)
        source, path = checkpoint(s, system, seed, epochs), proposals_path(s, system, seed, split)
        counts = write_proposals(s, load_model(source, s, seed, self.device), self.assets.inputs(split),
                                 frames["alpha_mrad"].to_numpy(np.float64), self.device, self.pool, path)
        write_receipt(s, unit, "inference", [path], {
            "system": system, "seed": seed, "split": split, "epoch": epochs, "lock": lock, "candidates": counts,
            "checkpoint_sha256": sha256_file(source), "seconds": time.time() - started})
        self.log(unit, "complete", seconds=round(time.time() - started, 1))

    def validate(self, system: str, seed: int, epochs: int) -> None:
        """Validation proposals, then their scoring in the background."""
        self.proposals(system, seed, "validation", epochs)
        self.scorer.submit(system, seed)

    def latency(self, seed: int, epochs: int) -> None:
        """Milliseconds per frame of the deployed path (one output, no auxiliary computation) and of all outputs."""
        s, cfg = self.s, self.s.r6["latency"]
        if receipt(s, "latency") is not None:
            return
        self.check(90.0, "latency")
        frames = self.assets.frames("validation")
        at = np.linspace(0, len(frames) - 1, min(int(cfg["frames"]), len(frames))).astype(int)
        x = torch.from_numpy(np.array(self.assets.inputs("validation")[at], np.float32))[:, None].to(self.device)
        alphas = frames["alpha_mrad"].to_numpy(np.float64)[at]
        angle = torch.as_tensor(alphas.astype(np.float32), device=self.device)
        grids, sigma = Grids.build(s.r6["grids"], self.device), float(s.v2["loss"]["sigma_px"])
        rows = []
        for system in P.SYSTEMS:
            model = load_model(checkpoint(s, system, seed, epochs), s, seed, self.device)
            sides = [k for k in coefficients(s.r6, system) if k not in s.r6["grids"]["native"]]
            for part in ("deployed network", "decoder on one CPU core", "all trained outputs"):
                times = []
                for r in range(int(cfg["warmup_rounds"]) + int(cfg["rounds"])):
                    for k in range(len(at)):
                        with torch.no_grad():
                            if part == "all trained outputs":
                                start = self.sync()
                                predict_grids(model, x[k:k + 1], angle[k:k + 1], grids, sides)
                                seconds = self.sync() - start
                            else:
                                start = self.sync()
                                out = model(x[k:k + 1], angle[k:k + 1], None, supervised=1)[0]
                                seconds = self.sync() - start
                        if part.startswith("decoder"):
                            z, flow = out["heatmaps"][0][0, 0].cpu().numpy(), out["flow"][0].cpu().numpy()
                            start = time.perf_counter()
                            spotiflow_maxima(z, flow, np.zeros_like(z), geometric_mask(float(alphas[k])), (2.0,), sigma,
                                             float(s.v2["decode"]["max_offset_px"]))
                            seconds = time.perf_counter() - start
                        if r >= int(cfg["warmup_rounds"]):
                            times.append(1e3 * seconds)
                rows.append({"system": system, "seed": seed, "part": part, "frames": len(at), "samples": len(times),
                             "median_ms_per_frame": float(np.median(times)),
                             "p95_ms_per_frame": float(np.percentile(times, 95)), "batch_size": 1,
                             "device": torch.cuda.get_device_name() if self.device.startswith("cuda") else "cpu"})
        path = s.layout.diagnostics / "latency.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        write_receipt(s, "latency", "inference", [path])
        self.log("latency", "complete")

    def panel_maps(self, fits: list[tuple[str, int]], epochs: int) -> None:
        """All trained outputs on the fixed validation frames of the heatmap comparison (CPU analysis later)."""
        s = self.s
        positions = heatmap_positions(s, self.assets)
        alphas = self.assets.frames("validation")["alpha_mrad"].to_numpy(np.float64)[positions]
        x = np.array(self.assets.inputs("validation")[positions], np.float32)
        grids = Grids.build(s.r6["grids"], self.device)
        for system, seed in fits:
            unit = f"maps-{fit_name(system, seed)}"
            if receipt(s, unit) is not None:
                continue
            self.check(30.0, unit)
            sides = [k for k in coefficients(s.r6, system) if k not in s.r6["grids"]["native"]]
            model = load_model(checkpoint(s, system, seed, epochs), s, seed, self.device)
            path = s.layout.diagnostics / f"{unit}.npz"
            np.savez(path, positions=positions, **dense_maps(model, x, alphas, grids, sides, self.device))
            write_receipt(s, unit, "inference", [path])
        self.log("panel maps", "complete")

    # --------------------------------------------------------------------------------------------------------- lock

    def lock(self, frozen: Mapping[str, Any], fits: list[tuple[str, int]]) -> None:
        """Freeze checkpoints, cutoffs, the common recall and the decision rules before test is opened."""
        s = self.s
        if s.layout.lock_path.is_file():
            verify_lock(s)
        else:
            lock_validation(s, frozen, fits)
            self.log("lock", "frozen")
        if receipt(s, "lock") is None:
            write_receipt(s, "lock", "evaluation", [s.layout.lock_path])


def heatmap_positions(s: Settings, assets: Assets) -> np.ndarray:
    """Fixed validation frames of the heatmap comparison, by ID hash.

    .. code-block:: python

        len(heatmap_positions(s, assets))      # 48
    """
    return fixed_frames(assets.labels("validation"), int(s.r6["diagnostics"]["heatmap_frames_per_angle"]),
                        "round6-heatmaps")


def lock_validation(s: Settings, frozen: Mapping[str, Any], fits: list[tuple[str, int]]) -> dict[str, Any]:
    """Write the lock from the validation results of every fit of the frozen schedule.

    The common recall is the mean validation recall of the MS4 fits at 50 counted FP per frame.

    Raises
    ------
    RuntimeError
        If a fit has no valid validation result.

    .. code-block:: python

        lock_validation(s, frozen_plan(s), fits)["content"]["common_recall"]
    """
    main = f"{s.r5['evaluation']['budget']:g}"
    points, files = {}, {}
    for system, seed in fits:
        name = fit_name(system, seed)
        if receipt(s, f"events-{name}-validation", hashes=True) is None:
            raise RuntimeError(f"{name} has no valid validation result")
        points[name] = read_json(result_folder(s, system, seed, "validation") / "points.json")
        files[name] = checkpoint(s, system, seed, int(frozen["epochs"]))
    recall = [points[fit_name("MS4", k)]["scopes"]["all"]["budget"][main]["all"] for k in frozen["seeds"]]
    files |= {"plan": s.layout.plan_path, "kernels": s.layout.measure / "kernels.npz",
              "protocol": s.layout.protocol_path}
    record = write_lock(s, {
        "fits": [list(f) for f in fits], "seeds": list(frozen["seeds"]), "epochs": int(frozen["epochs"]),
        "full_schedule": bool(frozen["full_schedule"]), "archived_ms4_seeds": list(frozen["archived"]), "files": files,
        "comparison": {"first": "MS16", "second": "MS4", "endpoint": f"pair_primary at {main} counted FP per frame"},
        "cutoffs": {n: {k: v["threshold"] for k, v in p["cutoffs"].items()} for n, p in points.items()},
        "common_recall": float(np.mean(recall)), "common_recall_seeds": recall,
        "evaluation": s.r5["evaluation"], "rules": s.r6["rules"],
        "examples": {k: s.r6["examples"][k] for k in ("text", "per_angle", "historical_case")},
        "timing_rule": read_json(s.layout.plan_path)["choice"]["rule"]})
    return record


__all__ = ["GpuJob", "Infeasible", "Monitor", "Paused", "Scorer", "cgroup_memory", "heatmap_positions",
           "lock_validation"]
