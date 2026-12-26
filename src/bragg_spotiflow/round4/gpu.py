"""The GPU job: every GPU step of the experiment in dependency order, resumable after any interruption.

Order: preflight (environment, data, protocol, determinism, timing and the forecast gate) and the M0 reuse check;
the screen (M1-M5 to the screen epoch with one seed, controls, the parent P, the teacher cache, M6 and M7, the
challenger C); the confirmation (C to the confirmation epoch with both seeds; M0 is E4's checkpoints of that epoch);
the final lock and one test inference pass per checkpoint of M0 and C. CPU scoring runs beside the next fit.

Finished units are skipped from their receipts, so the same command resumes. A signal or the job deadline saves the
running fit and exits with code 75.

.. code-block:: python

    GpuJob(s, "cuda", job_start, job_end).run()
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.prepare import environment_report
from bragg_spotiflow.round2.ledger import ledger_event
from bragg_spotiflow.round2.training import Stop, atomic_parquet
from bragg_spotiflow.round3.frames import load_manifest, split_frames
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.accounting import ceiling_hours, forecast
from bragg_spotiflow.round4.assets import Assets
from bragg_spotiflow.round4.consistency import build_teacher
from bragg_spotiflow.round4.controls import conditions_of, run_controls
from bragg_spotiflow.round4.coverage import CLASSES, confusion
from bragg_spotiflow.round4.data import triplet_positions
from bragg_spotiflow.round4.latency import measure
from bragg_spotiflow.round4.lock import freeze_protocol, frozen, verify_lock, write_lock
from bragg_spotiflow.round4.m0 import archived_maxima, compare_maxima, compare_outcomes, e4_checkpoint, verify_e4
from bragg_spotiflow.round4.models import build_detector, build_readout, parameter_table
from bragg_spotiflow.round4.predict import predict_table, probe_vectors
from bragg_spotiflow.round4.runs import (
    checkpoint_path,
    confirmed_arms,
    load_detector,
    load_state,
    maxima_path,
    score_path,
    spec_of,
)
from bragg_spotiflow.round4.selection import select
from bragg_spotiflow.round4.settings import (
    Settings,
    arm_spec,
    code_digest,
    epoch_of,
    fit_name,
    receipt,
    unit_name,
    utc,
    write_receipt,
)
from bragg_spotiflow.round4.smoke import gpu_gate
from bragg_spotiflow.round4.steps import validation_values
from bragg_spotiflow.round4.training import Arm, capture, loader, panel_point, run_fit
from bragg_spotiflow.train import configure_determinism, decode_pool, epoch_order

PAUSED, INFEASIBLE = 75, 76
TIMED_ARCHITECTURES = ("M0", "M3", "M4", "M5")


class Paused(RuntimeError):
    """Stop cleanly; the same command resumes."""


class Infeasible(RuntimeError):
    """A limit would be exceeded; no fit starts and nothing is silently removed."""


class Background:
    """CPU work in separate processes, one at a time, beside the GPU.

    .. code-block:: python

        bg = Background(s); bg.submit(["score", "--arm", "M1", "--seed", "0"]); bg.wait()
    """

    def __init__(self, s: Settings) -> None:
        self.s, self.queue, self.running = s, [], None
        self.logs = s.layout.logs / "background"

    def submit(self, arguments: list[str]) -> None:
        self.queue.append(arguments)
        self.poll()

    def poll(self) -> None:
        if self.running is not None:
            process, name, handle = self.running
            if process.poll() is None:
                return
            handle.close()
            self.running = None
            if process.returncode:
                raise RuntimeError(f"background step {name} failed with code {process.returncode}; see {self.logs}")
        if self.queue:
            arguments = self.queue.pop(0)
            name = "-".join(a for a in arguments if not a.startswith("--"))
            self.logs.mkdir(parents=True, exist_ok=True)
            handle = open(self.logs / f"{name}.log", "a")
            env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "BRAGG_ROUND4_CONFIG": str(self.s.config_path),
                                "OMP_NUM_THREADS": "2"}
            command = [sys.executable, "-m", "bragg_spotiflow.round4", *arguments]
            self.running = (subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT), name, handle)

    def wait(self) -> None:
        while self.running is not None or self.queue:
            self.poll()
            time.sleep(1.0)


class GpuJob:
    """All GPU units of the run within one allocation.

    .. code-block:: python

        GpuJob(s, "cuda", time.time(), time.time() + 36 * 3600).run()
    """

    def __init__(self, s: Settings, device: str, job_start: float, job_end: float, workers: int | None = None) -> None:
        r = s.r4["resources"]
        self.s, self.device = s, device
        self.job_start, self.job_end = float(job_start), float(job_end)
        self.deadline = self.job_end - 60.0 * float(r["reserve_minutes"])
        self.workers = int(workers or r["score_workers"])
        self.assets = Assets(s)
        self.background = Background(s)
        self.pool = None
        self.events: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------------------------------------------------

    def log(self, unit: str, state: str, **extra: Any) -> None:
        """One line per unit with its time, for the idle-time record."""
        row = {"utc": utc(), "time": time.time(), "unit": unit, "state": state,
               "job": os.environ.get("SLURM_JOB_ID"), **extra}
        self.s.layout.logs.mkdir(parents=True, exist_ok=True)
        with open(self.s.layout.logs / "units.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{row['utc']}] {unit}: {state} {extra if extra else ''}", flush=True)

    def checkpoint_time(self, seconds: float, what: str) -> None:
        if Stop.flag:
            raise Paused("stop signal received")
        if time.time() + seconds > self.deadline:
            raise Paused(f"not enough job time left for {what}")

    def run(self) -> None:
        """Run every unfinished unit; raises :class:`Paused` when the job should end and resume later."""
        run = f"gpu:{os.environ.get('SLURM_JOB_ID', f'local-{os.getpid()}')}:{int(self.job_start)}"
        ledger_event(self.s, run, "start", self.job_start, host=socket.gethostname())
        stop = threading.Event()

        def heartbeat() -> None:
            while not stop.wait(60):
                ledger_event(self.s, run, "heartbeat")

        threading.Thread(target=heartbeat, daemon=True).start()
        Stop.install()
        try:
            with decode_pool(self.workers) as pool:
                self.pool = pool
                self.experiment()
        finally:
            stop.set()
            ledger_event(self.s, run, "end")

    def experiment(self) -> None:
        s = self.s
        seed = int(s.r4["screen"]["seed"])
        self.preflight()
        for split in ("train", "validation"):
            self.background.submit(["coverage", "--split", split])
        self.m0()

        # Screen: every arm to the screen epoch with one seed; M6 and M7 need the parent first.
        arms = [*s.r4["arms"], *s.r4["stage2"]]
        self.run_arm("M0", seed, "screen")
        for arm in [a for a in arms if a != "M0" and a not in s.r4["stage2"]]:
            self.run_arm(arm, seed, "screen")
        self.controls(["M2", "M3", "M5"])
        parent = self.choose_parent()
        added = [a for a in arms if a in s.r4["stage2"]]
        if any(spec_of(s, a)["consistency"] for a in added):
            self.teacher(seed, parent)
        for arm in added:
            self.run_arm(arm, seed, "screen")
        challenger = self.choose_challenger()

        # Confirmation: only M0 and the challenger, with both seeds. The screen seed continues where it stopped.
        if spec_of(s, challenger)["consistency"]:
            for other in [k for k in s.r4["seeds"] if k != seed]:
                self.run_arm(parent, other, "screen")          # the teacher of the other seed, made the same way
                self.teacher(other, parent)
        for name in confirmed_arms(s):
            for k in s.r4["seeds"]:
                self.run_arm(name, k, "validation")
        self.background.wait()
        self.latency("final", confirmed_arms(s), "validation")
        self.lock()
        self.test_pass()
        self.log("gpu", "complete")

    # -----------------------------------------------------------------------------------------------------------------
    # Preflight
    # -----------------------------------------------------------------------------------------------------------------

    def preflight(self) -> None:
        """Environment, storage, data and protocol checks; on the first job also determinism, timing and forecast."""
        s = self.s
        self.log("preflight", "start")
        configure_determinism(s.v2)
        environment = environment_report(s.v2)
        free = shutil.disk_usage(s.layout.root.parent).free
        if free < 50e9:
            raise Infeasible(f"only {free / 1e9:.0f} GB free below {s.layout.root.parent}; 50 GB are needed")
        data = self.assets.verify()
        planned = s.r4["schedule"].get("updates_per_epoch")
        computed = len(self.assets.train.frames) // int(s.v2["train"]["effective_batch"])
        if planned and planned != computed:
            raise Infeasible(f"the manifest gives {computed} updates per epoch, the protocol says {planned}")
        protocol = {"inputs": data["inputs"], "environment": environment, "split": data["split"],
                    "probe_audit": data["probe_audit"],
                    "streams": {"shared": s.v2["experiment_id"], "added_modules": s.r4["experiment_id"]},
                    "seeds": s.r4["seeds"], "schedule": s.r4["schedule"], "screen": s.r4["screen"],
                    "selection": s.r4["selection"],
                    "decision": s.r4["decision"], "evaluation": s.r4["evaluation"], "deviations": DEVIATIONS}
        freeze_protocol(s, protocol)
        write_json(s.layout.root / "data_checks.json", data)
        # Hardware paths are exercised on development frames before anything is spent on the full fits.
        try:
            gate = gpu_gate(s, self.device)
        except RuntimeError as err:
            raise Infeasible(str(err)) from err
        if gate is not None:
            self.log("gpu-smoke", "passed", seconds=round(gate["seconds"]))
        if receipt(s, "preflight") is None:
            timing = self.hardware_checks()
            plan = forecast(s, timing, len(self.assets.train.frames))
            write_json(s.layout.root / "preflight.json", {"timing": timing, "forecast": plan, "utc": utc(),
                                                          "gpu": torch.cuda.get_device_name()
                                                          if self.device.startswith("cuda") else self.device})
            write_receipt(s, "preflight", "training", [s.layout.root / "preflight.json"])
        report = read_json(s.layout.root / "preflight.json")
        slow = {a: r for a, r in report["timing"]["ratio_to_M0"].items()
                if r > float(s.r4["resources"]["max_step_ratio"])}
        if slow:
            raise Infeasible(f"per-step time above twice E4's: {slow}; see preflight.json before changing anything")
        ceiling = ceiling_hours(s)
        if report["forecast"]["expected_gpu_hours"] > ceiling:
            raise Infeasible(f"forecast {report['forecast']['expected_gpu_hours']:.1f} GPU-h exceeds the ceiling of "
                             f"{ceiling} GPU-h")
        self.log("preflight", "complete", worst_gpu_hours=report["forecast"]["worst_gpu_hours"])

    def hardware_checks(self) -> dict[str, Any]:
        """Determinism of one step, seconds per update of each architecture, panel time and peak memory."""
        s, a = self.s, self.assets
        steps = int(s.r4["resources"].get("timed_updates", 30))
        warmup = max(2, steps // 6)
        eff, micro = int(s.v2["train"]["effective_batch"]), int(s.v2["train"]["microbatch"])
        per_epoch = len(a.train.frames) // eff
        order = epoch_order(s.v2, 0, 0, len(a.train.frames))[: eff * (warmup + steps)]
        out: dict[str, Any] = {"seconds_per_update": {}, "peak_bytes": {}, "panel_seconds": {}}
        first: dict[str, float] = {}
        for name in TIMED_ARCHITECTURES:
            spec = arm_spec(s, name)
            data = a.fit_data(spec, 0, self.pool)
            arm = Arm(s, spec, 0, per_epoch * int(s.r4["schedule"]["epochs"]), self.device, data.probes)
            if self.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            batches = iter(loader(s, data.train, order, self.device))
            start = None
            for k in range(min(warmup + steps, len(order) // eff)):
                if k == warmup:
                    self._sync()
                    start, counted = time.time(), 0
                logs = arm.step([next(batches) for _ in range(eff // micro)], k)
                if k == 0:
                    first[name] = logs["loss"]
                if start is not None:
                    counted += 1
            self._sync()
            out["seconds_per_update"][name] = (time.time() - start) / max(1, counted)
            if self.device.startswith("cuda"):
                out["peak_bytes"][name] = int(torch.cuda.max_memory_allocated())
            t0 = time.time()
            panel_point(s, arm, data, self.pool)
            out["panel_seconds"][name] = time.time() - t0
            if name == "M3":
                # A repeated first step from the same state must reproduce the loss.
                again = Arm(s, spec, 0, per_epoch * int(s.r4["schedule"]["epochs"]), self.device, data.probes)
                batch = next(iter(loader(s, data.train, order[:eff], self.device, workers=0)))
                out["determinism"] = {"first_loss": first[name], "repeated_loss": again.step([batch], 0)["loss"]}
                out["determinism"]["exact"] = out["determinism"]["first_loss"] == out["determinism"]["repeated_loss"]
            del arm
        base = out["seconds_per_update"]["M0"]
        out["ratio_to_M0"] = {k: v / base for k, v in out["seconds_per_update"].items()}
        return out

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    # -----------------------------------------------------------------------------------------------------------------
    # M0
    # -----------------------------------------------------------------------------------------------------------------

    def m0(self) -> None:
        """Accept E4 as M0 (static provenance and a full validation replay) and record its curves up to the stop."""
        s, a = self.s, self.assets
        if not s.layout.m0_path.is_file():
            self.log("m0", "verify")
            n_train, scale = len(a.train.frames), a.scale()
            checks = [verify_e4(s, seed, n_train, scale) for seed in s.r4["seeds"]]
            parity = []
            if all(c["passed"] for c in checks):
                parity = [self.replay_e4(seed) for seed in s.r4["seeds"]]
            record = {"reuse": bool(parity) and all(p["passed"] for p in parity), "checks": checks, "parity": parity,
                      "exact": bool(parity) and all(p["maxima"]["exact"] for p in parity)}
            if not record["reuse"]:
                write_json(s.layout.root / "m0_failure.json", record)
                raise Infeasible("E4 could not be verified as M0 (see m0_failure.json). A fresh M0 is not part of the "
                                 "GPU budget, so no fit was started")
            frozen(s.layout.m0_path, record)
            self.log("m0", "E4 accepted")
        for seed in s.r4["seeds"]:
            self.m0_history(seed)

    def parity_path(self, seed: int) -> Path:
        """Replayed validation maxima of the final E4 checkpoint (a parity check, not M0's maxima)."""
        return self.s.layout.root / "parity" / f"E4-s{seed}_validation.parquet"

    def replay_e4(self, seed: int) -> dict[str, Any]:
        """Recompute the validation maxima of an E4 checkpoint and compare them and their outcomes."""
        s, a = self.s, self.assets
        model, head = build_detector(s, arm_spec(s, "M0"), seed), build_readout(s, seed)
        load_state(model, head, e4_checkpoint(s, seed))
        model.to(self.device)
        head.to(self.device)
        maxima = self.predict(model, head, "validation")
        atomic_parquet(maxima, self.parity_path(seed))
        old = pd.read_parquet(archived_maxima(s, seed, "validation"))
        ctx = SC.build_context(s, "validation", None, a.validation.labels)
        budget = float(s.r4["evaluation"]["budget"])
        outcomes = []
        for table in (old, maxima):
            ev = SC.match_events(s, ctx, table, pool=self.pool)
            ranking = SC.ranking(ctx, ev)
            outcomes.append({"weak50": ranking.point(budget)["y"],
                             "ap": float(ranking.ap(np.ones((1, ctx.n_families)))[0])})
        result = {"seed": seed, "maxima": compare_maxima(old, maxima, s.r4["parity"]),
                  "outcomes": compare_outcomes(*outcomes, float(s.r4["parity"]["outcome_tolerance"]))}
        result["passed"] = result["maxima"]["passed"] and result["outcomes"]["passed"]
        return result

    def m0_history(self, seed: int) -> None:
        """Panel curves and development captures of the E4 epoch checkpoints (no retraining)."""
        s = self.s
        if receipt(s, f"history-M0-s{seed}") is not None:
            return
        self.background.poll()
        spec = arm_spec(s, "M0")
        data = self.assets.fit_data(spec, seed, self.pool)
        fit = s.layout.round3 / "fits" / f"{s.r4['round3']['reuse_arm']}-s{seed}"
        old = pd.read_csv(fit / "history.csv").set_index("epoch")
        folder = s.layout.fits / fit_name("M0", seed)
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        arm = Arm(s, spec, seed, 1, self.device, data.probes)
        stop_epoch = epoch_of(s, "validation")
        for epoch in range(1, stop_epoch + 1):
            path = fit / "epochs" / f"e{epoch:03d}.pt"
            if not path.is_file():
                continue
            load_state(arm.model, arm.head, path)
            train = {f"train_{k}": float(old.loc[epoch, f"train_{v}"]) for k, v in (
                ("detector", "base"), ("heatmap", "heatmap"), ("flow", "flow"), ("strength", "strength"))}
            rows.append({"epoch": epoch, "update": int(old.loc[epoch, "update"]), **train,
                         **panel_point(s, arm, data, self.pool)})
            if epoch in s.r4["schedule"]["capture_epochs"] or epoch == stop_epoch:
                capture(s, arm, data.development, folder / "captures" / f"e{epoch:03d}.npz")
        pd.DataFrame(rows).to_csv(folder / "history.csv", index=False)
        write_receipt(s, f"history-M0-s{seed}", "training", [folder / "history.csv"], {"epochs": len(rows)})

    # -----------------------------------------------------------------------------------------------------------------
    # Fits and validation
    # -----------------------------------------------------------------------------------------------------------------

    def run_arm(self, name: str, seed: int, split: str) -> None:
        """Fit (M0 has none), validation maxima and background scoring of one arm and seed at the split's epoch."""
        if name != "M0":
            self.fit(name, seed, split)
        self.validate(name, seed, split)
        if receipt(self.s, unit_name("score", name, seed, split)) is None:
            self.background.submit(["score", "--arm", name, "--seed", str(seed), "--split", split])
        self.background.poll()

    def fit(self, name: str, seed: int, split: str) -> None:
        s, unit, epoch = self.s, unit_name("fit", name, seed, split), epoch_of(self.s, split)
        if receipt(s, unit) is not None:
            return
        self.checkpoint_time(120.0, f"training {name}-s{seed}")
        spec = spec_of(s, name)
        if spec["coverage"]:
            self.background.wait()
        data = self.assets.fit_data(spec, seed, self.pool)
        self.log(unit, "start")
        record = run_fit(s, name, spec, seed, data, self.device, stop_epoch=epoch, deadline=self.deadline,
                         pool=self.pool)
        if record["status"] != "complete":
            raise Paused(f"{name}-s{seed} paused ({record['reason']}) at update {record['update']}")
        path = checkpoint_path(s, name, seed, epoch)
        write_receipt(s, unit, "training", [path, path.with_suffix(".json")],
                      {"arm": name, "seed": seed, "epoch": epoch, "seconds_per_update": record["seconds_per_update"]})
        self.log(unit, "complete", seconds_per_update=record["seconds_per_update"])

    def predict(self, model: torch.nn.Module, head: torch.nn.Module, split: str, capture_fn: Any = None,
                min_score: float | None = None) -> pd.DataFrame:
        part = getattr(self.assets, split)
        return predict_table(self.s, model, head, part.inputs, part.frames["alpha_mrad"].to_numpy(np.float64),
                             part.bank.index, part.bank.normalized(), self.device, self.pool, None,
                             capture=capture_fn, min_score=min_score)

    def validate(self, name: str, seed: int, split: str) -> None:
        """Raw validation maxima of one checkpoint, with gate and coverage statistics where the arm has them."""
        s, a, unit, epoch = self.s, self.assets, unit_name("validate", name, seed, split), epoch_of(self.s, split)
        if receipt(s, unit) is not None:
            return
        self.log(unit, "start")
        model, head = load_detector(s, name, seed, self.device, epoch)
        frames = np.arange(len(a.validation.frames))
        need_coverage = model.coverage_head is not None or (model.compact and model.experts.gate is not None)
        if need_coverage:
            self.background.wait()
        classes = a.coverage("validation", self.pool)[0] if need_coverage else None
        stats = AuxiliaryStats(model, classes, frames)
        maxima = self.predict(model, head, "validation", stats if need_coverage or model.compact else None)
        path = maxima_path(s, name, seed, split)
        atomic_parquet(maxima, path)
        outputs = [path]
        record: dict[str, Any] = {"arm": name, "seed": seed, "epoch": epoch, "frames": len(frames), "scale": a.scale(),
                                  "checkpoint_sha256": sha256_file(checkpoint_path(s, name, seed, epoch))}
        folder = s.layout.evaluation / split / fit_name(name, seed)
        folder.mkdir(parents=True, exist_ok=True)
        if stats.gates:
            table = stats.gate_table(a.validation.frames["alpha_mrad"].to_numpy())
            table.to_parquet(folder / "gates.parquet", index=False)
            outputs.append(folder / "gates.parquet")
        if stats.confusion is not None:
            record["coverage_confusion"] = stats.confusion.cpu().tolist()
        if stats.by_class is not None:
            record["gate_by_coverage"] = stats.gate_by_coverage()
        write_receipt(s, unit, "training", outputs, record)
        self.log(unit, "complete")

    # -----------------------------------------------------------------------------------------------------------------
    # Controls, latency, parent, teacher, challenger
    # -----------------------------------------------------------------------------------------------------------------

    def cutoff(self, name: str, seed: int, split: str) -> float:
        record = read_json(score_path(self.s, name, seed, split) / "summary.json")
        return float(record["cutoffs"][f"{self.s.r4['evaluation']['budget']:g}"]["threshold"])

    def controls(self, arms: Sequence[str]) -> None:
        """Input interventions on the screened arms that are conditioned on the microscope (validation panel)."""
        s, seed = self.s, int(self.s.r4["screen"]["seed"])
        todo = [arm for arm in arms if conditions_of(arm) and receipt(s, f"controls-{arm}-s{seed}") is None]
        if not todo:
            return
        self.background.wait()
        panel, ctx = self.assets.control_panel()
        for arm in todo:
            self.checkpoint_time(120.0, "controls")
            model, head = load_detector(s, arm, seed, self.device, epoch_of(s, "screen"))
            table = run_controls(s, arm, model, head, panel, ctx, self.cutoff(arm, seed, "screen"), self.device,
                                 self.pool)
            path = s.layout.evaluation / "controls" / f"{fit_name(arm, seed)}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.assign(seed=seed).to_csv(path, index=False)
            write_receipt(s, f"controls-{arm}-s{seed}", "evaluation", [path])
            self.log(f"controls-{arm}-s{seed}", "complete")

    def latency(self, key: str, arms: Sequence[str], split: str) -> dict[str, dict[str, Any]]:
        """Time the deployed path of the arms (screen-seed weights) in one session; returns rows by arm."""
        s = self.s
        path = s.layout.evaluation / "latency" / f"{key}.json"
        if receipt(s, f"latency-{key}") is None:
            frames = self.assets.latency_frames()
            models, parameters = {}, {}
            for arm in arms:
                model, head = load_detector(s, arm, int(s.r4["screen"]["seed"]), self.device, epoch_of(s, split))
                models[arm] = (model, head)
                parameters[arm] = parameter_table(model, head)
            rows = measure(s, models, frames["meas"], frames["probes"], frames["alphas"], self.device)
            for row in rows:
                row["parameters"] = parameters[row["arm"]]
            write_json(path, {"rows": rows, "frame_ids": frames["frame_ids"].tolist(), "utc": utc()})
            write_receipt(s, f"latency-{key}", "training", [path])
        return {r["arm"]: r for r in read_json(path)["rows"]}

    def _selection(self, pool: Sequence[str], latency: dict[str, dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        seeds = [int(self.s.r4["screen"]["seed"])]
        values = {arm: validation_values(self.s, arm, "screen", seeds) for arm in pool}
        return select(pool, values, {a: latency[a]["batch1_detector_ms"] for a in pool},
                      {a: latency[a]["parameters"]["deployed"] for a in pool}, self.s.r4["selection"])

    def choose_parent(self) -> str:
        s = self.s
        self.background.wait()
        arms = list(s.r4["screen"]["parent_pool"])
        latency = self.latency("screen-parent", arms, "screen")
        parent, rows = self._selection(arms, latency)
        record = frozen(s.layout.parent_path, {"parent": parent, "pool": arms, "rows": rows,
                                               "rules": s.r4["selection"]})
        self.log("parent", record["parent"])
        return record["parent"]

    def teacher(self, seed: int, parent: str) -> None:
        """Parent predictions at the screen epoch on the training frames, reduced to the sparse consistency cache."""
        s, a = self.s, self.assets
        if receipt(s, f"teacher-s{seed}") is not None:
            return
        self.background.wait()
        self.checkpoint_time(300.0, "the teacher cache")
        self.log(f"teacher-s{seed}", "start")
        epoch = epoch_of(s, "screen")
        model, head = load_detector(s, parent, seed, self.device, epoch)
        cutoff = self.cutoff(parent, seed, "screen")
        maxima = self.predict(model, head, "train", min_score=cutoff)
        cfg = dict(s.r4["consistency"]) | {"ignore_radius_px": s.r4["evaluation"]["ignore_radius_px"]}
        cache, record = build_teacher(a.train.labels, triplet_positions(a.train.frames), maxima, cutoff, cfg,
                                      self.pool, s.r4["angles"])
        folder = s.layout.cache / "teacher"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"s{seed}.tmp.npz"
        np.savez(tmp, **cache)
        tmp.replace(folder / f"s{seed}.npz")
        record |= {"parent": parent, "seed": seed, "epoch": epoch,
                   "checkpoint_sha256": sha256_file(checkpoint_path(s, parent, seed, epoch))}
        write_json(folder / f"s{seed}.json", record)
        write_receipt(s, f"teacher-s{seed}", "training", [folder / f"s{seed}.npz", folder / f"s{seed}.json"])
        self.log(f"teacher-s{seed}", "complete", targets=record["targets"])

    def choose_challenger(self) -> str:
        s = self.s
        self.background.wait()
        pool = list(s.r4["screen"]["candidates"])
        latency = self.latency("screen", [*s.r4["arms"], *s.r4["stage2"]], "screen")
        challenger, rows = self._selection(pool, latency)
        preference, with_m0 = self._selection(["M0", *pool], latency)
        record = frozen(s.layout.selection_path, {"challenger": challenger, "rows": rows,
                                                  "preference_including_m0": preference, "rows_including_m0": with_m0,
                                                  "rules": s.r4["selection"]})
        self.log("challenger", record["challenger"], preference_including_m0=record["preference_including_m0"])
        return record["challenger"]

    # -----------------------------------------------------------------------------------------------------------------
    # Lock and test
    # -----------------------------------------------------------------------------------------------------------------

    def lock(self) -> None:
        """Freeze everything the test evaluation depends on (validation only; no test input is read)."""
        s, a = self.s, self.assets
        checkpoints, cutoffs, validation = {}, {}, {}
        for name in confirmed_arms(s):
            for seed in s.r4["seeds"]:
                key = fit_name(name, seed)
                path = checkpoint_path(s, name, seed)
                checkpoints[key] = {"path": str(path), "sha256": sha256_file(path)}
                # The cutoffs must come from the very checkpoint that will see the test frames.
                if receipt(s, f"validate-{name}-s{seed}")["record"]["checkpoint_sha256"] != checkpoints[key]["sha256"]:
                    raise RuntimeError(f"{key}: its validation was made with another checkpoint")
                summary = read_json(score_path(s, name, seed, "validation") / "summary.json")
                cutoffs[key] = {m: v["threshold"] for m, v in summary["cutoffs"].items()}
                validation[key] = receipt(s, f"score-{name}-s{seed}")["outputs"]
        records = {p.name: read_json(p)["content_sha256"] for p in (
            s.layout.m0_path, s.layout.parent_path, s.layout.selection_path)}
        selection = read_json(s.layout.selection_path)
        test = split_frames(load_manifest(s), "test")      # manifest identities only: no test input is read
        extra = {}
        for name in ("controls", "latency"):
            folder = s.layout.evaluation / name
            extra[name] = {p.name: sha256_file(p) for p in sorted(folder.glob("*"))}
        content = {"selected": {"parent": read_json(s.layout.parent_path)["parent"],
                                "challenger": selection["challenger"],
                                "preference_including_m0": selection["preference_including_m0"]},
                   "arms": confirmed_arms(s), "seeds": s.r4["seeds"], "epoch": epoch_of(s, "test"),
                   "checkpoints": checkpoints, "cutoffs": cutoffs, "decision_records": records,
                   "validation_outputs": validation, "diagnostics": extra,
                   "data": {"train_frame_order": json_sha256(a.train.frames["frame_id"].tolist()),
                            "validation_frame_order": json_sha256(a.validation.frames["frame_id"].tolist()),
                            "test_frame_order": json_sha256(test["frame_id"].tolist()),
                            "label_sha256": a.train.labels.cache.record["label_sha256"]},
                   "analysis": {"evaluation": s.r4["evaluation"], "decision": s.r4["decision"],
                                "examples": s.r4["examples"], "transfer_check": "seed-mean test FP/frame inside "
                                "fp_band; per-seed values reported"}}
        lock = write_lock(s, content)
        self.log("lock", "frozen", sha256=lock["content_sha256"])

    def test_pass(self) -> None:
        """One inference pass per checkpoint of M0 and the challenger on the test split, after the lock verifies."""
        s = self.s
        verify_lock(s)
        a = self.assets
        for name in confirmed_arms(s):
            for seed in s.r4["seeds"]:
                if receipt(s, f"test-{name}-s{seed}") is not None:
                    continue
                self.checkpoint_time(120.0, f"test inference of {name}-s{seed}")
                self.log(f"test-{name}-s{seed}", "start")
                model, head = load_detector(s, name, seed, self.device)
                maps = None
                if seed == s.r4["examples"]["report_seed"]:
                    maps = TestMaps(s.layout.cache / "test_maps", name, len(a.test.frames), model)
                maxima = self.predict(model, head, "test", maps)
                path = maxima_path(s, name, seed, "test")
                atomic_parquet(maxima, path)
                outputs = [path] + (maps.close() if maps else [])
                write_receipt(s, f"test-{name}-s{seed}", "training", outputs, {
                    "arm": name, "seed": seed, "lock": read_json(s.layout.lock_path)["content_sha256"],
                    "frames": len(a.test.frames)})
                self.log(f"test-{name}-s{seed}", "complete")


class AuxiliaryStats:
    """Gate weights and coverage predictions gathered during the validation pass.

    .. code-block:: python

        stats = AuxiliaryStats(model, coverage_classes, frames)
    """

    def __init__(self, model: torch.nn.Module, classes: np.ndarray | None, frames: np.ndarray) -> None:
        self.model, self.classes, self.frames = model, classes, frames
        self.gates: list[np.ndarray] = []
        self.confusion: torch.Tensor | None = None
        self.by_class: torch.Tensor | None = None
        self.class_pixels: torch.Tensor | None = None

    def __call__(self, numbers: np.ndarray, maps: dict[str, Any]) -> None:
        gates, features = maps["gates"], maps["features"]
        target = None
        if self.classes is not None:
            target = torch.from_numpy(np.array(self.classes[self.frames[numbers]], np.int64)).to(features.device)
        if self.model.coverage_head is not None and target is not None:
            prediction = self.model.coverage_head(features).argmax(1)
            add = confusion(prediction, target)
            self.confusion = add if self.confusion is None else self.confusion + add
        if gates is None or self.model.experts.gate is None:
            return
        g = gates.float()
        entropy = -(g.clamp_min(1e-12).log() * g).sum(1)
        self.gates.append(torch.cat([g.mean((2, 3)), g.std((2, 3)), entropy.mean((1, 2))[:, None],
                                     g.amax(1).mean((1, 2))[:, None]], dim=1).cpu().numpy())
        if target is None:
            return
        small = target[:, ::2, ::2]
        total = torch.zeros(CLASSES, 3, device=g.device, dtype=torch.float64)
        pixels = torch.zeros(CLASSES, device=g.device, dtype=torch.float64)
        for c in range(CLASSES):
            mask = small == c
            total[c] = (g * mask[:, None]).sum((0, 2, 3)).double()
            pixels[c] = mask.sum()
        self.by_class = total if self.by_class is None else self.by_class + total
        self.class_pixels = pixels if self.class_pixels is None else self.class_pixels + pixels

    def gate_table(self, alphas: np.ndarray) -> pd.DataFrame:
        """Per frame: mean weight and spatial standard deviation of each branch, entropy and mean largest weight."""
        names = [f"{kind}_{branch}" for kind in ("mean", "spatial_std") for branch in ("3x3", "7x7", "dilated")]
        table = pd.DataFrame(np.concatenate(self.gates), columns=[*names, "entropy", "largest_weight"])
        return table.assign(frame=np.arange(len(table)), alpha_mrad=alphas)

    def gate_by_coverage(self) -> dict[str, Any]:
        mean = (self.by_class / self.class_pixels.clamp_min(1)[:, None]).cpu().numpy()
        return {str(c): {"pixels": int(self.class_pixels[c]), "mean_weights": mean[c].tolist()} for c in range(CLASSES)}


class TestMaps:
    """Finest test logits (and gates and coverage classes, if the arm has them) of one checkpoint, float16 memmaps.

    .. code-block:: python

        maps = TestMaps(folder, "M5", 12900, model)
    """

    def __init__(self, folder: Any, name: str, n: int, model: torch.nn.Module) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.model = model
        shapes = {"logits": ((n, 256, 256), np.float16)}
        if model.compact and model.experts.gate is not None:
            shapes["gates"] = ((n, 3, 128, 128), np.float16)
        if model.coverage_head is not None:
            shapes["coverage"] = ((n, 256, 256), np.uint8)
        self.paths = {k: folder / f"{name}.{k}.npy" for k in shapes}
        self.arrays = {k: np.lib.format.open_memmap(self.paths[k], mode="w+", dtype=t, shape=shape)
                       for k, (shape, t) in shapes.items()}

    def __call__(self, numbers: np.ndarray, maps: dict[str, Any]) -> None:
        self.arrays["logits"][numbers] = maps["logits"].cpu().numpy().astype(np.float16)
        if "gates" in self.arrays:
            self.arrays["gates"][numbers] = maps["gates"].float().cpu().numpy().astype(np.float16)
        if "coverage" in self.arrays:
            self.arrays["coverage"][numbers] = self.model.coverage_head(maps["features"]).argmax(1).cpu().numpy()

    def close(self) -> list[Any]:
        for array in self.arrays.values():
            array.flush()
        return list(self.paths.values())


DEVIATIONS = [
    ("FiLM sits after the normalization and before the activation of the last convolution block of each conditioned "
     "level, so no normalization follows it before the next layer mixes channels."),
    ("The fixed panel for learning curves, controls and captures is the 768-frame hash panel of the E4 history "
     "(256 per angle)."),
    ("Short protocol set by the PI (at most 4 GPU-hours): arms are screened after the screen epoch with one seed on "
     "validation; only the winner and M0 are trained to the confirmation epoch with both seeds and tested. The "
     "learning-rate cosine keeps the 8-epoch horizon, so no model is annealed to its end."),
    ("The teacher of M7 is the parent at the screen epoch. The interpolation check and the combined arm M8 are not "
     "part of this protocol."),
    ("The detector history reports L_parent (heatmap and flow loss on the supervised levels); auxiliary terms are "
     "separate columns."),
    "The Munshi metric uses detections at the frozen cutoff without ignored ones.",
    ("Only the finest heatmap head, the flow head and the strength readout are evaluated at inference; coarse heads "
     "exist in the training network."),
    "Dense test logits are kept only for seed 0 (for the post-lock examples).",
]

__all__ = ["INFEASIBLE", "PAUSED", "Background", "GpuJob", "Infeasible", "Paused", "code_digest", "probe_vectors"]
