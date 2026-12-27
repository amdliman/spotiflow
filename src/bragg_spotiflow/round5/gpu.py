"""The GPU job: every fit, proposal pass and head in dependency order, the lock and the single test pass.

Order: calibration; B0 seed 0 to the branch epoch and its panel proposals (for the B gate); the rest of B0; both
target widths on seed 0; heads; the width decision; the penalty arms if the gate passed; the second seed of the
selected width; diagnostics; the one allowed combination; the lock; test inference. CPU steps run beside the fits.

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
from bragg_spotiflow.round2.training import Stop, atomic_parquet, atomic_torch_save
from bragg_spotiflow.round3.frames import load_manifest, split_frames
from bragg_spotiflow.round5 import decisions
from bragg_spotiflow.round5 import heads as H
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.accounting import ceiling_hours, forecast, needed_hours, prior_timing
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.lock import freeze_protocol, verify_lock, write_lock
from bragg_spotiflow.round5.predict import checkpoint, load_detector, propose
from bragg_spotiflow.round5.settings import Settings, detector_spec, fit_name, receipt, utc, write_receipt
from bragg_spotiflow.round5.stability import panel_triplets
from bragg_spotiflow.round5.steps import step_name
from bragg_spotiflow.round5.timing import latency
from bragg_spotiflow.round5.training import Arm, fit_data, gradient_diagnostics, loader, run_fit
from bragg_spotiflow.round5.tta import Views, averaged
from bragg_spotiflow.train import configure_determinism, decode_pool, epoch_order

PAUSED, INFEASIBLE = 75, 76
DIAGNOSTIC_HEADS = ("R3x", "R3self")
NOTES = (
    "All detectors train 4 epochs on a full cosine schedule; the brief planned 8. The PI set a limit of 5 GPU-hours.",
    "B1, Bperm and the combination run only if they fit that limit together with all that the test results need.",
    "All detectors train on the 598 inner detector families, so old E4 (all 665 families) is historical context only.",
    "The head is fitted on proposals of 67 families that its detector never saw; validation and test are never fitted.",
    "The extra penalty is mined on the GPU by a maximum filter; frames with equal neighboring logits use the decoder.",
    "Lattice residuals use a fit on half of the anchors, checked on the other half; ambiguous frames have no fit.",
    "Dense maps of the example frames are computed by the CPU job from the locked checkpoints.",
)


class Paused(RuntimeError):
    """Stop cleanly; the same command resumes."""


class Infeasible(RuntimeError):
    """A limit would be exceeded; nothing is shortened or removed."""


class Background:
    """CPU steps in processes of their own beside the GPU: a few at once, each after the steps it needs.

    A thread starts queued steps as soon as they are ready, also during a fit. A failed step is reported by the next
    call, so the running fit still reaches its next checkpoint.

    .. code-block:: python

        bg = Background(s); bg.submit("gate", after=("measure", "stability")); bg.wait("gate"); bg.stop()
    """

    def __init__(self, s: Settings) -> None:
        r = s.r5["resources"]
        self.s, self.slots, self.workers = s, int(r["background_slots"]), int(r["background_workers"])
        self.queue: list[tuple[str, list[str], tuple[str, ...]]] = []
        self.running: dict[str, tuple[subprocess.Popen, Any]] = {}
        self.logs = s.layout.logs / "background"
        self.lock, self.closed, self.failure = threading.RLock(), threading.Event(), ""
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _watch(self) -> None:
        while not self.closed.wait(2.0):
            with self.lock:
                try:
                    self._advance()
                except Exception as err:          # shown by the next call of the main thread
                    self.failure = self.failure or f"{type(err).__name__}: {err}"

    def submit(self, kind: str, system: str | None = None, seed: int | None = None, after: Sequence[str] = ()) -> None:
        """Queue a step unless it is finished, queued or running."""
        name = step_name(kind, system, seed)
        with self.lock:
            if receipt(self.s, name) is None and name not in self.running and all(q[0] != name for q in self.queue):
                arguments = ["step", kind, "--workers", str(self.workers)]
                if system is not None:
                    arguments += ["--system", system, "--seed", str(seed)]
                self.queue.append((name, arguments, tuple(after)))
        self.poll()

    def poll(self) -> None:
        """Start what is ready; raises if a step failed since the last call."""
        with self.lock:
            self._advance()
            if self.failure:
                raise RuntimeError(self.failure)

    def _advance(self) -> None:
        for name, (process, handle) in list(self.running.items()):
            if process.poll() is not None:
                handle.close()
                del self.running[name]
                if process.returncode:
                    self.failure = self.failure or (f"background step {name} failed with code {process.returncode}; "
                                                    f"see {self.logs / name}.log")
        for item in list(self.queue) if not self.failure else ():
            name, arguments, after = item
            if len(self.running) >= self.slots:
                break
            if any(receipt(self.s, a) is None for a in after):
                continue
            self.queue.remove(item)
            self.logs.mkdir(parents=True, exist_ok=True)
            handle = open(self.logs / f"{name}.log", "a")
            env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "BRAGG_ROUND5_CONFIG": str(self.s.config_path),
                                "OMP_NUM_THREADS": "1"}
            command = [sys.executable, "-m", "bragg_spotiflow.round5", *arguments]
            self.running[name] = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT), handle

    def wait(self, *names: str) -> None:
        """Wait for some steps (all by default).

        Raises
        ------
        RuntimeError
            If a step failed, or waits for one that is neither finished nor going to run.
        """
        while True:
            self.poll()
            with self.lock:
                waiting, idle = [q[0] for q in self.queue], not self.running
                open_ = [n for n in (names or [*self.running, *waiting]) if receipt(self.s, n) is None]
            if not open_:
                return
            if idle:
                raise RuntimeError(f"background steps can never finish: {open_} (queued: {waiting})")
            if Stop.flag:
                raise Paused("stop signal received")
            time.sleep(0.5)

    def stop(self) -> None:
        """End the steps this job started; they repeat on resume."""
        self.closed.set()
        self.thread.join()
        for process, handle in self.running.values():
            process.terminate()
            process.wait()
            handle.close()
        self.running = {}


class GpuJob:
    """All GPU units of the run within one allocation.

    .. code-block:: python

        GpuJob(s, "cuda", time.time(), time.time() + 12 * 3600).run()
    """

    def __init__(self, s: Settings, device: str, job_start: float, job_end: float) -> None:
        r = s.r5["resources"]
        self.s, self.device = s, device
        self.job_start, self.job_end = float(job_start), float(job_end)
        self.deadline = self.job_end - 60.0 * float(r["reserve_minutes"])
        self.assets, self.background = Assets(s), Background(s)
        self.shared: dict[str, Any] = {}
        self.pool: Any = None
        self.seeds = [int(k) for k in s.r5["seeds"]]

    # -----------------------------------------------------------------------------------------------------------------

    def log(self, unit: str, state: str, **extra: Any) -> None:
        """One line per unit with its time, for the idle-time and cost record."""
        row = {"utc": utc(), "time": time.time(), "unit": unit, "state": state,
               "job": os.environ.get("SLURM_JOB_ID"), **extra}
        self.s.layout.logs.mkdir(parents=True, exist_ok=True)
        with open(self.s.layout.logs / "units.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{row['utc']}] {unit}: {state} {extra if extra else ''}", flush=True)

    def check_time(self, seconds: float, what: str) -> None:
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
            with decode_pool(int(self.s.r5["resources"]["decode_workers"])) as pool:
                self.pool = pool
                self.experiment()
        finally:
            self.background.stop()
            stop.set()
            ledger_event(self.s, run, "end")

    def experiment(self) -> None:
        """The whole dependency graph; every line is skipped if its receipt is valid."""
        s, bg = self.s, self.background
        first, others = self.seeds[0], self.seeds[1:]
        branch, epochs = int(s.r5["schedule"]["branch_epoch"]), int(s.r5["schedule"]["epochs"])
        self.preflight()
        bg.submit("measure")
        bg.submit("stability")
        bg.submit("targets", after=("measure",))

        self.fit("B0", first, branch)
        bg.wait("measure")
        self.proposals("B0", first, "panel", branch)
        bg.submit("gate", after=("measure", "stability"))
        self.fit("B0", first, epochs)
        self.validate("B0", first)
        for k in others:
            self.fit("B0", k, epochs)
            self.validate("B0", k)
        self.fit("A1", first, epochs)
        self.validate("A1", first)
        self.heads("B0", first, H.HEADS)
        self.fit("A2", first, epochs)
        self.validate("A2", first)
        for k in others:
            self.heads("B0", k, H.HEADS)

        bg.wait(*(step_name("events", n, first) for n in ("B0", "A1", "A2")))
        width = decisions.choose_width(s)["selected"]
        self.log("width", "decided", selected=width)
        if receipt(s, "gate") is None:
            bg.wait("gate")
        passed = decisions.decision(s, "gate")["passed"]
        self.log("gate", "passed" if passed else "not passed: B1 and Bperm are skipped")
        penalty = self.penalty_arms(passed)
        if width:
            for k in others:
                self.fit(width, k, epochs)
                self.validate(width, k)
        self.diagnostics(penalty)
        self.combine()
        self.finish_validation()
        self.lock()
        self.test_pass()
        bg.wait()
        self.log("gpu", "complete")

    def shortage(self, part: str, planned: str | None = None) -> str | None:
        """What is missing if a conditional part and everything that must follow it do not fit into this job."""
        hours, left = needed_hours(self.s, part, planned), (self.deadline - time.time()) / 3600.0
        return f"with the rest of the run it needs {hours:.2f} GPU-hours, {left:.2f} are left" if hours > left else None

    def penalty_arms(self, passed: bool) -> bool:
        """B1 and Bperm on both seeds as far as the GPU limit allows; recorded once, after the last of them.

        The limit is checked before every fit. Unfinished arms are no comparison: they stay out of the test, and the
        run goes on to its results.
        """
        known = decisions.decision(self.s, "penalty")
        if known is not None:
            return bool(known["runs"])
        reason = None if passed else "the prespecified feasibility gate failed"
        for name, k in [(n, k) for k in self.seeds for n in ("B1", "Bperm")] if passed else []:
            short = self.shortage("gate")
            if short:
                reason = f"stopped before {fit_name(name, k)} by the GPU limit: {short}"
                break
            self.fit(name, k, int(self.s.r5["schedule"]["epochs"]))
            self.validate(name, k)
        decisions.record(self.s, "penalty", {"runs": reason is None, "reason": reason, "gate_passed": bool(passed)})
        self.log("penalty", "complete" if reason is None else "skipped", reason=reason)
        return reason is None

    # -----------------------------------------------------------------------------------------------------------------
    # Preflight
    # -----------------------------------------------------------------------------------------------------------------

    def preflight(self) -> None:
        """Environment, storage, data and protocol checks, then the calibration and the forecast gate."""
        s = self.s
        configure_determinism(s.v2)
        free = shutil.disk_usage(s.layout.root.parent).free
        if free < 100e9:
            raise Infeasible(f"only {free / 1e9:.0f} GB free below {s.layout.root.parent}; 100 GB are needed")
        data = self.assets.verify()
        self.assets.split.to_csv(s.layout.split_path, index=False)
        freeze_protocol(s, {"inputs": {"labels": data["labels"], "inner_split": data["inner_split"]},
                            "environment": environment_report(s.v2), "split": data["split"],
                            "configuration": {k: v for k, v in s.r5.items() if k != "resources"}, "notes": NOTES})
        write_json(s.layout.root / "data_checks.json", data)
        if receipt(s, "calibration") is None:
            self.log("calibration", "start")
            cost = self.calibrate()
            write_json(s.layout.root / "calibration.json", {"timing": cost, "utc": utc(), "forecast": forecast(s, cost),
                                                            "gpu": torch.cuda.get_device_name()
                                                            if self.device.startswith("cuda") else self.device})
            write_receipt(s, "calibration", "training", [s.layout.root / "calibration.json"])
        cost = read_json(s.layout.root / "calibration.json")["timing"]
        if cost["seconds_per_update"] > float(s.r5["resources"]["max_step_seconds"]):
            raise Infeasible(f"one update takes {cost['seconds_per_update']:.3f} s, more than "
                             f"{s.r5['resources']['max_step_seconds']} s; no fit was started")
        plan, ceiling = forecast(s, cost), ceiling_hours(s)
        # The core includes the second seed of a width: without it question A has no answer.
        if plan["expected_gpu_hours"] > ceiling:
            raise Infeasible(f"the core of the run needs {plan['expected_gpu_hours']:.1f} GPU-h, the ceiling is "
                             f"{ceiling:.1f}; no fit was started")
        self.log("preflight", "complete", **{k: round(plan[k], 2) for k in plan if k.endswith("gpu_hours")})

    def calibrate(self) -> dict[str, Any]:
        """Seconds per update and per inferred frame on this GPU, and whether a repeated step is identical.

        The models are throwaway copies; every fit seeds its own streams, so nothing here reaches them.
        """
        s = self.s
        data = fit_data(s, self.assets, "B0", self.shared)
        eff, micro = int(s.v2["train"]["effective_batch"]), int(s.v2["train"]["microbatch"])
        steps = min(int(s.r5["resources"]["timed_updates"]), len(data.train) // eff - 1)
        order = epoch_order(s.v2, 0, 0, len(data.train))[:eff * (steps + 1)]
        losses = []
        for updates in (steps + 1, 1):
            arm = Arm(s, "B0", self.seeds[0], 10 * (steps + 1), self.device)
            batches = iter(loader(s, data.train, order, self.device))
            for k in range(updates):
                values = arm.step([next(batches) for _ in range(eff // micro)], k, 0)
                if k == 0:
                    losses.append(values["loss"])
                    self.sync()
                    start = time.time()
            if updates > 1:
                self.sync()
                seconds = (time.time() - start) / steps
        n = min(256, len(data.panel))
        x = torch.from_numpy(np.array(data.panel.inputs[data.panel.positions[:n]], np.float32))[:, None]
        angle = torch.full((n,), 2.0)
        arm.model.eval()
        views, per_frame = Views(self.device), {}
        for count in (1, 8):
            self.sync()
            start = time.time()
            for a in range(0, n, 32):
                averaged(arm.model, x[a:a + 32].to(self.device), angle[a:a + 32].to(self.device), views, 1e-3, count)
            self.sync()
            per_frame[count] = (time.time() - start) / n
        prior = prior_timing()
        return prior | {"seconds_per_update": seconds, "source": "calibration on the production GPU",
                "repeated_step": {"losses": losses, "identical": losses[0] == losses[1]},
                "forward_seconds_per_frame": per_frame[1], "tta_forward_seconds_per_frame": per_frame[8],
                # Decoding and transfer dominate a pass; only the network part is measured here.
                "inference_seconds_per_frame": max(prior["inference_seconds_per_frame"], per_frame[1]),
                "peak_gpu_bytes": self.peak()}

    def sync(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()

    def peak(self) -> int | None:
        return int(torch.cuda.max_memory_allocated()) if self.device.startswith("cuda") else None

    # -----------------------------------------------------------------------------------------------------------------
    # Fits and proposals
    # -----------------------------------------------------------------------------------------------------------------

    def fit(self, name: str, seed: int, stop_epoch: int) -> None:
        """Train a detector to the end of an epoch (the whole schedule or the branch point)."""
        s, unit = self.s, f"fit-{fit_name(name, seed)}-e{stop_epoch}"
        self.background.poll()
        if receipt(s, unit) is not None or receipt(s, f"fit-{fit_name(name, seed)}-e{s.r5['schedule']['epochs']}"):
            return
        self.check_time(120.0, f"training {fit_name(name, seed)}")
        if detector_spec(s, name)["penalty"]:
            self.background.wait("measure", "stability")
        data = fit_data(s, self.assets, name, self.shared)
        self.log(unit, "start")
        record = run_fit(s, name, seed, data, self.device, stop_epoch=stop_epoch, deadline=self.deadline,
                         pool=self.pool)
        if record["status"] != "complete":
            raise Paused(f"{fit_name(name, seed)} paused ({record['reason']}) at update {record['update']}")
        path = checkpoint(s, name, seed, stop_epoch)
        write_receipt(s, unit, "training", [path, path.with_suffix(".json")],
                      {"name": name, "seed": seed, "epoch": stop_epoch, "train_seconds": record["train_seconds"],
                       "updates": record["update"]})
        self.log(unit, "complete", train_seconds=round(record["train_seconds"]))

    def proposals(self, name: str, seed: int, split: str, epoch: int | None = None, lock: str | None = None,
                  tta: bool = False) -> None:
        """One label-free pass of a frozen detector: proposals, decoder features and, for B0, the eight-view average.

        ``panel`` and ``head`` are subsets of the training split; their frames are numbered in panel order.
        """
        s, a = self.s, self.assets
        unit = f"proposals-{fit_name(name, seed)}-{split}"
        done = receipt(s, unit)
        if done is not None and (lock is None or done["record"]["lock"] == lock):
            return
        self.background.poll()
        self.check_time(120.0, unit)
        self.log(unit, "start")
        epoch = int(s.r5["schedule"]["epochs"]) if epoch is None else epoch
        source, positions = split, None
        if split in ("panel", "head"):
            source, positions = "train", panel_triplets(s, a) if split == "panel" else a.head
        alphas = (a.train_frames if source == "train" else a.frames(source) if source != "test" else
                  split_frames(load_manifest(s), "test"))["alpha_mrad"].to_numpy(np.float64)
        if source == "test":
            verify_lock(s)
        model = load_detector(s, name, seed, epoch, self.device)
        started = time.time()
        keep = split != "panel"
        run = propose(s, model, a.inputs(source), alphas, self.device, self.pool, positions, features=keep, tta=tta)
        path = SC.proposals_path(s, name, seed, split)
        atomic_parquet(run["table"], path)
        outputs = [path]
        if keep:
            np.save(path.with_suffix(".features.npy"), run["features"])
            outputs.append(path.with_suffix(".features.npy"))
        if tta:
            outputs.append(SC.proposals_path(s, f"{name}.tta", seed, split))
            atomic_parquet(run["tta"], outputs[-1])
        counts = np.bincount(run["table"]["frame"], minlength=len(alphas) if positions is None else len(positions))
        write_receipt(s, unit, "proposals", outputs, {
            "name": name, "seed": seed, "split": split, "epoch": epoch, "lock": lock, "frames": len(counts),
            "checkpoint_sha256": sha256_file(checkpoint(s, name, seed, epoch)), "seconds": time.time() - started,
            "candidates": {"total": int(counts.sum()), "median": float(np.median(counts)), "max": int(counts.max()),
                           "empty_frames": int((counts == 0).sum())},
            "short_flow_pixels": run.get("short_flow_pixels")})
        self.log(unit, "complete", seconds=round(time.time() - started))

    def score(self, system: str, seed: int, *after: str) -> None:
        """Queue the scoring of a validation system, and its reading at the common recall that both B0 seeds define."""
        self.background.submit("events", system, seed, after=("measure", *after))
        self.background.submit("matched", system, seed, after=(
            step_name("events", system, seed), *(step_name("events", "B0", k) for k in self.seeds)))

    def validate(self, name: str, seed: int) -> None:
        """Validation proposals and their background scoring; B0 also gives the head-fitting proposals and TTA."""
        base = name == "B0"
        self.proposals(name, seed, "validation", tta=base)
        self.score(name, seed)
        if base:
            self.score("B0.tta", seed)
            self.proposals(name, seed, "head")
            self.background.submit("labels", name, seed)

    # -----------------------------------------------------------------------------------------------------------------
    # Heads
    # -----------------------------------------------------------------------------------------------------------------

    def tokens(self, name: str, seed: int, split: str) -> H.Tokens:
        """Head inputs of a proposal file; no label or metadata is read."""
        path = SC.proposals_path(self.s, name, seed, split)
        table = pd.read_parquet(path)
        a = self.assets
        frames = a.train_frames.iloc[a.head] if split == "head" else split_frames(load_manifest(self.s), split)
        return H.Tokens.build(table, np.load(path.with_suffix(".features.npy")),
                              frames["alpha_mrad"].to_numpy(np.float64), float(self.s.v2["inputs"]["log_offset"]))

    def heads(self, name: str, seed: int, kinds: Sequence[str]) -> None:
        """Fit the heads of one frozen detector on the head families and score the validation candidates."""
        s, unit = self.s, f"heads-{fit_name(name, seed)}"
        if receipt(s, unit) is None:
            self.check_time(300.0, unit)
            self.background.wait(step_name("labels", name, seed))
            self.log(unit, "start")
            train = self.tokens(name, seed, "head")
            target = np.load(s.layout.heads / f"{fit_name(name, seed)}_targets.npy")
            stats = H.Standardizer.fit(train)
            validation = self.tokens(name, seed, "validation")
            histories, outputs, sizes = [], [], {}
            s.layout.scores.mkdir(parents=True, exist_ok=True)
            for kind in kinds:
                self.background.poll()
                started = time.time()
                head, history = H.fit_head(s, kind, seed, train, target, stats, self.device)
                sizes[kind] = H.parameters(head)
                path = s.layout.heads / f"{fit_name(f'{name}.{kind}', seed)}.pt"
                atomic_torch_save({"model": head.state_dict(), "stats": vars(stats), "kind": kind, "seed": seed,
                                   "detector": name}, path)
                histories.append(history.assign(detector=name, parameters=sizes[kind], seconds=time.time() - started))
                outputs.append(path)
                system = f"{name}.{kind}"
                scores = {system: H.score_tokens(s, head, validation, stats, self.device)}
                if kind == "R3" and name == "B0":
                    frames = self.assets.frames("validation")
                    donor = H.donors(frames, np.diff(validation.offsets), s.r5["experiment_id"])
                    scores["B0.R3x"], coverage = H.disrupted_scores(s, head, validation, stats, donor, self.device)
                    scores["B0.R3self"] = H.isolated_scores(s, head, validation, stats, self.device)
                    write_json(s.layout.heads / f"R3x-s{seed}.json", coverage | {
                        "donor_rule": "same angle, other family, closest candidate count, ties by hash; partners take "
                                      "the donor content of their original score rank"})
                    np.save(s.layout.heads / f"R3x-s{seed}_donors.npy", donor)
                    outputs += [s.layout.heads / f"R3x-s{seed}.json", s.layout.heads / f"R3x-s{seed}_donors.npy"]
                for key, value in scores.items():
                    np.save(SC.scores_path(s, key, seed, "validation"), value)
                    outputs.append(SC.scores_path(s, key, seed, "validation"))
            gap = abs(sizes["R3"] - sizes["R1"]) / sizes["R1"]
            if gap > float(s.r5["heads"]["parameter_tolerance"]):
                raise RuntimeError(f"R1 and R3 differ by {gap:.0%} in size")
            path = s.layout.heads / f"{fit_name(name, seed)}_history.csv"
            pd.concat(histories, ignore_index=True).to_csv(path, index=False)
            write_receipt(s, unit, "heads", [*outputs, path], {"parameters": sizes, "peak_gpu_bytes": self.peak()})
            self.log(unit, "complete")
        for kind in (*kinds, *(DIAGNOSTIC_HEADS if name == "B0" else ())):
            self.score(f"{name}.{kind}", seed, step_name("events", name, seed))

    # -----------------------------------------------------------------------------------------------------------------
    # Diagnostics, the combination, the lock and test
    # -----------------------------------------------------------------------------------------------------------------

    def diagnostics(self, penalty: bool) -> None:
        """Latency of every deployed path and, for the penalty, gradients on fixed batches at three epochs."""
        s, seed = self.s, self.seeds[0]
        if receipt(s, "latency") is None:
            self.check_time(180.0, "latency")
            model = load_detector(s, "B0", seed, int(s.r5["schedule"]["epochs"]), self.device)
            loaded = {k: H.load_head(s, f"B0.{k}", seed, self.device) for k in H.HEADS}
            path = s.layout.audit / "latency.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            latency(s, self.assets, model, loaded, self.device).to_csv(path, index=False)
            write_receipt(s, "latency", "proposals", [path])
            self.log("latency", "complete")
        if penalty and receipt(s, "gradients") is None:
            self.check_time(180.0, "gradient diagnostics")
            plan = s.r5["schedule"]
            rows = []
            data = fit_data(s, self.assets, "B1", self.shared)
            for k in self.seeds:
                for epoch in (e for e in plan["capture_epochs"] if e >= plan["branch_epoch"]):
                    for name in ("B1", "Bperm") if epoch > plan["branch_epoch"] else ("B1",):
                        rows += gradient_diagnostics(s, name, k, epoch, data, self.device)
            path = s.layout.audit / "gradients.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            write_receipt(s, "gradients", "training", [path])
            self.log("gradients", "complete")

    def score_matched(self) -> None:
        """Wait until every validation system is scored and read at the common recall."""
        self.background.wait(*(step_name("matched", n, k) for n, k in decisions.systems(self.s, "validation")))

    def combine(self) -> None:
        """Take the combination decision and run the one allowed combination on both seeds."""
        s = self.s
        if decisions.decision(s, "combination") is None:
            self.score_matched()
        rule = decisions.choose_combination(s, lambda kind: self.shortage("combination", kind))
        if receipt(s, "combination") is None:
            write_receipt(s, "combination", "evaluation", [s.layout.decisions / "combination.json"])
            self.log("combination", rule["kind"] or "skipped", reason=rule["reason"])
        epochs = int(s.r5["schedule"]["epochs"])
        for k in self.seeds if rule["kind"] == "context" else ():
            self.proposals(rule["detector"], k, "head")
            self.background.submit("labels", rule["detector"], k)
        for k in self.seeds:
            if rule["kind"] == "context":
                self.heads(rule["detector"], k, ("R1", "R3"))
            elif rule["kind"] == "penalty":
                self.fit(rule["detector"], k, epochs)
                self.validate(rule["detector"], k)

    def finish_validation(self) -> None:
        self.score_matched()
        self.background.wait()

    def lock(self) -> None:
        """Freeze everything the test evaluation depends on; no test input or label is read before this."""
        s = self.s
        if s.layout.lock_path.is_file():
            verify_lock(s)
            return
        listed = decisions.systems(s, "test")
        epochs = int(s.r5["schedule"]["epochs"])
        files: dict[str, Path] = {"kernels": s.layout.measure / "kernels.npz",
                                  "inner_split": s.layout.split_path}
        files |= {f"decision {n}": s.layout.decisions / f"{n}.json" for n in decisions.RECORDS}
        cutoffs, recall_cutoffs, validation = {}, {}, {}
        for system, k in listed:
            detector, mode = SC.parse(system)
            key = fit_name(system, k)
            files[f"detector {fit_name(detector, k)}"] = checkpoint(s, detector, k, epochs)
            used = receipt(s, f"proposals-{fit_name(detector, k)}-validation")["record"]["checkpoint_sha256"]
            if used != sha256_file(files[f"detector {fit_name(detector, k)}"]):
                raise RuntimeError(f"{key}: its validation proposals came from another checkpoint")
            if mode not in ("", "tta"):
                files[f"head {key}"] = s.layout.heads / f"{key}.pt"
            cutoffs[key] = {m: v["threshold"] for m, v in SC.points(s, system, k, "validation")["cutoffs"].items()}
            recall_cutoffs[key] = read_json(SC.result_folder(s, system, k, "validation") / "matched.json")["cutoff"]
            validation[key] = receipt(s, step_name("events", system, k))["outputs"]
        manifest = load_manifest(s)
        content = {
            "systems": listed, "comparisons": decisions.comparisons(s), "files": files, "cutoffs": cutoffs,
            "recall_cutoffs": recall_cutoffs, "recall_target": decisions.decision(s, "recall_target")["value"],
            "validation_outputs": validation, "epoch": epochs, "seeds": self.seeds,
            "stability": receipt(s, "stability")["outputs"], "gate_outputs": receipt(s, "gate")["outputs"],
            "data": {"inner_split": self.assets.split_record()["mapping_sha256"],
                     **{f"{split}_frame_order": json_sha256(split_frames(manifest, split)["frame_id"].tolist())
                        for split in ("train", "validation", "test")},
                     "label_sha256": self.assets.labels("validation").cache.record["label_sha256"]},
            "analysis": {k: s.r5[k] for k in ("evaluation", "rules", "examples", "tta", "lattice", "measurement")},
            "excluded_from_test": [n for n, _ in decisions.systems(s, "validation")
                                   if n not in {x for x, _ in listed}]}
        record = write_lock(s, content)
        self.log("lock", "frozen", sha256=record["content_sha256"])

    def test_pass(self) -> None:
        """One inference pass of every locked detector on test, then the locked heads on its own candidates."""
        s = self.s
        if receipt(s, "test-complete") is not None:
            return
        lock = verify_lock(s)["content_sha256"]
        write_receipt(s, "lock", "evaluation", [s.layout.lock_path], {"lock": lock})
        listed = decisions.systems(s, "test")
        for detector, k in dict.fromkeys((SC.parse(n)[0], k) for n, k in listed):
            own = [n for n, q in listed if q == k and SC.parse(n)[0] == detector]
            done = [receipt(s, f"test-{fit_name(n, k)}") for n in own]
            if all(r is not None and r["record"]["lock"] == lock for r in done):
                continue
            self.proposals(detector, k, "test", lock=lock, tta=f"{detector}.tta" in own)
            heads = [n for n in own if SC.parse(n)[1] not in ("", "tta")]
            tokens = self.tokens(detector, k, "test") if heads else None
            for name in own:
                outputs = [SC.proposals_path(s, name, k, "test")]
                if name in heads:
                    head, stats = H.load_head(s, name, k, self.device)
                    outputs = [SC.scores_path(s, name, k, "test")]
                    np.save(outputs[0], H.score_tokens(s, head, tokens, stats, self.device))
                write_receipt(s, f"test-{fit_name(name, k)}", "proposals", outputs, {"lock": lock, "system": name,
                                                                                    "seed": k})
        write_receipt(s, "test-complete", "proposals", [], {"lock": lock})
        self.log("test", "complete")
