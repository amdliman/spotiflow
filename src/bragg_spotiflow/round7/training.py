"""One paired fit: the unchanged MS4 training step of Round 6 on the slots of the Round 7 schedule.

Both arms of a seed start from identical tensors and use the same slot order, learning rate and batch size. Only the
frame shown in a slot differs. Files of a fit in ``fits/<arm>/seed-<s>``: ``fit.json``, ``history.csv`` (initial state
and every pass), ``trace.parquet`` (every update), ``pass-<j>.pt`` (complete state at the kept passes), ``maps/``,
``resume.pt`` every 500 updates and at every pass end, ``done.json`` or ``status.json``.

.. code-block:: python

    data = fit_data(s)
    run_fit(s, "Mixed", 0, data, "cuda", progress=Progress(s, "cuda", pool))["status"]
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.loss import denominators
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_parquet, atomic_torch_save
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.froc import FP, TP, Ranking
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round5.training import _decode, capture, loader
from bragg_spotiflow.round6.network import LEVELS
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.sampler import Schedule, stream_sha256
from bragg_spotiflow.round7.settings import KINDS, Settings, code_digest, fit_name, receipt, science_sha256, utc
from bragg_spotiflow.train import configure_determinism, lr_at

SYSTEM = "MS4"                      # four supervised center maps, no extra grids


@dataclass
class FitData:
    """Training frames of one part, the schedule over them and the digests that identify both.

    .. code-block:: python

        data = fit_data(s); data.schedule.slots
    """

    part: Part
    examples: DetectorExamples
    schedule: Schedule
    signature: dict[str, Any]


def fit_data(s: Settings) -> FitData:
    """The matched training part with the frozen schedule of the primary comparison.

    .. code-block:: python

        len(fit_data(s).examples)        # frames of U and of the chosen Z and F views
    """
    record = receipt(s, "schedule")
    if record is None:
        raise RuntimeError("the schedule is missing or stale")
    part = load_part(s, "train")
    triplets = pd.read_parquet(s.layout.manifest / "triplets.parquet")
    schedule = Schedule(triplets, part.frames, s.r7["training"]["pattern"], s.r7["experiment_id"])
    return make_fit_data(s, part, schedule, record["record"]["schedule_sha256"])


def make_fit_data(s: Settings, part: Part, schedule: Schedule, digest: str) -> FitData:
    """Bundle a part and a schedule with the digests of labels and inputs.

    .. code-block:: python

        make_fit_data(s, part, schedule, record["schedule_sha256"])
    """
    examples = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), np.arange(len(part.frames)))
    return FitData(part, examples, schedule, {
        "part": part.name, "schedule": digest, "frames": part.labels.cache.record["frame_order_sha256"],
        "labels": part.labels.cache.record["sha256"]})


# ---------------------------------------------------------------------------------------------------------------------
# Progress panel
# ---------------------------------------------------------------------------------------------------------------------


class Progress:
    """The fixed learning panel: losses on the device now, ranking in the background. Never used to choose a model.

    .. code-block:: python

        progress = Progress(s, "cuda", pool)
        progress.start(arm, {"pass": 0}); rows = progress.finish()
    """

    def __init__(self, s: Settings, device: str, pool: Executor | None, part: Part | None = None,
                 positions: np.ndarray | None = None) -> None:
        part = load_part(s, "primary") if part is None else part
        if positions is None:
            positions = pd.read_parquet(s.layout.manifest / "progress.parquet")["frame"].to_numpy(np.int64)
        self.s, self.pool = s, pool
        self.ctx = SC.build_context(s, "validation", positions, part.labels)
        self.kind = self.ctx.frames["kind"].to_numpy()
        examples = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), positions)
        # Batches hold one kind only, so the losses of U, Z and F can be told apart. Targets stay on the device.
        self.batches = []
        for kind in KINDS:
            rows = np.flatnonzero(self.kind == kind)
            size = int(s.v2["train"]["microbatch"])
            for a, b in enumerate(loader(s, examples, rows.tolist(), device)):
                self.batches.append((kind, rows[a * size:(a + 1) * size], {k: v.to(device) for k, v in b.items()}))
        self.thread = ThreadPoolExecutor(1)
        self.waiting: list[Future] = []

    @torch.no_grad()
    def start(self, arm: GridArm, row: dict[str, Any]) -> None:
        """Evaluate the present weights in evaluation mode; :meth:`finish` returns the completed row."""
        s = self.s
        sigma, limit = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
        arm.model.eval()
        totals: dict[tuple[str, str], Any] = {}
        jobs = []
        for kind, frames, b in self.batches:
            out = arm.forward(b)
            for k, v in arm.losses(out, b, denominators(b, LEVELS)).items():
                totals[kind, k] = totals.get((kind, k), 0.0) + v * len(frames)
            job = (b["angle"].cpu().numpy(), b["img"][:, 0].cpu().numpy(),
                   out["heatmaps"][0][:, 0].float().cpu().numpy(), out["flow"].float().cpu().numpy(), sigma, limit, "",
                   {})
            jobs.append((frames, self.pool.submit(_decode, job) if self.pool else _decode(job)))
        arm.model.train()
        count = {k: int((self.kind == k).sum()) for k in KINDS}
        names = sorted({k for _, k in totals})
        for name in names:
            values = {k: float(totals[k, name]) for k in KINDS if (k, name) in totals}
            row[f"val_{name}"] = sum(values.values()) / len(self.kind)
            if name in ("loss", "heatmap", "flow"):
                row |= {f"val_{name}_{k}": v / count[k] for k, v in values.items()}
                row[f"val_{name}_ZF"] = (values["Z"] + values["F"]) / (count["Z"] + count["F"])
        self.waiting.append(self.thread.submit(self._score, jobs, row))

    def _score(self, jobs: Sequence[tuple[np.ndarray, Any]], row: dict[str, Any]) -> dict[str, Any]:
        tables: dict[int, Any] = {}
        for frames, job in jobs:
            tables |= dict(zip(frames.tolist(), job.result() if isinstance(job, Future) else job, strict=True))
        order = sorted(tables)
        maxima = concat_frames([tables[i] for i in order], order)
        ev = SC.match_events(self.s, self.ctx, maxima, pool=None)
        recalls = []
        for kind in KINDS:
            mask = self.kind == kind
            point = masked_ranking(self.ctx, ev, mask).point(float(self.s.r5["evaluation"]["budget"]))
            row |= {f"val_weak50_{kind}": point["y"], f"val_weak50_{kind}_supported": point["supported"]}
            recalls.append(point["y"] if point["supported"] else np.nan)
            here = mask[ev["frame"].to_numpy()] & (ev["logit"].to_numpy() >= 0)
            row[f"val_fp_at_logit0_{kind}"] = float(((ev["status"].to_numpy() == FP) & here).sum() / mask.sum())
        return row | {"val_weak50_ZF": float((recalls[1] + recalls[2]) / 2),
                      "val_maxima_per_frame": len(maxima) / len(self.ctx.frames)}

    def finish(self) -> list[dict[str, Any]]:
        """Wait for all rankings and return their rows."""
        rows = [f.result() for f in self.waiting]
        self.waiting = []
        return rows


def masked_ranking(ctx: SC.Context, ev: pd.DataFrame, mask: np.ndarray) -> Ranking:
    """The pooled ranking of the frames in ``mask`` with their own false-positive denominator.

    .. code-block:: python

        masked_ranking(ctx, ev, ctx.frames.kind.to_numpy() == "Z").point(50.0)["y"]
    """
    frame, status, ref = (ev[c].to_numpy() for c in ("frame", "status", "ref"))
    weak = np.where(status == TP, ctx.refs["weak"].to_numpy(bool)[np.where(status == TP, ref, 0)], False)
    keep = mask[frame]
    family = ctx.frames["family"].to_numpy()[frame[keep]]
    return Ranking.from_events(ev["logit"].to_numpy(np.float64)[keep], status[keep], weak[keep], family,
                               *ctx.family_counts(mask))


# ---------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------


def fit_signature(s: Settings, arm: str, seed: int, passes: int, data: FitData) -> str:
    """Identity of a fit: science, arm, seed, schedule, frames, labels and training code.

    .. code-block:: python

        fit_signature(s, "Mixed", 0, 4, data)
    """
    return json_sha256({"science": science_sha256(s), "arm": arm, "seed": int(seed), "passes": int(passes),
                        "data": data.signature, "code": code_digest("training"),
                        "streams": [data.schedule.digest(arm, seed, j) for j in range(passes)]})


def run_fit(s: Settings, arm_name: str, seed: int, data: FitData, device: str, *, passes: int = 4,
            progress: Progress | None = None, snapshots: Mapping[str, Any] | None = None,
            guard: Callable[[int, float], str | None] | None = None, max_updates: int | None = None) -> dict[str, Any]:
    """Train or resume one fit over the cosine schedule of ``passes``.

    ``guard(updates_left, seconds_per_update)`` is asked every 100 updates; a reason makes the fit save its state and
    pause. A paused fit continues exactly where it stopped. The delivered frame positions of every pass are hashed and
    must equal the frozen schedule.

    .. code-block:: python

        run_fit(s, "Original", 0, data, "cuda", progress=progress)["update"]
    """
    fit_dir = s.layout.fit_dir(arm_name, seed)
    fit_dir.mkdir(parents=True, exist_ok=True)
    numerics = configure_determinism(s.v2)
    t = s.v2["train"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    per_pass = data.schedule.slots // eff
    if eff % micro or data.schedule.slots % eff:
        raise ValueError(f"invalid schedule: batch {eff}/{micro}, {data.schedule.slots} slots")
    signature = fit_signature(s, arm_name, seed, passes, data)
    if (fit_dir / "done.json").is_file():
        done = read_json(fit_dir / "done.json")
        if done["signature"] != signature:
            raise RuntimeError(f"{fit_name(arm_name, seed)} was trained under another configuration, data or code")
        return done
    arm = GridArm(s, SYSTEM, seed, passes * per_pass, device)
    state: dict[str, Any] = {"update": 0, "history": [], "trace": [], "wall": 0.0, "delivered": [], "streams": {}}
    resume, keep = fit_dir / "resume.pt", {*map(int, s.r7["training"]["keep_passes"]), passes}
    if resume.is_file():
        if sha256_file(resume) != read_json(resume.with_suffix(".json"))["sha256"]:
            raise RuntimeError(f"{fit_name(arm_name, seed)}: resume.pt differs from its record")
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{fit_name(arm_name, seed)}: resume file from another configuration, data or code")
        arm.model.load_state_dict(ck["model"])
        arm.optimizer.load_state_dict(ck["optimizer"])
        _set_rng_state(ck["rng"])
        state = ck["state"]
    else:
        write_json(fit_dir / "fit.json", {
            "arm": arm_name, "seed": seed, "signature": signature, "init": arm.init, "numerics": numerics,
            "passes": passes,
            "updates_per_pass": per_pass, "horizon": arm.horizon, "microbatch": micro, "effective_batch": eff,
            "optimizer": {k: t[k] for k in ("lr", "min_lr", "weight_decay", "betas")}, "data": data.signature,
            "parameters": sum(p.numel() for p in arm.model.parameters())})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()

    def save(wait: bool = True) -> None:
        if wait and progress is not None:
            ranked = {r["pass"]: r for r in progress.finish()}
            state["history"] = [ranked.get(r["pass"], r) for r in state["history"]]
        pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        if state["trace"]:
            atomic_parquet(pd.DataFrame(state["trace"]), fit_dir / "trace.parquet")
        atomic_torch_save({"signature": signature, "arm": arm_name, "seed": seed, "model": arm.model.state_dict(),
                           "optimizer": arm.optimizer.state_dict(), "rng": _rng_state(), "state": state}, resume)
        write_json(resume.with_suffix(".json"), {"sha256": sha256_file(resume), "update": state["update"],
                                                 "signature": signature, "utc": utc()})

    def observe(index: int) -> None:
        """Losses, ranking and example maps of the state after ``index`` passes."""
        row = {"pass": index, "update": state["update"], "lr": lr_at(s.v2, max(state["update"] - 1, 0), arm.horizon),
               "train_seconds": state["wall"]}
        if index:
            recent = pd.DataFrame(state["trace"][-per_pass:]).drop(columns=["update", "lr"]).mean()
            row |= {f"train_{k}": float(v) for k, v in recent.items()}
            row["images_per_second"] = state["update"] * eff / max(state["wall"], 1e-9)
        if device.startswith("cuda"):
            row |= {"gpu_peak_bytes": int(torch.cuda.max_memory_allocated()),
                    "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        if progress is not None:
            progress.start(arm, row)
        state["history"].append(dict(row))
        if snapshots is not None:
            capture(s, arm, snapshots, fit_dir / "maps" / f"pass-{index}.npz")

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"arm": arm_name, "seed": seed, "status": status, "reason": reason, "update": state["update"],
               "horizon": arm.horizon, "passes": passes, "updates_per_pass": per_pass, "signature": signature,
               "init": arm.init, "streams": state["streams"], "train_seconds": state["wall"], "numerics": numerics}
        if status == "complete":
            path = fit_dir / f"pass-{passes}.pt"
            rec["checkpoint"] = {"path": path.name, "sha256": sha256_file(path)}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            for old in (fit_dir / "status.json", resume, resume.with_suffix(".json")):
                old.unlink(missing_ok=True)
        return rec

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if not state["history"]:
        observe(0)
    elif progress is not None and "val_weak50_ZF" not in state["history"][-1]:
        progress.start(arm, state["history"][-1])       # stopped before the ranking of this pass was saved
    every, ask = int(s.r7["training"]["checkpoint_every_updates"]), int(s.r7["resources"]["pace_check_updates"])
    while state["update"] < arm.horizon:
        index, step = divmod(state["update"], per_pass)
        order = data.schedule.positions(arm_name, seed, index)
        batches = iter(loader(s, data.examples, order[step * eff:].tolist(), device))
        t0, first = time.time(), step
        for _ in range(step, per_pass):
            group = [next(batches) for _ in range(eff // micro)]
            logs = arm.step(group, state["update"])
            state["delivered"] += [int(i) for b in group for i in b["index"]]
            state["trace"].append({"update": state["update"], "lr": arm.optimizer.param_groups[0]["lr"], **logs})
            state["update"] += 1
            u = state["update"]
            if u % per_pass == 0:
                break
            done_here = u % per_pass - first
            reason = "signal" if Stop.flag else "max_updates" if max_updates is not None and u >= max_updates else None
            if reason is None and guard is not None and u % ask == 0 and done_here >= min(ask, 50):
                reason = guard(arm.horizon - u, (time.time() - t0) / done_here)
            # A checkpoint a few updates before the end of a pass would only repeat the one written there.
            if reason or (u % every == 0 and per_pass - u % per_pass > every // 10):
                state["wall"] += time.time() - t0
                save()
                t0, first = time.time(), u % per_pass
            if reason:
                return finish("paused", reason)
        state["wall"] += time.time() - t0
        digest = stream_sha256(np.array(state["delivered"]))
        if digest != data.schedule.digest(arm_name, seed, index):
            raise RuntimeError(f"{fit_name(arm_name, seed)}: pass {index} did not deliver the scheduled frames")
        state["streams"][str(index)], state["delivered"] = digest, []
        observe(index + 1)
        halt = Stop.flag or (max_updates is not None and state["update"] >= max_updates)
        save(wait=halt or state["update"] == arm.horizon)
        if index + 1 in keep:
            keep_state(resume, fit_dir / f"pass-{index + 1}.pt")
        if halt and state["update"] < arm.horizon:
            return finish("paused", "signal" if Stop.flag else "max_updates")
    return finish("complete", "planned_passes")


def keep_state(resume: Path, target: Path) -> None:
    """Keep the present resume file under its own name. Later saves replace ``resume.pt`` and leave this one alone.

    .. code-block:: python

        keep_state(fit_dir / "resume.pt", fit_dir / "pass-2.pt")
    """
    target.unlink(missing_ok=True)
    os.link(resume, target)
    write_json(target.with_suffix(".json"), read_json(resume.with_suffix(".json")))


def snapshot_frames(s: Settings, part: Part) -> dict[str, Any]:
    """Inputs of the few fixed example frames whose maps are kept over the training.

    .. code-block:: python

        snapshot_frames(s, load_part(s, "primary"))["names"]
    """
    positions = pd.read_parquet(s.layout.manifest / "snapshots.parquet")["frame"].to_numpy(np.int64)
    rows = part.frames.iloc[positions]
    return {"inputs": np.stack([np.array(part.windows[i], np.float32) for i in positions]),
            "alphas": rows["alpha_mrad"].to_numpy(np.float64), "names": rows["frame_id"].tolist()}


def load_state(s: Settings, arm: str, seed: int, passes: int = 4) -> dict[str, Any]:
    """The verified final state of a complete fit.

    Raises
    ------
    RuntimeError
        If the fit is incomplete or its file differs from the record.

    .. code-block:: python

        load_state(s, "Mixed", 1)["model"]
    """
    fit_dir = s.layout.fit_dir(arm, seed)
    path = fit_dir / f"pass-{passes}.pt"
    done = read_json(fit_dir / "done.json") if (fit_dir / "done.json").is_file() else None
    if done is None or done["status"] != "complete" or sha256_file(path) != done["checkpoint"]["sha256"]:
        raise RuntimeError(f"{fit_name(arm, seed)}: no verified final checkpoint")
    return torch.load(path, map_location="cpu", weights_only=False)


__all__ = ["FitData", "Progress", "fit_data", "fit_signature", "keep_state", "load_state", "make_fit_data",
           "masked_ranking", "run_fit", "snapshot_frames"]
