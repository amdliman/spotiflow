"""Six paired fits: E4, E5 and E6 with seeds 0 and 1, one fixed schedule, exact resume.

The three arms of a seed start from the same detector and readout state, see the same frame order, take the same
number of updates on one cosine schedule and are scored at the same epochs. No arm stops early and no epoch is
picked: the common final update is evaluated. The strength readout trains on detached features with its own optimizer,
so it cannot change the detector.

Files of a fit: ``fit.json``, ``history.csv``, ``epochs/e###.pt`` with JSON sidecars, ``resume.pt``, ``status.json``
or ``done.json``.

.. code-block:: python

    data = load_training_data(s)
    run_arm(s, data, "E6", 0, epochs=8, device="cuda", deadline=t_end, pool=pool)
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.inputs import open_inputs
from bragg_spotiflow.loss import merge_denominators
from bragg_spotiflow.model import build_model, state_sha256, stream_seed
from bragg_spotiflow.round2.network import forward_shared, strength_head
from bragg_spotiflow.round2.objective import strength_loss
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round3 import scoring as SC
from bragg_spotiflow.round3.batches import Round3Dataset, collate_round3
from bragg_spotiflow.round3.frames import Labels, load_labels, load_manifest, split_frames, take_frames
from bragg_spotiflow.round3.maxima import select
from bragg_spotiflow.round3.objective import round3_denominators, round3_loss
from bragg_spotiflow.round3.predict import spotiflow_table
from bragg_spotiflow.round3.settings import Settings, round3_sha256, utc
from bragg_spotiflow.train import configure_determinism, epoch_order, lr_at, source_digest, validation_subset

MODULES = ("batches.py", "objective.py", "training.py", "predict.py", "maxima.py")


def training_digest() -> str:
    """Hash of the code that determines a fit: v2's training path, the reused Round 2 modules and Round 3's own.

    .. code-block:: python

        training_digest()[:12]
    """
    here = Path(__file__).resolve().parent
    return json_sha256([source_digest(), {n: sha256_file(here / n) for n in MODULES},
                        {n: sha256_file(here.parent / "round2" / n) for n in ("network.py", "objective.py")}])


@dataclass
class TrainingData:
    """Training inputs and labels, the fixed learning-curve panel and the strength scale (shared by all fits)."""

    n_train: int
    order_sha256: str
    train_set: Round3Dataset
    panel_set: Round3Dataset
    panel: Labels
    panel_refs: pd.DataFrame
    panel_inputs: np.ndarray
    scale: float


def fit_strength_scale(labels: Labels) -> dict[str, Any]:
    """Median strictly positive ``I_G`` of the training peaks.

    .. code-block:: python

        fit_strength_scale(load_labels(s, "train"))["scale"]
    """
    x = np.asarray(labels.cache.array("peak_strength"), np.float64)
    if labels.split != "train" or not (x > 0).any():
        raise ValueError("the strength scale comes from positive training strengths")
    return {"split": "train", "scale": float(np.median(x[x > 0])), "references": len(x),
            "zero_strength": int((x <= 0).sum()), "label_sha256": labels.cache.record["label_sha256"]}


def load_training_data(s: Settings) -> TrainingData:
    """Memory-mapped training split and the fixed validation panel.

    .. code-block:: python

        data = load_training_data(s)
    """
    manifest = load_manifest(s)
    train, val = split_frames(manifest, "train"), split_frames(manifest, "validation")
    scale = float(read_json(s.layout.root / "strength_scale.json")["scale"])
    labels, validation = load_labels(s, "train", train), load_labels(s, "validation", val)
    return assemble(s, labels, open_inputs(s.layout, "train", train), validation,
                    open_inputs(s.layout, "validation", val), scale)


def assemble(s: Settings, train: Labels, train_inputs: np.ndarray, validation: Labels, val_inputs: np.ndarray,
             scale: float) -> TrainingData:
    """Datasets and panel tables of a job from loaded splits.

    .. code-block:: python

        data = assemble(s, train, x_train, validation, x_val, 0.02)
    """
    positions = validation_subset(s.v2, validation.frames)
    panel = take_frames(validation, positions)
    e = s.v2["evaluation"]
    return TrainingData(
        len(train.frames), json_sha256(train.frames["frame_id"].tolist()),
        Round3Dataset(train_inputs, train, s.r3, s.v2, scale),
        Round3Dataset(val_inputs, validation, s.r3, s.v2, scale, positions), panel,
        SC.reference_attributes(panel.references, panel.frames, e["weak_percentile"], e["strong_percentile"]),
        np.asarray(val_inputs[positions]), scale)


class Arm:
    """Detector, detached strength readout and their optimizers, with the single training step used everywhere.

    .. code-block:: python

        arm = Arm(s, "E5", seed=0, horizon=26168, device="cuda")
        logs = arm.step([batch], update=0)
    """

    def __init__(self, s: Settings, name: str, seed: int, horizon: int, device: str) -> None:
        self.s, self.name, self.horizon, self.device = s, name, int(horizon), device
        self.rule, self.weak_pct = s.r3["arms"][name], float(s.v2["evaluation"]["weak_percentile"])
        self.model, init = build_model(s.v2, "random", seed)
        head_seed = stream_seed(s.v2["experiment_id"], seed, "strength_head", s.r3["experiment_id"])
        self.head = strength_head(int(self.model._backbone.out_channels_list[0]), int(s.r3["strength"]["hidden"]),
                                  head_seed)
        self.init = {"detector_sha256": init["state_sha256"], "head_sha256": state_sha256(self.head),
                     "init_seed": init["init_seed"], "head_seed": head_seed, "parameters": init["parameters"]}
        self.model.to(device).train()
        self.head.to(device).train()
        t = s.v2["train"]
        kw = {"lr": t["lr"], "betas": tuple(t["betas"]), "weight_decay": t["weight_decay"]}
        self.optimizers = [torch.optim.AdamW(m.parameters(), **kw) for m in (self.model, self.head)]

    def losses(self, batch: Mapping[str, torch.Tensor], den: Mapping[str, float]
               ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Detector loss parts, readout loss and shared features of one microbatch."""
        out, features = forward_shared(self.model, batch["img"])
        parts = round3_loss(out, batch, self.rule, self.weak_pct, self.s.v2["loss"], den)
        # Detached: no strength gradient reaches the detector.
        readout = strength_loss(self.head(features.detach()), batch, float(self.s.r3["strength"]["smooth_l1_beta"]),
                                den["centers"])
        return parts, readout, features

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch: accumulate, check finite losses, step both optimizers; returns the logged terms."""
        den = merge_denominators([round3_denominators(mb, 4) for mb in microbatches])
        lr = lr_at(self.s.v2, update, self.horizon)
        for o in self.optimizers:
            for g in o.param_groups:
                g["lr"] = lr
            o.zero_grad(set_to_none=True)
        logs: dict[str, float] = {}
        for mb in microbatches:
            mb = {k: v.to(self.device, non_blocking=True) for k, v in mb.items()}
            parts, readout, _ = self.losses(mb, den)
            (parts["loss"] + readout).backward()
            for k, v in (parts | {"strength": readout}).items():
                logs[k] = logs.get(k, 0.0) + float(v.detach())
        if not all(math.isfinite(v) for v in logs.values()):
            raise FloatingPointError(f"{self.name}: non-finite loss at update {update}: {logs}")
        for o in self.optimizers:
            o.step()
        return logs


def loader(s: Settings, dataset: Any, positions: Sequence[int], device: str) -> torch.utils.data.DataLoader:
    """Microbatches of the given dataset rows in the given order.

    .. code-block:: python

        loader(s, data.train_set, order.tolist(), "cuda")
    """
    t = s.v2["train"]
    return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, list(map(int, positions))),
                                       batch_size=int(t["microbatch"]), num_workers=int(t["num_workers"]),
                                       collate_fn=collate_round3, pin_memory=device.startswith("cuda"))


def panel_point(s: Settings, arm: Arm, data: TrainingData, pool: Executor | None) -> dict[str, float]:
    """Loss components, count AP, IR-AP and weak recall within 50 FP per frame on the panel at the controlled NMS.

    .. code-block:: python

        panel_point(s, arm, data, pool)["val_weak_recall"]
    """
    e, frames = s.r3["evaluation"], data.panel.frames
    table = spotiflow_table(s, arm.model, arm.head, data.panel_inputs, frames["alpha_mrad"].to_numpy(), arm.device,
                            pool, int(s.r3["training"]["panel_batch"]))
    cand = SC.ranked(select(table, float(s.r3["decode"]["controlled_nms_px"])), "score")
    ev = SC.match_split(cand, data.panel_refs, data.panel.unresolved, len(frames), e["match_radius_px"],
                        e["ignore_radius_px"], pool)
    point = SC.summarize(ev, data.panel_refs, frames, [e["primary_mark"]])
    mark = point["marks"][f"{e['primary_mark']:g}"]
    totals: dict[str, float] = {}
    arm.model.eval()
    arm.head.eval()
    with torch.no_grad():
        for b in loader(s, data.panel_set, range(len(data.panel_set)), arm.device):
            b = {k: v.to(arm.device, non_blocking=True) for k, v in b.items()}
            parts, readout, _ = arm.losses(b, round3_denominators(b, 4))
            for name, v in (parts | {"strength": readout}).items():
                totals[name] = totals.get(name, 0.0) + float(v) * len(b["img"])
    arm.model.train()
    arm.head.train()
    return {"val_ap": point["ap"], "val_irap": point["irap"], "val_weak_recall": mark["weak_recall"],
            "val_recall": mark["recall"], "val_fp_per_frame": mark["fp_per_frame"], "val_threshold": mark["threshold"],
            "val_candidates_per_frame": len(cand) / len(frames),
            **{f"val_{k}": v / len(frames) for k, v in totals.items()}}


def run_arm(s: Settings, data: TrainingData, name: str, seed: int, epochs: int, device: str, *,
            deadline: float | None = None, pool: Executor | None = None, max_updates: int | None = None
            ) -> dict[str, Any]:
    """Train (or resume) one fit for exactly ``epochs`` epochs.

    Returns the record of ``done.json`` (``complete``) or ``status.json`` (``paused``: signal, deadline or, in tests,
    ``max_updates``). A paused fit continues exactly where it stopped.

    .. code-block:: python

        run_arm(s, data, "E4", 1, epochs=8, device="cuda", deadline=t_end, pool=pool)["status"]
    """
    fit_dir = s.layout.fits / f"{name}-s{seed}"
    fit_dir.mkdir(parents=True, exist_ok=True)
    numerics = configure_determinism(s.v2)
    t = s.v2["train"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    per_epoch = data.n_train // eff
    if eff % micro or per_epoch < 1 or epochs < 1:
        raise ValueError(f"invalid schedule: batch {eff}/{micro}, {per_epoch} updates per epoch, {epochs} epochs")
    signature = json_sha256({"round3": round3_sha256(s), "arm": name, "seed": seed, "epochs": epochs,
                             "train_frames": data.order_sha256, "scale": data.scale, "code": training_digest()})
    if (fit_dir / "done.json").is_file():
        rec = read_json(fit_dir / "done.json")
        if rec["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name} was trained under another configuration, schedule or code")
        return rec
    arm = Arm(s, name, seed, epochs * per_epoch, device)
    state: dict[str, Any] = {"update": 0, "history": [], "sums": {}, "count": 0, "wall": 0.0, "orders": {}}
    resume = fit_dir / "resume.pt"
    if resume.is_file():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name}: resume file from another configuration, schedule or code")
        arm.model.load_state_dict(ck["model"])
        arm.head.load_state_dict(ck["head"])
        for o, sd in zip(arm.optimizers, ck["optimizers"], strict=True):
            o.load_state_dict(sd)
        state = ck["state"]
        _set_rng_state(ck["rng"])
    else:
        write_json(fit_dir / "fit.json", {"arm": name, "seed": seed, "signature": signature, "init": arm.init,
                                          "rule": arm.rule, "numerics": numerics, "scale": data.scale,
                                          "updates_per_epoch": per_epoch, "epochs": epochs, "horizon": arm.horizon,
                                          "train_frames": data.n_train, "panel_frames": len(data.panel.frames)})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "slurm_job_id": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()

    def save_resume() -> None:
        atomic_torch_save({"signature": signature, "model": arm.model.state_dict(), "head": arm.head.state_dict(),
                           "optimizers": [o.state_dict() for o in arm.optimizers], "state": state,
                           "rng": _rng_state()}, resume)

    def record_point(epoch: int) -> None:
        # Learning-curve row; training terms are means since the previous row. The epoch's weights are kept.
        t0 = time.time()
        row = {"epoch": epoch, "update": state["update"], "lr": lr_at(s.v2, max(0, state["update"] - 1), arm.horizon),
               **{f"train_{k}": v / state["count"] for k, v in state["sums"].items()},
               **panel_point(s, arm, data, pool), "train_seconds_cumulative": state["wall"]}
        if epoch:
            path = fit_dir / "epochs" / f"e{epoch:03d}.pt"
            atomic_torch_save({"model": arm.model.state_dict(), "head": arm.head.state_dict(), "arm": name,
                               "seed": seed, "update": state["update"], "scale": data.scale,
                               "signature": signature}, path)
            write_json(path.with_suffix(".json"), {"sha256": sha256_file(path), "epoch": epoch, "signature": signature,
                                                   "update": state["update"],
                                                   "detector_sha256": state_sha256(arm.model)})
        row["val_seconds"] = time.time() - t0
        if device.startswith("cuda"):
            row["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
        state["history"].append(row)
        state["sums"], state["count"] = {}, 0
        pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        save_resume()

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"arm": name, "seed": seed, "status": status, "reason": reason, "update": state["update"],
               "epochs_completed": state["update"] // per_epoch, "updates_per_epoch": per_epoch, "epochs": epochs,
               "signature": signature, "init": arm.init, "orders": state["orders"], "train_seconds": state["wall"],
               "numerics": numerics}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            (fit_dir / "status.json").unlink(missing_ok=True)
        return rec

    if not state["history"]:
        record_point(0)
    while state["update"] < epochs * per_epoch:
        epoch, step = divmod(state["update"], per_epoch)
        order = epoch_order(s.v2, seed, epoch, data.n_train)
        state["orders"][str(epoch)] = json_sha256(order.tolist())
        it = iter(loader(s, data.train_set, order[step * eff:], device))
        t0 = time.time()
        for _ in range(step, per_epoch):
            logs = arm.step([next(it) for _ in range(eff // micro)], state["update"])
            state["update"] += 1
            state["count"] += 1
            for k, v in logs.items():
                state["sums"][k] = state["sums"].get(k, 0.0) + v
            u = state["update"]
            if u % per_epoch == 0:
                break
            if u % int(s.r3["training"]["checkpoint_every_updates"]) == 0:
                save_resume()
            late = deadline is not None and time.time() >= deadline
            if Stop.flag or late or (max_updates is not None and u >= max_updates):
                state["wall"] += time.time() - t0
                save_resume()
                return finish("paused", "signal" if Stop.flag else "deadline" if late else "max_updates")
        state["wall"] += time.time() - t0
        record_point(state["update"] // per_epoch)
    return finish("complete", "planned_epochs")
