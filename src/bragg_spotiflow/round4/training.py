"""One fit of one arm and seed: the E4 schedule with the arm's objective, early stops, exact resume and captures.

The detector trains on ``L_parent + 0.1 L_cov + 0.1 L_cons`` (auxiliary terms only for their arms); ``L_parent`` is the
masked E4 loss on the supervised levels. The strength readout trains on detached features with its own optimizer. Frame
order, batch size, updates, schedule and initial states match E4 of the same seed.

A fit stops at ``stop_epoch`` of the unchanged schedule horizon, so its learning rates and frame order are those of
E4 up to that epoch, and a later call with a larger ``stop_epoch`` continues it exactly.

Files of a fit: ``fit.json``, ``history.csv``, ``epochs/e###.pt`` (+ JSON) and ``captures/e###.npz`` at the capture
and stop epochs, ``resume.pt``, and ``done.json`` or ``status.json``.

.. code-block:: python

    data = FitData(...)
    record = run_fit(s, "M3", spec, 0, data, "cuda", stop_epoch=2, deadline=t_end, pool=pool)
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.loss import denominators, merge_denominators, spotiflow_loss
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.round2.objective import strength_loss
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round3.scoring import counted
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.consistency import consistency_loss
from bragg_spotiflow.round4.coverage import IGNORE, coverage_loss
from bragg_spotiflow.round4.data import Examples, collate
from bragg_spotiflow.round4.models import build_detector, build_readout, initial_hashes, parameter_table
from bragg_spotiflow.round4.predict import predict_table, probe_vectors
from bragg_spotiflow.round4.settings import Settings, code_digest, fit_name, science_sha256, utc
from bragg_spotiflow.train import configure_determinism, epoch_order, lr_at

DIAGNOSTIC_FRAMES = 16          # fixed training frames for gradient norms: the first batch of the first epoch order


@dataclass
class Frames:
    """Inputs, convergence angles and probe indices of some frames with their probe bank (normalized).

    .. code-block:: python

        dev = Frames(x, alphas, ids, bank.normalized(), ["D03-1mrad", ...])
    """

    inputs: np.ndarray
    alphas: np.ndarray
    probe_ids: np.ndarray
    probes: torch.Tensor
    names: list[str] = field(default_factory=list)


@dataclass
class FitData:
    """Everything one fit reads. ``signature`` identifies the data that decide its result.

    .. code-block:: python

        data = FitData(train_set, train_probes, panel_set, panel_frames, panel_ctx, dev, scale, weights, {...})
    """

    train: Examples
    probes: torch.Tensor
    panel: Examples
    panel_frames: Frames
    panel_ctx: SC.Context
    development: Frames
    scale: float
    class_weights: np.ndarray | None
    signature: dict[str, Any]


class Arm:
    """Detector, readout and their optimizers, with the single training step used everywhere.

    .. code-block:: python

        arm = Arm(s, spec, seed=0, horizon=26168, device="cuda", probes=bank.normalized())
        logs = arm.step([batch], update=0)
    """

    def __init__(self, s: Settings, spec: Mapping[str, Any], seed: int, horizon: int, device: str,
                 probes: torch.Tensor, class_weights: np.ndarray | None = None) -> None:
        self.s, self.spec, self.horizon, self.device = s, dict(spec), int(horizon), device
        self.model = build_detector(s, spec, seed)
        self.head = build_readout(s, seed)
        self.init = initial_hashes(self.model, self.head) | {"parameters": parameter_table(self.model, self.head)}
        self.model.to(device).train()
        self.head.to(device).train()
        self.probes = probes.to(device)
        self.weights = None
        if spec["coverage"]:
            if class_weights is None:
                raise ValueError("a coverage arm needs the train class weights")
            self.weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        t = s.v2["train"]
        kw = {"lr": t["lr"], "betas": tuple(t["betas"]), "weight_decay": t["weight_decay"]}
        self.optimizers = [torch.optim.AdamW(m.parameters(), **kw) for m in (self.model, self.head)]

    def to_device(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def denominators(self, batches: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, float]:
        """Valid counts of the effective batch for every mean of the objective."""
        parts = []
        for b in batches:
            d = denominators(b, int(self.spec["levels"])) | {"centers": float(len(b["center_u"]))}
            d["coverage"] = float((b["coverage"] != IGNORE).sum()) if self.spec["coverage"] else 0.0
            d["consistency"] = float(len(b["cons_ref"])) if "cons_ref" in b else 0.0
            parts.append(d)
        return merge_denominators(parts)

    def losses(self, batch: Mapping[str, torch.Tensor], den: Mapping[str, float]) -> dict[str, torch.Tensor]:
        """Loss terms of one microbatch: ``detector`` (``L_parent``), ``coverage``, ``consistency``, ``strength``
        and ``loss`` (the detector objective plus the separate readout loss)."""
        levels = int(self.spec["levels"])
        vector = probe_vectors(self.model, self.probes, batch["probe_id"]) if self.model.needs_probe else None
        out, features = self.model(batch["img"], batch["angle"], vector, supervised=levels)
        lc = self.s.v2["loss"]
        parts = spotiflow_loss(out, batch, lc["pos_weight"], lc["positive_threshold"], 0.0, lc["dice_eps"], den)
        terms = {k: parts[k] for k in ("heatmap", "flow", *(f"heatmap_lv{v}" for v in range(levels)))}
        terms["detector"] = parts["base"]
        objective = parts["base"]
        if self.spec["coverage"]:
            terms["coverage"] = coverage_loss(self.model.coverage_head(features).float(), batch["coverage"],
                                              self.weights, den["coverage"])
            objective = objective + float(self.s.r4["coverage"]["weight"]) * terms["coverage"]
        if self.spec["consistency"]:
            cc = self.s.r4["consistency"]
            terms["consistency"] = consistency_loss(out["heatmaps"][0], batch, den["consistency"], float(cc["beta_px"]),
                                                    float(cc["temperature"]), int(cc["window"]))
            objective = objective + float(cc["weight"]) * terms["consistency"]
        # Detached: no strength gradient reaches the detector.
        terms["strength"] = strength_loss(self.head(features.detach()), batch,
                                          float(self.s.r3["strength"]["smooth_l1_beta"]), den["centers"])
        terms["loss"] = objective + terms["strength"]
        return terms

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch: accumulate, step both optimizers, return the logged terms and supports."""
        den = self.denominators(microbatches)
        lr = lr_at(self.s.v2, update, self.horizon)
        for o in self.optimizers:
            for g in o.param_groups:
                g["lr"] = lr
            o.zero_grad(set_to_none=True)
        logs: dict[str, torch.Tensor] = {}
        for batch in microbatches:
            terms = self.losses(self.to_device(batch), den)
            terms["loss"].backward()
            for k, v in terms.items():
                logs[k] = logs.get(k, 0.0) + v.detach()
        values = {k: float(v) for k, v in zip(logs, torch.stack(list(logs.values())).tolist(), strict=True)}
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"{self.spec['arm']}: non-finite loss at update {update}: {values}")
        for o in self.optimizers:
            o.step()
        values |= {"support_coverage_px": den["coverage"], "support_consistency": den["consistency"]}
        return values

    def gradient_norms(self, batch: Mapping[str, torch.Tensor]) -> dict[str, float]:
        """Detector gradient norm of each objective term on a fixed batch (running batch statistics, no update)."""
        self.model.eval()
        b = self.to_device(batch)
        terms = self.losses(b, self.denominators([b]))
        params = [p for p in self.model.parameters() if p.requires_grad]
        out = {}
        for name in ("detector", "coverage", "consistency"):
            if name not in terms:
                continue
            grads = torch.autograd.grad(terms[name], params, retain_graph=True, allow_unused=True)
            out[f"grad_{name}"] = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))
        self.model.train()
        return out


def loader(s: Settings, dataset: Examples, order: Sequence[int], device: str, workers: int | None = None
           ) -> torch.utils.data.DataLoader:
    """Microbatches of the dataset rows in the given order.

    .. code-block:: python

        loader(s, data.train, order.tolist(), "cuda")
    """
    t = s.v2["train"]
    return torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, list(map(int, order))),
                                       batch_size=int(t["microbatch"]),
                                       num_workers=int(t["num_workers"] if workers is None else workers),
                                       collate_fn=collate, pin_memory=device.startswith("cuda"))


def panel_point(s: Settings, arm: Arm, data: FitData, pool: Executor | None) -> dict[str, float]:
    """Validation detector loss, count AP and weak recall at the FP budget on the fixed panel.

    .. code-block:: python

        panel_point(s, arm, data, pool)["val_weak50"]
    """
    f, budget = data.panel_frames, float(s.r4["evaluation"]["budget"])
    maxima = predict_table(s, arm.model, arm.head, f.inputs, f.alphas, f.probe_ids, f.probes, arm.device, pool)
    ev = SC.match_events(s, data.panel_ctx, maxima, pool=pool)
    point = SC.ranking(data.panel_ctx, ev).point(budget)
    family = data.panel_ctx.frames["family"].to_numpy()
    ap = MT.ranked_point(counted(ev, family), data.panel_ctx.refs, data.panel_ctx.n_families)["ap"]
    totals: dict[str, float] = {}
    n = 0
    arm.model.eval()
    arm.head.eval()
    with torch.no_grad():
        for b in loader(s, data.panel, range(len(data.panel)), arm.device, workers=0):
            b = arm.to_device(b)
            terms = arm.losses(b, arm.denominators([b]))
            for k, v in terms.items():
                if k != "consistency":      # the panel has no teacher targets
                    totals[k] = totals.get(k, 0.0) + float(v) * len(b["img"])
            n += len(b["img"])
    arm.model.train()
    arm.head.train()
    return {"val_ap": ap, "val_weak50": point["y"], "val_weak50_supported": point["supported"],
            **{f"val_{k}": v / n for k, v in totals.items()}}


@torch.no_grad()
def capture(s: Settings, arm: Arm, frames: Frames, path: Path) -> None:
    """Finest logits (and gate weights, coverage classes) of the development panel, float16.

    .. code-block:: python

        capture(s, arm, data.development, fit_dir / "captures" / "e004.npz")
    """
    device = arm.device
    arm.model.eval()
    logits, gates, classes = [], [], []
    bank = frames.probes.to(device)
    for a in range(0, len(frames.inputs), 8):
        x = torch.from_numpy(np.array(frames.inputs[a:a + 8], np.float32))[:, None].to(device)
        angle = torch.as_tensor(frames.alphas[a:a + 8].astype(np.float32), device=device)
        vector = None
        if arm.model.needs_probe:
            vector = probe_vectors(arm.model, bank, torch.as_tensor(frames.probe_ids[a:a + 8], device=device))
        out, features = arm.model(x, angle, vector, supervised=1)
        logits.append(out["heatmaps"][0][:, 0].float().cpu().numpy().astype(np.float16))
        if arm.model.compact:
            gates.append(arm.model.gate_weights.float().cpu().numpy().astype(np.float16))
        if arm.model.coverage_head is not None:
            classes.append(arm.model.coverage_head(features).argmax(1).cpu().numpy().astype(np.uint8))
    arm.model.train()
    arrays = {"names": np.array(frames.names), "logits": np.concatenate(logits)}
    if gates:
        arrays["gates"] = np.concatenate(gates)
    if classes:
        arrays["coverage"] = np.concatenate(classes)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def fit_signature(s: Settings, spec: Mapping[str, Any], seed: int, data: FitData) -> str:
    """Identity of a fit: science, architecture, seed, schedule, data and training code.

    .. code-block:: python

        fit_signature(s, spec, 0, data)
    """
    return json_sha256({"science": science_sha256(s), "spec": dict(spec), "seed": int(seed),
                        "epochs": int(s.r4["schedule"]["epochs"]), "data": data.signature, "scale": data.scale,
                        "code": code_digest("training")})


def run_fit(s: Settings, name: str, spec: Mapping[str, Any], seed: int, data: FitData, device: str, *,
            stop_epoch: int | None = None, deadline: float | None = None, pool: Executor | None = None,
            max_updates: int | None = None) -> dict[str, Any]:
    """Train (or resume) one fit up to ``stop_epoch`` of the scheduled epochs (all of them by default).

    Returns ``done.json`` (``complete``) or ``status.json`` (``paused``: signal, deadline or, in tests,
    ``max_updates``). A paused or stopped fit continues exactly where it stopped.

    .. code-block:: python

        run_fit(s, "M1", arm_spec(s, "M1"), 1, data, "cuda", stop_epoch=2, deadline=t_end)["status"]
    """
    fit_dir = s.layout.fits / fit_name(name, seed)
    fit_dir.mkdir(parents=True, exist_ok=True)
    numerics = configure_determinism(s.v2)
    t = s.v2["train"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    epochs = int(s.r4["schedule"]["epochs"])
    stop_epoch = epochs if stop_epoch is None else int(stop_epoch)
    n_train = len(data.train)
    per_epoch = n_train // eff
    if eff % micro or per_epoch < 1:
        raise ValueError(f"invalid schedule: batch {eff}/{micro}, {per_epoch} updates per epoch")
    signature = fit_signature(s, spec, seed, data)
    if (fit_dir / "done.json").is_file():
        rec = read_json(fit_dir / "done.json")
        if rec["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name} was trained under another configuration, data or code")
        if rec["epochs_completed"] >= stop_epoch:
            return rec
    arm = Arm(s, spec, seed, epochs * per_epoch, device, data.probes, data.class_weights)
    state: dict[str, Any] = {"update": 0, "history": [], "sums": {}, "count": 0, "wall": 0.0, "orders": {},
                             "first_batch": None}
    resume = fit_dir / "resume.pt"
    if resume.is_file():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name}: resume file from another configuration, data or code")
        arm.model.load_state_dict(ck["model"])
        arm.head.load_state_dict(ck["head"])
        for o, sd in zip(arm.optimizers, ck["optimizers"], strict=True):
            o.load_state_dict(sd)
        state = ck["state"]
        _set_rng_state(ck["rng"])
    else:
        write_json(fit_dir / "fit.json", {
            "arm": name, "seed": seed, "spec": dict(spec), "signature": signature, "init": arm.init,
            "numerics": numerics, "scale": data.scale, "updates_per_epoch": per_epoch, "epochs": epochs,
            "horizon": arm.horizon, "train_frames": n_train, "data": data.signature})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "slurm_job_id": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()
    diagnostic = None

    def save_resume() -> None:
        atomic_torch_save({"signature": signature, "model": arm.model.state_dict(), "head": arm.head.state_dict(),
                           "optimizers": [o.state_dict() for o in arm.optimizers], "state": state,
                           "rng": _rng_state()}, resume)

    def record_epoch(epoch: int) -> None:
        nonlocal diagnostic
        t0 = time.time()
        if diagnostic is None:
            first = epoch_order(s.v2, seed, 0, n_train)[:DIAGNOSTIC_FRAMES]
            diagnostic = collate([data.train[int(i)] for i in first])
        row = {"epoch": epoch, "update": state["update"], "lr": lr_at(s.v2, state["update"] - 1, arm.horizon),
               **{f"train_{k}": v / state["count"] for k, v in state["sums"].items()},
               **panel_point(s, arm, data, pool), **arm.gradient_norms(diagnostic),
               "train_seconds_cumulative": state["wall"]}
        if epoch in s.r4["schedule"]["capture_epochs"] or epoch == stop_epoch:
            path = fit_dir / "epochs" / f"e{epoch:03d}.pt"
            atomic_torch_save({"model": arm.model.state_dict(), "head": arm.head.state_dict(), "arm": name,
                               "spec": dict(spec), "seed": seed, "update": state["update"], "scale": data.scale,
                               "signature": signature}, path)
            write_json(path.with_suffix(".json"), {"sha256": sha256_file(path), "epoch": epoch, "signature": signature,
                                                   "update": state["update"],
                                                   "detector_sha256": state_sha256(arm.model)})
            capture(s, arm, data.development, fit_dir / "captures" / f"e{epoch:03d}.npz")
        row["record_seconds"] = time.time() - t0
        if device.startswith("cuda"):
            row["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
        state["history"].append(row)
        state["sums"], state["count"] = {}, 0
        pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        save_resume()

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"arm": name, "seed": seed, "status": status, "reason": reason, "update": state["update"],
               "epochs_completed": state["update"] // per_epoch, "updates_per_epoch": per_epoch, "epochs": epochs,
               "signature": signature, "init": arm.init, "orders": state["orders"],
               "first_batch_sha256": state["first_batch"], "train_seconds": state["wall"], "numerics": numerics,
               "seconds_per_update": state["wall"] / max(1, state["update"])}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            (fit_dir / "status.json").unlink(missing_ok=True)
            if stop_epoch == epochs:          # an early stop keeps the optimizer state to continue from
                resume.unlink(missing_ok=True)
        return rec

    every = int(s.r4["schedule"].get("checkpoint_every_updates", s.v2["train"]["checkpoint_every_updates"]))
    while state["update"] < stop_epoch * per_epoch:
        epoch, step = divmod(state["update"], per_epoch)
        order = epoch_order(s.v2, seed, epoch, n_train)
        state["orders"][str(epoch)] = json_sha256(order.tolist())
        it = iter(loader(s, data.train, order[step * eff:], device))
        t0 = time.time()
        for _ in range(step, per_epoch):
            batches = [next(it) for _ in range(eff // micro)]
            if state["first_batch"] is None:
                state["first_batch"] = json_sha256([b["index"].tolist() for b in batches])
            logs = arm.step(batches, state["update"])
            state["update"] += 1
            state["count"] += 1
            for k, v in logs.items():
                state["sums"][k] = state["sums"].get(k, 0.0) + v
            u = state["update"]
            if u % per_epoch == 0:
                break
            late = deadline is not None and time.time() >= deadline
            stop = Stop.flag or late or (max_updates is not None and u >= max_updates)
            if u % every == 0 or stop:
                state["wall"] += time.time() - t0
                save_resume()
                t0 = time.time()
            if stop:
                return finish("paused", "signal" if Stop.flag else "deadline" if late else "max_updates")
        state["wall"] += time.time() - t0
        record_epoch(state["update"] // per_epoch)
    return finish("complete", "planned_epochs")


def checkpoint_at(s: Settings, arm: str, seed: int, epoch: int) -> Path:
    """The verified checkpoint a fit saved at the end of ``epoch``.

    Raises
    ------
    RuntimeError
        If the fit has not reached the epoch or the checkpoint differs from its record.

    .. code-block:: python

        checkpoint_at(s, "M4", 0, 2)
    """
    fit_dir = s.layout.fits / fit_name(arm, seed)
    path = fit_dir / "epochs" / f"e{epoch:03d}.pt"
    if not path.is_file() or not (fit_dir / "fit.json").is_file():
        raise RuntimeError(f"{fit_dir.name}: no checkpoint of epoch {epoch}")
    meta = read_json(path.with_suffix(".json"))
    if meta["signature"] != read_json(fit_dir / "fit.json")["signature"] or sha256_file(path) != meta["sha256"]:
        raise RuntimeError(f"{fit_dir.name}: the checkpoint of epoch {epoch} differs from its record")
    return path
