"""One detector fit of Round 6: the Round 5 baseline training with four or sixteen supervised outputs.

Both systems of a seed share the initialization, the example order, the optimizer, the schedule and every numerical
setting. The twelve extra targets are made on the device, so the data loader is the same for both.

Files of a fit: ``fit.json``, ``history.csv``, ``epochs/e###.pt`` (+ JSON) and ``captures/e###.npz`` at the capture
epochs, ``resume.pt`` (+ JSON) every 500 updates and at every epoch end, ``done.json`` or ``status.json``.

.. code-block:: python

    run_fit(s, "MS16", 0, 4, data, "cuda", panel=panel, guard=guard)["status"]
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.loss import denominators, merge_denominators
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round5.data import Assets, DetectorExamples
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round5.training import FitData, Panel, capture, fit_data, loader
from bragg_spotiflow.round6.grids import FINE, Grids, anchor_bitmap, coefficients
from bragg_spotiflow.round6.loss import grid_loss
from bragg_spotiflow.round6.network import LEVELS, predict_grids
from bragg_spotiflow.round6.settings import Settings, code_digest, fit_name, science_sha256, utc
from bragg_spotiflow.train import configure_determinism, epoch_order, lr_at

BASELINE = "B0"                                # the Round 5 detector whose targets and data both systems use


class GridExamples(DetectorExamples):
    """The B0 example of a frame with the bitmap of its accepted anchors, from which extra masks are made.

    .. code-block:: python

        GridExamples(s, inputs, labels, detector_spec(s, "B0"), positions)[0]["anchors"].shape     # (1, 256, 256)
    """

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        item = super().__getitem__(k)
        points = self.cache.frame(int(self.positions[k]))[0]
        return item | {"anchors": torch.from_numpy(anchor_bitmap(np.asarray(points, np.float32))[None])}


def grid_data(s: Settings, assets: Assets) -> FitData:
    """Training frames, validation panel and development frames of B0, with anchors.

    .. code-block:: python

        len(grid_data(s, Assets(s)).train)        # 47175
    """
    data, spec = fit_data(s, assets, BASELINE), detector_spec(s, BASELINE)
    return replace(data, train=GridExamples(s, assets.inputs("train"), assets.labels("train"), spec,
                                            data.train.positions),
                   panel=GridExamples(s, assets.inputs("validation"), assets.labels("validation"), spec,
                                      data.panel.positions))


class GridArm:
    """A detector with its optimizer and the one training step of both systems.

    .. code-block:: python

        arm = GridArm(s, "MS16", seed=0, horizon=4 * 2948, device="cuda")
        logs = arm.step([batch], update=0)
    """

    def __init__(self, s: Settings, system: str, seed: int, horizon: int, device: str, path: str = "feature") -> None:
        self.s, self.system, self.seed, self.horizon = s, system, int(seed), int(horizon)
        self.device, self.path = device, path
        self.coefficients = coefficients(s.r6, system)
        self.grids = Grids.build(s.r6["grids"], device)
        self.sides = [r.side for r in self.grids.extra if r.side in self.coefficients]
        self.model = detector_model(s, seed)
        self.init = {"unet": self.model.info["unet_sha256"], "detector": state_sha256(self.model)}
        self.model.to(device).train()
        t = s.v2["train"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                           weight_decay=t["weight_decay"])

    def to_device(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def extra_targets(self, batch: Mapping[str, torch.Tensor]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Targets and masks of the supervised extra outputs of a batch on the device."""
        if not self.sides:
            return {}
        return self.grids.targets(batch["heatmap_lv0"], batch["valid_lv0"], batch["anchors"], self.sides)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        return predict_grids(self.model, batch["img"], batch["angle"], self.grids, self.sides, self.path)

    def losses(self, out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], den: Mapping[str, Any],
               extra: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None) -> dict[str, torch.Tensor]:
        """Loss terms of a microbatch; without ``extra`` the batch is a whole effective batch."""
        if extra is None:
            extra = self.extra_targets(batch)
            den = dict(den) | {f"n{k}": v.sum() for k, (_, v) in extra.items()}
        cfg = self.s.v2["loss"]
        return grid_loss(out, batch, den, extra, self.coefficients, float(cfg["pos_weight"]),
                         float(cfg["positive_threshold"]))

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch: accumulate, step the optimizer and return the logged terms."""
        den: dict[str, Any] = merge_denominators([denominators(b, LEVELS) for b in microbatches])
        # Every mask is needed before the first backward pass: the divisor counts the whole effective batch.
        ready = [(b, self.extra_targets(b)) for b in map(self.to_device, microbatches)]
        den |= {f"n{k}": torch.stack([extra[k][1].sum() for _, extra in ready]).sum() for k in self.sides}
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(self.s.v2, update, self.horizon)
        self.optimizer.zero_grad(set_to_none=True)
        logs: dict[str, Any] = {}
        for batch, extra in ready:
            terms = self.losses(self.forward(batch), batch, den, extra)
            terms["loss"].backward()
            for k, v in terms.items():
                logs[k] = logs.get(k, 0.0) + v.detach()
        values = dict(zip(logs, torch.stack(list(logs.values())).tolist(), strict=True))
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"{self.system}-s{self.seed}: non-finite loss at update {update}: {values}")
        self.optimizer.step()
        return values


def captured_epochs(s: Settings, epochs: int) -> list[int]:
    """Epochs with a kept checkpoint and maps of the development frames.

    .. code-block:: python

        captured_epochs(s, 4)      # [1, 2, 4]
    """
    return sorted({e for e in s.r6["capture_epochs"] if e <= epochs} | {epochs})


def fit_signature(s: Settings, system: str, seed: int, epochs: int, path: str, data: FitData) -> str:
    """Identity of a fit: science, system, seed, schedule, resizing path, data and training code.

    .. code-block:: python

        fit_signature(s, "MS16", 0, 4, "feature", data)
    """
    return json_sha256({"science": science_sha256(s), "system": system, "seed": int(seed), "epochs": int(epochs),
                        "path": path, "data": data.signature, "code": code_digest("training")})


def run_fit(s: Settings, system: str, seed: int, epochs: int, data: FitData, device: str, *, panel: Panel,
            path: str = "feature", guard: Callable[[int, float], str | None] | None = None,
            max_updates: int | None = None) -> dict[str, Any]:
    """Train or resume one fit over the full cosine schedule of ``epochs``.

    ``guard(updates_left, seconds_per_update)`` is asked now and then; a reason makes the fit save its state and pause.
    Returns ``done.json`` (``complete``) or ``status.json`` (``paused``). A paused fit continues exactly where it
    stopped.

    .. code-block:: python

        run_fit(s, "MS4", 2, 4, data, "cuda", panel=panel)["update"]        # 11792
    """
    fit_dir = s.layout.fits / fit_name(system, seed)
    (fit_dir / "epochs").mkdir(parents=True, exist_ok=True)
    numerics = configure_determinism(s.v2)
    t = s.v2["train"]
    eff, micro, n_train = int(t["effective_batch"]), int(t["microbatch"]), len(data.train)
    per_epoch = n_train // eff
    if eff % micro or per_epoch < 1:
        raise ValueError(f"invalid schedule: batch {eff}/{micro}, {per_epoch} updates per epoch")
    signature = fit_signature(s, system, seed, epochs, path, data)
    if (fit_dir / "done.json").is_file():
        done = read_json(fit_dir / "done.json")
        if done["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name} was trained under another configuration, data or code")
        return done
    arm = GridArm(s, system, seed, epochs * per_epoch, device, path)
    state: dict[str, Any] = {"update": 0, "history": [], "sums": {}, "count": 0, "wall": 0.0, "orders": {},
                             "cursor": None}
    resume, keep = fit_dir / "resume.pt", captured_epochs(s, epochs)
    if resume.is_file():
        if sha256_file(resume) != read_json(resume.with_suffix(".json"))["sha256"]:
            raise RuntimeError(f"{fit_dir.name}: resume.pt differs from its record")
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name}: resume file from another configuration, data or code")
        arm.model.load_state_dict(ck["model"])
        arm.optimizer.load_state_dict(ck["optimizer"])
        _set_rng_state(ck["rng"])
        state = ck["state"]
    else:
        write_json(fit_dir / "fit.json", {
            "name": system, "seed": seed, "signature": signature, "init": arm.init, "numerics": numerics,
            "updates_per_epoch": per_epoch, "epochs": epochs, "horizon": arm.horizon, "train_frames": n_train,
            "data": data.signature, "path": path, "coefficients": {str(k): v for k, v in arm.coefficients.items()},
            "microbatch": micro, "effective_batch": eff,
            "parameters": sum(p.numel() for p in arm.model.parameters()), "archived": None})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "slurm_job_id": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()

    def save(wait: bool = True) -> None:
        """Atomic resume file with its hash; ``wait`` first completes the panel rows that are still being ranked."""
        if wait:
            ranked = {r["epoch"]: r for r in panel.finish()}
            state["history"] = [ranked.get(r["epoch"], r) for r in state["history"]]
        if state["history"]:
            pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        lr = lr_at(s.v2, state["update"], arm.horizon)
        atomic_torch_save({"signature": signature, "model": arm.model.state_dict(), "rng": _rng_state(),
                           "optimizer": arm.optimizer.state_dict(), "state": state, "scheduler": {
                               "next_update": state["update"], "horizon": arm.horizon, "next_lr": lr}}, resume)
        write_json(resume.with_suffix(".json"), {"sha256": sha256_file(resume), "update": state["update"],
                                                 "signature": signature, "utc": utc()})

    def record_epoch(epoch: int) -> None:
        row = {"epoch": epoch, "update": state["update"], "lr": lr_at(s.v2, state["update"] - 1, arm.horizon),
               **{f"train_{k}": v / state["count"] for k, v in state["sums"].items()},
               "train_seconds_cumulative": state["wall"]}
        if device.startswith("cuda"):
            row |= {"gpu_peak_bytes": int(torch.cuda.max_memory_allocated()),
                    "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        panel.start(arm, row)                    # adds the panel losses now, the ranking metrics in the background
        state["history"].append(dict(row))
        state["sums"], state["count"] = {}, 0
        if epoch in keep:
            target = fit_dir / "epochs" / f"e{epoch:03d}.pt"
            atomic_torch_save({"model": arm.model.state_dict(), "name": system, "seed": seed,
                               "update": state["update"], "signature": signature}, target)
            write_json(target.with_suffix(".json"), {
                "sha256": sha256_file(target), "epoch": epoch, "signature": signature, "update": state["update"],
                "bytes": target.stat().st_size, "detector_sha256": state_sha256(arm.model)})
            capture(s, arm, data.development, fit_dir / "captures" / f"e{epoch:03d}.npz")

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"name": system, "seed": seed, "status": status, "reason": reason, "update": state["update"],
               "epochs_completed": state["update"] // per_epoch, "updates_per_epoch": per_epoch, "epochs": epochs,
               "signature": signature, "init": arm.init, "orders": state["orders"], "train_seconds": state["wall"],
               "numerics": numerics, "archived": None}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            for old in (fit_dir / "status.json", resume, resume.with_suffix(".json")):
                old.unlink(missing_ok=True)
        return rec

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if state["history"] and state["update"] % per_epoch == 0 and "val_ap" not in state["history"][-1]:
        panel.start(arm, state["history"][-1])   # stopped before the ranking of this epoch was saved
    every, ask = int(s.r6["checkpoint_every_updates"]), int(s.r6["resources"]["pace_check_updates"])
    while state["update"] < arm.horizon:
        epoch, step = divmod(state["update"], per_epoch)
        order = epoch_order(s.v2, seed, epoch, n_train)
        digest = json_sha256(order.tolist())
        if state["orders"].setdefault(str(epoch), digest) != digest:
            raise RuntimeError(f"{fit_dir.name}: the example order of epoch {epoch} changed")
        batches = iter(loader(s, data.train, order[step * eff:], device))
        t0, first = time.time(), step
        for _ in range(step, per_epoch):
            logs = arm.step([next(batches) for _ in range(eff // micro)], state["update"])
            state["update"] += 1
            state["count"] += 1
            for k, v in logs.items():
                state["sums"][k] = state["sums"].get(k, 0.0) + v
            u = state["update"]
            if u % per_epoch == 0:
                break
            done_here = u % per_epoch - first
            reason = "signal" if Stop.flag else "max_updates" if max_updates is not None and u >= max_updates else None
            if reason is None and guard is not None and u % ask == 0 and done_here >= min(ask, 50):
                reason = guard(arm.horizon - u, (time.time() - t0) / done_here)
            if u % every == 0 or reason:
                state["wall"] += time.time() - t0
                state["cursor"] = {"epoch": epoch, "step": u % per_epoch, "order_sha256": digest}
                save()
                t0, first = time.time(), u % per_epoch
            if reason:
                return finish("paused", reason)
        state["wall"] += time.time() - t0
        record_epoch(state["update"] // per_epoch)
        state["cursor"] = {"epoch": state["update"] // per_epoch, "step": 0, "order_sha256": None}
        halt = Stop.flag or (max_updates is not None and state["update"] >= max_updates)
        save(wait=halt or state["update"] == arm.horizon)
        if halt and state["update"] < arm.horizon:
            return finish("paused", "signal" if Stop.flag else "max_updates")
    return finish("complete", "planned_epochs")


def weighted_history(table: pd.DataFrame, weights: Mapping[int, float]) -> pd.DataFrame:
    """Raw and weighted loss of every output, group sums and totals, one row per epoch and part (train, val).

    A system without an output has no value there. ``auxiliary`` is the sum of all weighted heatmap terms but the
    finest; ``reference`` is the four-grid loss of MS4.

    .. code-block:: python

        weighted_history(pd.read_csv(fit_dir / "history.csv"), coefficients(s.r6, "MS16"))
    """
    from bragg_spotiflow.round6.grids import group_of

    rows = []
    for r in table.to_dict("records"):
        for part in ("train", "val"):
            raw = {int(k.rsplit("_", 1)[1]): v for k, v in r.items() if k.startswith(f"{part}_raw_")}
            weighted = {k: raw[k] * w for k, w in weights.items()}
            groups: dict[int, float] = {}
            for k, v in weighted.items():
                groups[group_of(k)] = groups.get(group_of(k), 0.0) + v
            rows.append({"epoch": int(r["epoch"]), "update": int(r["update"]), "part": part,
                         **{f"raw_{k}": v for k, v in sorted(raw.items(), reverse=True)},
                         **{f"weighted_{k}": v for k, v in weighted.items()},
                         **{f"group_{k}": v for k, v in groups.items()},
                         "fine": weighted[FINE], "auxiliary": sum(v for k, v in weighted.items() if k != FINE),
                         "flow": r[f"{part}_flow"], "objective": r[f"{part}_loss"],
                         "reference": r[f"{part}_reference"]})
    return pd.DataFrame(rows)


__all__ = ["GridArm", "GridExamples", "captured_epochs", "fit_signature", "grid_data", "run_fit", "weighted_history"]
