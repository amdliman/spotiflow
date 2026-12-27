"""One detector fit: E4's schedule and objective with the arm's finest target or penalty, exact resume and branching.

A fit follows the unchanged eight-epoch cosine schedule. At the branch epoch the full state (weights, optimizer, random
generators, counters) is kept, and a child fit starts from it. Panel validation runs one forward pass on the GPU; its
decoding and matching finish in the background while training goes on.

Files of a fit: ``fit.json``, ``history.csv``, ``epochs/e###.pt`` (+ JSON) and ``captures/e###.npz`` at the capture
epochs, ``epochs/state_e002.pt``, ``resume.pt``, ``done.json`` or ``status.json``.

.. code-block:: python

    run_fit(s, "A1", 0, data, "cuda", pool=pool, deadline=t_end)["status"]
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.loss import denominators, merge_denominators
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.data import case_frames, panel_positions
from bragg_spotiflow.round5.data import LEVELS, Assets, DetectorExamples, collate
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.mining import Miner
from bragg_spotiflow.round5.predict import _decode, checkpoint, detector_model
from bragg_spotiflow.round5.settings import Settings, code_digest, detector_spec, fit_name, science_sha256, utc
from bragg_spotiflow.round5.stability import Protected
from bragg_spotiflow.train import configure_determinism, epoch_order, lr_at

LOSSES = ("loss", "base", "reference", "heatmap", "flow", *(f"heatmap_lv{k}" for k in range(LEVELS)))


@dataclass
class FitData:
    """What a fit reads. ``signature`` identifies the data that decide its result.

    .. code-block:: python

        data = fit_data(s, assets, "A2")
    """

    train: DetectorExamples
    panel: DetectorExamples
    panel_ctx: SC.Context
    development: dict[str, Any]
    miner_kernels: Kernels | None
    signature: dict[str, Any]


def fit_data(s: Settings, assets: Assets, name: str, shared: dict[str, Any] | None = None) -> FitData:
    """Training examples of the 598 detector families, the fixed validation panel and the development frames.

    .. code-block:: python

        fit_data(s, Assets(s), "B0").train.positions.shape         # (47175,)
    """
    shared = {} if shared is None else shared
    spec = detector_spec(s, name)
    if "panel" not in shared:
        validation = assets.frames("validation")
        shared["panel"] = panel_positions(s, validation)
        shared["ctx"] = SC.build_context(s, "validation", shared["panel"], assets.labels("validation"))
        cases = case_frames(s, s.r5["examples"]["development"],
                            {k: assets.frames(k) for k in s.r5["examples"]["development"]})
        x = np.stack([np.array(assets.inputs(r.split)[r.position], np.float32) for r in cases.itertuples()])
        shared["development"] = {"inputs": x, "alphas": cases["angle"].to_numpy(np.float64),
                                 "names": [f"{r.case_id}-{r.angle}mrad" for r in cases.itertuples()]}
    protected, kernels = None, None
    signature: dict[str, Any] = {"inner_split": assets.split_record()["mapping_sha256"],
                                 "frames": json_sha256(assets.train_frames["frame_id"].iloc[
                                     assets.detector].tolist())}
    if spec["penalty"]:
        protected = Protected.load(s)
        path = s.layout.measure / "kernels.npz"
        kernels = Kernels.load(path)
        signature |= {"kernels": sha256_file(path), "protected": {
            k: sha256_file(s.layout.stability / f"protected_{k}.npy") for k in ("offsets", "rc", "label")}}
    # The panel needs targets only, so it is built without the penalty.
    return FitData(DetectorExamples(s, assets.inputs("train"), assets.labels("train"), spec, assets.detector,
                                    protected),
                   DetectorExamples(s, assets.inputs("validation"), assets.labels("validation"),
                                    spec | {"penalty": None}, shared["panel"]),
                   shared["ctx"], shared["development"], kernels, signature)


class Arm:
    """A detector with its optimizer and the single training step used everywhere.

    .. code-block:: python

        arm = Arm(s, "B0", seed=0, horizon=8 * 2948, device="cuda")
        logs = arm.step([batch], update=0, epoch=0)
    """

    def __init__(self, s: Settings, name: str, seed: int, horizon: int, device: str,
                 kernels: Kernels | None = None) -> None:
        self.s, self.name, self.seed, self.horizon, self.device = s, name, int(seed), int(horizon), device
        self.spec = detector_spec(s, name)
        self.model = detector_model(s, seed)
        self.init = {"unet": self.model.info["unet_sha256"], "detector": state_sha256(self.model)}
        self.model.to(device).train()
        t = s.v2["train"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                           weight_decay=t["weight_decay"])
        self.miner = Miner(s, kernels, device) if self.spec["penalty"] else None

    def to_device(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        return self.model(batch["img"], batch["angle"], None, supervised=LEVELS)[0]

    def losses(self, out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], den: Mapping[str, float],
               extra: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        from bragg_spotiflow.round5.loss import detector_loss

        lc = self.s.v2["loss"]
        return detector_loss(out, batch, den, float(lc["pos_weight"]), float(lc["positive_threshold"]), extra)

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int, epoch: int) -> dict[str, float]:
        """One effective batch: accumulate, step the optimizer and return the logged terms."""
        den = merge_denominators([denominators(b, LEVELS) for b in microbatches])
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(self.s.v2, update, self.horizon)
        self.optimizer.zero_grad(set_to_none=True)
        logs: dict[str, Any] = {}
        counts: dict[str, float] = {}
        for batch in microbatches:
            b = self.to_device(batch)
            out = self.forward(b)
            extra = None
            if self.miner is not None:
                extra, stats = self.miner.weights(out["heatmaps"][0][:, 0], out["flow"], batch, seed=self.seed,
                                                  epoch=epoch, update=update,
                                                  permute=self.spec["penalty"] == "permuted")
                counts = {k: counts.get(k, 0.0) + v for k, v in stats.items()}
            terms = self.losses(out, b, den, extra)
            terms["loss"].backward()
            for k, v in terms.items():
                logs[k] = logs.get(k, 0.0) + v.detach()
        values = dict(zip(logs, torch.stack(list(logs.values())).tolist(), strict=True))
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"{self.name}-s{self.seed}: non-finite loss at update {update}: {values}")
        self.optimizer.step()
        return values | {f"mined_{k}": v for k, v in counts.items()}


def loader(s: Settings, dataset: DetectorExamples, order: Sequence[int], device: str, workers: int | None = None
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


class Panel:
    """The fixed validation panel: losses on the GPU now, ranking metrics in the background.

    .. code-block:: python

        panel = Panel(s, data, "cuda", pool)
        panel.start(arm, {"epoch": 1}); rows = panel.finish()
    """

    def __init__(self, s: Settings, data: FitData, device: str, pool: Executor | None) -> None:
        self.s, self.data, self.pool = s, data, pool
        # Targets are built once and stay on the device (about 1.5 MB per frame).
        self.batches = [{k: v.to(device) for k, v in b.items()}
                        for b in loader(s, data.panel, range(len(data.panel)), device)]
        self.thread = ThreadPoolExecutor(1)
        self.waiting: list[Future] = []

    @torch.no_grad()
    def start(self, arm: Arm, row: dict[str, Any]) -> None:
        """Evaluate the present weights; the row is completed when :meth:`finish` returns it."""
        s = self.s
        sigma, max_offset = float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"])
        arm.model.eval()
        totals: dict[str, Any] = {}
        jobs = []
        for b in self.batches:
            out = arm.forward(b)
            for k, v in arm.losses(out, b, denominators(b, LEVELS)).items():
                totals[k] = totals.get(k, 0.0) + v * len(b["img"])
            job = (b["angle"].cpu().numpy(), b["img"][:, 0].cpu().numpy(),
                   out["heatmaps"][0][:, 0].float().cpu().numpy(), out["flow"].float().cpu().numpy(), sigma,
                   max_offset, "", {})
            jobs.append(self.pool.submit(_decode, job) if self.pool else _decode(job))
        arm.model.train()
        n = len(self.data.panel)
        row |= {f"val_{k}": float(v) / n for k, v in totals.items()}
        self.waiting.append(self.thread.submit(self._score, jobs, row))

    def _score(self, jobs: list[Any], row: dict[str, Any]) -> dict[str, Any]:
        tables = [t for j in jobs for t in (j.result() if isinstance(j, Future) else j)]
        maxima = concat_frames(tables, range(len(tables)))
        ctx = self.data.panel_ctx
        ranking = SC.ranking(ctx, SC.match_events(self.s, ctx, maxima, pool=self.pool))
        point = ranking.point(float(self.s.r5["evaluation"]["budget"]))
        return row | {"val_ap": float(ranking.ap(np.ones((1, ctx.n_families)))[0]), "val_weak50": point["y"],
                      "val_weak50_supported": point["supported"], "val_maxima_per_frame": len(maxima) / len(ctx.frames)}

    def finish(self) -> list[dict[str, Any]]:
        rows = [f.result() for f in self.waiting]
        self.waiting = []
        return rows


@torch.no_grad()
def capture(s: Settings, arm: Arm, development: Mapping[str, Any], path: Path) -> None:
    """Finest logits and flow of the development frames, float16.

    .. code-block:: python

        capture(s, arm, data.development, fit_dir / "captures" / "e004.npz")
    """
    arm.model.eval()
    logits, flows = [], []
    for a in range(0, len(development["inputs"]), 8):
        x = torch.from_numpy(development["inputs"][a:a + 8])[:, None].to(arm.device)
        angle = torch.as_tensor(development["alphas"][a:a + 8].astype(np.float32), device=arm.device)
        out, _ = arm.model(x, angle, None, supervised=1)
        logits.append(out["heatmaps"][0][:, 0].float().cpu().numpy().astype(np.float16))
        flows.append(out["flow"].float().cpu().numpy().astype(np.float16))
    arm.model.train()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, names=np.array(development["names"]), logits=np.concatenate(logits),
                        flow=np.concatenate(flows))
    tmp.replace(path)


def fit_signature(s: Settings, name: str, seed: int, data: FitData) -> str:
    """Identity of a fit: science, detector, seed, data, training code and, for a branch, its parent state.

    .. code-block:: python

        fit_signature(s, "B1", 0, data)
    """
    spec = detector_spec(s, name)
    parent = None
    if spec["parent"]:
        branch = int(s.r5["schedule"]["branch_epoch"])
        parent = read_json(checkpoint(s, spec["parent"], seed, branch).with_suffix(".json"))["sha256"]
    return json_sha256({"science": science_sha256(s), "spec": spec, "seed": int(seed), "data": data.signature,
                        "parent": parent, "code": code_digest("training")})


def run_fit(s: Settings, name: str, seed: int, data: FitData, device: str, *, stop_epoch: int | None = None,
            deadline: float | None = None, pool: Executor | None = None, max_updates: int | None = None
            ) -> dict[str, Any]:
    """Train or resume one fit up to ``stop_epoch`` of the planned epochs (all of them by default).

    Returns ``done.json`` (``complete``) or ``status.json`` (``paused``: signal, deadline or, in tests,
    ``max_updates``). A paused or stopped fit continues exactly where it stopped.

    .. code-block:: python

        run_fit(s, "B0", 1, data, "cuda", pool=pool)["epochs_completed"]
    """
    fit_dir = s.layout.fits / fit_name(name, seed)
    (fit_dir / "epochs").mkdir(parents=True, exist_ok=True)
    numerics = configure_determinism(s.v2)
    t, plan = s.v2["train"], s.r5["schedule"]
    eff, micro, epochs = int(t["effective_batch"]), int(t["microbatch"]), int(plan["epochs"])
    stop_epoch = epochs if stop_epoch is None else int(stop_epoch)
    n_train, branch = len(data.train), int(plan["branch_epoch"])
    per_epoch = n_train // eff
    if eff % micro or per_epoch < 1:
        raise ValueError(f"invalid schedule: batch {eff}/{micro}, {per_epoch} updates per epoch")
    signature = fit_signature(s, name, seed, data)
    if (fit_dir / "done.json").is_file():
        rec = read_json(fit_dir / "done.json")
        if rec["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name} was trained under another configuration, data or code")
        if rec["epochs_completed"] >= stop_epoch:
            return rec
    arm = Arm(s, name, seed, epochs * per_epoch, device, data.miner_kernels)
    state: dict[str, Any] = {"update": 0, "history": [], "sums": {}, "count": 0, "wall": 0.0, "orders": {}}
    resume = fit_dir / "resume.pt"

    def restore(path: Path) -> dict[str, Any]:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        arm.model.load_state_dict(ck["model"])
        arm.optimizer.load_state_dict(ck["optimizer"])
        _set_rng_state(ck["rng"])
        return ck

    if resume.is_file():
        ck = restore(resume)
        if ck["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name}: resume file from another configuration, data or code")
        state = ck["state"]
    else:
        if arm.spec["parent"]:
            source = s.layout.fits / fit_name(arm.spec["parent"], seed) / "epochs" / f"state_e{branch:03d}.pt"
            if sha256_file(source) != read_json(source.with_suffix(".json"))["sha256"]:
                raise RuntimeError(f"{source} differs from its record")
            state["update"] = restore(source)["state"]["update"]
            if state["update"] != branch * per_epoch:
                raise RuntimeError(f"{source} is not the end of epoch {branch}")
        write_json(fit_dir / "fit.json", {
            "name": name, "seed": seed, "spec": arm.spec, "signature": signature, "init": arm.init,
            "numerics": numerics, "updates_per_epoch": per_epoch, "epochs": epochs, "horizon": arm.horizon,
            "train_frames": n_train, "data": data.signature, "first_update": state["update"],
            "started_from_sha256": state_sha256(arm.model),
            "parameters": sum(p.numel() for p in arm.model.parameters())})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "slurm_job_id": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()
    panel = Panel(s, data, device, pool)

    def snapshot() -> dict[str, Any]:
        return {"signature": signature, "model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict(),
                "state": state, "rng": _rng_state()}

    def flush() -> None:
        """Merge finished panel rows into the history before any state is written."""
        state["history"] += panel.finish()
        if state["history"]:
            pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)

    def record_epoch(epoch: int) -> None:
        flush()
        row = {"epoch": epoch, "update": state["update"], "lr": lr_at(s.v2, state["update"] - 1, arm.horizon),
               **{f"train_{k}": v / state["count"] for k, v in state["sums"].items()},
               "train_seconds_cumulative": state["wall"]}
        if device.startswith("cuda"):
            row["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
        panel.start(arm, row)
        state["sums"], state["count"] = {}, 0
        if epoch in plan["capture_epochs"] or epoch == stop_epoch:
            path = fit_dir / "epochs" / f"e{epoch:03d}.pt"
            atomic_torch_save({"model": arm.model.state_dict(), "name": name, "seed": seed,
                               "update": state["update"], "signature": signature}, path)
            write_json(path.with_suffix(".json"), {"sha256": sha256_file(path), "epoch": epoch,
                                                   "signature": signature, "update": state["update"],
                                                   "detector_sha256": state_sha256(arm.model)})
            capture(s, arm, data.development, fit_dir / "captures" / f"e{epoch:03d}.npz")
        # Stopping, branching and pausing all need the complete history of the epochs so far.
        if epoch in (branch, stop_epoch):
            flush()
        if epoch == branch and arm.spec["penalty"] is None:
            path = fit_dir / "epochs" / f"state_e{branch:03d}.pt"
            atomic_torch_save(snapshot(), path)
            write_json(path.with_suffix(".json"), {"sha256": sha256_file(path), "update": state["update"]})

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"name": name, "seed": seed, "status": status, "reason": reason, "update": state["update"],
               "epochs_completed": state["update"] // per_epoch, "updates_per_epoch": per_epoch, "epochs": epochs,
               "signature": signature, "init": arm.init, "orders": state["orders"], "train_seconds": state["wall"],
               "numerics": numerics}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            (fit_dir / "status.json").unlink(missing_ok=True)
            if stop_epoch == epochs:
                resume.unlink(missing_ok=True)
        return rec

    every = int(plan["checkpoint_every_updates"])
    while state["update"] < stop_epoch * per_epoch:
        epoch, step = divmod(state["update"], per_epoch)
        order = epoch_order(s.v2, seed, epoch, n_train)
        state["orders"][str(epoch)] = json_sha256(order.tolist())
        batches = iter(loader(s, data.train, order[step * eff:], device))
        t0 = time.time()
        for _ in range(step, per_epoch):
            logs = arm.step([next(batches) for _ in range(eff // micro)], state["update"], epoch)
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
                flush()
                atomic_torch_save(snapshot(), resume)
                t0 = time.time()
            if stop:
                return finish("paused", "signal" if Stop.flag else "deadline" if late else "max_updates")
        state["wall"] += time.time() - t0
        record_epoch(state["update"] // per_epoch)
        if state["update"] // per_epoch == stop_epoch:
            atomic_torch_save(snapshot(), resume)
    return finish("complete", "planned_epochs")


def gradient_diagnostics(s: Settings, name: str, seed: int, epoch: int, data: FitData, device: str
                         ) -> list[dict[str, Any]]:
    """Baseline and penalty gradients on fixed training batches at one checkpoint, without any update.

    The model runs in evaluation mode on a copy, so no running statistic, optimizer or training stream changes. Both
    the mined and the permuted extras are applied to the same logits, so their added weights are equal by construction.

    .. code-block:: python

        gradient_diagnostics(s, "B1", 0, 4, data, "cuda")[0]["cosine"]
    """
    arm = Arm(s, name, seed, 1, device, data.miner_kernels)
    source = detector_spec(s, name)["parent"] if epoch == int(s.r5["schedule"]["branch_epoch"]) else name
    arm.model.load_state_dict(torch.load(checkpoint(s, source, seed, epoch), map_location="cpu",
                                         weights_only=False)["model"])
    arm.model.eval()
    size = int(s.v2["train"]["microbatch"])
    count = int(s.r5["gate"]["gradient_batches"])
    order = epoch_order(s.v2, seed, 0, len(data.train))[:size * count]
    params = [p for p in arm.model.parameters() if p.requires_grad]
    rows = []
    for k, batch in enumerate(loader(s, data.train, order, device, workers=0)):
        b = arm.to_device(batch)
        den = denominators(b, LEVELS)
        for kind in ("mined", "permuted"):
            out = arm.forward(b)
            logits = out["heatmaps"][0]
            extra, stats = arm.miner.weights(logits[:, 0], out["flow"], batch, seed=seed, epoch=epoch, update=k,
                                             permute=kind == "permuted")
            terms = arm.losses(out, b, den, extra)
            row = {"detector": name, "seed": seed, "epoch": epoch, "batch": k, "penalty": kind,
                   "base_loss": float(terms["base"].detach()),
                   "increment_loss": float(terms["increment"].detach()), **stats}
            grads = {}
            for term in ("base", "increment"):
                parts = torch.autograd.grad(terms[term], [logits, *params], retain_graph=True, allow_unused=True)
                row[f"{term}_logit_gradient"] = float(parts[0].norm()) if parts[0] is not None else 0.0
                grads[term] = torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                         for g, p in zip(parts[1:], params, strict=True)])
                row[f"{term}_gradient"] = float(grads[term].norm())
            product = row["base_gradient"] * row["increment_gradient"]
            row["cosine"] = float(grads["base"] @ grads["increment"]) / product if product > 0 else float("nan")
            rows.append(row)
    return rows
