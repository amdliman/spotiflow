"""Paired training of E1 and E2: one step function, epoch-wise panel validation, early stopping, exact resume.

Pairing. Both arms of a seed start from the v2 C2 state of that seed and the same head state, see the v2 example
order, and follow one cosine schedule over the planned horizon (:mod:`bragg_spotiflow.round2.plan`). Their state and
order hashes are stored with every fit and compared before the lock.

E1 is the C2 detector. Its strength readout is trained on **detached** features by its own optimizer, so detector
gradients, optimizer state and predictions equal plain C2 (tested over several steps). E2 trains detector and head
together with the objective of :mod:`bragg_spotiflow.round2.objective`.

Files of a fit: ``fit.json``, ``history.csv``, ``epochs/e###.pt`` and ``epochs/u004973.pt`` with JSON sidecars,
``panel/*.parquet`` (all panel candidates per point), ``viz/*.npz`` (raw maps of the fixed frames), ``mining/``,
``resume.pt``, and ``done.json`` once the fit has reached its planned epochs or stopped early.

.. code-block:: python

    data = load_training_data(s, workers=16)
    rec = run_arm(s, data, "E2", 0, epochs=12, horizon_epochs=12, device="cuda", deadline=t_end, pool=pool)
"""

from __future__ import annotations

import json
import math
import os
import random
import signal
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

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.evaluate import disk_radii
from bragg_spotiflow.loss import merge_denominators
from bragg_spotiflow.model import build_model, state_sha256, stream_seed
from bragg_spotiflow.round2.batches import Round2Dataset, collate_round2
from bragg_spotiflow.round2.lineage import concat, decode_chunk
from bragg_spotiflow.round2.network import forward_shared, strength_head
from bragg_spotiflow.round2.objective import ObjectiveSpec, round2_denominators, round2_loss, strength_loss
from bragg_spotiflow.round2.settings import Settings, round2_sha256
from bragg_spotiflow.train import (
    SplitData,
    configure_determinism,
    epoch_order,
    load_split,
    lr_at,
    select_frames,
    source_digest,
    validation_subset,
)

ROUND2_TRAINING_MODULES = ("batches.py", "lineage.py", "network.py", "objective.py", "training.py")


def arm_spec(s: Settings, arm: str) -> ObjectiveSpec:
    """The detector objective of an arm from the configuration.

    .. code-block:: python

        arm_spec(s, "E1") == ObjectiveSpec(dice=0.5)
    """
    a, st, m = s.r2["arms"][arm], s.r2["strength"], s.r2["mining"]
    joint = a["strength"] == "joint"
    return ObjectiveSpec(dice=float(s.r2["dice"]), weak_boost=float(a["weak_boost"]),
                         extra_copies=float(m["extra_copies"]) if a["mining"] else 0.0,
                         max_negatives=int(m["max_per_frame"]) if a["mining"] else 0,
                         min_logit=float(m["min_logit"]) if a["mining"] else 0.0,
                         strength=float(st["coefficient"]) if joint else 0.0, beta=float(st["smooth_l1_beta"])
                         if joint else 1.0)


def training_digest() -> str:
    """Hash of the code that determines a fit: v2's training path plus the Round 2 training modules.

    .. code-block:: python

        training_digest()[:12]
    """
    here = Path(__file__).resolve().parent
    return json_sha256([source_digest(), {n: sha256_file(here / n) for n in ROUND2_TRAINING_MODULES}])


# ---------------------------------------------------------------------------------------------------------------------
# Data shared by all fits
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class TrainingData:
    """Training split, validation panel, its scored references, the fixed visualization frames and the scale.

    The two datasets (targets and masks built on the fly) are shared by every fit of the job.
    """

    train: SplitData
    panel: SplitData
    panel_refs: pd.DataFrame
    viz: np.ndarray            # panel frame numbers
    scale: float
    train_set: Round2Dataset
    panel_set: Round2Dataset


def strength_scale(s: Settings) -> dict[str, Any]:
    """Saved training-only strength record (scale and fixed absolute bins), written by the audit.

    .. code-block:: python

        strength_scale(s)["scale"]
    """
    return read_json(s.layout.root / "strength_scale.json")


def fit_strength_scale(s: Settings, references: pd.DataFrame) -> dict[str, Any]:
    """Median strictly positive training ``I_G`` and absolute bin edges, from training references only.

    .. code-block:: python

        fit_strength_scale(s, train.references)
    """
    x = references["I_G"].to_numpy(np.float64)
    positive = x[x > 0]
    if not len(positive):
        raise ValueError("no positive training strength")
    q = list(map(float, s.r2["strength"]["absolute_bin_quantiles"]))
    edges = np.quantile(positive, q)
    edges[0], edges[-1] = 0.0, np.inf
    return {"scale": float(np.median(positive)), "power": float(s.r2["strength"]["power"]), "references": len(x),
            "zero_strength": int((x <= 0).sum()), "bin_quantiles": q, "bin_edges": edges.tolist(), "split": "train"}


def viz_frames(s: Settings, data: SplitData) -> np.ndarray:
    """Fixed frames for figures: per angle, thin/thick x sparse/crowded cells, one frame each by ID hash.

    Uses frame identity, thickness and reference counts only, never predictions.

    .. code-block:: python

        viz_frames(s, panel)      # 12 frame numbers
    """
    n_ref = data.references["frame_id"].value_counts()
    f = data.frames.assign(n=data.frames["frame_id"].map(n_ref).fillna(0).astype(int))
    f["key"] = [json_sha256(["round2-viz", x]) for x in f["frame_id"]]
    out = []
    for _, g in f.groupby("alpha_mrad"):
        g = g[g["n"] > 0]
        thick, crowd = g["thickness_A"] > g["thickness_A"].median(), g["n"] > g["n"].median()
        order = sorted(g.groupby([thick.rename("t"), crowd.rename("c")]), key=lambda kv: kv[0])
        cells = [c.sort_values("key")["frame"].tolist() for _, c in order]
        picks = [c[i] for i in range(max(map(len, cells))) for c in cells if i < len(c)]
        out += picks[: int(s.r2["figures"]["frames_per_angle"])]
    return np.sort(np.asarray(out, dtype=np.int64))


def scored_references(s: Settings, data: SplitData) -> pd.DataFrame:
    """v2 reference table (weights, ranks, strata) of a split or panel.

    .. code-block:: python

        refs = scored_references(s, panel)
    """
    e = s.v2["evaluation"]
    return MT.reference_table(data.references, data.frames, e["weak_percentile"], e["strong_percentile"],
                              disk_radii())


def load_training_data(s: Settings, workers: int) -> TrainingData:
    """Load the training split and the v2 validation panel into memory-mapped / in-memory tables.

    .. code-block:: python

        data = load_training_data(s, workers=16)
    """
    train = load_split(s.v2, s.layout, "train", workers=workers)
    full = load_split(s.v2, s.layout, "validation", workers=workers)
    panel = select_frames(full, validation_subset(s.v2, full.frames))
    return assemble(s, train, panel, float(strength_scale(s)["scale"]))


def assemble(s: Settings, train: SplitData, panel: SplitData, scale: float) -> TrainingData:
    """Shared tables and datasets of a job from an already loaded training split and panel.

    .. code-block:: python

        data = assemble(s, train, panel, scale=0.02)
    """
    return TrainingData(train, panel, scored_references(s, panel), viz_frames(s, panel), scale,
                        make_dataset(s, train, scale), make_dataset(s, panel, scale))


def make_dataset(s: Settings, data: SplitData, scale: float) -> Round2Dataset:
    """The Round 2 dataset of a split with the configured masks.

    .. code-block:: python

        ds = make_dataset(s, data.train, data.scale)
    """
    return Round2Dataset(data, 4, float(s.v2["loss"]["sigma_px"]), s.r2, scale,
                         float(s.v2["evaluation"]["weak_percentile"]), float(s.v2["loss"]["positive_threshold"]))


# ---------------------------------------------------------------------------------------------------------------------
# One arm: model, head, optimizers and the training step
# ---------------------------------------------------------------------------------------------------------------------


class Arm:
    """Detector, strength head and optimizer(s) of one fit, with a single training step used everywhere.

    .. code-block:: python

        a = Arm(s, "E1", seed=0, horizon=1000, device="cpu")
        logs = a.step([microbatch], update=0, mining=False)
    """

    def __init__(self, s: Settings, arm: str, seed: int, horizon: int, device: str) -> None:
        self.s, self.name, self.horizon, self.device = s, arm, int(horizon), device
        self.spec = arm_spec(s, arm)
        self.joint = s.r2["arms"][arm]["strength"] == "joint"
        self.model, self.init = build_model(s.v2, "random", seed)
        channels = int(self.model._backbone.out_channels_list[0])
        head_seed = stream_seed(s.v2["experiment_id"], seed, "strength_head", s.r2["experiment_id"])
        self.head = strength_head(channels, int(s.r2["strength"]["hidden"]), head_seed)
        self.init = {"detector_sha256": self.init["state_sha256"], "head_sha256": state_sha256(self.head),
                     "init_seed": self.init["init_seed"], "head_seed": head_seed,
                     "parameters": self.init["parameters"],
                     "head_parameters": sum(p.numel() for p in self.head.parameters())}
        self.model.to(device).train()
        self.head.to(device).train()
        t = s.v2["train"]
        kw = {"lr": t["lr"], "betas": tuple(t["betas"]), "weight_decay": t["weight_decay"]}
        # E1: the detector optimizer sees detector parameters only; the readout has its own optimizer.
        own = [*self.model.parameters(), *self.head.parameters()] if self.joint else list(self.model.parameters())
        self.opt = torch.optim.AdamW(own, **kw)
        self.head_opt = None if self.joint else torch.optim.AdamW(self.head.parameters(), **kw)

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [self.opt] if self.head_opt is None else [self.opt, self.head_opt]

    def losses(self, batch: Mapping[str, torch.Tensor], den: Mapping[str, float], mining: bool
               ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor]:
        """Loss parts, the separate readout loss (E1 only) and the shared features of one microbatch."""
        out, features = forward_shared(self.model, batch["img"])
        lc = self.s.v2["loss"]
        if self.joint:
            return round2_loss(out, self.head(features), batch, self.spec, lc, den, mining), None, features
        parts = round2_loss(out, None, batch, self.spec, lc, den, mining)
        readout = strength_loss(self.head(features.detach()), batch, float(self.s.r2["strength"]["smooth_l1_beta"]),
                                den["centers"])
        return parts, readout, features

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int, mining: bool) -> dict[str, float]:
        """One effective batch: accumulate, check finite losses, step every optimizer; returns the logged terms."""
        den = merge_denominators([round2_denominators(mb, 4) for mb in microbatches])
        lr = lr_at(self.s.v2, update, self.horizon)
        for o in self.optimizers:
            for g in o.param_groups:
                g["lr"] = lr
            o.zero_grad(set_to_none=True)
        logs: dict[str, float] = {}
        for mb in microbatches:
            mb = {k: v.to(self.device, non_blocking=True) for k, v in mb.items()}
            parts, readout, _ = self.losses(mb, den, mining)
            parts["loss"].backward()
            if readout is not None:
                readout.backward()
                parts["strength"] = readout
            for k, v in parts.items():
                logs[k] = logs.get(k, 0.0) + float(v.detach())
        if not all(math.isfinite(v) for v in logs.values()):
            raise FloatingPointError(f"{self.name}: non-finite loss at update {update}: {logs}")
        for o in self.optimizers:
            o.step()
        return logs


# ---------------------------------------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------------------------------------


def decode_options(s: Settings) -> dict[str, float]:
    """The v2 decoding constants.

    .. code-block:: python

        decode_options(s)["nms"]   # 3.0
    """
    d = s.v2["decode"]
    return {"nms": float(d["nms_radius_px"]), "sigma": float(s.v2["loss"]["sigma_px"]),
            "max_offset": float(d["max_offset_px"]), "dup": float(d["near_duplicate_px"])}


@torch.no_grad()
def predict(s: Settings, model: torch.nn.Module, head: torch.nn.Module, data: SplitData, device: str,
            pool: Executor | None, batch: int = 32, lineage: bool = False, at_references: bool = False,
            keep_maps: Sequence[int] = ()) -> dict[str, Any]:
    """Decode every frame from its input window alone: candidates with ``u_hat``; optionally raw maxima and maps.

    ``at_references`` additionally samples the strength map at the reference centers (offline analysis of the head,
    never an input to the network or to the candidates).

    .. code-block:: python

        res = predict(s, model, head, panel, "cuda", pool)
        res["candidates"][["frame", "logit", "refined_row", "refined_col", "u_hat"]]
    """
    model.eval()
    head.eval()
    opts, alphas = decode_options(s), data.frames["alpha_mrad"].to_numpy()
    points = None
    if at_references:
        refs = data.references
        pos = pd.Series(np.arange(len(data.frames)), index=data.frames["frame_id"].to_numpy())
        frame = refs["frame_id"].map(pos).to_numpy(np.int64)
        bounds = np.searchsorted(frame, np.arange(len(data.frames) + 1))
        rc = refs[["row", "col"]].to_numpy(np.float64)
        points = [rc[bounds[i]:bounds[i + 1]] for i in range(len(data.frames))]
    keep = set(map(int, keep_maps))
    futures, results, maps = [], [], {}
    for a in range(0, len(data.frames), batch):
        idx = np.arange(a, min(a + batch, len(data.frames)))
        x = torch.from_numpy(np.ascontiguousarray(data.inputs[idx], dtype=np.float32))[:, None].to(device)
        out, features = forward_shared(model, x)
        logits = out["heatmaps"][0][:, 0].float().cpu().numpy()
        flows, u = out["flow"].float().cpu().numpy(), head(features)[:, 0].float().cpu().numpy()
        for k, i in enumerate(idx.tolist()):
            if i in keep:
                maps[i] = np.concatenate([logits[k][None], flows[k], u[k][None]]).astype(np.float16)
        job = (idx, alphas[idx], logits, flows, u, None if points is None else [points[i] for i in idx], opts, lineage)
        if pool is None:
            results.extend(decode_chunk(job))
        else:
            futures.append(pool.submit(decode_chunk, job))
    for f in futures:
        results.extend(f.result())
    cand = concat([c for c, _, _ in results])
    cand["family"] = data.frames["family"].to_numpy()[cand["frame"].to_numpy()]
    return {"candidates": cand, "raw": concat([r for _, r, _ in results]) if lineage else None, "maps": maps,
            "u_at_references": np.concatenate([u for _, _, u in results]) if at_references else None}


def panel_point(s: Settings, arm: Arm, data: TrainingData, loader: Any, pool: Executor | None
                ) -> tuple[dict[str, float], pd.DataFrame, dict[int, np.ndarray]]:
    """AP, IR-AP and eval-mode loss components on the validation panel; the arm returns to training mode.

    .. code-block:: python

        row, candidates, maps = panel_point(s, arm, data, panel_loader, pool)
    """
    res = predict(s, arm.model, arm.head, data.panel, arm.device, pool, int(s.r2["training"]["panel_batch"]),
                  keep_maps=data.viz)
    cand = res["candidates"]
    ri, dist = MT.match_split(cand, data.panel_refs, float(s.v2["evaluation"]["match_radius_px"]))
    ev = cand.assign(ref=ri, dist=dist, tp=ri >= 0)
    point = MT.ranked_point(ev, data.panel_refs, len(data.panel.families))
    totals: dict[str, float] = {}
    n = 0
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(arm.device, non_blocking=True) for k, v in b.items()}
            parts, readout, _ = arm.losses(b, round2_denominators(b, 4), mining=False)
            if readout is not None:
                parts["strength"] = readout
            k = len(b["img"])
            for name, v in parts.items():
                totals[name] = totals.get(name, 0.0) + float(v) * k
            n += k
    arm.model.train()
    arm.head.train()
    row = {"val_irap": point["irap"], "val_ap": point["ap"], "val_candidates_per_frame": len(cand) / len(
        data.panel.frames), **{f"val_{k}": v / max(1, n) for k, v in totals.items()}}
    return row, cand, res["maps"]


# ---------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------


class Stop:
    """Set by SIGUSR1/SIGTERM; the running fit saves its state and pauses."""

    flag = False

    @classmethod
    def install(cls) -> None:
        def handler(_signum: int, _frame: Any) -> None:
            cls.flag = True

        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, handler)


def early_stop_update(state: dict[str, Any], epoch: int, irap: float, patience: int, min_improvement: float,
                      min_epochs: int) -> bool:
    """Update the early-stopping record with one epoch's panel IR-AP; true when training should stop.

    The counter restarts when IR-AP exceeds the last reference value by at least ``min_improvement``; the best epoch
    is the strict maximum (earlier epoch on ties).

    .. code-block:: python

        early_stop_update(state, 7, 0.71, patience=5, min_improvement=0.001, min_epochs=5)
    """
    if irap > state.get("best_irap", -np.inf):
        state["best_irap"], state["best_epoch"] = float(irap), int(epoch)
    if irap >= state.get("reference_irap", -np.inf) + min_improvement:
        state["reference_irap"], state["stale_epochs"] = float(irap), 0
    else:
        state["stale_epochs"] = int(state.get("stale_epochs", 0)) + 1
    return state["stale_epochs"] >= patience and epoch >= min_epochs


def atomic_torch_save(obj: Any, path: Path) -> None:
    """``torch.save`` to a temporary file, then rename, so readers never see a partial file.

    .. code-block:: python

        atomic_torch_save({"a": 1}, Path("x.pt"))
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_parquet(table: pd.DataFrame, path: Path) -> None:
    """Write a Parquet table atomically.

    .. code-block:: python

        atomic_parquet(cand, fit_dir / "panel" / "e001.parquet")
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def _rng_state() -> dict[str, Any]:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _set_rng_state(r: Mapping[str, Any]) -> None:
    torch.set_rng_state(r["torch"])
    np.random.set_state(r["numpy"])
    random.setstate(r["python"])
    if r["cuda"] and len(r["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(r["cuda"])


def _mining_example(arm: Arm, mb: Mapping[str, torch.Tensor], order: np.ndarray, data: TrainingData) -> pd.DataFrame:
    """Mined pixels of one batch with their distances to accepted centers and rejected-candidate pixels."""
    from scipy.spatial import cKDTree

    from bragg_spotiflow.round2.objective import mine_negatives

    with torch.no_grad():
        out, _ = forward_shared(arm.model, mb["img"].to(arm.device))
    z = out["heatmaps"][0]
    sel, count = mine_negatives(z, mb["negative_ok"].to(arm.device), arm.spec.max_negatives, arm.spec.min_logit)
    b, _, r, c = (x.cpu().numpy() for x in torch.nonzero(sel, as_tuple=True))
    base = data.train_set.base
    rows = []
    for k in np.unique(b):
        i, m = int(order[k]), b == k
        pts = np.column_stack([r[m], c[m]]).astype(np.float64)
        dist = [cKDTree(p.astype(np.float64)).query(pts)[0] if len(p) else np.full(len(pts), np.nan)
                for p in (base.points[i], base.ignore[i])]
        rows.append(pd.DataFrame({"frame_id": base.frames["frame_id"].iloc[i], "row": r[m], "col": c[m],
                                  "logit": z[int(k), 0].cpu().numpy()[r[m], c[m]], "accepted_px": dist[0],
                                  "rejected_px": dist[1], "eligible_in_frame": int(count[int(k)])}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_arm(s: Settings, data: TrainingData, arm_name: str, seed: int, epochs: int, horizon_epochs: int, device: str,
            *, deadline: float | None = None, pool: Executor | None = None, out_dir: Path | None = None,
            max_updates: int | None = None) -> dict[str, Any]:
    """Train (or resume) one arm for up to ``epochs`` epochs under the common schedule over ``horizon_epochs``.

    Returns a status record: ``complete`` (planned epochs reached or stopped early), ``budget`` (the next epoch would
    not finish before ``deadline``; stopped at an epoch boundary) or ``paused`` (signal, deadline or ``max_updates``
    inside an epoch). The last two resume exactly where they stopped.

    .. code-block:: python

        run_arm(s, data, "E1", 0, epochs=7, horizon_epochs=12, device="cuda", deadline=t_end, pool=pool)
    """
    fit_dir = Path(out_dir) if out_dir is not None else s.layout.fits / f"{arm_name}-s{seed}"
    fit_dir.mkdir(parents=True, exist_ok=True)
    if (fit_dir / "done.json").is_file():
        return read_json(fit_dir / "done.json")
    numerics = configure_determinism(s.v2)
    t, tr = s.v2["train"], s.r2["training"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    if eff % micro:
        raise ValueError("effective_batch must be a multiple of microbatch")
    n_train = len(data.train.frames)
    per_epoch = n_train // eff
    if per_epoch < 1 or epochs < 1 or horizon_epochs < epochs:
        raise ValueError(f"{arm_name}: invalid epochs {epochs} / horizon {horizon_epochs} / {per_epoch} updates")
    warmup = int(s.r2["mining"]["warmup_epochs"])
    historical = int(tr["historical_update"])
    arm = Arm(s, arm_name, seed, horizon_epochs * per_epoch, device)
    signature = json_sha256({"round2": round2_sha256(s), "arm": arm_name, "seed": seed,
                             "horizon_epochs": horizon_epochs,
                             "train_frames": json_sha256(data.train.frames["frame_id"].tolist()),
                             "scale": data.scale, "code": training_digest(),
                             "split_sha256": read_json(s.layout.split_record)["split_sha256"]})
    state: dict[str, Any] = {"update": 0, "history": [], "sums": {}, "count": 0, "wall": 0.0, "orders": {},
                             "epoch_seconds": []}
    resume = fit_dir / "resume.pt"
    if resume.is_file():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{fit_dir.name}: resume file from a different configuration, data or code")
        arm.model.load_state_dict(ck["model"])
        arm.head.load_state_dict(ck["head"])
        for o, sd in zip(arm.optimizers, ck["optimizers"], strict=True):
            o.load_state_dict(sd)
        state = ck["state"]
        _set_rng_state(ck["rng"])
    else:
        write_json(fit_dir / "fit.json", {"arm": arm_name, "seed": seed, "signature": signature, "init": arm.init,
                                          "objective": vars(arm.spec), "numerics": numerics, "scale": data.scale,
                                          "updates_per_epoch": per_epoch, "horizon_updates": arm.horizon,
                                          "horizon_epochs": horizon_epochs, "planned_epochs": epochs,
                                          "train_frames": n_train, "panel_frames": len(data.panel.frames),
                                          "viz_frames": data.panel.frames["frame_id"].iloc[data.viz].tolist()})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "update": state["update"],
                             "host": socket.gethostname(), "command": sys.argv, "code": code_revision(
                                 s.layout.project), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()
    ds = data.train_set
    workers = int(t["num_workers"])
    cuda = device.startswith("cuda")
    panel_loader = torch.utils.data.DataLoader(
        data.panel_set, batch_size=int(tr["panel_batch"]), num_workers=min(8, workers), collate_fn=collate_round2,
        pin_memory=cuda, persistent_workers=workers > 0)

    def save_resume() -> None:
        atomic_torch_save({"signature": signature, "model": arm.model.state_dict(), "head": arm.head.state_dict(),
                           "optimizers": [o.state_dict() for o in arm.optimizers], "state": state, "rng": _rng_state(),
                           "schedule": {"horizon_updates": arm.horizon, "next_lr": lr_at(s.v2, state["update"],
                                                                                         arm.horizon)},
                           "sampler": {"epoch": state["update"] // per_epoch, "step": state["update"] % per_epoch}},
                          resume)

    def record_point(kind: str, tag: str) -> float:
        # Score the panel, append to the history, and save the checkpoint, its candidates and the fixed-frame maps.
        tv, u = time.time(), state["update"]
        row, cand, maps = panel_point(s, arm, data, panel_loader, pool)
        row = {"kind": kind, "tag": tag, "update": u, "epoch": u / per_epoch, "lr": lr_at(s.v2, u - 1, arm.horizon)
               if u else np.nan, **{f"train_{k}": v / state["count"] for k, v in state["sums"].items()}, **row,
               "train_seconds_cumulative": state["wall"]}
        if kind != "init":
            path = fit_dir / "epochs" / f"{tag}.pt"
            atomic_torch_save({"model": arm.model.state_dict(), "head": arm.head.state_dict(), "arm": arm_name,
                               "seed": seed, "update": u, "scale": data.scale, "signature": signature}, path)
            write_json(path.with_suffix(".json"), {"sha256": sha256_file(path), "update": u, "kind": kind,
                                                   "val_irap": row["val_irap"], "signature": signature,
                                                   "detector_sha256": state_sha256(arm.model)})
        atomic_parquet(cand[["frame", "family", "rank", "logit", "refined_row", "refined_col", "u_hat"]],
                       fit_dir / "panel" / f"{tag}.parquet")
        (fit_dir / "viz").mkdir(exist_ok=True)
        np.savez_compressed(fit_dir / "viz" / f"{tag}.npz", **{str(k): v for k, v in maps.items()})
        row["val_seconds"] = time.time() - tv
        if cuda:
            row["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
        state["history"].append(row)
        # Epoch means restart at epoch ends only, so the historical point does not split the epoch average.
        if kind != "historical":
            state["sums"], state["count"] = {}, 0
        pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        return row["val_irap"]

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"arm": arm_name, "seed": seed, "status": status, "reason": reason, "update": state["update"],
               "epochs_completed": state["update"] // per_epoch, "updates_per_epoch": per_epoch,
               "signature": signature, "init": arm.init, "orders": state["orders"],
               "early_stop": {k: state.get(k) for k in ("best_irap", "best_epoch", "reference_irap", "stale_epochs")},
               "train_seconds": state["wall"], "numerics": numerics}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            (fit_dir / "status.json").unlink(missing_ok=True)
        return rec

    if not state["history"]:
        record_point("init", "e000")
        save_resume()
    while True:
        epoch, step = divmod(state["update"], per_epoch)
        if step == 0 and state.get("stop_early"):
            return finish("complete", "early_stop")
        if step == 0 and epoch >= epochs:
            return finish("complete", "planned_epochs")
        if step == 0 and deadline is not None and state["epoch_seconds"] and (
                time.time() + max(state["epoch_seconds"]) > deadline):
            save_resume()
            return finish("budget", "next epoch would exceed the GPU budget")
        order = epoch_order(s.v2, seed, epoch, n_train)
        state["orders"][str(epoch)] = json_sha256(order.tolist())
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, order[step * eff:].tolist()), batch_size=micro, num_workers=workers,
            collate_fn=collate_round2, pin_memory=cuda)
        it, mining = iter(loader), arm.spec.extra_copies > 0 and epoch >= warmup
        t0 = t_epoch = time.time()
        for k in range(step, per_epoch):
            mbs = [next(it) for _ in range(eff // micro)]
            if mining and k == 0:
                was = arm.model.training
                arm.model.eval()                    # logging only: must not touch the batch-norm statistics
                example = _mining_example(arm, mbs[0], order[:micro], data)
                arm.model.train(was)
                if len(example):
                    atomic_parquet(example, fit_dir / "mining" / f"e{epoch + 1:03d}.parquet")
            logs = arm.step(mbs, state["update"], mining)
            state["update"] += 1
            for name, v in logs.items():
                state["sums"][name] = state["sums"].get(name, 0.0) + v
            state["count"] += 1
            u = state["update"]
            if u == historical and u % per_epoch:
                state["wall"] += time.time() - t0
                record_point("historical", f"u{u:06d}")
                save_resume()
                t0 = time.time()
            elif u % int(tr["checkpoint_every_updates"]) == 0 and u % per_epoch:
                save_resume()
            late = deadline is not None and time.time() >= deadline
            if (Stop.flag or late or (max_updates is not None and u >= max_updates)) and u % per_epoch:
                state["wall"] += time.time() - t0
                save_resume()
                return finish("paused", "signal" if Stop.flag else "deadline" if late else "max_updates")
        state["wall"] += time.time() - t0
        done = state["update"] // per_epoch
        irap = record_point("epoch", f"e{done:03d}")
        state["stop_early"] = early_stop_update(state, done, irap, int(tr["patience_epochs"]),
                                                float(tr["min_improvement"]), int(tr["min_epochs"]))
        state["epoch_seconds"].append(time.time() - t_epoch)
        save_resume()
        more = not state["stop_early"] and done < epochs
        if more and (Stop.flag or (max_updates is not None and state["update"] >= max_updates)):
            return finish("paused", "signal" if Stop.flag else "max_updates")
