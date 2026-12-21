"""One fit: data, paired order, masked objective, cosine AdamW, validation every five epochs, resume and selection.

Pairing and streams. For seed ``s`` the example order of epoch ``e`` is a permutation drawn from the stream
``order:s:e`` (independent of the initialization stream ``init:s:random``), so all six configurations of a seed see
identical batches; the two fits of a loss pair start from the identical model state. Optimizer, schedule and history
are created fresh for every fit and restored only from that fit's own resume file.

Resume. ``resume.pt`` holds model, optimizer, update counter, epoch, position in the epoch, history and the best
record. It is written atomically every ``checkpoint_every_updates`` updates, at the end of every epoch and on SIGUSR1
/ SIGTERM (then the process exits 75). A resume file whose fit signature differs (configuration, data, code of the
training path) is refused.

Selection. The checkpoint with maximum validation IR-AP is ``best.pt`` (ties: earlier epoch, i.e. replaced only on a
strict improvement). Its validation candidates are saved for threshold selection. No early stopping.

.. code-block:: python

    fit = FitSpec.from_config(cfg, "A2", 0)
    run_fit(cfg, layout, fit, device="cuda")
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import signal
import socket
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import decode as D
from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import Layout, code_revision, json_sha256, read_json, scientific_config, write_json
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.inputs import open_inputs
from bragg_spotiflow.labels import geometric_mask, split_labels
from bragg_spotiflow.loss import denominators, merge_denominators, spotiflow_loss
from bragg_spotiflow.model import build_model, state_sha256, stream_seed
from bragg_spotiflow.targets import FrameDataset, collate

EXIT_PAUSED = 75
TRAINING_PATH_MODULES = ("train.py", "loss.py", "targets.py", "model.py", "decode.py", "matching.py", "metrics.py",
                         "labels.py", "inputs.py", "a7.py")


@dataclass(frozen=True)
class FitSpec:
    """Identity of one of the 12 fits.

    .. code-block:: python

        FitSpec.from_config(cfg, "C1", 1).name   # 'C1-s1'
    """

    config_id: str
    seed: int
    init: str
    dice: float

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], config_id: str, seed: int) -> FitSpec:
        c = cfg["configurations"][config_id]
        return cls(config_id, int(seed), str(c["init"]), float(c["dice"]))

    @property
    def name(self) -> str:
        return f"{self.config_id}-s{self.seed}"


def source_digest() -> str:
    """SHA-256 of the training-path source files (a change makes old resume files unusable).

    .. code-block:: python

        source_digest()[:12]
    """
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in TRAINING_PATH_MODULES:
        h.update(name.encode() + b"\0" + (root / name).read_bytes())
    return h.hexdigest()


def shared_signature(cfg: Mapping[str, Any], layout: Layout) -> dict[str, Any]:
    """Everything that must be identical across the 12 fits (configuration minus init/loss, data, code).

    .. code-block:: python

        sig = shared_signature(cfg, layout)
    """
    sci = scientific_config(cfg)
    sci = {k: v for k, v in sci.items() if k != "configurations"}
    split = read_json(layout.split_record)
    inputs = {s: read_json(layout.inputs / f"{s}.json")["frame_order_sha256"] for s in ("train", "validation")}
    return {"scientific_config_sha256": json_sha256(sci), "split_sha256": split["split_sha256"],
            "manifest_sha256": split["manifest_sha256"], "inputs": inputs, "source_sha256": source_digest()}


def epoch_order(cfg: Mapping[str, Any], seed: int, epoch: int, n: int) -> np.ndarray:
    """The epoch's example order (full batches only; the incomplete tail is dropped).

    .. code-block:: python

        order = epoch_order(cfg, 0, 3, 52350)   # identical for A1..C2 at seed 0
    """
    rng = np.random.default_rng(stream_seed(cfg["experiment_id"], seed, "order", epoch))
    perm = rng.permutation(n)
    eff = int(cfg["train"]["effective_batch"])
    return perm[: (n // eff) * eff]


def lr_at(cfg: Mapping[str, Any], update: int, total: int) -> float:
    """Cosine decay from ``lr`` at update 0 to ``min_lr`` at the last update (no warm-up).

    .. code-block:: python

        lr_at(cfg, 0, 100), lr_at(cfg, 99, 100)   # (1e-4, 1e-6)
    """
    t = cfg["train"]
    frac = update / max(1, total - 1)
    return float(t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1.0 + math.cos(math.pi * frac)))


def configure_determinism(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic kernels (warn-only), no cuDNN autotuning; returns the recorded numeric settings.

    .. code-block:: python

        configure_determinism(cfg)["deterministic"]
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    det = bool(cfg["train"]["deterministic"])
    torch.use_deterministic_algorithms(det, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = det
    return {"deterministic": det, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "precision": cfg["train"]["precision"]}


# ---------------------------------------------------------------------------------------------------------------------
# Data and prediction
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class SplitData:
    """Frames, labels and cached inputs of one split, with the frame/family indices used by scoring."""

    frames: pd.DataFrame
    references: pd.DataFrame
    ignore: pd.DataFrame
    inputs: np.ndarray
    families: list[str]


def load_split(cfg: Mapping[str, Any], layout: Layout, split: str, workers: int = 1,
               subset: int | None = None) -> SplitData:
    """Read one split (labels from the cache, inputs as a memmap); ``subset`` keeps the first frames (smoke only).

    .. code-block:: python

        val = load_split(cfg, layout, "validation", workers=16)
    """
    manifest = pd.read_parquet(layout.manifest_path)
    frames = manifest[manifest["split"] == split].reset_index(drop=True)
    inputs = open_inputs(layout, split, frames)
    refs, ignore = split_labels(cfg, layout, manifest, split, workers=workers)
    if subset is not None:
        frames = frames.iloc[:subset].copy()
        inputs = inputs[:subset]
        keep = set(frames["frame_id"])
        refs, ignore = refs[refs["frame_id"].isin(keep)], ignore[ignore["frame_id"].isin(keep)]
    families = sorted(frames["family_id"].unique())
    frames["frame"] = np.arange(len(frames))
    frames["family"] = frames["family_id"].map({f: i for i, f in enumerate(families)}).to_numpy(np.int64)
    return SplitData(frames, refs.reset_index(drop=True), ignore.reset_index(drop=True), inputs, families)


def _decode_chunk(args: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]) -> list[dict]:
    frames, alphas, logits, flows, opts = args
    out = []
    for f, a, z, fl in zip(frames, alphas, logits, flows, strict=True):
        c = D.decode_frame(z, fl, geometric_mask(float(a)), opts["nms"], opts["sigma"], opts["max_offset"],
                           opts["dup"])
        c["frame"] = np.full(len(c["logit"]), int(f), np.int32)
        c["rank"] = np.arange(len(c["logit"]), dtype=np.int32)
        out.append(c)
    return out


def decode_pool(workers: int) -> ProcessPoolExecutor:
    """Spawned CPU workers for decoding (safe next to an initialized CUDA context).

    .. code-block:: python

        with decode_pool(16) as pool: ...
    """
    return ProcessPoolExecutor(max(1, workers), mp_context=multiprocessing.get_context("spawn"))


@torch.no_grad()
def predict_split(cfg: Mapping[str, Any], model: torch.nn.Module, data: SplitData, device: str,
                  pool: ProcessPoolExecutor | None, batch: int = 32,
                  keep_maps: Callable[[int], bool] | None = None) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Candidates of every frame of a split (eval mode), and optionally raw maps of selected frames.

    Returns
    -------
    tuple[pd.DataFrame, dict[int, np.ndarray]]
        Candidate table (``frame, rank`` + :data:`bragg_spotiflow.decode.CANDIDATE_FIELDS`, ``family``) and
        ``{frame: (4, 256, 256)}`` logit + flow maps for frames where ``keep_maps(frame)`` is true.

    .. code-block:: python

        cand, _ = predict_split(cfg, model, val, "cuda", pool)
    """
    model.eval()
    opts = {"nms": float(cfg["decode"]["nms_radius_px"]), "sigma": float(cfg["loss"]["sigma_px"]),
            "max_offset": float(cfg["decode"]["max_offset_px"]), "dup": float(cfg["decode"]["near_duplicate_px"])}
    alphas = data.frames["alpha_mrad"].to_numpy()
    futures, results, maps = [], [], {}
    for a in range(0, len(data.frames), batch):
        idx = np.arange(a, min(a + batch, len(data.frames)))
        x = torch.from_numpy(np.ascontiguousarray(data.inputs[idx], dtype=np.float32))[:, None].to(device)
        out = model(x)
        logits = out["heatmaps"][0][:, 0].float().cpu().numpy()
        flows = out["flow"].float().cpu().numpy()
        if keep_maps is not None:
            for k, i in enumerate(idx):
                if keep_maps(int(i)):
                    maps[int(i)] = np.concatenate([logits[k][None], flows[k]], axis=0)
        job = (idx, alphas[idx], logits, flows, opts)
        if pool is None:
            results.extend(_decode_chunk(job))
        else:
            futures.append(pool.submit(_decode_chunk, job))
    for fut in futures:
        results.extend(fut.result())
    fields = [*D.CANDIDATE_FIELDS, "frame", "rank"]
    table = pd.DataFrame({k: np.concatenate([r[k] for r in results]) if results else np.empty(0) for k in fields})
    table["family"] = data.frames["family"].to_numpy()[table["frame"].to_numpy()]
    return table, maps


def validation_scores(cfg: Mapping[str, Any], cand: pd.DataFrame, data: SplitData) -> dict[str, float]:
    """IR-AP (primary) and AP at the match radius on a split's candidates.

    .. code-block:: python

        validation_scores(cfg, cand, val)["irap"]
    """
    radii = {1: disk_radius_px(1), 2: disk_radius_px(2), 4: disk_radius_px(4)}
    ev = cand.copy()
    refs = MT.reference_table(data.references, data.frames, cfg["evaluation"]["weak_percentile"],
                              cfg["evaluation"]["strong_percentile"], radii)
    ri, dist = MT.match_split(ev, refs, float(cfg["evaluation"]["match_radius_px"]))
    ev["ref"], ev["dist"], ev["tp"] = ri, dist, ri >= 0
    return MT.ranked_point(ev, refs, len(data.families))


@torch.no_grad()
def validation_loss(cfg: Mapping[str, Any], model: torch.nn.Module, data: SplitData, device: str, spec: FitSpec,
                    batch: int = 32) -> dict[str, float]:
    """Mean masked loss components on a split in eval mode (frame-weighted over batches of the given size).

    .. code-block:: python

        validation_loss(cfg, model, val, "cuda", spec)["base"]
    """
    model.eval()
    ds = FrameDataset(data.inputs, data.frames, data.references, data.ignore, model.config.levels,
                      cfg["loss"]["sigma_px"])
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=min(
        8, int(cfg["train"]["num_workers"])), collate_fn=collate)
    totals: dict[str, float] = {}
    n = 0
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        parts = spotiflow_loss(model(b["img"]), b, cfg["loss"]["pos_weight"], cfg["loss"]["positive_threshold"],
                               spec.dice, cfg["loss"]["dice_eps"])
        k = len(b["img"])
        for name, v in parts.items():
            totals[name] = totals.get(name, 0.0) + float(v) * k
        n += k
    return {f"val_{k}": v / max(1, n) for k, v in totals.items()}


# ---------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------


class _Stop:
    flag = False

    @classmethod
    def handler(cls, signum: int, frame: Any) -> None:
        cls.flag = True


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_fit(cfg: Mapping[str, Any], layout: Layout, spec: FitSpec, device: str, *, train_subset: int | None = None,
            val_subset: int | None = None, out_dir: Path | None = None, max_updates: int | None = None,
            decode_workers: int = 8, label_workers: int = 1) -> dict[str, Any]:
    """Train (or resume) one fit to completion; returns the completion record (also ``done.json``).

    ``max_updates`` stops early after that many total updates with a resume file (tests of interruption only).

    .. code-block:: python

        record = run_fit(cfg, layout, FitSpec.from_config(cfg, "B1", 0), "cuda", decode_workers=16)
    """
    fit_dir = Path(out_dir) if out_dir is not None else layout.fit_dir(spec.config_id, spec.seed)
    fit_dir.mkdir(parents=True, exist_ok=True)
    if (fit_dir / "done.json").is_file():
        return read_json(fit_dir / "done.json")
    numerics = configure_determinism(cfg)
    t_cfg = cfg["train"]
    eff, micro = int(t_cfg["effective_batch"]), int(t_cfg["microbatch"])
    if eff % micro:
        raise ValueError("effective_batch must be a multiple of microbatch")
    accum = eff // micro
    train = load_split(cfg, layout, "train", workers=label_workers, subset=train_subset)
    val = load_split(cfg, layout, "validation", workers=label_workers, subset=val_subset)
    shared = shared_signature(cfg, layout)
    signature = json_sha256({"shared": shared, "fit": asdict(spec), "train_subset": train_subset,
                             "val_subset": val_subset})
    model, init_info = build_model(cfg, spec.init, spec.seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t_cfg["lr"], betas=tuple(t_cfg["betas"]),
                            weight_decay=t_cfg["weight_decay"])
    n_batches = len(train.frames) // eff
    total = n_batches * int(t_cfg["epochs"])
    state = {"update": 0, "epoch": 0, "step": 0, "history": [], "best": {"irap": -math.inf, "epoch": None},
             "epoch_sums": {}, "epoch_count": 0, "wall": 0.0}
    resume = fit_dir / "resume.pt"
    if resume.is_file():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{spec.name}: resume file from a different configuration, data or code")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
    else:
        write_json(fit_dir / "fit.json", {"fit": asdict(spec), "signature": signature, "shared": shared,
                                          "init": init_info, "numerics": numerics, "updates_total": total,
                                          "batches_per_epoch": n_batches, "accumulation": accum,
                                          "train_frames": len(train.frames), "val_frames": len(val.frames)})
    ds = FrameDataset(train.inputs, train.frames, train.references, train.ignore, model.config.levels,
                      cfg["loss"]["sigma_px"])
    # Append-only record of every start or resume of this fit.
    start = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "update": state["update"],
             "epoch": state["epoch"], "host": socket.gethostname(), "command": sys.argv,
             "code": code_revision(layout.project),
             "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                                                      "SLURM_RESTART_COUNT")}}
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps(start) + "\n")
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, _Stop.handler)
    validate_every = int(t_cfg["validate_every"])
    epochs = int(t_cfg["epochs"])
    pool = decode_pool(decode_workers) if decode_workers > 1 else None

    def save_resume() -> None:
        _atomic_save({"signature": signature, "model": model.state_dict(), "optimizer": opt.state_dict(),
                      "state": state}, resume)

    try:
        while state["epoch"] < epochs:
            epoch = state["epoch"]
            order = epoch_order(cfg, spec.seed, epoch, len(train.frames))
            start = state["step"] * eff
            loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(ds, order[start:].tolist()), batch_size=micro, shuffle=False,
                num_workers=int(t_cfg["num_workers"]), collate_fn=collate, pin_memory=device.startswith("cuda"),
                persistent_workers=False)
            it = iter(loader)
            model.train()
            t0 = time.time()
            while state["step"] < n_batches:
                mbs = [next(it) for _ in range(accum)]
                den = merge_denominators([denominators(mb, model.config.levels) for mb in mbs])
                for g in opt.param_groups:
                    g["lr"] = lr_at(cfg, state["update"], total)
                opt.zero_grad(set_to_none=True)
                logs: dict[str, float] = {}
                for mb in mbs:
                    mb = {k: v.to(device, non_blocking=True) for k, v in mb.items()}
                    parts = spotiflow_loss(model(mb["img"]), mb, cfg["loss"]["pos_weight"],
                                           cfg["loss"]["positive_threshold"], spec.dice, cfg["loss"]["dice_eps"],
                                           den)
                    parts["loss"].backward()
                    for k, v in parts.items():
                        logs[k] = logs.get(k, 0.0) + float(v.detach())
                if not all(math.isfinite(v) for v in logs.values()):
                    raise FloatingPointError(f"{spec.name}: non-finite loss at update {state['update']}: {logs}")
                opt.step()
                state["update"] += 1
                state["step"] += 1
                for k, v in logs.items():
                    state["epoch_sums"][k] = state["epoch_sums"].get(k, 0.0) + v
                state["epoch_count"] += 1
                every = int(t_cfg["checkpoint_every_updates"])
                if _Stop.flag or (max_updates is not None and state["update"] >= max_updates):
                    state["wall"] += time.time() - t0
                    save_resume()
                    return {"status": "paused", "update": state["update"]}
                if every and state["update"] % every == 0:
                    save_resume()
            del it, loader
            state["wall"] += time.time() - t0
            row = {"epoch": epoch + 1, "update": state["update"], "lr_last": lr_at(cfg, state["update"] - 1, total),
                   **{f"train_{k}": v / max(1, state["epoch_count"]) for k, v in state["epoch_sums"].items()},
                   "epoch_seconds": time.time() - t0}
            if device.startswith("cuda"):
                row["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
            if (epoch + 1) % validate_every == 0 or epoch + 1 == epochs:
                tv = time.time()
                cand, _ = predict_split(cfg, model, val, device, pool)
                scores = validation_scores(cfg, cand, val)
                row |= {"val_irap": scores["irap"], "val_ap": scores["ap"],
                        **validation_loss(cfg, model, val, device, spec), "val_seconds": time.time() - tv,
                        "val_candidates_per_frame": len(cand) / max(1, len(val.frames))}
                if scores["irap"] > state["best"]["irap"]:
                    state["best"] = {"irap": scores["irap"], "ap": scores["ap"], "epoch": epoch + 1,
                                     "update": state["update"]}
                    _atomic_save({"state_dict": model.state_dict(), "epoch": epoch + 1}, fit_dir / "best.pt")
                    cand.to_parquet(fit_dir / "best_validation_candidates.parquet", compression="zstd")
                model.train()
            state["history"].append(row)
            pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
            state.update(epoch=epoch + 1, step=0, epoch_sums={}, epoch_count=0)
            save_resume()
    finally:
        if pool is not None:
            pool.shutdown()
    best = torch.load(fit_dir / "best.pt", map_location="cpu", weights_only=False)
    record = {"fit": asdict(spec), "status": "complete", "signature": signature, "best": state["best"],
              "best_state_sha256": state_sha256(best["state_dict"]), "final_state_sha256": state_sha256(model),
              "updates": state["update"], "train_seconds": state["wall"], "init": init_info, "numerics": numerics}
    _atomic_save({"state_dict": model.state_dict(), "epoch": epochs}, fit_dir / "last.pt")
    write_json(fit_dir / "done.json", record)
    return record
