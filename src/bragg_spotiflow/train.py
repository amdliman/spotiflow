"""One fit: data, paired order, masked objective, cosine AdamW over a fixed number of updates, resume.

Budget. Every fit runs the same number of updates ``U`` (frozen before the first fit, see
:mod:`bragg_spotiflow.benchmark`) with cosine decay over ``U``; the final checkpoint ``final.pt`` is the one evaluated.
Learning-curve points (update 0, i.e. the initialization itself, and ``validations`` evenly spaced points) are scored on
a fixed hash-chosen validation subset; they are diagnostics, not a selection rule.

Pairing and streams. For seed ``s`` the example order of epoch ``e`` is a permutation drawn from the stream
``order:s:e`` (independent of the initialization stream ``init:s:random``), so all six configurations of a seed see
identical batches; the two fits of a loss pair start from the identical model state. Optimizer, schedule and history
are created fresh for every fit and restored only from that fit's own resume file.

Resume. ``resume.pt`` holds model, optimizer, update counter, history and timing. It is written atomically every
``checkpoint_every_updates`` updates, at every learning-curve point, and on SIGUSR1 / SIGTERM or a passed deadline
(then the fit returns ``paused``). A resume file whose fit signature differs (configuration, budget, data, code of the
training path) is refused.

.. code-block:: python

    fit = FitSpec.from_config(cfg, "A2", 0)
    run_fit(cfg, layout, fit, "cuda", updates=4000)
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


def _assemble(frames: pd.DataFrame, refs: pd.DataFrame, ignore: pd.DataFrame, inputs: np.ndarray) -> SplitData:
    families = sorted(frames["family_id"].unique())
    frames = frames.reset_index(drop=True)
    frames["frame"] = np.arange(len(frames))
    frames["family"] = frames["family_id"].map({f: i for i, f in enumerate(families)}).to_numpy(np.int64)
    return SplitData(frames, refs.reset_index(drop=True), ignore.reset_index(drop=True), inputs, families)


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
    data = _assemble(frames, refs, ignore, inputs)
    return select_frames(data, np.arange(min(subset, len(frames)))) if subset is not None else data


def select_frames(data: SplitData, positions: np.ndarray) -> SplitData:
    """The split restricted to the given frame positions, renumbered, with its inputs loaded into memory.

    .. code-block:: python

        sub = select_frames(val, validation_subset(cfg, val.frames))
    """
    positions = np.asarray(positions, dtype=np.int64)
    frames = data.frames.iloc[positions].drop(columns=["frame", "family"])
    keep = set(frames["frame_id"])
    refs = data.references[data.references["frame_id"].isin(keep)]
    ignore = data.ignore[data.ignore["frame_id"].isin(keep)]
    return _assemble(frames, refs, ignore, np.asarray(data.inputs[positions]))


def validation_subset(cfg: Mapping[str, Any], frames: pd.DataFrame) -> np.ndarray:
    """Positions of the fixed learning-curve frames: per angle, the first ``k`` frames ordered by a hash of the ID.

    .. code-block:: python

        pos = validation_subset(cfg, val.frames)   # 3 x 256 positions, sorted
    """
    k = int(cfg["train"]["validation_subset_per_angle"])
    key = np.array([json_sha256(["validation_subset", cfg["experiment_id"], f]) for f in frames["frame_id"]])
    out: list[int] = []
    for alpha in sorted(frames["alpha_mrad"].unique()):
        idx = np.flatnonzero(frames["alpha_mrad"].to_numpy() == alpha)
        out.extend(idx[np.argsort(key[idx], kind="stable")][:k].tolist())
    return np.sort(np.asarray(out, dtype=np.int64))


def validation_points(total: int, n: int) -> list[int]:
    """Updates after which the learning curve is scored (update 0 is always scored first).

    .. code-block:: python

        validation_points(4000, 3)   # [1333, 2667, 4000]
    """
    return sorted({max(1, round(total * k / n)) for k in range(1, n + 1)})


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


def run_fit(cfg: Mapping[str, Any], layout: Layout, spec: FitSpec, device: str, updates: int, *,
            data: tuple[SplitData, SplitData] | None = None, train_subset: int | None = None,
            out_dir: Path | None = None, max_updates: int | None = None, deadline: float | None = None,
            decode_workers: int = 8, label_workers: int = 1) -> dict[str, Any]:
    """Train (or resume) one fit for ``updates`` updates; returns the completion record (also ``done.json``).

    ``data`` is a preloaded (train, validation subset) pair reused across fits. ``max_updates`` (interruption tests)
    and ``deadline`` (Unix time) pause the fit with a resume file and return ``{"status": "paused"}``.

    .. code-block:: python

        record = run_fit(cfg, layout, FitSpec.from_config(cfg, "B1", 0), "cuda", 4000, decode_workers=16)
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
    if data is None:
        train = load_split(cfg, layout, "train", workers=label_workers, subset=train_subset)
        full = load_split(cfg, layout, "validation", workers=label_workers)
        val = select_frames(full, validation_subset(cfg, full.frames))
    else:
        train, val = data
    total = int(updates)
    n_batches = len(train.frames) // eff
    if total < 1 or n_batches < 1:
        raise ValueError(f"{spec.name}: needs at least one update and one full batch")
    points = validation_points(total, int(t_cfg["validations"]))
    shared = shared_signature(cfg, layout)
    signature = json_sha256({"shared": shared, "fit": asdict(spec), "updates": total, "train_subset": train_subset})
    model, init_info = build_model(cfg, spec.init, spec.seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t_cfg["lr"], betas=tuple(t_cfg["betas"]),
                            weight_decay=t_cfg["weight_decay"])
    state: dict[str, Any] = {"update": 0, "history": [], "sums": {}, "count": 0, "wall": 0.0, "val_wall": 0.0}
    resume = fit_dir / "resume.pt"
    if resume.is_file():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise RuntimeError(f"{spec.name}: resume file from a different configuration, budget, data or code")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
    else:
        write_json(fit_dir / "fit.json", {"fit": asdict(spec), "signature": signature, "shared": shared,
                                          "init": init_info, "numerics": numerics, "updates_total": total,
                                          "epochs_equivalent": total * eff / len(train.frames),
                                          "batches_per_epoch": n_batches, "accumulation": accum,
                                          "validation_points": points, "train_frames": len(train.frames),
                                          "val_subset_frames": len(val.frames)})
    ds = FrameDataset(train.inputs, train.frames, train.references, train.ignore, model.config.levels,
                      cfg["loss"]["sigma_px"])
    # Append-only record of every start or resume of this fit.
    start = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "update": state["update"],
             "host": socket.gethostname(), "command": sys.argv, "code": code_revision(layout.project),
             "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps(start) + "\n")
    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, _Stop.handler)
    every = int(t_cfg["checkpoint_every_updates"])
    pool = decode_pool(decode_workers) if decode_workers > 1 else None

    def save_resume() -> None:
        _atomic_save({"signature": signature, "model": model.state_dict(), "optimizer": opt.state_dict(),
                      "state": state}, resume)

    def learning_curve_point() -> None:
        # Score the current weights on the fixed validation subset; train_* are means since the previous point.
        tv = time.time()
        cand, _ = predict_split(cfg, model, val, device, pool)
        scores = validation_scores(cfg, cand, val)
        u = state["update"]
        row = {"update": u, "epoch": u / n_batches, "lr": lr_at(cfg, u - 1, total) if u else np.nan,
               **{f"train_{k}": v / state["count"] for k, v in state["sums"].items()},
               "val_irap": scores["irap"], "val_ap": scores["ap"], **validation_loss(cfg, model, val, device, spec),
               "val_candidates_per_frame": len(cand) / max(1, len(val.frames)), "val_seconds": time.time() - tv,
               "train_seconds_cumulative": state["wall"]}
        if device.startswith("cuda"):
            row["gpu_peak_bytes"] = int(torch.cuda.max_memory_allocated())
        state["history"].append(row)
        state["val_wall"] += row["val_seconds"]
        state["sums"], state["count"] = {}, 0
        pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        model.train()

    try:
        if not state["history"]:
            learning_curve_point()          # update 0: the initialization itself (zero-shot for pretrained weights)
            save_resume()
        while state["update"] < total:
            epoch, step = divmod(state["update"], n_batches)
            stop = min(n_batches, step + total - state["update"])
            order = epoch_order(cfg, spec.seed, epoch, len(train.frames))
            loader = torch.utils.data.DataLoader(
                torch.utils.data.Subset(ds, order[step * eff:stop * eff].tolist()), batch_size=micro, shuffle=False,
                num_workers=int(t_cfg["num_workers"]), collate_fn=collate, pin_memory=device.startswith("cuda"),
                persistent_workers=False)
            it = iter(loader)
            model.train()
            t0 = time.time()
            for _ in range(stop - step):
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
                for k, v in logs.items():
                    state["sums"][k] = state["sums"].get(k, 0.0) + v
                state["count"] += 1
                if state["update"] in points:
                    state["wall"] += time.time() - t0
                    learning_curve_point()
                    save_resume()
                    t0 = time.time()
                elif every and state["update"] % every == 0:
                    save_resume()
                late = deadline is not None and time.time() >= deadline
                if _Stop.flag or late or (max_updates is not None and state["update"] >= max_updates):
                    state["wall"] += time.time() - t0
                    save_resume()
                    return {"status": "paused", "update": state["update"]}
            state["wall"] += time.time() - t0
            del it, loader
    finally:
        if pool is not None:
            pool.shutdown()
    _atomic_save({"state_dict": model.state_dict(), "update": total}, fit_dir / "final.pt")
    last = state["history"][-1]
    record = {"fit": asdict(spec), "status": "complete", "signature": signature, "updates": total,
              "final_state_sha256": state_sha256(model), "final_val_subset": {"irap": last["val_irap"],
                                                                             "ap": last["val_ap"]},
              "train_seconds": state["wall"], "validation_seconds": state["val_wall"], "init": init_info,
              "numerics": numerics}
    write_json(fit_dir / "done.json", record)
    resume.unlink()
    return record
