"""GPU budget: calibration on the allocated GPU, the frozen update count, the one-job runner, and smoke runs.

The whole experiment may use at most ``budget.gpu_hours`` of GPU time, spent in one 1-GPU job:

1. :func:`calibrate` times ``calibration_updates`` real training updates (after 5 warm-up updates; real loader,
   random init, Dice on) and one learning-curve validation on the allocated GPU.
2. :func:`freeze_budget` turns the time left before the job's deadline into the largest equal update count ``U`` for
   the 12 fits (:func:`updates_for_budget`) and writes ``frozen.json`` before the first fit. ``U`` never changes
   afterwards; training refuses data, configuration or code that differ from the record.
3. :func:`run_budget` trains the fits in order (seed 0: A1..C2, then seed 1) and pauses cleanly at the deadline.

The smoke runs write separate experiment roots (``<experiment_id>-smoke`` / ``-chain``) and exercise the code paths.

.. code-block:: python

    rec = run_budget(cfg, layout, "cuda", deadline=time.time() + 3 * 3600, workers=16)
    rec = run_smoke(cfg, layout, "cpu", workers=4)
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import socket
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import data as DT
from bragg_spotiflow.config import Layout, code_revision, fit_ids, read_json, scientific_config, write_json
from bragg_spotiflow.loss import denominators, merge_denominators, spotiflow_loss
from bragg_spotiflow.model import build_model
from bragg_spotiflow.targets import FrameDataset, collate
from bragg_spotiflow.train import (
    FitSpec,
    SplitData,
    configure_determinism,
    decode_pool,
    epoch_order,
    load_split,
    predict_split,
    run_fit,
    select_frames,
    shared_signature,
    validation_loss,
    validation_scores,
    validation_subset,
)

WARMUP_UPDATES = 5


def _utc(t: float | None = None) -> str:
    return datetime.datetime.fromtimestamp(time.time() if t is None else t, datetime.UTC).isoformat()


def calibrate(cfg: Mapping[str, Any], layout: Layout, device: str, train: SplitData, val: SplitData,
              workers: int) -> dict[str, Any]:
    """Seconds per training update and per learning-curve validation on this device; writes ``benchmark/``.

    .. code-block:: python

        calibrate(cfg, layout, "cuda", train, val_subset, 16)["seconds_per_update"]
    """
    numerics = configure_determinism(cfg)
    t, lc = cfg["train"], cfg["loss"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    n = int(cfg["budget"]["calibration_updates"])
    cuda = device.startswith("cuda")
    model, _ = build_model(cfg, "random", 0)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=tuple(t["betas"]), weight_decay=t["weight_decay"])
    ds = FrameDataset(train.inputs, train.frames, train.references, train.ignore, model.config.levels,
                      lc["sigma_px"])
    # Seed-0 example order, continued into later epochs if the split is smaller than the calibration.
    need = (WARMUP_UPDATES + n) * eff
    per_epoch = (len(train.frames) // eff) * eff
    if per_epoch == 0:
        raise ValueError("the training split has fewer frames than one batch")
    order = np.concatenate([epoch_order(cfg, 0, e, len(train.frames)) for e in range(-(-need // per_epoch))])[:need]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, order.tolist()), batch_size=micro,
                                         num_workers=int(t["num_workers"]), collate_fn=collate, pin_memory=cuda)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    wait = 0.0
    t_start = time.time()
    for u in range(WARMUP_UPDATES + n):
        if u == WARMUP_UPDATES:
            if cuda:
                torch.cuda.synchronize()
            t_start, wait = time.time(), 0.0
        t0 = time.time()
        mbs = [next(it) for _ in range(eff // micro)]
        wait += time.time() - t0
        opt.zero_grad(set_to_none=True)
        den = merge_denominators([denominators(mb, model.config.levels) for mb in mbs])
        for mb in mbs:
            mb = {k: v.to(device, non_blocking=True) for k, v in mb.items()}
            spotiflow_loss(model(mb["img"]), mb, lc["pos_weight"], lc["positive_threshold"], 0.5, lc["dice_eps"],
                           den)["loss"].backward()
        opt.step()
    if cuda:
        torch.cuda.synchronize()
    # Mean (not median) wall time per update, so loader stalls are paid for.
    s_update = (time.time() - t_start) / n
    del it, loader
    # One learning-curve point with untrained weights (many candidates, so decoding is not underestimated).
    with decode_pool(workers) as pool:
        tv = time.time()
        cand, _ = predict_split(cfg, model, val, device, pool)
        validation_scores(cfg, cand, val)
        validation_loss(cfg, model, val, device, FitSpec("C2", 0, "random", 0.5))
        s_val = time.time() - tv
    rec = {"utc": _utc(), "device": device, "gpu": torch.cuda.get_device_name(0) if cuda else None,
           "numerics": numerics, "microbatch": micro, "accumulation": eff // micro, "timed_updates": n,
           "seconds_per_update": s_update, "loader_wait_fraction": wait / max(1e-9, s_update * n),
           "seconds_per_validation": s_val, "validation_frames": len(val.frames),
           "val_candidates_per_frame_untrained": len(cand) / max(1, len(val.frames)),
           "gpu_peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None}
    write_json(layout.root / "benchmark" / f"calibration_{device.replace(':', '')}.json", rec)
    return rec


def updates_for_budget(available_s: float, n_fits: int, n_validations: int, s_update: float, s_validation: float,
                       overhead_s: float, safety: float) -> int:
    """Largest equal update count per fit such that ``n_fits`` fits finish in ``available_s`` seconds.

    Each fit costs ``overhead_s + n_validations * s_validation * safety + U * s_update * safety``.

    .. code-block:: python

        updates_for_budget(9000, 12, 4, 0.15, 15, 60, 1.15)   # 3600
    """
    per_fit = available_s / n_fits - overhead_s - n_validations * s_validation * safety
    return max(0, math.floor(per_fit / (s_update * safety)))


def freeze_budget(cfg: Mapping[str, Any], layout: Layout, calib: Mapping[str, Any] | None = None,
                  deadline: float | None = None) -> dict[str, Any]:
    """Fix the update count of every fit before the first fit and record it with the shared fit signature.

    With ``train.updates: budget`` the count comes from the calibration and the time left before ``deadline``
    (Unix time) minus ``budget.reserve_minutes``; an integer ``train.updates`` is used as given. Never overwrites a
    different record (a changed budget needs a new experiment ID).

    Raises
    ------
    RuntimeError
        If a different frozen record exists, or the budget allows fewer than ``budget.min_updates`` per fit.

    .. code-block:: python

        freeze_budget(cfg, layout, calib, deadline)["budget"]["updates_per_fit"]
    """
    shared = shared_signature(cfg, layout)
    path = layout.root / "frozen.json"
    if path.is_file():
        old = read_json(path)
        if old["shared"] != shared:
            raise RuntimeError("a different frozen record exists; use a new experiment_id for a new budget")
        return old
    t, b = cfg["train"], cfg["budget"]
    n_train = int((pd.read_parquet(layout.manifest_path, columns=["split"])["split"] == "train").sum())
    n_fits, n_val = len(fit_ids(cfg)), int(t["validations"]) + 1
    budget: dict[str, Any] = {"mode": "budget" if t["updates"] == "budget" else "fixed", "fits": n_fits,
                              "train_frames": n_train}
    if t["updates"] == "budget":
        if calib is None or deadline is None:
            raise ValueError("a budget freeze needs the calibration and the job deadline")
        available = deadline - time.time() - 60 * float(b["reserve_minutes"])
        u = updates_for_budget(available, n_fits, n_val, calib["seconds_per_update"],
                               calib["seconds_per_validation"], float(b["per_fit_overhead_s"]), float(b["safety"]))
        if u < int(b["min_updates"]):
            raise RuntimeError(f"only {u} updates per fit fit in the GPU budget (minimum {b['min_updates']}); "
                               "nothing was trained")
        budget |= {"deadline_utc": _utc(deadline), "available_seconds": available, "calibration": dict(calib),
                   "predicted_seconds_per_fit": float(b["per_fit_overhead_s"]) + float(b["safety"]) * (
                       n_val * calib["seconds_per_validation"] + u * calib["seconds_per_update"])}
    else:
        u = int(t["updates"])
    budget |= {"updates_per_fit": u, "epochs_equivalent": u * int(t["effective_batch"]) / max(1, n_train)}
    record = {"created_utc": _utc(), "shared": shared, "scientific_config": scientific_config(cfg),
              "budget": budget, "code": code_revision(layout.project)}
    write_json(path, record)
    return record


def check_frozen(cfg: Mapping[str, Any], layout: Layout) -> None:
    """Refuse to train unless the current data, configuration and code match the frozen record.

    .. code-block:: python

        check_frozen(cfg, layout)
    """
    path = layout.root / "frozen.json"
    if not path.is_file():
        raise RuntimeError("no frozen budget record: the GPU job writes it after calibration (`train` without --fit)")
    frozen, now = read_json(path)["shared"], shared_signature(cfg, layout)
    diff = [k for k in frozen if frozen[k] != now.get(k)]
    if diff:
        raise RuntimeError(f"current state differs from the frozen record in {diff}")


def fit_updates(cfg: Mapping[str, Any], layout: Layout) -> int:
    """The update count of every fit: the configured integer, or the frozen budget.

    .. code-block:: python

        fit_updates(cfg, layout)
    """
    if cfg["train"]["updates"] != "budget":
        return int(cfg["train"]["updates"])
    return int(read_json(layout.root / "frozen.json")["budget"]["updates_per_fit"])


def run_budget(cfg: Mapping[str, Any], layout: Layout, device: str, deadline: float, workers: int
               ) -> dict[str, Any]:
    """The GPU job: load data once, calibrate and freeze (first run only), then train every incomplete fit in order.

    A fit still running 9 minutes before ``deadline`` (or on SIGUSR1) is paused with a resume file and the run
    stops; the start and end of each run are appended to ``gpu_runs.jsonl``.

    .. code-block:: python

        run_budget(cfg, layout, "cuda", deadline, 16)["status"]   # 'complete' or 'paused'
    """
    log_path = layout.root / "gpu_runs.jsonl"
    t0 = time.time()
    entry: dict[str, Any] = {"utc_start": _utc(t0), "deadline_utc": _utc(deadline), "host": socket.gethostname(),
                             "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "device": device}
    with open(log_path, "a") as fh:
        fh.write(json.dumps({"event": "start", **entry}) + "\n")
    train = load_split(cfg, layout, "train", workers=workers)
    full = load_split(cfg, layout, "validation", workers=workers)
    val = select_frames(full, validation_subset(cfg, full.frames))
    del full
    if (layout.root / "frozen.json").is_file():
        check_frozen(cfg, layout)
    else:
        calib = calibrate(cfg, layout, device, train, val, workers) if cfg["train"]["updates"] == "budget" else None
        freeze_budget(cfg, layout, calib, deadline)
    updates = fit_updates(cfg, layout)
    status, done = "complete", []
    for c, s in fit_ids(cfg):
        # Pause on our own clock too, in case Slurm's signal ten minutes before the limit is missed.
        rec = run_fit(cfg, layout, FitSpec.from_config(cfg, c, s), device, updates, data=(train, val),
                      deadline=deadline - 9 * 60, decode_workers=workers)
        if rec.get("status") == "paused":
            status = "paused"
            break
        done.append(f"{c}-s{s}")
    entry |= {"utc_end": _utc(), "seconds": time.time() - t0, "status": status, "updates_per_fit": updates,
              "fits_complete_after_run": done}
    with open(log_path, "a") as fh:
        fh.write(json.dumps({"event": "end", **entry}) + "\n")
    return entry


def smoke_config(cfg: Mapping[str, Any], workers: int = 2) -> dict[str, Any]:
    """The smoke variant of the configuration: own root, 6 updates of batch 4 as 2 x 2, two learning-curve points.

    .. code-block:: python

        Layout.from_config(smoke_config(cfg)).root.name   # 'sf-bragg-v2-smoke'
    """
    scfg = copy.deepcopy(dict(cfg))
    scfg["experiment_id"] = f"{cfg['experiment_id']}-smoke"
    scfg["train"] |= {"updates": 6, "validations": 2, "validation_subset_per_angle": 4, "effective_batch": 4,
                      "microbatch": 2, "num_workers": min(2, workers), "checkpoint_every_updates": 5}
    return scfg


def run_smoke(cfg: Mapping[str, Any], layout: Layout, device: str, workers: int, stacks_per_split: int = 3
              ) -> dict[str, Any]:
    """Short real-data end-to-end training in a separate smoke root (never the production experiment).

    .. code-block:: python

        rec = run_smoke(cfg, layout, "cpu", workers=4)
    """
    from bragg_spotiflow.prepare import prepare_split

    scfg = smoke_config(cfg, workers)
    sl = Layout.from_config(scfg)
    catalog = DT.read_catalog(scfg)
    split = DT.assign_split(scfg, DT.build_families(scfg, catalog))
    chosen = []
    for name in ("train", "validation"):
        uu = sorted(split.loc[split["split"] == name, "uuid"])[:stacks_per_split]
        chosen += list(catalog[catalog["uuid"].isin(uu) & (catalog["alpha_mrad"] == 2)]["rel_path"])
    stacks = DT.audit_stacks(scfg, catalog, full=True, workers=min(4, workers), subset=chosen)
    manifest, record = DT.build_manifest(scfg, catalog, stacks, split)
    sl.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(sl.manifest_path, index=False)
    write_json(sl.split_record, record)
    for s in ("train", "validation"):
        prepare_split(scfg, sl, s, workers=min(4, workers))
    results = {}
    for cid in ("B2", "C1"):
        spec = FitSpec.from_config(scfg, cid, 0)
        rec = run_fit(scfg, sl, spec, device, int(scfg["train"]["updates"]), train_subset=40, decode_workers=1,
                      label_workers=1)
        hist = pd.read_csv(sl.fit_dir(cid, 0) / "history.csv")
        results[spec.name] = {"final_val_subset": rec["final_val_subset"], "history": hist.to_dict("records")}
    write_json(sl.root / "smoke.json", results)
    return results


def run_chain_smoke(cfg: Mapping[str, Any], device: str, workers: int, specimens: Mapping[str, int] | None = None
                    ) -> dict[str, Any]:
    """Whole chain on a few frames in its own root: 12 tiny fits, lock, test prediction, scoring, report.

    Frames: depths 4, 12, 20 of every angle of the first specimens of each split (2 train, 2 validation, 3 test).
    Three updates of batch 6 as 2 x 3, 50 bootstrap draws. Exercises code paths only; numbers carry no meaning.

    .. code-block:: python

        run_chain_smoke(cfg, "cpu", workers=4)["report"]
    """
    from bragg_spotiflow.evaluate import evaluate_all
    from bragg_spotiflow.prepare import prepare_split
    from bragg_spotiflow.report import build_report

    specimens = dict(specimens or {"train": 2, "validation": 2, "test": 3})
    scfg = smoke_config(cfg, workers)
    scfg["experiment_id"] = f"{cfg['experiment_id']}-chain"
    scfg["train"] |= {"updates": 3, "validations": 1, "validation_subset_per_angle": 2, "effective_batch": 6,
                      "microbatch": 3}
    scfg["evaluation"] = copy.deepcopy(dict(cfg["evaluation"]))
    scfg["evaluation"]["bootstrap"] = dict(cfg["evaluation"]["bootstrap"]) | {"draws": 50}
    scfg["evaluation"]["overlay_frames_per_angle"] = 1
    sl = Layout.from_config(scfg)
    catalog = DT.read_catalog(scfg)
    split = DT.assign_split(scfg, DT.build_families(scfg, catalog))
    chosen = []
    for name, k in specimens.items():
        uu = sorted(split.loc[split["split"] == name, "uuid"])[:k]
        chosen += list(catalog[catalog["uuid"].isin(uu)]["rel_path"])
    stacks = DT.audit_stacks(scfg, catalog, full=False, workers=min(4, workers), subset=chosen)
    manifest, _ = DT.build_manifest(scfg, catalog, stacks, split)
    manifest = manifest[manifest["depth_index"].isin([4, 12, 20])].reset_index(drop=True)
    record = DT.split_record(scfg, manifest, stacks.iloc[0:0])
    sl.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(sl.manifest_path, index=False)
    write_json(sl.split_record, record)
    for s in ("train", "validation"):
        prepare_split(scfg, sl, s, workers=min(4, workers))
    freeze_budget(scfg, sl)
    for cid, seed in fit_ids(scfg):
        run_fit(scfg, sl, FitSpec.from_config(scfg, cid, seed), device, fit_updates(scfg, sl), decode_workers=1,
                label_workers=1)
    summary = evaluate_all(scfg, sl, device, workers=min(4, workers))
    lock = read_json(sl.lock_path)
    # Smoke reports stay in the smoke root; only real runs publish into the project's reports/.
    report = build_report(scfg, sl, publish=False)
    return {"root": str(sl.root), "chosen": lock["chosen_configuration"], "report": str(report),
            "effects_rows": len(summary["effects"])}


