"""Training-only resource benchmark (before any scored fit) and the small real-data smoke run.

The benchmark times full training updates (data loading, forward, masked loss, backward, AdamW) for each microbatch
size, measures peak GPU memory and loader throughput, and the validation pass (inference + CPU decode + IR-AP) on a
validation sample. It extrapolates GPU-hours and disk use for the 12 fits. It never writes a fit directory.

The smoke run writes a separate experiment root (``<experiment_id>-smoke``) with a few stacks per split and trains
two short fits (one pretrained with Dice, one random without) with accumulation 2, validating every epoch.

.. code-block:: python

    rec = run_benchmark(cfg, layout, "cuda", updates=60, microbatches=[16, 8], workers=16)
    rec = run_smoke(cfg, layout, "cpu", workers=4)
"""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import data as DT
from bragg_spotiflow.config import Layout, write_json
from bragg_spotiflow.loss import denominators, merge_denominators, spotiflow_loss
from bragg_spotiflow.model import build_model
from bragg_spotiflow.targets import FrameDataset, collate
from bragg_spotiflow.train import (
    FitSpec,
    configure_determinism,
    decode_pool,
    epoch_order,
    load_split,
    predict_split,
    run_fit,
    validation_scores,
)


def run_benchmark(cfg: Mapping[str, Any], layout: Layout, device: str, updates: int, microbatches: Sequence[int],
                  workers: int) -> dict[str, Any]:
    """Measure update time, memory and validation cost; write ``benchmark/benchmark.json``.

    .. code-block:: python

        run_benchmark(cfg, layout, "cuda", 60, [16], 16)["estimate"]["total_gpu_hours"]
    """
    numerics = configure_determinism(cfg)
    train = load_split(cfg, layout, "train", workers=workers)
    val = load_split(cfg, layout, "validation", workers=workers)
    t, lc = cfg["train"], cfg["loss"]
    eff = int(t["effective_batch"])
    rec: dict[str, Any] = {"device": device, "numerics": numerics, "settings": []}
    if device.startswith("cuda"):
        rec["gpu"] = torch.cuda.get_device_name(0)
    order = epoch_order(cfg, 0, 0, len(train.frames))
    for init in ("random", "general"):
        for micro in microbatches:
            model, _ = build_model(cfg, init, 0)
            model.to(device).train()
            opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
            ds = FrameDataset(train.inputs, train.frames, train.references, train.ignore, model.config.levels,
                              cfg["loss"]["sigma_px"])
            n = (updates + 10) * eff
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, order[:n].tolist()), batch_size=micro,
                                                 num_workers=int(t["num_workers"]), collate_fn=collate,
                                                 pin_memory=device.startswith("cuda"))
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            it = iter(loader)
            times, waits = [], []
            for u in range(updates + 10):
                t0 = time.time()
                mbs = [next(it) for _ in range(eff // micro)]
                t1 = time.time()
                opt.zero_grad(set_to_none=True)
                den = merge_denominators([denominators(mb, model.config.levels) for mb in mbs])
                for mb in mbs:
                    mb = {k: v.to(device, non_blocking=True) for k, v in mb.items()}
                    spotiflow_loss(model(mb["img"]), mb, lc["pos_weight"], lc["positive_threshold"], 0.5,
                                   lc["dice_eps"], den)["loss"].backward()
                opt.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                if u >= 10:
                    times.append(time.time() - t0)
                    waits.append(t1 - t0)
            rec["settings"].append({"init": init, "microbatch": micro, "accumulation": eff // micro,
                                    "seconds_per_update_median": float(np.median(times)),
                                    "loader_wait_median": float(np.median(waits)),
                                    "examples_per_second": eff / float(np.median(times)),
                                    "gpu_peak_bytes": int(torch.cuda.max_memory_allocated())
                                    if device.startswith("cuda") else None})
            del model, opt, it, loader
    # Validation cost on a sample of frames.
    sample = min(256, len(val.frames))
    sub = load_split(cfg, layout, "validation", workers=workers, subset=sample)
    model, _ = build_model(cfg, "general", 0)
    model.to(device)
    with decode_pool(workers) as pool:
        t0 = time.time()
        cand, _ = predict_split(cfg, model, sub, device, pool)
        scores = validation_scores(cfg, cand, sub)
        val_s = (time.time() - t0) * len(val.frames) / sample
    best = min(rec["settings"], key=lambda s: s["seconds_per_update_median"])
    per_update = max(s["seconds_per_update_median"] for s in rec["settings"] if s["microbatch"] == best["microbatch"])
    total_updates = (len(train.frames) // eff) * int(t["epochs"])
    n_val = len(range(int(t["validate_every"]), int(t["epochs"]) + 1, int(t["validate_every"])))
    n_val += int(int(t["epochs"]) % int(t["validate_every"]) != 0)
    per_fit_h = (total_updates * per_update + n_val * val_s) / 3600
    cand_pf = len(cand) / sample
    rec["validation_sample"] = {"frames": sample, "candidates_per_frame": cand_pf, "irap_untrained_general":
                                scores["irap"], "seconds_full_validation": val_s}
    # Artifact sizes: model state (best.pt, last.pt), resume (model + two AdamW moments), candidate tables.
    out = layout.root / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    cand.to_parquet(out / "sample_candidates.parquet", compression="zstd")
    per_cand = (out / "sample_candidates.parquet").stat().st_size / max(1, len(cand))
    (out / "sample_candidates.parquet").unlink()
    state_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
    n_test = int((pd.read_parquet(layout.manifest_path, columns=["split"])["split"] == "test").sum())
    rec["estimate"] = {
        "microbatch": best["microbatch"], "updates_per_fit": total_updates, "validations_per_fit": n_val,
        "seconds_per_update_used": per_update, "hours_per_fit": per_fit_h, "total_gpu_hours": 12 * per_fit_h,
        "disk_bytes_per_fit": int(5 * state_bytes + per_cand * cand_pf * len(val.frames)),
        "disk_bytes_test_candidates_per_fit": int(per_cand * cand_pf * n_test),
        "note": "untrained-model candidate density; trained models usually emit fewer candidates"}
    write_json(out / f"benchmark_{device.replace(':', '')}.json", rec)
    return rec


def smoke_config(cfg: Mapping[str, Any], workers: int = 2) -> dict[str, Any]:
    """The smoke variant of the configuration: own experiment root, 2 epochs, batch 4 as 2 x 2, validation each epoch.

    .. code-block:: python

        Layout.from_config(smoke_config(cfg)).root.name   # 'sf-bragg-v1-smoke'
    """
    scfg = copy.deepcopy(dict(cfg))
    scfg["experiment_id"] = f"{cfg['experiment_id']}-smoke"
    scfg["train"] |= {"epochs": 2, "validate_every": 1, "effective_batch": 4, "microbatch": 2,
                      "num_workers": min(2, workers), "checkpoint_every_updates": 5}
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
        rec = run_fit(scfg, sl, spec, device, train_subset=40, val_subset=12, decode_workers=1, label_workers=1)
        hist = pd.read_csv(sl.fit_dir(cid, 0) / "history.csv")
        results[spec.name] = {"best": rec["best"], "history": hist.to_dict("records")}
    write_json(sl.root / "smoke.json", results)
    return results


def run_chain_smoke(cfg: Mapping[str, Any], device: str, workers: int, specimens: Mapping[str, int] | None = None
                    ) -> dict[str, Any]:
    """Whole chain on a few frames in its own root: 12 tiny fits, lock, test prediction, scoring, report.

    Frames: depths 4, 12, 20 of every angle of the first specimens of each split (2 train, 2 validation, 3 test).
    One epoch, batch 6 as 2 x 3, 50 bootstrap draws. Exercises code paths only; numbers carry no meaning.

    .. code-block:: python

        run_chain_smoke(cfg, "cpu", workers=4)["report"]
    """
    from bragg_spotiflow.evaluate import predict_all, score_all, write_lock
    from bragg_spotiflow.prepare import prepare_split
    from bragg_spotiflow.report import build_report

    specimens = dict(specimens or {"train": 2, "validation": 2, "test": 3})
    scfg = smoke_config(cfg, workers)
    scfg["experiment_id"] = f"{cfg['experiment_id']}-chain"
    scfg["train"] |= {"epochs": 1, "validate_every": 1, "effective_batch": 6, "microbatch": 3}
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
    from bragg_spotiflow.config import fit_ids

    for cid, seed in fit_ids(scfg):
        run_fit(scfg, sl, FitSpec.from_config(scfg, cid, seed), device, decode_workers=1, label_workers=1)
    lock = write_lock(scfg, sl)
    predict_all(scfg, sl, device, workers=min(4, workers))
    summary = score_all(scfg, sl, device)
    # Smoke reports stay in the smoke root; only real runs publish into the project's reports/.
    report = build_report(scfg, sl, publish=False)
    return {"root": str(sl.root), "chosen": lock["chosen_configuration"], "report": str(report),
            "effects_rows": len(summary["effects"])}


def freeze_budget(cfg: Mapping[str, Any], layout: Layout) -> dict[str, Any]:
    """Record the frozen budget after the benchmark: shared fit signature, full scientific configuration, estimate.

    Never overwrites a different record (a changed budget needs a new experiment ID).

    Raises
    ------
    FileNotFoundError
        Without a GPU benchmark record or prepared caches.
    RuntimeError
        If a different frozen record exists.

    .. code-block:: python

        freeze_budget(cfg, layout)["shared"]["split_sha256"]
    """
    import datetime

    from bragg_spotiflow.config import code_revision, read_json, scientific_config
    from bragg_spotiflow.train import shared_signature

    bench = layout.root / "benchmark" / "benchmark_cuda.json"
    if not bench.is_file():
        raise FileNotFoundError(f"run the GPU benchmark first ({bench})")
    shared = shared_signature(cfg, layout)
    path = layout.root / "frozen.json"
    if path.is_file():
        old = read_json(path)
        if old["shared"] != shared:
            raise RuntimeError("a different frozen record exists; use a new experiment_id for a new budget")
        return old
    b = read_json(bench)
    record = {"created_utc": datetime.datetime.now(datetime.UTC).isoformat(), "shared": shared,
              "scientific_config": scientific_config(cfg), "benchmark": {"gpu": b.get("gpu"),
                                                                        "estimate": b["estimate"]},
              "code": code_revision(layout.project)}
    write_json(path, record)
    return record


def check_frozen(cfg: Mapping[str, Any], layout: Layout) -> None:
    """Refuse to train unless the current data, configuration and code match the frozen record.

    .. code-block:: python

        check_frozen(cfg, layout)
    """
    from bragg_spotiflow.config import read_json
    from bragg_spotiflow.train import shared_signature

    path = layout.root / "frozen.json"
    if not path.is_file():
        raise RuntimeError("no frozen budget record: run the benchmark, review it, then `python -m bragg_spotiflow "
                           "freeze`")
    frozen, now = read_json(path)["shared"], shared_signature(cfg, layout)
    diff = [k for k in frozen if frozen[k] != now.get(k)]
    if diff:
        raise RuntimeError(f"current state differs from the frozen record in {diff}")
