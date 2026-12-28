"""Everything that needs no GPU and must be settled before the job starts. Runs on the login node in a few minutes.

Data checks and the protocol, the frozen brightness kernels of Round 5, the target study with its preview, the resizing
diagnostic on real weights, and the reuse check of the archived B0 fits on the CPU. The GPU job refuses to start without
these receipts.

.. code-block:: bash

    python -m bragg_spotiflow.round6 prepare --workers 8
"""

from __future__ import annotations

import shutil
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.prepare import environment_report
from bragg_spotiflow.round3.diagnosis import fixed_frames
from bragg_spotiflow.round5 import settings as R5
from bragg_spotiflow.round5.data import Assets, collate
from bragg_spotiflow.round6 import diagnostics as D
from bragg_spotiflow.round6.grids import Grids
from bragg_spotiflow.round6.lock import freeze_protocol
from bragg_spotiflow.round6.network import head_diagnostic
from bragg_spotiflow.round6.plan import TEST_FRAMES, TRAIN_FRAMES, VALIDATION_FRAMES
from bragg_spotiflow.round6.predict import load_model
from bragg_spotiflow.round6.reuse import archive_files, check_seed
from bragg_spotiflow.round6.settings import Settings, archive_settings, receipt, utc, write_receipt
from bragg_spotiflow.round6.training import GridExamples, grid_data
from bragg_spotiflow.train import decode_pool, epoch_order

MEASURE = ("kernels.npz", "kernels.json", "references_validation.parquet")
STEPS = ("data", "targets", "resizing", "reuse")


def check_data(s: Settings, pool: Executor | None) -> None:
    """Split, label and input digests, the frozen protocol, and the brightness kernels copied from Round 5."""
    assets = Assets(s)
    data = assets.verify()
    counts = {"train": len(assets.detector), **{k: data["split"]["frames"][k] for k in ("validation", "test")}}
    if not s.r6.get("smoke") and counts != {"train": TRAIN_FRAMES, "validation": VALIDATION_FRAMES,
                                            "test": TEST_FRAMES}:
        raise RuntimeError(f"unexpected number of frames: {counts}")
    old = archive_settings_receipt(s, "measure")
    s.layout.measure.mkdir(parents=True, exist_ok=True)
    for name in MEASURE:
        source = s.layout.round5 / "measure" / name
        if old["outputs"][f"measure/{name}"]["sha256"] != sha256_file(source):
            raise RuntimeError(f"{source} differs from its Round 5 receipt")
        shutil.copyfile(source, s.layout.measure / name)
    assets.split.to_csv(s.layout.split_path, index=False)
    freeze_protocol(s, {"labels": data["labels"], "inner_split": data["inner_split"],
                        "kernels": sha256_file(s.layout.measure / "kernels.npz")}, environment_report(s.v2))
    write_json(s.layout.root / "data_checks.json", data | {"frames": counts})
    write_receipt(s, "data", "prepare", [s.layout.root / "data_checks.json",
                                         *(s.layout.measure / n for n in MEASURE)], {"frames": counts})


def archive_settings_receipt(s: Settings, name: str) -> dict[str, Any]:
    """A valid Round 5 receipt.

    Raises
    ------
    RuntimeError
        If the archived unit is missing or its code or configuration changed since.
    """
    record = R5.receipt(archive_settings(s), name)
    if record is None:
        raise RuntimeError(f"Round 5 has no valid receipt for {name}")
    return record


def study_targets(s: Settings, pool: Executor | None) -> None:
    """The target tables and the maps behind the preview (one crowded detector-training frame)."""
    assets, out = Assets(s), s.layout.diagnostics
    out.mkdir(parents=True, exist_ok=True)
    tables = D.target_study(s, assets, pool)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    labels, positions = D.study_frames(s, assets)
    counts = np.bincount(labels.references["frame"].to_numpy(), minlength=len(positions))
    alpha = labels.frames["alpha_mrad"].to_numpy()
    # The frame with the median number of sites at 2 mrad: neither the emptiest nor the most crowded one.
    own = np.flatnonzero(alpha == 2)
    pick = int(own[np.argsort(counts[own], kind="stable")[len(own) // 2]])
    points, _, ignored = labels.cache.frame(int(positions[pick]))
    grids = {rule: Grids.build(s.r6["grids"], "cpu", rule) for rule in D.RULES}
    maps = D.frame_targets(points, float(alpha[pick]), ignored, grids)
    np.savez_compressed(out / "target_preview.npz", points=points, alpha=alpha[pick],
                        frame_id=labels.frames["frame_id"].iloc[pick],
                        **{f"{rule}_{side}": y.astype(np.float16) for (rule, side), (y, _) in maps.items()},
                        **{f"valid_{side}": v for (rule, side), (_, v) in maps.items() if rule != "native" or
                           side in s.r6["grids"]["native"]})
    from bragg_spotiflow.round6.figures import target_preview

    target_preview(out / "target_preview.npz", tables["targets"], out / "target_preview.png")
    write_receipt(s, "targets", "prepare", [*(out / f"{n}.csv" for n in tables), out / "target_preview.npz",
                                            out / "target_preview.png"], {"frames": len(positions)})


def check_resizing(s: Settings, pool: Executor | None) -> None:
    """Resized features against resized logits for the initial and the archived final weights."""
    assets, out = Assets(s), s.layout.diagnostics
    out.mkdir(parents=True, exist_ok=True)
    data = GridExamples(s, assets.inputs("train"), assets.labels("train"), R5.detector_spec(s, "B0"), assets.detector)
    batch = collate([data[int(k)] for k in epoch_order(s.v2, 0, 0, len(data))[:4]])
    grids, tolerance = Grids.build(s.r6["grids"], "cpu"), float(s.r6["diagnostics"]["equivalence_tolerance"])
    old, parts, results = archive_settings(s), [], {}
    initial = initial_model(s, 0)
    path = archive_files(old, s.r6["round5"]["archived_system"], 0, int(s.r6["full_epochs"]))["checkpoint"]
    for name, model in (("initial", initial), ("archived B0 seed 0", load_model(path, s, 0, "cpu"))):
        r = head_diagnostic(model.requires_grad_(True), batch["img"], batch["angle"], grids, tolerance)
        parts.append(r.pop("table").assign(weights=name))
        results[name] = r
    chosen = "logit" if all(r["equivalent"] for r in results.values()) else "feature"
    pd.concat(parts, ignore_index=True).to_csv(out / "resizing.csv", index=False)
    write_json(out / "resizing.json", {"path": chosen, "expected": s.r6["grids"]["prediction"], "results": results,
                                       "utc": utc()})
    if chosen != s.r6["grids"]["prediction"]:
        raise RuntimeError(f"the resizing diagnostic selects the {chosen} path, the configuration expects "
                           f"{s.r6['grids']['prediction']}")
    write_receipt(s, "resizing", "prepare", [out / "resizing.csv", out / "resizing.json"], {"path": chosen})


def initial_model(s: Settings, seed: int) -> torch.nn.Module:
    """The common initialization of both systems."""
    from bragg_spotiflow.round6.predict import detector_model

    return detector_model(s, seed)


def reuse_positions(s: Settings, assets: Assets) -> np.ndarray:
    """The fixed validation frames whose saved proposals are compared, by ID hash.

    .. code-block:: python

        len(reuse_positions(s, assets))       # 96
    """
    return fixed_frames(assets.labels("validation"), int(s.r6["reuse"]["frames_per_angle"]), "round6-reuse")


def check_reuse(s: Settings, pool: Executor | None, device: str = "cpu", name: str = "reuse") -> dict[str, Any]:
    """All reuse conditions of every archived seed on a device; writes ``<name>.json``.

    .. code-block:: python

        check_reuse(s, pool)["seeds"]["0"]["accepted"]
    """
    assets, old = Assets(s), archive_settings(s)
    data, positions = grid_data(s, assets), reuse_positions(s, assets)
    s.layout.diagnostics.mkdir(parents=True, exist_ok=True)
    system = s.r6["round5"]["archived_system"]
    seeds = {k for p in s.r6["plans"] for k in p["seeds"]}
    archived = [k for k in sorted(seeds) if (old.layout.fits / R5.fit_name(system, k) / "done.json").is_file()]
    earlier: dict[str, Any] = {}
    if name != "reuse":
        earlier = {k: v for k, v in read_json(s.layout.root / "reuse.json")["seeds"].items() if v["accepted"]}
        archived = [k for k in archived if str(k) in earlier]
    record = {"utc": utc(), "device": device, "frames": json_sha256(positions.tolist()), "not_archived": sorted(
        seeds - set(archived)), "seeds": {str(k): check_seed(s, old, k, data, assets, device, pool, positions,
                                                             earlier.get(str(k))) for k in archived}}
    path = s.layout.root / f"{name}.json"
    write_json(path, record)
    write_receipt(s, name, "prepare", [path], {k: v["accepted"] for k, v in record["seeds"].items()})
    return record


def prepare(s: Settings, workers: int, steps: tuple[str, ...] = STEPS) -> list[str]:
    """Run the unfinished steps; returns the names of those that ran.

    .. code-block:: python

        prepare(load_settings(), 8)
    """
    functions = {"data": check_data, "targets": study_targets, "resizing": check_resizing, "reuse": check_reuse}
    ran = []
    for name in steps:
        if receipt(s, name) is not None:
            continue
        print(f"[{utc()}] prepare: {name}", flush=True)
        with decode_pool(workers) as pool:
            functions[name](s, pool)
        ran.append(name)
    return ran


def prepared(s: Settings) -> list[str]:
    """Steps without a valid receipt.

    .. code-block:: python

        prepared(s)       # [] when the GPU job may start
    """
    return [n for n in STEPS if receipt(s, n) is None]


def report(s: Settings) -> str:
    """The compact table shown before the first fit: what each grid represents, the resizing path and the reuse.

    .. code-block:: python

        print(report(s))
    """
    t = pd.read_csv(s.layout.diagnostics / "targets.csv")
    t = t[(t["rule"] == s.r6["grids"]["smoothing"]) | t["side"].isin(s.r6["grids"]["native"])].drop_duplicates(
        "side").sort_values("side", ascending=False)
    names = {"side": "grid", "mean_target": "mean target", "fraction_saturated": ">=0.99", "site_retention":
             "sites kept", "pair_retention": "pairs 2.5-4 px kept", "mean_valley_depth": "valley"}
    lines = [t[list(names)].rename(columns=names).round(3).to_string(index=False)]
    lines.append(f"resizing path: {read_json(s.layout.diagnostics / 'resizing.json')['path']}")
    for name in ("reuse.json", "reuse_gpu.json"):
        if (s.layout.root / name).is_file():
            for k, v in read_json(s.layout.root / name)["seeds"].items():
                lines.append(f"archived B0 seed {k} on {v['device']}: " + (
                    "accepted as MS4" if v["accepted"] else f"rejected ({', '.join(v['failed'])})"))
    return "\n".join(lines)


__all__ = ["check_reuse", "prepare", "prepared", "report"]
