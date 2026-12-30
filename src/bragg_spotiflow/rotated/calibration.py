"""Disk size, brightness and contrast scales, frozen once from the unique rotated detector-training frames.

Zone and free views are pooled per angle and every frame counts once, so the length of the schedule, repeated slots
and the seed have no influence on any threshold. The scales are written before a validation frame is measured. The
confirmation measures its references with the scales of Run 1 and fits nothing.

.. code-block:: python

    calibrate(s, workers=128)["angles"]["4"]["visible_threshold_C"]
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import json_sha256, sha256_file, write_json
from bragg_spotiflow.data import _plane_digest
from bragg_spotiflow.rotated.arrays import load_part
from bragg_spotiflow.rotated.guard import RotatedGuard
from bragg_spotiflow.rotated.settings import KINDS, Study, finished, receipt, write_receipt
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7 import calibration as K7
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.references import make_context


def _over_frames(s: Study, part: Part, kernels: Kernels, function: Callable[[np.ndarray], Any], workers: int
                 ) -> list[Any]:
    """Run one of Round 7's per-frame functions on all frames of a part; the forked workers share the loaded part."""
    K7.STATE.update(s=s, part=part, kernels=kernels)
    n = len(part.frames)
    pieces = [p for p in np.array_split(np.arange(n), max(1, n // 100)) if len(p)]
    try:
        with ProcessPoolExecutor(min(workers, len(pieces))) as pool:
            return list(pool.map(function, pieces))
    finally:
        K7.STATE.clear()


def _empty(s: Study, disks: dict[int, dict[str, Any]]) -> Kernels:
    m, inputs = s.r5["measurement"], s.v2["inputs"]
    return Kernels(float(inputs["log_offset"]), float(inputs["log_ceiling"]), float(m["support_fraction"]),
                   {a: d["disk"] for a, d in disks.items()}, {a: d["rim"] for a, d in disks.items()},
                   {k: {a: np.zeros(2) for a in disks} for k in ("I", "C")}, dict.fromkeys(disks, 0.0))


def calibrate(s: Study, workers: int) -> dict[str, Any]:
    """Freeze the scales of every angle from the training part.

    Raises
    ------
    Blocked
        If a probe is off center, an angle has no samples, or a cached window differs from its raw plane.

    .. code-block:: python

        calibrate(s, workers=128)["source"]["frames"]        # 160350, each used once
    """
    done = receipt(s, "calibration", hashes=True)
    if done is not None:
        return done["record"]
    out, m = s.layout.measure, s.r5["measurement"]
    train = load_part(s, "train", tables=False)
    frames = train.frames
    if frames["frame_id"].duplicated().any() or set(frames["kind"]) != set(KINDS) or set(frames["role"]) != {
            "detector"}:
        raise Blocked("the calibration set must hold every rotated detector-training frame exactly once")
    guard, files = RotatedGuard.load(s, "eligible"), frames.drop_duplicates("rel_path")
    with ThreadPoolExecutor(min(16, workers)) as pool:
        probes = list(pool.map(lambda r: guard.read(r[0], r[1], ("dataProbe",), "calibration")["dataProbe"],
                               zip(files["root_key"], files["rel_path"], strict=True)))
    by_angle = {a: np.stack([p for p, x in zip(probes, files["alpha_mrad"], strict=True) if x == a]) for a in ANGLES}
    disks = K7.disk_templates(by_angle, float(m["footprint_fraction"]), float(m["rim_px"]))
    kernels = _empty(s, disks)
    parts = _over_frames(s, train, kernels, K7.sample_frames, workers)
    sample = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    scales = K7.freeze_scales(kernels, sample, m)
    out.mkdir(parents=True, exist_ok=True)
    kernels.save(out / "kernels.npz")
    record = {
        "angles": {str(a): {k: v for k, v in d.items() if k not in ("disk", "rim")} | {"rim_px": len(d["rim"])}
                   | scales[str(a)] for a, d in disks.items()},
        "probe_digests": {str(a): sorted({_plane_digest(p) for p in by_angle[a]}) for a in ANGLES},
        "window_check": K7.window_check(s, train, np.arange(len(frames))),
        "source": {"frames": len(frames), "views": int(frames["child_uuid"].nunique()), "files": len(files),
                   "families": int(frames["family_id"].nunique()), "kinds": list(KINDS),
                   "frame_ids_sha256": json_sha256(frames["frame_id"].tolist()),
                   "samples_per_frame": int(m["samples_per_frame"])}, "sha256": sha256_file(out / "kernels.npz")}
    write_json(out / "calibration.json", record)
    write_receipt(s, "calibration", "prepare", [out / "kernels.npz", out / "calibration.json"], record,
                  after=["labels", "inputs"])
    return record


def measure_references(s: Study, workers: int) -> dict[str, Any]:
    """Measure brightness and contrast at the scoring references with the frozen scales, and freeze their tables.

    .. code-block:: python

        measure_references(s, workers=128)["sites"]
    """
    done = receipt(s, "references", hashes=True)
    if done is not None:
        return done["record"]
    source = finished(s.first, "calibration", hashes=True)["record"]["sha256"]
    copied = [s.layout.measure / x for x in ("kernels.npz", "calibration.json")] if s.mode == "confirm" else []
    for path in copied:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s.first.layout.measure / path.name, path)
    kernels = Kernels.load(s.layout.measure / "kernels.npz")
    primary = load_part(s, "primary")
    measured = pd.concat(_over_frames(s, primary, kernels, K7.measure_references, workers), ignore_index=True)
    if len(measured) != len(primary.labels.references):
        raise RuntimeError("measured sites and labels differ in number")
    outputs = [write_table(s.layout.references / "primary_measured.parquet", measured), *_contexts(s, primary), *copied]
    sites = pd.read_parquet(s.layout.references / "primary_sites.parquet")
    groups = ("weak", "strong_quarter", "strong_decile", "visible", "visible_weak", "below_cutoff_weak",
              "undefined_weak", "bright_ref")
    record = {"sites": len(sites), **{k: int(sites[k].sum()) for k in groups}, "calibration_sha256": source,
              "undefined_contrast": int((~sites["valid_C"]).sum()),
              "undefined_brightness": int((~sites["valid_I"]).sum()),
              "pairs": len(pd.read_parquet(s.layout.pairs / "primary.parquet", columns=["a"]))}
    write_receipt(s, "references", "prepare", outputs, record, after=["labels", "inputs"])
    return record


def _contexts(s: Study, primary: Part) -> list[Path]:
    """Sites with strength ranks and measured classes, unresolved sites, frames and close pairs of the scored part."""
    ctx = make_context(s, primary, sorted(primary.frames["family_id"].unique()))
    folder = s.layout.references
    return [write_table(folder / "primary_sites.parquet", ctx.refs.drop(columns=["frame_id"])),
            write_table(folder / "primary_frames.parquet", ctx.frames),
            write_table(folder / "primary_unresolved.parquet", ctx.labels.unresolved.drop(columns=["frame_id"])),
            write_table(s.layout.pairs / "primary.parquet", ctx.pairs)]


__all__ = ["calibrate", "measure_references"]
