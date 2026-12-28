"""Disk size, brightness and contrast scales, frozen once from the original (U) views of the training part.

Every U detector-training frame counts once. No Z or F view, validation frame, reserved family or prediction enters
any number that is fitted here; the frozen scales are then applied to the reference sites of all parts.

.. code-block:: python

    calibrate(s, workers=64)["angles"]["4"]["radius_px"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.config import json_sha256, sha256_file, write_json
from bragg_spotiflow.data import _plane_digest, disk_radius_px
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round3.scoring import close_pairs
from bragg_spotiflow.round5.measure import Kernels, classes, invert_window, template, weighted_quantile
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.guard import Guard
from bragg_spotiflow.round7.panels import PARTS
from bragg_spotiflow.round7.settings import Settings, receipt, write_receipt

STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Disk footprint
# ---------------------------------------------------------------------------------------------------------------------


def disk_templates(probes: Mapping[int, np.ndarray], fraction: float, rim: float) -> dict[int, dict[str, Any]]:
    """Footprint, rim and equivalent-area radius per angle from the median of the normalized probes of its files.

    Raises
    ------
    Blocked
        If a probe is off center or below half maximum at the origin. No radius is ever guessed.

    .. code-block:: python

        disk_templates({1: probes_1mrad}, 0.5, 2.0)[1]["radius_px"]
    """
    out = {}
    for angle, planes in probes.items():
        planes = np.asarray(planes, np.float64)
        normal = planes / planes.max(axis=(1, 2), keepdims=True)
        try:
            disk, ring = template(np.median(normal, axis=0), fraction, rim)
            distinct = np.unique(normal.reshape(len(normal), -1), axis=0).reshape(-1, *normal.shape[1:])
            areas = [len(template(p, fraction, rim)[0]) for p in distinct]
        except ValueError as exc:
            raise Blocked(f"the probe calibration of {angle} mrad fails: {exc}") from exc
        out[int(angle)] = {"disk": disk, "rim": ring, "radius_px": math.sqrt(len(disk) / math.pi), "files": len(planes),
                           "distinct_probes": len(distinct), "area_px": len(disk),
                           "area_range_px": [int(min(areas)), int(max(areas))],
                           "geometric_radius_px": disk_radius_px(angle)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Samples of the training frames
# ---------------------------------------------------------------------------------------------------------------------


def start_worker(s: Settings, part: str, kernels: str) -> None:
    """Open one part and the kernels in a worker process.

    .. code-block:: python

        ProcessPoolExecutor(8, initializer=start_worker, initargs=(s, "train", path))
    """
    STATE.update(s=s, part=load_part(s, part), kernels=Kernels.load(Path(kernels)))


def sample_frames(positions: np.ndarray) -> dict[str, np.ndarray]:
    """I and C at up to 512 reproducible valid pixels per frame and their distance to the nearest A8 site.

    .. code-block:: python

        sample_frames(np.array([0, 1]))["C"]
    """
    s, part, kernels = STATE["s"], STATE["part"], STATE["kernels"]
    cache, m = part.labels.cache, s.r5["measurement"]
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("angle", "frame", "I", "C", "control", "per_frame")}
    for i in positions:
        angle = int(part.frames["alpha_mrad"].iloc[i])
        support = kernels.supports(angle)
        pixels = np.argwhere(support["valid_I"] & support["valid_C"])
        rng = np.random.default_rng(stream_seed(s.r5["experiment_id"], 0, "measure", part.frames["frame_id"].iloc[i]))
        chosen = pixels[rng.choice(len(pixels), min(int(m["samples_per_frame"]), len(pixels)), replace=False)]
        value = kernels.at(part.window(i), angle, chosen[:, 0], chosen[:, 1])
        sites = all_sites(cache, i)
        distance = cKDTree(sites).query(chosen)[0] if len(sites) else np.full(len(chosen), np.inf)
        control = distance >= float(m["control_distance_px"])
        for name, v in (("angle", np.full(len(chosen), angle, np.int8)), ("frame", np.full(len(chosen), i, np.int32)),
                        ("I", value["I"]), ("C", value["C"]), ("control", control),
                        ("per_frame", np.full(len(chosen), int(control.sum())))):
            parts[name].append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def all_sites(cache: Any, frame: int) -> np.ndarray:
    """Accepted and unresolved sites of one frame.

    .. code-block:: python

        all_sites(part.labels.cache, 0).shape
    """
    a, b = cache.array("peak_offsets")[frame:frame + 2]
    c, d = cache.array("unresolved_offsets")[frame:frame + 2]
    return np.concatenate([cache.array("peak_rc")[a:b], cache.array("unresolved_rc")[c:d]])


def freeze_scales(kernels: Kernels, sample: Mapping[str, np.ndarray], measurement: Mapping[str, Any],
                  percentiles: Sequence[float] = ()) -> dict[str, Any]:
    """Fill the percentile tables of I and C and the visibility cutoff of every angle; returns their record.

    The percentiles pool all sampled pixels. For the cutoff every frame has the same total weight, however many of its
    pixels lie far enough from all accepted and unresolved sites. ``control_C`` holds the contrast of the control
    pixels at further ``percentiles``, for the sensitivity of the visibility classes.

    .. code-block:: python

        freeze_scales(kernels, sample, s.r5["measurement"])["1"]["visible_threshold_C"]
    """
    grid, record = np.linspace(0.0, 1.0, int(measurement["grid"]) + 1), {}
    for angle in kernels.disks:
        here = sample["angle"] == angle
        control = here & sample["control"]
        if not here.any() or not control.any():
            raise Blocked(f"no calibration samples for {angle} mrad")
        contrast, weight = sample["C"][control], 1.0 / sample["per_frame"][control]
        kernels.visible[angle] = weighted_quantile(contrast, weight, float(measurement["visible_control"]))
        per_frame = pd.Series(sample["per_frame"][here]).groupby(sample["frame"][here]).first()
        entry: dict[str, Any] = {"samples": int(here.sum()), "controls": int(control.sum()),
                                 "controls_per_frame": {k: float(per_frame.agg(k)) for k in ("min", "median", "max")},
                                 "frames_without_controls": int((per_frame == 0).sum()),
                                 "visible_threshold_C": kernels.visible[angle], "control_C": {
                                     f"p{100 * q:g}": weighted_quantile(contrast, weight, float(q))
                                     for q in percentiles}}
        for kind in ("I", "C"):
            kernels.grids[kind][angle] = np.quantile(sample[kind][here], grid, method="higher")
            entry[kind] = {f"p{round(100 * q)}": kernels.threshold(kind, angle, q) for q in (0.75, 0.90, 0.99)}
        record[str(angle)] = entry
    return record


def window_check(s: Settings, part: Part, positions: np.ndarray, per_angle: int = 4) -> dict[str, Any]:
    """Compare cached windows with the raw planes of a few U training frames, and the inverse where nothing clips.

    .. code-block:: python

        window_check(s, part, positions)["max_relative_error"]
    """
    guard, inputs = Guard.load(s, "eligible"), s.v2["inputs"]
    offset, ceiling = float(inputs["log_offset"]), float(inputs["log_ceiling"])
    rng = np.random.default_rng(stream_seed(s.r5["experiment_id"], 0, "window-check"))
    angle = part.frames["alpha_mrad"].to_numpy()[positions]
    chosen = np.concatenate([rng.choice(positions[angle == a], min(per_angle, int((angle == a).sum())), replace=False)
                             for a in ANGLES])
    worst, clipped = 0.0, 0
    for i in np.sort(chosen):
        row = part.frames.iloc[int(i)]
        raw = guard.read(row["root_key"], row["rel_path"], ("dataMeas",), "window-check")["dataMeas"][
            :, :, int(row["depth_index"])]
        if not np.array_equal(np.asarray(part.windows[int(i)]), log_window(raw, offset, ceiling)):
            raise Blocked(f"{row['frame_id']}: the cached window differs from its raw plane")
        inside = raw <= ceiling
        clipped += int((~inside).sum())
        back = invert_window(part.window(int(i)), offset, ceiling)
        worst = max(worst, float((np.abs(back - raw) / (np.abs(raw) + offset)).max()))
    if worst > 1e-4:
        raise Blocked(f"inverting the window changes intensities by up to {worst:.1e}")
    return {"frames": len(chosen), "max_relative_error": worst, "clipped_pixels": clipped}


# ---------------------------------------------------------------------------------------------------------------------
# Reference sites
# ---------------------------------------------------------------------------------------------------------------------


def measure_references(positions: np.ndarray) -> pd.DataFrame:
    """I, C and the frozen classes at the nearest pixel of every accepted site of some frames, in label order.

    .. code-block:: python

        measure_references(np.arange(10))["visible"].mean()
    """
    part, kernels = STATE["part"], STATE["kernels"]
    cache, rows = part.labels.cache, []
    for i in positions:
        a, b = cache.array("peak_offsets")[i:i + 2]
        rc = np.rint(cache.array("peak_rc")[a:b]).astype(np.int64)
        angle = int(part.frames["alpha_mrad"].iloc[i])
        rows.append(pd.DataFrame(classes(kernels, np.full(len(rc), angle), kernels.at(part.window(i), angle, rc[:, 0],
                                                                                     rc[:, 1]))))
    return pd.concat(rows, ignore_index=True)


def weak_flags(references: pd.DataFrame, weak: float) -> tuple[np.ndarray, np.ndarray]:
    """Strength percentile ``(rank + 0.5) / n`` within each frame (by descending ``I_G``, then ordinal) and weak flag.

    .. code-block:: python

        weak_flags(labels.references, 0.75)[1].mean()
    """
    r = references[["frame", "ordinal", "I_G"]].reset_index(drop=True)
    order = r.sort_values(["frame", "I_G", "ordinal"], ascending=[True, False, True], kind="stable")
    rank = order.groupby("frame").cumcount().reindex(r.index).to_numpy()
    p = (rank + 0.5) / r.groupby("frame")["ordinal"].transform("size").to_numpy()
    return p, p > weak


def support_table(part: Part, measured: pd.DataFrame, evaluation: Mapping[str, Any]) -> pd.DataFrame:
    """Sites and contributing families per view kind and angle for the groups that the comparison reports.

    .. code-block:: python

        support_table(part, measured, s.r5["evaluation"]).query("group == 'weak'")
    """
    refs = part.labels.references.reset_index(drop=True)
    _, weak = weak_flags(refs, 0.75)
    frames = part.frames[["frame", "kind", "alpha_mrad", "family_id"]]
    low, high = evaluation["pair_primary_px"]
    pairs = close_pairs(refs, len(frames), float(evaluation["pair_max_px"]), evaluation["pair_edges_px"])
    pairs = pairs[(pairs["separation_px"] >= low) & (pairs["separation_px"] < high)]
    visible, bright = measured["visible"].to_numpy(), measured["bright"].to_numpy()
    groups = {"all": np.ones(len(refs), bool), "weak": weak, "visible_weak": weak & visible,
              "below_cutoff_weak": weak & measured["valid_C"].to_numpy() & ~visible,
              "undefined_contrast": ~measured["valid_C"].to_numpy(), "bright_true": bright}
    owner = {k: refs["frame"].to_numpy()[m] for k, m in groups.items()} | {"close_pairs": pairs["frame"].to_numpy()}
    rows = []
    for name, frame in owner.items():
        t = frames.iloc[frame]
        for kind in ("U", "Z", "F"):
            for angle in ("all", *ANGLES):
                here = t[(t["kind"] == kind) & ((t["alpha_mrad"] == angle) if angle != "all" else True)]
                size = here.groupby("family_id").size().to_numpy(float)
                share = size / size.sum() if len(size) else size
                rows.append({"group": name, "kind": kind, "angle": str(angle), "sites": len(here),
                             "families": len(size),
                             "effective_families": float(1 / (share**2).sum()) if len(size) else 0.0,
                             "largest_share": float(share.max()) if len(size) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------------------------------------------------


def _pieces(positions: np.ndarray, size: int) -> list[np.ndarray]:
    return [p for p in np.array_split(positions, max(1, len(positions) // size)) if len(p)]


def calibrate(s: Settings, workers: int) -> dict[str, Any]:
    """Freeze the scales, then measure the references of every part and report the support of each stratum.

    .. code-block:: python

        calibrate(s, workers=64)["sha256"]
    """
    done = receipt(s, "calibration", hashes=True)
    if done is not None:
        return done["record"]
    out, m, inputs = s.layout.measure, s.r5["measurement"], s.v2["inputs"]
    out.mkdir(parents=True, exist_ok=True)
    train = load_part(s, "train")
    original = np.flatnonzero((train.frames["kind"] == "U").to_numpy())
    files = train.frames.iloc[original].drop_duplicates("rel_path")
    guard = Guard.load(s, "eligible")
    with ThreadPoolExecutor(min(16, workers)) as pool:
        probes = list(pool.map(lambda r: guard.read(r[0], r[1], ("dataProbe",), "calibration")["dataProbe"],
                               zip(files["root_key"], files["rel_path"], strict=True)))
    by_angle = {a: np.stack([p for p, x in zip(probes, files["alpha_mrad"], strict=True) if x == a]) for a in ANGLES}
    disks = disk_templates(by_angle, float(m["footprint_fraction"]), float(m["rim_px"]))
    # The radius holds for every opened stack whose probe also occurs in the training files; the others are counted.
    known = {a: {_plane_digest(p) for p in by_angle[a]} for a in ANGLES}
    checks = pd.read_parquet(s.layout.manifest / "stack_checks.parquet", columns=["alpha_mrad", "probe_digest"])
    checks = checks.dropna()
    checks["other"] = [d not in known[a] for a, d in zip(checks["alpha_mrad"], checks["probe_digest"], strict=True)]
    opened = checks.groupby("alpha_mrad")["other"].agg(["size", "sum"]).astype(int)
    kernels = Kernels(float(inputs["log_offset"]), float(inputs["log_ceiling"]), float(m["support_fraction"]),
                      {a: d["disk"] for a, d in disks.items()}, {a: d["rim"] for a, d in disks.items()},
                      {k: {a: np.zeros(2) for a in disks} for k in ("I", "C")}, dict.fromkeys(disks, 0.0))
    draft, path = out / "draft.npz", out / "kernels.npz"
    kernels.save(draft)
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(s, "train", str(draft))) as pool:
        parts = list(pool.map(sample_frames, _pieces(original, 100)))
    sample = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    scales = freeze_scales(kernels, sample, m, s.r7["diagnostics"]["control_percentiles"])
    kernels.save(path)
    draft.unlink()
    angles = {str(a): {k: v for k, v in d.items() if k not in ("disk", "rim")} | {
        "rim_px": len(d["rim"]), "stacks": int(opened.loc[a, "size"]), "other_probe_stacks": int(opened.loc[a, "sum"])}
              | scales[str(a)] for a, d in disks.items()}
    outputs, support, bands = [path], [], {}
    for name in PARTS:
        part = train if name == "train" else load_part(s, name)
        if not len(part.frames):
            continue
        with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(s, name, str(path))) as pool:
            measured = pd.concat(pool.map(measure_references, _pieces(np.arange(len(part.frames)), 100)),
                                 ignore_index=True)
        if len(measured) != len(part.labels.references):
            raise RuntimeError(f"{name}: measured sites and labels differ in number")
        outputs.append(write_table(s.layout.references / f"{name}_measured.parquet", measured))
        support.append(support_table(part, measured, s.r5["evaluation"]).assign(part=name))
        if name == "train":
            bands = contrast_bands(part, measured, s.r7["diagnostics"]["contrast_bands"])
    outputs.append(write_table(out / "support.parquet", pd.concat(support, ignore_index=True)))
    record = {"angles": angles, "contrast_bands": bands, "window_check": window_check(s, train, original),
              "source": {"frames": len(original), "files": len(files), "families": int(files["family_id"].nunique()),
                         "frame_ids_sha256": json_sha256(train.frames["frame_id"].iloc[original].tolist()),
                         "seed_stream": f"{s.r5['experiment_id']}:measure:0:<frame_id>",
                         "samples_per_frame": int(m["samples_per_frame"])}, "sha256": sha256_file(path)}
    write_json(out / "calibration.json", record)
    write_receipt(s, "calibration", "prepare", [*outputs, out / "calibration.json"], record)
    return record


def contrast_bands(part: Part, measured: pd.DataFrame, count: int) -> dict[str, list[float]]:
    """Inner edges of ``count`` contrast bands per angle: quantiles over the weak U training sites with defined C.

    .. code-block:: python

        len(contrast_bands(part, measured, 10)["1"])        # 9
    """
    refs = part.labels.references.reset_index(drop=True)
    _, weak = weak_flags(refs, 0.75)
    frame = refs["frame"].to_numpy()
    good = weak & measured["valid_C"].to_numpy() & (part.frames["kind"].to_numpy()[frame] == "U")
    angle, c = part.frames["alpha_mrad"].to_numpy()[frame], measured["C"].to_numpy()
    q: Sequence[float] = np.arange(1, count) / count
    return {str(a): np.quantile(c[good & (angle == a)], q).tolist() if (good & (angle == a)).any() else []
            for a in ANGLES}


__all__ = ["all_sites", "calibrate", "contrast_bands", "disk_templates", "freeze_scales", "sample_frames",
           "support_table", "weak_flags", "window_check"]
