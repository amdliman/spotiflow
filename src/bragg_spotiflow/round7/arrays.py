"""A8 labels and input windows of the three parts, as flat arrays in the frame order of the part.

One worker handles one view. A label comes from the three ``dataPots`` planes of the same view and depth, never from
another view and never from ``dataMeas``. Files per part below ``cache/<part>``: the arrays of
:mod:`bragg_spotiflow.a8.training_cache`, ``inputs.npy`` (fixed log window) and ``clipped.npz`` (the raw planes of the
frames in which the window clips, so that brightness is always measured on unclipped values).

.. code-block:: python

    prepare_labels(s, workers=64); prepare_inputs(s, workers=64)
    part = load_part(s, "primary")
    part.window(0), part.labels.references.head()
"""

from __future__ import annotations

import math
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow.a8.cohort import SITE_TABLE
from bragg_spotiflow.a8.rule import PEAK, UNRESOLVED, eligible_sites, frame_masks, label_mean, mean_plane
from bragg_spotiflow.a8.training_cache import ARRAYS, LabelCache
from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.data import _plane_digest
from bragg_spotiflow.inputs import frame_order_sha256, log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round7 import integrity
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.integrity import KEY, stable_key
from bragg_spotiflow.round7.panels import PARTS, choose_views, final_attrition, full_manifest, part_frames, part_views
from bragg_spotiflow.round7.settings import Settings, receipt, write_receipt
from bragg_spotiflow.targets import build_targets


def view_paths(s: Settings, child: str) -> tuple[Path, Path]:
    """Site table and packed ignore masks of one view.

    .. code-block:: python

        sites, ignore = view_paths(s, child)
    """
    return s.layout.references / "sites" / f"{child}.parquet", s.layout.references / "ignore" / f"{child}.npy"


# ---------------------------------------------------------------------------------------------------------------------
# Labels of one view
# ---------------------------------------------------------------------------------------------------------------------


def site_table(sites: pd.DataFrame, depth: int) -> pd.DataFrame:
    """Peaks and unresolved sites of one depth in the column layout of the archived A8 run.

    .. code-block:: python

        site_table(label_mean(mean, s.rule), 12)["site"].is_unique
    """
    pixel = sites["pixel_row"].to_numpy() * a7.SHAPE[1] + sites["pixel_col"].to_numpy()
    neighbor = sites["neighbor"].to_numpy()
    table = pd.DataFrame({"depth_index": np.int16(depth), "site": pixel.astype(np.int32),
                          "order": np.arange(len(sites), dtype=np.int32)})
    table[SITE_TABLE] = sites[SITE_TABLE]
    table["neighbor_site"] = np.where(neighbor >= 0, pixel[neighbor], -1).astype(np.int32)
    for a in ANGLES:
        table[f"eligible_{a}mrad"] = eligible_sites(sites["row"], sites["col"], a)
    return table[sites["label"].to_numpy() > 0]


def plane_agreement(sites: pd.DataFrame, planes: Sequence[np.ndarray], rule: dict[str, Any], near: float
                    ) -> list[dict[str, Any]]:
    """The same rule on each single-angle plane, compared with the peaks of the mean. A diagnostic, never a label.

    .. code-block:: python

        plane_agreement(sites, [p1, p2, p4], s.rule, 0.75)[0]["found"]
    """
    rows = []
    for a, plane in zip(ANGLES, planes, strict=True):
        single = label_mean(plane, rule)
        mine, theirs = (t[["row", "col"]].to_numpy(float)[
            (t["label"].to_numpy() == PEAK) & eligible_sites(t["row"], t["col"], a)] for t in (sites, single))
        row = {"alpha_mrad": a, "peaks": len(mine), "single_peaks": len(theirs), "found": np.nan, "distance_px": np.nan}
        if len(mine) and len(theirs):
            d = cKDTree(theirs).query(mine)[0]
            row |= {"found": float((d <= near).mean()), "distance_px": float(np.median(d))}
        rows.append(row)
    return rows


def label_view(item: tuple[str, str, Sequence[tuple[int, str]], dict[int, list[str]]]) -> dict[str, Any]:
    """Label all depths of one view and write its site table and ignore masks.

    A plane whose digest differs from the integrity scan stops the run. A depth that the rule cannot label (candidate
    cap, two candidates in one pixel) is reported and makes the whole view ineligible.

    .. code-block:: python

        label_view(("rotated_main", child, files, digests))["failures"]        # []
    """
    s, guard = integrity.WORKER["s"], integrity.WORKER["guard"]
    root_key, child, files, digests = item
    depths, rule = int(s.v2["data"]["n_depths"]), s.rule
    stacks = [guard.read(root_key, rel, ("dataPots",), "labels")["dataPots"] for _, rel in files]
    checked = set(s.r7["integrity"]["pilot"]["depth_indices"])
    packed = np.zeros((depths, len(ANGLES), a7.SHAPE[0], a7.SHAPE[1] // 8), np.uint8)
    tables, counts, agreement, failures = [], [], [], []
    for t in range(depths):
        planes = [np.ascontiguousarray(p[:, :, t]) for p in stacks]
        if [_plane_digest(p) for p in planes] != [digests[a][t] for a in ANGLES]:
            raise RuntimeError(f"{child} depth {t}: a potential plane changed since the integrity scan")
        try:
            sites = label_mean(mean_plane(planes), rule)
        except ValueError as exc:
            failures.append(f"depth {t}: {exc}")
            continue
        table = site_table(sites, t)
        tables.append(table)
        for k, a in enumerate(ANGLES):
            strict, _ = frame_masks(sites, a, rule["ignore_radius_px"])
            packed[t, k] = np.packbits(strict, axis=1)
            eligible = table[f"eligible_{a}mrad"].to_numpy()
            counts.append({"child_uuid": child, "depth_index": t, "alpha_mrad": a, "ignored_px": int(strict.sum()),
                           "peaks": int((eligible & (table["label"] == PEAK)).sum()),
                           "unresolved": int((eligible & (table["label"] == UNRESOLVED)).sum())})
        if t in checked:
            agreement += [{"child_uuid": child, "depth_index": t, **r}
                          for r in plane_agreement(sites, planes, rule, .75)]
    if not failures:
        sites_path, ignore_path = view_paths(s, child)
        write_table(sites_path, pd.concat(tables, ignore_index=True))
        tmp = ignore_path.with_suffix(f".tmp{os.getpid()}.npy")
        np.save(tmp, packed)
        tmp.replace(ignore_path)
    return {"child_uuid": child, "failures": failures, "counts": counts, "agreement": agreement}


def label_views(s: Settings, views: pd.DataFrame, allowed: pd.DataFrame, planes: pd.DataFrame, workers: int
                ) -> list[dict[str, Any]]:
    """Label several views in parallel.

    .. code-block:: python

        label_views(s, part_views(chosen, "train"), allowed, planes, workers=64)
    """
    for name in ("sites", "ignore"):
        (s.layout.references / name).mkdir(parents=True, exist_ok=True)
    files = allowed.merge(views[KEY], on=KEY)
    here = planes.merge(views[KEY], on=KEY).sort_values("depth_index")
    digests = here.groupby([*KEY, "alpha_mrad"])["pots_digest"].agg(list)
    items = [(r, c, sorted(zip(g["alpha_mrad"].tolist(), g["rel_path"], strict=True)),
              {a: digests[r, c, a] for a in ANGLES}) for (r, c), g in files.groupby(KEY, sort=True)]
    with ProcessPoolExecutor(workers, initializer=integrity.start_worker, initargs=(s, "eligible")) as pool:
        return list(pool.map(label_view, items, chunksize=1))


# ---------------------------------------------------------------------------------------------------------------------
# Agreement with the archived A8 run
# ---------------------------------------------------------------------------------------------------------------------


def archive_parity(s: Settings, frames: pd.DataFrame) -> dict[str, Any]:
    """Compare every original view of a part with the archived A8 labels: order, classes, coordinates and masks.

    Only the per-specimen files of the open, retained parents in ``frames`` are read. For the emptiest, the median and
    the most crowded frame of each angle the dense training targets are compared as well.

    Raises
    ------
    Blocked
        On any difference beyond the configured tolerance.

    .. code-block:: python

        archive_parity(s, frames)["sites_compared"]
    """
    tol = s.r7["integrity"]["parity"]
    originals = frames[(frames["kind"] == "U") & (frames["alpha_mrad"] == 1)].drop_duplicates("child_uuid")
    exact = ["depth_index", "site", "order", "label", "reason", "neighbor_site", *(f"eligible_{a}mrad" for a in ANGLES)]
    measured = [c for c in SITE_TABLE if c not in exact]
    record = {"views": len(originals), "sites_compared": 0, "largest_shift_px": 0.0, "largest_relative": 0.0,
              "targets_compared": 0, "largest_target_difference": 0.0}
    old_tables: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for child in originals["child_uuid"]:
        new, ours = pd.read_parquet(view_paths(s, child)[0]), np.load(view_paths(s, child)[1])
        old = pd.read_parquet(s.a8_root / "sites" / f"{child}.parquet")
        theirs = np.load(s.a8_root / "ignore" / f"{child}.npy")
        if len(new) != len(old) or not new[exact].equals(old[exact].astype(new[exact].dtypes.to_dict())):
            raise Blocked(f"{child}: A8 sites differ from the archived run in order, class or eligibility")
        if not np.array_equal(ours, theirs):
            raise Blocked(f"{child}: A8 ignore masks differ from the archived run")
        a, b = new[measured].to_numpy(float), old[measured].to_numpy(float)
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise Blocked(f"{child}: undefined A8 measurements differ from the archived run")
        delta = np.where(np.isfinite(a), np.abs(a - np.where(np.isfinite(b), b, 0)), 0.0)
        relative = delta / np.maximum(np.abs(np.where(np.isfinite(b), b, 0)), 1e-12)
        shift = delta[:, [measured.index("row"), measured.index("col")]]
        record["largest_shift_px"] = max(record["largest_shift_px"], float(shift.max(initial=0)))
        record["largest_relative"] = max(record["largest_relative"], float(relative.max(initial=0)))
        record["sites_compared"] += len(new)
        old_tables[child] = (old, theirs)
    if record["largest_shift_px"] > tol["position_px"] or record["largest_relative"] > tol["relative"]:
        raise Blocked(f"A8 measurements differ from the archived run: {record}")
    counts = frames[(frames["kind"] == "U")].sort_values(["peaks", "frame"])
    for angle, group in counts.groupby("alpha_mrad"):
        for row in (group.iloc[0], group.iloc[len(group) // 2], group.iloc[-1]):
            old, masks = old_tables[row["child_uuid"]]
            paths = view_paths(s, row["child_uuid"])
            new, bits = pd.read_parquet(paths[0]), np.load(paths[1])
            levels = []
            for table, packed in ((old, masks), (new, bits)):
                here = (table["depth_index"] == row["depth_index"]) & table[f"eligible_{angle}mrad"]
                points = table.loc[here & (table["label"] == PEAK), ["row", "col"]].to_numpy(np.float32)
                ignored = np.argwhere(np.unpackbits(packed[row["depth_index"], ANGLES.index(angle)], axis=1))
                levels.append(build_targets(points, float(angle), ignored, 4, float(s.v2["loss"]["sigma_px"])))
            for name in levels[0]:
                pair = [x[name] if isinstance(x[name], (list, tuple)) else [x[name]] for x in levels]
                for first, second in zip(*pair, strict=True):
                    gap = np.abs(np.asarray(first, float) - np.asarray(second, float)).max(initial=0)
                    record["largest_target_difference"] = max(record["largest_target_difference"], float(gap))
            record["targets_compared"] += 1
    if record["largest_target_difference"] > tol["position_px"]:
        raise Blocked(f"training targets differ from those of the archived labels: {record}")
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Flat label arrays
# ---------------------------------------------------------------------------------------------------------------------


def write_label_arrays(s: Settings, part: str, frames: pd.DataFrame, threads: int) -> list[Path]:
    """Write the label arrays of one part in frame order; the record is written last.

    .. code-block:: python

        write_label_arrays(s, "train", frames, threads=16)
    """
    out = s.layout.root / "cache" / part
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache.json").unlink(missing_ok=True)
    n = len(frames)
    offsets = {"peak": np.r_[0, frames["peaks"].to_numpy(np.int64).cumsum()],
               "unresolved": np.r_[0, frames["unresolved"].to_numpy(np.int64).cumsum()]}
    peaks, unclear = int(offsets["peak"][-1]), int(offsets["unresolved"][-1])
    arrays = {"peak_rc": np.empty((peaks, 2), np.float32), "peak_strength": np.empty(peaks, np.float32),
              "peak_z": np.empty(peaks, np.float32), "unresolved_rc": np.empty((unclear, 2), np.float32),
              "unresolved_reason": np.empty(unclear, np.int8), "ignore_bits": np.empty((n, 256, 32), np.uint8),
              "peak_offsets": offsets["peak"], "unresolved_offsets": offsets["unresolved"],
              "geometry_bits": np.stack([np.packbits(geometric_mask(a), axis=1) for a in ANGLES]),
              "angle_index": frames["alpha_mrad"].map({a: k for k, a in enumerate(ANGLES)}).to_numpy(np.int8),
              "has_labels": np.ones(n, bool)}
    depths, angles = frames["depth_index"].tolist(), frames["alpha_mrad"].tolist()

    def fill(item: tuple[str, np.ndarray]) -> None:
        sites_path, ignore_path = view_paths(s, item[0])
        packed, sites = np.load(ignore_path), pd.read_parquet(sites_path)
        depth, label = sites["depth_index"].to_numpy(), sites["label"].to_numpy()
        eligible = {a: sites[f"eligible_{a}mrad"].to_numpy() for a in ANGLES}
        rc = sites[["row", "col"]].to_numpy(np.float32)
        values = {"peak": {"peak_rc": rc, "peak_strength": sites["I_G"].to_numpy(np.float32),
                           "peak_z": sites["z"].to_numpy(np.float32)},
                  "unresolved": {"unresolved_rc": rc, "unresolved_reason": sites["reason"].to_numpy(np.int8)}}
        for i in item[1]:
            t, a = depths[i], angles[i]
            arrays["ignore_bits"][i] = packed[t, ANGLES.index(a)]
            for name, code in (("peak", PEAK), ("unresolved", UNRESOLVED)):
                chosen = np.flatnonzero((depth == t) & eligible[a] & (label == code))
                where = slice(offsets[name][i], offsets[name][i + 1])
                if len(chosen) != where.stop - where.start:
                    raise ValueError(f"{item[0]} depth {t}: site table and counts disagree")
                for target, column in values[name].items():
                    arrays[target][where] = column[chosen]

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, list(frames.groupby("child_uuid", sort=True).indices.items())))
    for name in ARRAYS:
        np.save(out / f"{name}.npy", arrays[name])
    write_json(out / "cache.json", {
        "split": part, "frames": n, "frames_with_labels": n, "peaks": peaks, "unresolved": unclear,
        "angles_mrad": list(ANGLES), "frame_order_sha256": frame_order_sha256(frames), "rule": s.rule,
        "packing": "np.packbits along columns, most significant bit first",
        "sha256": {k: sha256_file(out / f"{k}.npy") for k in ARRAYS}})
    return [out / "cache.json", *(out / f"{k}.npy" for k in ARRAYS)]


def label_statistics(frames: pd.DataFrame, references: pd.DataFrame, unresolved: pd.DataFrame, s: Settings
                     ) -> pd.DataFrame:
    """Density, nearest-neighbor spacing, unresolved share and score quantiles per view kind, angle and depth band.

    .. code-block:: python

        label_statistics(part.frames, part.labels.references, part.labels.unresolved, s)
    """
    bands = s.r5["evaluation"]["thickness_bands_A"]
    f = frames.assign(band=np.select([frames["thickness_A"].between(*b) for b in bands], range(len(bands)), -1))
    spacing = np.full(len(references), np.nan)
    rc, frame = references[["row", "col"]].to_numpy(float), references["frame"].to_numpy()
    bounds = np.searchsorted(frame, np.arange(len(frames) + 1))
    for a, b in pairwise(bounds):
        if b - a > 1:
            spacing[a:b] = cKDTree(rc[a:b]).query(rc[a:b], k=2)[0][:, 1]
    r = references.assign(spacing=spacing).merge(f[["frame", "kind", "alpha_mrad", "band"]], on="frame")
    u = unresolved.merge(f[["frame", "kind", "alpha_mrad", "band"]], on="frame")
    keys = ["kind", "alpha_mrad", "band"]
    q = r.groupby(keys).agg(sites=("z", "size"), z_p10=("z", lambda x: x.quantile(.1)), z_median=("z", "median"),
                            z_p90=("z", lambda x: x.quantile(.9)), spacing_median=("spacing", "median"),
                            spacing_p10=("spacing", lambda x: x.quantile(.1)))
    out = f.groupby(keys).agg(frames=("frame", "size"), empty_frames=("peaks", lambda x: int((x == 0).sum())),
                              crowded_max=("peaks", "max")).join(q)
    out["unresolved_sites"] = u.groupby(keys).size()
    out = out.reset_index().fillna({"sites": 0, "unresolved_sites": 0})
    out["sites_per_frame"] = out["sites"] / out["frames"]
    out["unresolved_share"] = out["unresolved_sites"] / (out["sites"] + out["unresolved_sites"]).clip(lower=1)
    return out


def prepare_labels(s: Settings, workers: int) -> dict[str, Any]:
    """Choose the views, label them, compare with the archived run and write frame tables, manifest and label arrays.

    A view that cannot be labelled in all depths leaves the eligible set and the choice is repeated by the same rule;
    no label or model outcome beyond that enters.

    .. code-block:: python

        prepare_labels(s, workers=64)["parts"]
    """
    done = receipt(s, "labels", hashes=True)
    if done is not None:
        return done["record"]
    if receipt(s, "integrity") is None:
        raise Blocked("the integrity record is missing or stale")
    out, depths = s.layout.manifest, int(s.v2["data"]["n_depths"])
    scanned, planes, allowed = (pd.read_parquet(out / f"{k}.parquet") for k in ("integrity", "planes",
                                                                                "allowed_eligible"))
    views = pd.read_parquet(out / "views.parquet")
    facts = views[[*KEY, "system", "formula", "direction"]]
    scanned = scanned.drop(columns=["direction"]).merge(facts, on=KEY, validate="one_to_one")
    failed: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    while True:
        good = scanned[(scanned["technical"] == "") & ~scanned["child_uuid"].isin(failed)]
        chosen = choose_views(good, s.r7["panels"]["text"])
        need = pd.concat([part_views(chosen, p) for p in PARTS])
        need = need[~need["child_uuid"].isin(results)]
        if need.empty:
            break
        for r in label_views(s, need, allowed, planes, workers):
            results[r["child_uuid"]] = r
            if r["failures"]:
                failed[r["child_uuid"]] = "; ".join(r["failures"])
    if not (chosen["panel"] == "train").any() or not (chosen["panel"] == "primary").any():
        raise Blocked("no matched parent is left in detector training or validation")
    counts = pd.DataFrame([c for r in results.values() if not r["failures"] for c in r["counts"]])
    outputs: list[Path] = []
    parity, record = {}, {"parts": {}, "label_failures": failed}
    tables, statistics = {}, []
    for part in PARTS:
        frames = part_frames(chosen, allowed, planes, part, depths)
        frames = frames.merge(counts, on=["child_uuid", "depth_index", "alpha_mrad"], validate="one_to_one")
        frames = frames.sort_values("frame", ignore_index=True)
        tables[part] = frames
        if len(frames) and part != "additional":
            parity[part] = archive_parity(s, frames)
        outputs += [write_table(s.layout.manifest / f"{part}.parquet", frames), *write_label_arrays(s, part, frames,
                                                                                                    min(workers, 32))]
        labels = part_labels(s, part, frames)
        statistics.append(label_statistics(frames, labels.references, labels.unresolved, s).assign(part=part))
        record["parts"][part] = {"frames": len(frames), "views": int(frames["child_uuid"].nunique()),
                                 "parents": int(frames["parent_uuid"].nunique()),
                                 "families": int(frames["family_id"].nunique()), "peaks": int(frames["peaks"].sum()),
                                 "frame_order_sha256": frame_order_sha256(frames)}
    if set(tables["train"]["family_id"]) & (set(tables["primary"]["family_id"])
                                            | set(tables["additional"]["family_id"])):
        raise Blocked("a family occurs in detector training and validation")
    status = scanned[[*KEY, "technical"]].merge(chosen[[*KEY, "view_rank", "view_key", "matched", "panel"]], on=KEY,
                                                how="left")
    status["later_reason"] = [";".join(x for x in (t, "label_failure" if c in failed else "") if x)
                              for t, c in zip(status["technical"], status["child_uuid"], strict=True)]
    status["panel"] = status["panel"].fillna("excluded")
    manifest, final = full_manifest(views, pd.read_parquet(out / "stacks.parquet"), planes,
                                    pd.read_parquet(out / "stack_checks.parquet"), status, depths,
                                    s.r7["dataset_version"])
    agreement = pd.DataFrame([a for r in results.values() for a in r["agreement"]])
    agreement = agreement.merge(final[["child_uuid", "kind", "role"]].drop_duplicates("child_uuid"), on="child_uuid")
    outputs += [write_table(out / "frames.parquet", manifest), write_table(out / "final_views.parquet", final),
                write_table(out / "attrition.parquet", final_attrition(final, depths)),
                write_table(out / "label_agreement.parquet", agreement),
                write_table(out / "label_statistics.parquet", pd.concat(statistics, ignore_index=True))]
    record |= {"archive_parity": parity, "cohort_changed_by_labels": len(failed),
               "view_order_sha256": stable_key(*chosen["child_uuid"]),
               "manifest_rows": len(manifest)}
    write_receipt(s, "labels", "prepare", outputs, record)
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Input windows
# ---------------------------------------------------------------------------------------------------------------------


def write_stack(item: tuple[str, str, list[int], list[int], int, str, list[str]]) -> list[tuple[int, np.ndarray]]:
    """Write the windows of some depths of one stack at their places in the part; returns the raw planes that clip.

    .. code-block:: python

        write_stack((root_key, rel, depths, positions, header_bytes, path, digests))
    """
    s, guard = integrity.WORKER["s"], integrity.WORKER["guard"]
    root_key, rel, depths, positions, header, path, digests = item
    inputs = s.v2["inputs"]
    stack = guard.read(root_key, rel, ("dataMeas",), "inputs")["dataMeas"]
    planes = np.ascontiguousarray(np.moveaxis(stack[:, :, depths], 2, 0))
    if [_plane_digest(p) for p in planes] != digests:
        raise RuntimeError(f"{rel}: a measured plane changed since the integrity scan")
    window = np.ascontiguousarray(log_window(planes, inputs["log_offset"], inputs["log_ceiling"]))
    handle = os.open(path, os.O_WRONLY)
    try:
        for plane, position in zip(window, positions, strict=True):
            data, offset = memoryview(plane).cast("B"), header + position * plane.nbytes
            while len(data):                                 # one call may write less than asked for
                written = os.pwrite(handle, data, offset)
                data, offset = data[written:], offset + written
    finally:
        os.close(handle)
    clipped = np.flatnonzero((planes > inputs["log_ceiling"]).any(axis=(1, 2)))
    return [(positions[i], planes[i].copy()) for i in clipped]


def write_inputs(s: Settings, part: str, frames: pd.DataFrame, pool: Executor) -> tuple[dict[str, Any], list[Path]]:
    """Write ``inputs.npy`` and ``clipped.npz`` of one part in the order of ``frames``.

    .. code-block:: python

        record, files = write_inputs(s, "train", frames, pool)
    """
    out = s.layout.root / "cache" / part
    tmp, shape = out / "inputs.tmp", (len(frames), *a7.SHAPE)
    if len(frames):
        header = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape).offset
    else:                                                    # an empty array cannot be mapped
        with open(tmp, "wb") as fh:
            np.save(fh, np.empty(shape, np.float32))
        header = 0
    items = [(*key, g["depth_index"].tolist(), g["frame"].tolist(), header, str(tmp), g["meas_digest"].tolist())
             for key, g in frames.groupby(["root_key", "rel_path"], sort=False)]
    raw = sorted((c for clipped in pool.map(write_stack, items, chunksize=2) for c in clipped), key=lambda c: c[0])
    tmp.replace(out / "inputs.npy")
    np.savez(out / "clipped.npz", positions=np.array([p for p, _ in raw], np.int64),
             planes=np.stack([x for _, x in raw]) if raw else np.empty((0, *a7.SHAPE), np.float32))
    return {"frames": len(frames), "bytes": (out / "inputs.npy").stat().st_size, "clipped_frames": len(raw),
            "frame_order_sha256": frame_order_sha256(frames)}, [out / "inputs.npy", out / "clipped.npz"]


def prepare_inputs(s: Settings, workers: int) -> dict[str, Any]:
    """Write the input windows of all parts from verified planes, in the frame order of the label arrays.

    .. code-block:: python

        prepare_inputs(s, workers=64)["parts"]["train"]["bytes"]
    """
    done = receipt(s, "inputs")
    if done is not None:
        return done["record"]
    if receipt(s, "labels") is None:
        raise Blocked("the labels are missing or stale")
    record: dict[str, Any] = {"parts": {}}
    outputs = []
    need = sum(len(pd.read_parquet(s.layout.manifest / f"{p}.parquet", columns=["frame"])) for p in PARTS) * 262144
    free = shutil.disk_usage(s.layout.root).free
    if free < need + s.r7["resources"]["min_free_disk_gb"] * 1e9:
        raise RuntimeError(f"{free / 1e9:.0f} GB free, but the inputs need {need / 1e9:.0f} GB and a reserve")
    with ProcessPoolExecutor(workers, initializer=integrity.start_worker, initargs=(s, "eligible")) as pool:
        for part in PARTS:
            frames = pd.read_parquet(s.layout.manifest / f"{part}.parquet")
            record["parts"][part], files = write_inputs(s, part, frames, pool)
            outputs += files
    write_receipt(s, "inputs", "prepare", outputs, record)
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Part:
    """Frames, labels and windows of one part in one common order.

    .. code-block:: python

        part = load_part(s, "train"); len(part.frames) == len(part.windows)
    """

    name: str
    frames: pd.DataFrame
    labels: Labels
    directory: Path
    offset: float
    ceiling: float

    @cached_property
    def windows(self) -> np.ndarray:
        """Memory map ``(n, 256, 256)`` of the network inputs."""
        return np.load(self.directory / "inputs.npy", mmap_mode="r" if len(self.frames) else None)

    @cached_property
    def _clipped(self) -> dict[int, np.ndarray]:
        with np.load(self.directory / "clipped.npz") as z:
            return dict(zip(z["positions"].tolist(), z["planes"], strict=True))

    def window(self, frame: int) -> np.ndarray:
        """The window of a frame as input for intensity measurements: never clipped, from raw values where needed.

        .. code-block:: python

            kernels.at(part.window(5), 1, rows, cols)["I"]
        """
        raw = self._clipped.get(int(frame))
        if raw is None:
            return np.asarray(self.windows[int(frame)])
        # Same scale as the cached window, in float64 and without the upper limit.
        top = float(np.float32(math.log1p(self.ceiling / self.offset)))
        return np.log1p(raw.astype(np.float64) / self.offset) / top

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k not in ("windows", "_clipped")}


def part_labels(s: Settings, name: str, frames: pd.DataFrame) -> Labels:
    """The label arrays of a part as the tables that the scorers of Rounds 3 to 6 read.

    .. code-block:: python

        part_labels(s, "primary", frames).references[["frame", "ordinal", "row", "col", "I_G"]]
    """
    cache = LabelCache(s.layout.root / "cache" / name)
    if cache.record["frame_order_sha256"] != frame_order_sha256(frames):
        raise RuntimeError(f"the label arrays of {name} have another frame order")
    ids = pd.CategoricalDtype(frames["frame_id"].to_numpy())

    def table(kind: str, columns: dict[str, np.ndarray]) -> pd.DataFrame:
        offsets = np.asarray(cache.array(f"{kind}_offsets"))
        frame = np.repeat(np.arange(len(frames), dtype=np.int32), np.diff(offsets))
        rc = np.asarray(cache.array(f"{kind}_rc"))
        return pd.DataFrame({"frame_id": pd.Categorical.from_codes(frame, dtype=ids), "frame": frame,
                             "ordinal": (np.arange(len(frame)) - offsets[frame]).astype(np.int32),
                             "row": rc[:, 0], "col": rc[:, 1], **columns})

    references = table("peak", {"z": np.asarray(cache.array("peak_z")),
                                "I_G": np.asarray(cache.array("peak_strength"))})
    return Labels(name, frames, references, table("unresolved", {
        "reason": np.asarray(cache.array("unresolved_reason"))}), cache)


def load_part(s: Settings, name: str) -> Part:
    """Open a prepared part after checking that its labels and inputs have finished and share one order.

    .. code-block:: python

        load_part(s, "primary").frames["kind"].value_counts()
    """
    if name not in PARTS:
        raise PermissionError(f"there is no part {name}; closed roles have none")
    labels, inputs = (receipt(s, k) for k in ("labels", "inputs"))
    if labels is None or inputs is None:
        raise RuntimeError("the prepared arrays are missing or stale")
    frames = pd.read_parquet(s.layout.manifest / f"{name}.parquet")
    order = frame_order_sha256(frames)
    if any(r["record"]["parts"][name]["frame_order_sha256"] != order for r in (labels, inputs)):
        raise RuntimeError(f"labels and inputs of {name} have different frame orders")
    c = s.v2["inputs"]
    return Part(name, frames, part_labels(s, name, frames), s.layout.root / "cache" / name, float(c["log_offset"]),
                float(c["log_ceiling"]))


def arrays_record(s: Settings) -> dict[str, Any]:
    """Digests of the label arrays of all parts, for the protocol.

    .. code-block:: python

        arrays_record(s)["train"]["peak_rc"][:12]
    """
    return {p: read_json(s.layout.root / "cache" / p / "cache.json")["sha256"] for p in PARTS}


__all__ = ["Part", "archive_parity", "arrays_record", "label_statistics", "label_view", "load_part", "part_labels",
           "plane_agreement", "prepare_inputs", "prepare_labels", "site_table", "view_paths", "write_inputs",
           "write_label_arrays"]
