"""Aligned visual examples: everything a later interactive review needs to show one frame.

Three groups: the named training and validation cases of the brief (all three angles), the six historical test frames
(opened after the lock like every test frame), and frames chosen by a fixed rule: per split and angle, those at the
configured quantiles of the weak-recall difference between the selected Spotiflow pipeline (seed mean) and FCU-Net.

Each frame gets a folder with exact linear planes (gzip, little-endian float32, row-major 256 x 256), 8-bit display
images on the same pixel grid, transparent overlays at four times that grid, the A8 sites, all detections of every
locked pipeline down to its loosest frozen threshold, and ``frame.json``. Exact logits of all heatmaps go to the bulk
file ``<run>/examples/heatmaps_<split>.npz`` outside Git.

.. code-block:: python

    with decode_pool(16) as pool:
        build_examples(s, pool)          # <run>/examples/package/<example_id>/...
"""

from __future__ import annotations

import gzip
import shutil
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from bragg_spotiflow import a7
from bragg_spotiflow.a8.cohort import group_triplets, read_potential, specimen_paths, triplet_planes
from bragg_spotiflow.a8.rule import ANGLES, PEAK, UNRESOLVED, mean_plane
from bragg_spotiflow.a8.scoring import IGNORED, TP
from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.data import read_catalog
from bragg_spotiflow.inputs import log_window, open_inputs
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3 import scoring as SC
from bragg_spotiflow.round3.evaluation import native_strength, spotiflow_systems, verify_lock
from bragg_spotiflow.round3.frames import load_labels, load_manifest, read_raw, split_frames, take_frames
from bragg_spotiflow.round3.maxima import select
from bragg_spotiflow.round3.settings import Settings, package_digest, require_open, utc

OVERLAY_SCALE = 4                 # overlay pixels per detector pixel
STATUS = {0: "FP", 1: "TP", 2: "ignored"}
REASON = {0: "", 1: "score_3_to_5", 2: "shoulder"}
MARKS = {"TP": (0, 184, 148, 255), "FP": (236, 70, 71, 255), "FN": (242, 166, 0, 255), "ignored": (156, 156, 156, 255),
         "peak": (37, 125, 224, 255), "unresolved": (156, 156, 156, 255)}


# ---------------------------------------------------------------------------------------------------------------------
# Which frames
# ---------------------------------------------------------------------------------------------------------------------


def named_cases(s: Settings, split: str) -> pd.DataFrame:
    """Frames of the named cases of a split: three angles in training and validation, the reviewed frame in test.

    .. code-block:: python

        named_cases(s, "validation")["example_id"].tolist()   # ['D07-1mrad', 'D07-2mrad', ...]
    """
    require_open(s, split)
    cases = pd.read_csv(s.layout.project / "reports/sf-bragg-a8/visual_review_data/cases.csv", dtype={"case_id": str})
    ids = s.r3["cases"]["historical_test" if split == "test" else split]
    rows = []
    for c in cases[cases["case_id"].isin(ids)].to_dict("records"):
        for a in ANGLES if split != "test" else [int(c["selected_alpha_mrad"])]:
            rows.append({"example_id": f"{c['case_id']}-{a}mrad", "group": "historical test" if split == "test" else
                         f"named {split}", "case_id": c["case_id"], "frame_id": c[f"frame_id_{a}mrad"],
                         "selection": c["selection_reason"]})
    return pd.DataFrame(rows)


def chosen_frames(s: Settings, split: str, lock: Mapping[str, Any]) -> pd.DataFrame:
    """Agreements and disagreements by rule: fixed quantiles of the weak-recall difference in each angle.

    Frames with at least five weak peaks are sorted by the difference, then by frame ID.

    .. code-block:: python

        chosen_frames(s, "test", lock)[["example_id", "weak_recall_difference"]]
    """
    folder, chosen = s.layout.root / "evaluation" / split, lock["content"]["selected"]
    tables = {n: pd.read_parquet(folder / n / "frames.parquet") for n in (*chosen["spotiflow"], chosen["fcunet"])}
    base = tables[chosen["fcunet"]]
    recall = {n: t["weak_tp"] / t["weak_n"].where(t["weak_n"] >= 5) for n, t in tables.items()}
    difference = sum(recall[n] for n in chosen["spotiflow"]) / len(chosen["spotiflow"]) - recall[chosen["fcunet"]]
    frames = split_frames(load_manifest(s), split)
    t = pd.DataFrame({"frame_id": frames["frame_id"], "alpha": base["alpha_mrad"], "d": difference}).dropna()
    rows = []
    for a, group in t.sort_values(["d", "frame_id"]).groupby("alpha"):
        for q in s.r3["cases"]["chosen_quantiles"]:
            row = group.iloc[round(q * (len(group) - 1))]
            rows.append({"example_id": f"{split[0].upper()}-{a}mrad-q{round(100 * q):02d}", "group": f"chosen {split}",
                         "case_id": "", "frame_id": row["frame_id"], "weak_recall_difference": float(row["d"]),
                         "selection": f"quantile {q:g} of the weak-recall difference Spotiflow (seed mean) - FCU-Net "
                                      f"among {len(group)} {a} mrad frames with at least five weak peaks"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Tables of the example frames
# ---------------------------------------------------------------------------------------------------------------------


def site_table(s: Settings, split: str, sub: Any, refs: pd.DataFrame) -> pd.DataFrame:
    """A8 sites of the example frames with strength, z and reason; peak ``k`` is reference ``k`` of the scoring.

    .. code-block:: python

        site_table(s, "validation", sub, refs).query("kind == 'unresolved'")["reason"]
    """
    root = s.layout.test_labels if split == "test" else s.a8_root
    parts = []
    for i, f in enumerate(sub.frames.itertuples()):
        sites = pd.read_parquet(specimen_paths(root, f.uuid)[0])
        sites = sites[(sites["depth_index"] == f.depth_index) & sites[f"eligible_{f.alpha_mrad}mrad"]]
        for label, kind, letter in ((PEAK, "peak", "P"), (UNRESOLVED, "unresolved", "U")):
            t = sites[sites["label"] == label].reset_index(drop=True)
            out = pd.DataFrame({"frame": i, "site_id": [f"{letter}{k:04d}" for k in range(len(t))], "kind": kind,
                                "row": t["row"], "col": t["col"], "radius_px": t["radius_px"], "z": t["z"],
                                "strength_I_G": t["I_G"], "reason": t["reason"].map(REASON) if kind == "unresolved"
                                else "", "separation_px": t["separation_px"]})
            if kind == "peak":
                own = refs[refs["frame"] == i].reset_index(drop=True)
                if len(own) != len(t) or not np.allclose(own[["row", "col"]], t[["row", "col"]], atol=1e-4):
                    raise RuntimeError(f"{f.frame_id}: site table and label cache disagree")
                out = out.assign(strength_percentile=own["percentile"], weakest_quarter=own["weak"],
                                 nearest_peak_px=own["separation_px"].replace(np.inf, np.nan))
            parts.append(out)
    return pd.concat(parts, ignore_index=True)


def example_maxima(s: Settings, split: str, system: str, sub: Any, positions: np.ndarray, inputs: np.ndarray,
                   pool: Executor | None) -> pd.DataFrame:
    """Raw maxima of the example frames, renumbered: saved ones, or new CPU inference for training frames.

    .. code-block:: python

        example_maxima(s, "train", "E4-s0", sub, positions, inputs, pool)
    """
    from bragg_spotiflow.round3.plan import final_checkpoint
    from bragg_spotiflow.round3.predict import load_checkpoint, spotiflow_table

    if split == "train":
        if system == "FCUNet":
            return pd.read_parquet(s.layout.maxima / "FCUNet_examples.parquet")
        arm, seed = system.split("-s")
        model, head = load_checkpoint(s, final_checkpoint(s, arm, int(seed))[0], "cpu")
        return spotiflow_table(s, model, head, inputs, sub.frames["alpha_mrad"].to_numpy(), "cpu", pool, batch=8)
    table = pd.read_parquet(s.layout.maxima / f"{system}_{split}.parquet",
                            filters=[("frame", "in", positions.tolist())])
    return table.assign(frame=np.searchsorted(positions, table["frame"]).astype(np.int32))


def spot_table(s: Settings, name: str, frozen: Mapping[str, Any], maxima: pd.DataFrame, refs: pd.DataFrame,
               sub: Any) -> pd.DataFrame:
    """Every detection of one locked pipeline down to its loosest frozen threshold with its final outcome.

    The outcome does not depend on the cutoff, so any stricter threshold is a filter on ``score``.

    .. code-block:: python

        spots = spot_table(s, "E4-s0@nms2", lock["pipelines"]["E4-s0@nms2"], maxima, refs, sub)
    """
    e = s.r3["evaluation"]
    cand = SC.ranked(select(maxima, float(frozen["nms_px"])), frozen["score"])
    ev = SC.match_split(cand, refs, sub.unresolved, len(sub.frames), e["match_radius_px"], e["ignore_radius_px"],
                        near=e["near_duplicate_px"])
    keep = ev["logit"].to_numpy() >= min(frozen["thresholds"].values())
    ev, cand = ev[keep].reset_index(drop=True), cand[keep].reset_index(drop=True)
    ref_first = np.searchsorted(refs["frame"].to_numpy(), ev["frame"].to_numpy())
    un_first = np.searchsorted(sub.unresolved["frame"].to_numpy(), ev["frame"].to_numpy())
    site = [f"P{r - a:04d}" if k == TP else f"U{u - b:04d}" if k == IGNORED else "" for k, r, a, u, b in zip(
        ev["status"], ev["ref"], ref_first, ev["unresolved"], un_first, strict=True)]
    return pd.DataFrame({"frame": ev["frame"], "pipeline": name, "rank": ev["rank"], "row": ev["row"],
                         "col": ev["col"], "anchor_row": cand["anchor_row"], "anchor_col": cand["anchor_col"],
                         "score": ev["logit"], "strength": native_strength(s, frozen["system"], cand),
                         "outcome": ev["status"].map(STATUS), "a8_site": site,
                         "distance_px": ev["dist"].where(ev["status"] != 0), "duplicate": ev["duplicate"],
                         "near_duplicate": ev["near_duplicate"],
                         "at_primary_threshold": ev["logit"] >= frozen["thresholds"][f"{e['primary_mark']:g}"]})


def check_against_saved(s: Settings, split: str, name: str, spots: pd.DataFrame, positions: np.ndarray) -> int:
    """The example outcomes must equal the scored tables of the whole split; returns the rows compared.

    .. code-block:: python

        check_against_saved(s, "test", "E4-s0@nms2", spots, positions)
    """
    saved = pd.read_parquet(s.layout.root / "evaluation" / split / name / "detections.parquet",
                            filters=[("frame", "in", positions.tolist())])
    mine = spots[spots["at_primary_threshold"]]
    same = len(saved) == len(mine) and np.array_equal(np.searchsorted(positions, saved["frame"]), mine["frame"]) and (
        np.array_equal(saved["status"].map(STATUS), mine["outcome"])) and np.array_equal(saved["logit"], mine["score"])
    if not same:
        raise RuntimeError(f"{split} {name}: example tables differ from the scored split")
    return len(mine)


def heatmaps(s: Settings, epochs: Sequence[int], inputs: np.ndarray) -> dict[str, np.ndarray]:
    """Finest logits ``(epochs, n, 256, 256)`` of every fit at the common epochs (CPU, saved checkpoints).

    .. code-block:: python

        heatmaps(s, [1, 2, 4, 8], inputs)["E4-s0"].shape
    """
    from bragg_spotiflow.round3.predict import load_checkpoint, spotiflow_maps

    out = {}
    for fit in spotiflow_systems(s):
        stack = []
        for e in epochs:
            model, head = load_checkpoint(s, s.layout.fits / fit / "epochs" / f"e{e:03d}.pt", "cpu")
            stack.append(np.concatenate([spotiflow_maps(model, head, inputs[a:a + 8], "cpu")[0]
                                         for a in range(0, len(inputs), 8)]))
        out[fit] = np.stack(stack).astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Files of one frame
# ---------------------------------------------------------------------------------------------------------------------


def write_exact(path: Path, plane: np.ndarray) -> None:
    """One plane as gzip of little-endian float32 in row order; the bytes are reproducible.

    .. code-block:: python

        write_exact(folder / "measured.f32.gz", meas)
        np.frombuffer(gzip.decompress(path.read_bytes()), "<f4").reshape(256, 256)
    """
    path.write_bytes(gzip.compress(np.ascontiguousarray(plane, dtype="<f4").tobytes(), 6, mtime=0))


def _gray(path: Path, unit: np.ndarray) -> None:
    Image.fromarray(np.round(255 * np.clip(unit, 0, 1)).astype(np.uint8)).save(path, optimize=True)


def _overlay(path: Path, marks: Sequence[tuple[str, np.ndarray]]) -> None:
    """Open circles (peaks, TP), crosses (FP), squares (FN) and small dots (ignored) on a transparent image."""
    k = OVERLAY_SCALE
    image = Image.new("RGBA", (256 * k, 256 * k), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for kind, rc in marks:
        color = MARKS[kind]
        for r, c in (np.asarray(rc, np.float64).reshape(-1, 2) + 0.5) * k:
            if kind == "FP":
                draw.line((c - 6, r - 6, c + 6, r + 6), fill=color, width=2)
                draw.line((c - 6, r + 6, c + 6, r - 6), fill=color, width=2)
            elif kind == "FN":
                draw.rectangle((c - 7, r - 7, c + 7, r + 7), outline=color, width=2)
            else:
                size = 3 if kind in ("ignored", "unresolved") else 8
                draw.ellipse((c - size, r - size, c + size, r + size), outline=color, width=2)
    image.save(path, optimize=True)


def write_frame(job: dict[str, Any]) -> dict[str, Any]:
    """Write the folder of one example frame and return its counts.

    .. code-block:: python

        write_frame(job)["counts"]
    """
    folder, meta, sites, spots = Path(job["folder"]), job["meta"], job["sites"], job["spots"]
    folder.mkdir(parents=True)
    for name, plane in job["planes"].items():
        write_exact(folder / f"{name}.f32.gz", plane)
    # Like quantities share a window: the three potentials, their mean and the FCU-Net map; the network's own log
    # window is used for the measurement; every heatmap shows the probability from 0 to 1.
    high = float(meta["display"]["potential_high"])
    _gray(folder / "measured.png", log_window(job["planes"]["measured"], *job["window"]))
    for name in ("potential_1mrad", "potential_2mrad", "potential_4mrad", "potential_mean", "fcunet_map"):
        _gray(folder / f"{name}.png", np.sqrt(np.clip(job["planes"][name] / high, 0, 1)))
    _gray(folder / "probe.png", job["planes"]["probe"] / job["planes"]["probe"].max())
    Image.fromarray(job["mask"]).save(folder / "masks.png", optimize=True)
    for fit, logits in job["heatmaps"].items():
        _gray(folder / f"heatmaps_{fit}.png", np.concatenate(list(1 / (1 + np.exp(-logits.astype(np.float64)))), 1))
    peaks = sites[sites["kind"] == "peak"]
    _overlay(folder / "overlay_a8.png", [(k, sites.loc[sites["kind"] == k, ["row", "col"]].to_numpy())
                                         for k in ("unresolved", "peak")])
    counts = []
    for name, t in spots[spots["at_primary_threshold"]].groupby("pipeline", sort=False):
        found = set(t.loc[t["outcome"] == "TP", "a8_site"])
        hit = peaks["site_id"].isin(found)
        sites[f"found:{name}"] = sites["site_id"].isin(found).where(sites["kind"] == "peak")
        n = {k: int((t["outcome"] == k).sum()) for k in ("TP", "FP", "ignored")}
        if n["TP"] != int(hit.sum()):
            raise RuntimeError(f"{meta['example_id']} {name}: a peak was matched twice")
        counts.append({"pipeline": name, **n, "FN": int((~hit).sum()), "weak_found": int((
            hit & peaks["weakest_quarter"].astype(bool)).sum()), "duplicates": int(t["duplicate"].sum())})
        if name in job["shown"]:
            _overlay(folder / f"overlay_{name.replace('@', '_')}.png", [
                *((k, t.loc[t["outcome"] == k, ["row", "col"]].to_numpy()) for k in ("ignored", "TP", "FP")),
                ("FN", peaks.loc[~hit, ["row", "col"]].to_numpy())])
    found_nothing = [n for n in job["pipelines"] if n not in {c["pipeline"] for c in counts}]
    counts += [{"pipeline": n, "TP": 0, "FP": 0, "ignored": 0, "FN": len(peaks), "weak_found": 0, "duplicates": 0}
               for n in found_nothing]
    sites.drop(columns="frame").to_csv(folder / "a8_sites.csv", index=False)
    spots.drop(columns="frame").to_csv(folder / "spots.csv", index=False)
    meta = meta | {"counts_at_primary_threshold": counts, "a8": {
        "peaks": len(peaks), "weakest_quarter": int(peaks["weakest_quarter"].astype(bool).sum()),
        "unresolved": int((sites["kind"] == "unresolved").sum())}}
    write_json(folder / "frame.json", meta)
    return {k: meta[k] for k in ("example_id", "group", "case_id", "split", "frame_id", "alpha_mrad", "thickness_A",
                                 "formula", "crystal_system", "selection", "weak_recall_difference")} | meta["a8"] | {
        f"{c['pipeline']}:{k}": c[k] for c in counts for k in ("TP", "FP", "FN", "ignored")}


# ---------------------------------------------------------------------------------------------------------------------
# All examples
# ---------------------------------------------------------------------------------------------------------------------


def _split_jobs(s: Settings, split: str, wanted: pd.DataFrame, lock: Mapping[str, Any], epochs: Sequence[int],
                package: Path, pool: Executor | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Everything the frame folders of one split need, and the consistency record of the split."""
    c = lock["content"]
    whole = split_frames(load_manifest(s), split)
    positions = np.flatnonzero(whole["frame_id"].isin(wanted["frame_id"]))
    sub = take_frames(load_labels(s, split, whole), positions)
    we = s.v2["evaluation"]
    refs = SC.reference_attributes(sub.references, sub.frames, we["weak_percentile"], we["strong_percentile"])
    inputs = np.asarray(open_inputs(s.layout, split, whole)[positions])
    raw = read_raw(s, sub.frames)
    maps = np.load(s.layout.fcunet / f"{'examples' if split == 'train' else split}_maps.npy", mmap_mode="r")
    fcu = np.asarray(maps if split == "train" else maps[positions])
    catalog = read_catalog(s.v2).drop_duplicates("uuid").set_index("uuid")
    triplets = group_triplets(whole[whole["uuid"].isin(sub.frames["uuid"])], read_catalog(s.v2))[0].set_index(
        ["uuid", "depth_index"], drop=False)
    root, planes = Path(s.v2["paths"]["data_root"]), {}
    for key in set(zip(sub.frames["uuid"], sub.frames["depth_index"], strict=True)):
        t = triplets.loc[key].to_dict()
        stacks = [read_potential(root / t[f"rel_path_{a}"], np.array([key[1]])) for a in ANGLES]
        planes[key] = triplet_planes(stacks, 0, t)
    sites, spots, maxima = site_table(s, split, sub, refs), [], {}
    compared, largest = 0, 0.0
    for name, frozen in c["pipelines"].items():
        system = frozen["system"]
        if system not in maxima:
            maxima[system] = example_maxima(s, split, system, sub, positions, inputs, pool)
        spots.append(spot_table(s, name, frozen, maxima[system], refs, sub))
        if split != "train":
            compared += check_against_saved(s, split, name, spots[-1], positions)
    spots = pd.concat(spots, ignore_index=True)
    dense = heatmaps(s, epochs, inputs)
    for fit, stack in dense.items():
        # The display maps are computed on the CPU; at the saved maxima they must show the scored values.
        t = maxima[fit]
        shown = stack[-1][t["frame"], t["anchor_row"], t["anchor_col"]]
        largest = max(largest, float(np.abs(shown - t["score"]).max()))
    folder = s.layout.root / "examples"
    np.savez_compressed(folder / f"heatmaps_{split}.npz", frame_id=sub.frames["frame_id"].to_numpy(str),
                        epochs=np.asarray(epochs), **{k: v.astype(np.float16) for k, v in dense.items()})
    inp, jobs = s.v2["inputs"], []
    ignore = np.asarray(sub.cache.array("ignore_bits")[positions])
    for i, f in enumerate(sub.frames.itertuples()):
        for row in wanted[wanted["frame_id"] == f.frame_id].to_dict("records"):
            three = planes[(f.uuid, f.depth_index)]
            mean, open_ = mean_plane(three), geometric_mask(float(f.alpha_mrad))
            zone = np.unpackbits(ignore[i], axis=1).astype(bool)
            mask = np.where(~open_, 0, np.where(zone, 128, 255)).astype(np.uint8)
            meta = {**{k: row[k] for k in ("example_id", "group", "case_id", "selection")},
                    "weak_recall_difference": row.get("weak_recall_difference"), "split": split,
                    "frame_id": f.frame_id, "uuid": f.uuid, "material_id": f.mat_id, "formula": f.pretty_formula,
                    "crystal_system": f.system, "space_group_number": int(catalog.loc[f.uuid, "space_group_number"]),
                    "composition_z_count": catalog.loc[f.uuid, "composition"], "family_id": f.family_id,
                    "alpha_mrad": int(f.alpha_mrad), "thickness_A": float(f.thickness_A), "depth_index": int(
                        f.depth_index),
                    "geometry": {"shape": [256, 256], "center_row_col": list(map(float, a7.CENTER)), "dq_inv_A":
                                 a7.DQ, "energy_kV": a7.ENERGY_KV, "excluded_beam_radius_px": float(
                                     a7.direct_beam_radius_px(float(f.alpha_mrad))),
                                 "axes": "zero-based (row, col); row down = qx; col right = qy; pixel centers are "
                                         "integers"},
                    "planes": {"measured": "dataMeas, linear, unclipped", "probe": "dataProbe, linear",
                               **{f"potential_{a}mrad": f"dataPots of the {a} mrad simulation, linear" for a in ANGLES},
                               "potential_mean": "mean of the three dataPots planes (input of the A8 rule)",
                               "fcunet_map": "FCU-Net, mean of five passes, linear", "format":
                               "gzip of little-endian float32, 256 x 256, row order"},
                    "display": {"potential_high": float(np.quantile(mean[open_], 0.999)) or 1.0,
                                "potential": "sqrt(clip(x / potential_high, 0, 1)); the same window for the three "
                                             "potentials, their mean and the FCU-Net map",
                                "measured": "the log window of the network input", "probe": "x / max",
                                "masks": "0 excluded by geometry, 128 unresolved zone (2 px), 255 counted",
                                "heatmaps": {"value": "sigmoid(logit) x 255", "epochs_left_to_right": list(epochs)},
                                "overlay_scale": OVERLAY_SCALE},
                    "thresholds": {n: v["thresholds"] for n, v in c["pipelines"].items()},
                    "selected": c["selected"], "lock": lock["content_sha256"]}
            jobs.append({"folder": str(package / row["example_id"]), "meta": meta, "mask": mask,
                         "window": (inp["log_offset"], inp["log_ceiling"]), "pipelines": list(c["pipelines"]),
                         "shown": [*c["selected"]["spotiflow"], c["selected"]["fcunet"]],
                         "sites": sites[sites["frame"] == i].copy(), "spots": spots[spots["frame"] == i],
                         "heatmaps": {k: v[:, i] for k, v in dense.items()},
                         "planes": {"measured": raw["dataMeas"][i], "probe": raw["dataProbe"][i],
                                    **{f"potential_{a}mrad": p for a, p in zip(ANGLES, three, strict=True)},
                                    "potential_mean": mean, "fcunet_map": fcu[i]}})
    return jobs, {"frames": len(sub.frames), "detections_equal_to_scored_tables": compared,
                  "largest_logit_difference_cpu_vs_scored": largest}


def build_examples(s: Settings, pool: Executor | None) -> dict[str, Any]:
    """Write all example folders and ``index.csv``; a finished set of the same lock and code is kept.

    .. code-block:: python

        build_examples(s, pool)["frames"]
    """
    lock, root = verify_lock(s), s.layout.root / "examples"
    package, record_path = root / "package", root / "examples.json"
    identity = [lock["content_sha256"], package_digest("round3/examples.py")]
    if record_path.is_file() and (old := read_json(record_path))["identity"] == identity:
        return old
    root.mkdir(parents=True, exist_ok=True)
    if package.is_dir():
        shutil.rmtree(package)                    # only this function writes here; an incomplete set is rebuilt
    last = int(read_json(s.layout.plan_path)["epochs"])
    epochs = sorted({e for e in s.r3["training"]["map_epochs"] if e < last} | {last})
    rows, consistency = [], {}
    for split in ("train", "validation", "test"):
        wanted = named_cases(s, split)
        if split != "train":
            wanted = pd.concat([wanted, chosen_frames(s, split, lock)], ignore_index=True)
        jobs, consistency[split] = _split_jobs(s, split, wanted, lock, epochs, package, pool)
        rows += list(pool.map(write_frame, jobs) if pool else map(write_frame, jobs))
    index = pd.DataFrame(rows)
    index.to_csv(package / "index.csv", index=False)
    record = {"identity": identity, "utc": utc(), "frames": len(index), "epochs": epochs, "consistency": consistency,
              "bulk": sorted(p.name for p in root.glob("heatmaps_*.npz"))}
    write_json(record_path, record)
    return record
