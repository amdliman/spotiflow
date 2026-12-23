"""Recover the six locked E1 examples from native NERSC sources.

.. code-block:: bash

    python scripts/export_e1_six_frame_review.py
"""

from __future__ import annotations

import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import tifffile
from py4DSTEM.process.diffraction.utils import element_symbols

from bragg_spotiflow import a7, inputs
from bragg_spotiflow.config import json_sha256, sha256_file
from bragg_spotiflow.data import _plane_digest, read_catalog
from bragg_spotiflow.round2.evidence import structure_paths
from bragg_spotiflow.round2.lattice import read_xyz
from bragg_spotiflow.round2.settings import DEFAULT_ROUND2, Settings, load_settings, round2_sha256

BASELINE = "0fa7e7a5fe7b37c76a2fd7379599e132c0a33196"
RUN = "E1-s0-e007"
NAME = "e1_six_frame_review"
PROMPT = "prompts/Spotiflow_E1_Six_Frame_Crystal_and_CBED_Audit.md"
OVERLAY = "reports/sf-bragg-round2/tables/overlay_counts.csv"
HTML = "E1_CBED_Crystal_Review.html"
RADIUS = np.hypot(*np.mgrid[-128:128, -128:128])


def require(condition: bool, message: str) -> None:
    """Enforce a scientific check, including under optimized Python.

    .. code-block:: python

        require(len(frames) == 6, "six frames required")
    """
    if not condition:
        raise ValueError(message)


def write_json(path: Path, value: Any) -> None:
    """Write portable JSON with strict numeric values.

    .. code-block:: python

        write_json(out / "checks.json", checks)
    """
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def specification(project: Path) -> pd.DataFrame:
    """Read the PI's ordered, signed-off cases and compare with the baseline overlay table.

    .. code-block:: python

        cases = specification(project)
    """
    cols = ["case", "alpha_mrad", "thickness_A", "A7", "TP", "FP", "FN", "frame_id"]
    rows = [line.strip("|").replace("`", "").split("|") for line in (project / PROMPT).read_text().splitlines()
            if re.match(r"^\| 0[1-6] \|", line)]
    cases = pd.DataFrame([[v.strip() for v in row] for row in rows], columns=cols)
    cases = cases.astype(dict.fromkeys(cols[1:-1], int)).set_index("frame_id")
    require(len(cases) == cases.index.nunique() == 6, "audit prompt must specify six unique frame IDs")
    prior = subprocess.check_output(["git", "show", f"{BASELINE}:{OVERLAY}"], cwd=project)
    require(prior == (project / OVERLAY).read_bytes(), "baseline overlay table changed")
    saved = pd.read_csv(project / OVERLAY).query("split=='test' and arm=='E1' and seed==0 and policy=='f1'")
    saved = saved.set_index("frame_id").loc[cases.index]
    require(saved[["TP", "FP", "FN"]].equals(cases[["TP", "FP", "FN"]]), "baseline scores differ from request")
    require((saved.cutoff == 0.0532100573182106).all(), "baseline cutoff")
    return cases


def crystal_record(row: pd.Series, cat: pd.Series, raw: pd.Series, xyz: Path, archive: Path) -> dict[str, Any]:
    """Join source identity, parent composition and independently counted occupied simulation sites.

    .. code-block:: python

        crystal = crystal_record(row, cat, raw, xyz_path, archive)
    """
    require(all(row[k] == cat[k] for k in ("rel_path", "alpha_mrad", "pretty_formula", "mat_id"))
            and cat.recipe_ok and row.system == cat.space_group_system, f"{row.frame_id}: catalog join")
    counts = Counter(element_symbols[int(z) - 1] for z in raw.atomic_numbers)
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", raw.full_formula)
    require({el: int(n or 1) for el, n in parts} == counts, f"{row.frame_id}: full formula disagrees with atom list")
    divisor = math.gcd(*counts.values())
    ratio = {el: counts[el] // divisor for el, _ in parts}
    atoms, thermal = read_xyz(xyz)
    cell = Counter(element_symbols[int(z) - 1] for z in atoms[:, 0])
    require(cell.keys() == counts.keys(), f"{row.frame_id}: XYZ element set differs")
    target = archive / "structures" / xyz.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(xyz, target)
    require(sha256_file(target) == sha256_file(xyz), f"{row.frame_id}: XYZ copy differs")
    return {
        "case": row["case"], "frame_id": row.frame_id, "uuid": row.uuid, "sim_id": row.sim_id, "family": row.family_id,
        "test_index": int(row.test_index), "material_id": raw.mat_id, "catalog_row": int(cat.catalog_row),
        "stack": row.rel_path, "structure": cat.structure_rel, "archived_xyz": str(target.relative_to(archive)),
        "xyz_sha256": sha256_file(target), "recipe_ok": bool(cat.recipe_ok), "depth_index": int(row.depth_index),
        "thickness_A": int(row.thickness_A), "thickness_nm": row.thickness_A / 10,
        "semiangle_mrad": int(row.alpha_mrad),
        "energy_kV": int(raw.E0), "dq_inv_A": a7.DQ, "rotation_type": raw.rotation_type,
        "simulation_seed": int(raw.simulation_seed),
        "orientation": {k: np.asarray(raw[k]).tolist() for k in ("uvw", "u", "v", "w", "angles", "theta_1", "phi",
                                                                  "theta_2") if not np.all(pd.isna(raw[k]))} or None,
        "source_formula": raw.pretty_formula, "full_formula": raw.full_formula,
        "reduced_formula": "".join(f"{e}{n if n > 1 else ''}" for e, n in ratio.items()),
        "elements": list(ratio), "ratio": ratio, "catalog_counts": dict(counts),
        "atomic_percent": {el: 100 * n / counts.total() for el, n in counts.items()},
        "xyz_counts": dict(cell), "xyz_atomic_percent": {el: 100 * n / cell.total() for el, n in cell.items()},
        "xyz_occupancy": 1, "thermal_rms_A": thermal, "xyz_site_count": cell.total(),
        "crystal_system": raw.space_group_system, "sg_number": int(raw.space_group_number),
        "sg_symbol": raw.space_group_symbol, "centering": raw.space_group_symbol[0],
        "prototype": None, "parent_cell": None, "zone_axis": None,
        "provenance": {"identity": "test manifest + master_simulation.pkl joined on uuid and sim_id",
                       "acquisition": "master_simulation.pkl; HDF5 thicknesses, qx and qy",
                       "parent_symmetry": "catalog space_group_system, space_group_number, space_group_symbol",
                       "stoichiometry": "catalog atomic_numbers and full_formula; percent by atom count",
                       "simulation_composition": "occupied sites in finite Prismatic XYZ; crop can alter ratios",
                       "centering": "initial lattice letter of catalog Hermann–Mauguin symbol"},
    }


def native_arrays(root: Path, row: pd.Series, archive: Path, crystal: dict[str, Any]) -> tuple[dict, dict]:
    """Save the detector planes at native precision and check both source digests and TIFF readback.

    .. code-block:: python

        arrays, stats = native_arrays(data_root, row, archive, crystal)
    """
    depth = int(row.depth_index)
    with h5py.File(root / row.rel_path, "r") as h:
        require(h["thicknesses"][depth] == row.thickness_A, f"{row.frame_id}: HDF5 thickness")
        arrays = {k: h[k][:, :, depth] for k in ("dataMeas", "dataPots")}
        arrays.update({k: h[k][()] for k in ("dataProbe", "qx", "qy") if k in h})
        for k in ("qx", "qy"):
            np.testing.assert_allclose(arrays[k].ravel(), a7.EXPECTED_Q, rtol=0, atol=1e-9)
    stats = {}
    for k in ["dataMeas", "dataPots", "dataProbe"]:
        if k not in arrays:
            continue
        a = arrays[k]
        digest = _plane_digest(a)
        if k != "dataProbe":
            require(digest == row[{"dataMeas": "meas_digest", "dataPots": "pots_digest"}[k]],
                    f"{row.frame_id}: {k} manifest digest")
            require(a.dtype == np.float32, f"{row.frame_id}: {k} dtype {a.dtype}")
        require(a.shape == (256, 256), f"{row.frame_id}: {k} dimensions {a.shape}")
        require(np.isfinite(a).all(), f"{row.frame_id}: {k} contains nonfinite values")
        stats[k] = {"shape": list(a.shape), "dtype": str(a.dtype), "digest": digest, "min": float(a.min()),
                    "max": float(a.max()), "sum": float(a.sum(dtype=np.float64)),
                    "nonfinite": int((~np.isfinite(a)).sum()),
                    "percentiles_1_50_99_99.8": np.percentile(a, [1, 50, 99, 99.8]).tolist()}
    stem = f"case{row['case']}_{row.sim_id}"
    tif = archive / "images" / f"{stem}.tif"
    tifffile.imwrite(tif, arrays["dataMeas"], photometric="minisblack", metadata={"axes": "YX"})
    require(_plane_digest(tifffile.imread(tif)) == row.meas_digest, f"{row.frame_id}: TIFF readback")
    crystal.update(tiff=f"images/{tif.name}", npz=f"{stem}.npz")
    np.savez_compressed(archive / crystal["npz"], **arrays, metadata=json.dumps(crystal))
    return arrays, stats


def save_crystals(portable: Path, records: list[dict]) -> None:
    """Keep the crystal comparison readable in JSON and unambiguous in CSV.

    .. code-block:: python

        save_crystals(portable, records)
    """
    write_json(portable / "crystals.json", records)
    pd.DataFrame([{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()}
                  for r in records]).to_csv(portable / "crystals.csv", index=False)


def primary(s: Settings, archive: Path, portable: Path) -> tuple:
    """Persist original planes before opening prediction or display inputs.

    .. code-block:: python

        frames, selected, records, planes, checks = primary(settings, archive, portable)
    """
    root = Path(s.v2["paths"]["data_root"])
    lock = json.loads(s.layout.lock_path.read_text())
    require(round2_sha256(s) == lock["round2_sha256"], "Round 2 configuration differs from lock")
    expected = specification(s.layout.project)
    frames = pd.read_parquet(s.layout.manifest_path, filters=[("split", "==", "test")]).reset_index(drop=True)
    require(lock["test_frame_ids_sha256"] == json_sha256(frames.frame_id.tolist())
            and len(frames) == lock["test_frames"], "locked test order")
    require(set(expected.index) == set(lock["test_figure_frames"]), "locked figure frames")
    require(frames.frame_id.is_unique, "duplicate test frame ID")
    selected = frames.assign(test_index=frames.index).set_index("frame_id").loc[expected.index]
    require(selected[["alpha_mrad", "thickness_A"]].equals(expected[["alpha_mrad", "thickness_A"]]), "case conditions")
    selected = selected.join(expected.drop(columns=["alpha_mrad", "thickness_A"])).reset_index()
    require(selected.uuid.nunique() == 5 and selected.uuid.iloc[0] == selected.uuid.iloc[4]
            and selected.sim_id.nunique() == 6, "specimen or simulation identity")
    roles = pd.read_parquet(s.layout.manifest_path, columns=["family_id", "split"],
                            filters=[("family_id", "in", selected.family_id.unique().tolist())]).drop_duplicates()
    require(set(roles.split) == {"test"}, "related specimens cross a split boundary")
    cat = read_catalog(s.v2).set_index(["uuid", "sim_id"])
    require(cat.index.is_unique, "duplicate catalog simulation identity")
    raw = pd.read_pickle(root / s.v2["data"]["catalog"])
    paths = structure_paths(s)
    records, planes = [], []
    checks = {"baseline": BASELINE, "run": RUN, "split": "test", "frame_order_sha256": lock["test_frame_ids_sha256"],
              "split_sha256": lock["split_sha256"], "cases": {}, "errors": {}}
    checks["family_split_check"] = {fid: "test only" for fid in sorted(roles.family_id)}
    (archive / "images").mkdir(parents=True, exist_ok=True)
    portable.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        try:
            c = cat.loc[row.uuid, row.sim_id]
            xyz = Path(paths.loc[row.uuid])
            require(xyz == root / c.structure_rel, f"{row.frame_id}: structure path disagrees")
            record = crystal_record(row, c, raw.iloc[c.catalog_row], xyz, archive)
            arrays, stats = native_arrays(root, row, archive, record)
            records.append(record)
            planes.append(arrays)
            checks["cases"][row["case"]] = {"frame_id": row.frame_id, "planes": stats}
            save_crystals(portable, records)
        except Exception as exc:
            checks["errors"][row.frame_id] = f"{type(exc).__name__}: {exc}"
        write_json(portable / "checks.json", checks)
    require(not checks["errors"], f"primary extraction failures: {checks['errors']}")
    return frames, selected, records, planes, checks


def decisions(candidates: pd.DataFrame, raw: pd.DataFrame, refs: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Make inclusive, ranked, one-to-one assignments before computing either endpoint's radius.

    .. code-block:: python

        spots = decisions(saved_candidates, saved_raw_maxima, cached_peaks, cutoff)
    """
    from bragg_spotiflow.matching import ranked_match
    from bragg_spotiflow.round2.lineage import reasons_from_stages, reference_stages

    candidates = candidates.sort_values("rank").reset_index(drop=True)
    np.testing.assert_array_equal(candidates["rank"], np.arange(len(candidates)))
    require(candidates.logit.is_monotonic_decreasing, "candidate ranks disagree with logits")
    above = candidates.logit.to_numpy(np.float64) >= cutoff
    ref_rc = refs[["row", "col"]].to_numpy(float)
    rc = candidates[["refined_row", "refined_col"]].to_numpy(float)
    match, distance = ranked_match(rc[above], ref_rc, 2)
    hit = np.zeros(len(refs), bool)
    hit[match[match >= 0]] = True
    stages = reference_stages(ref_rc, hit, rc, candidates[["anchor_row", "anchor_col"]].to_numpy(float), above,
                              raw[["row", "col"]].to_numpy(float), 2)
    reasons = reasons_from_stages(stages)
    pred = candidates.loc[above, ["rank", "refined_row", "refined_col", "logit"]].rename(columns={
        "rank": "prediction_id", "refined_row": "pred_row", "refined_col": "pred_col"})
    pred = pred.astype(dict.fromkeys(["pred_row", "pred_col", "logit"], float))
    pred["reference_id"] = pd.array(np.where(match < 0, None, match), dtype="Int64")
    pred["classification"] = np.where(match >= 0, "TP", "FP")
    pred["distance_px"] = distance
    pred["confidence_sigmoid"] = 1 / (1 + np.exp(-pred.logit.astype(float)))
    missed = pd.DataFrame({"classification": "FN", "reference_id": refs.ordinal[~hit], "miss_reason": reasons[~hit]})
    out = pd.concat([pred, missed], ignore_index=True).merge(refs.rename(columns={
        "ordinal": "reference_id", "row": "ref_row", "col": "ref_col"}), how="left", on="reference_id", validate="m:1")
    out["prediction_id"] = out.prediction_id.astype("Int64")
    for prefix in ("pred", "ref"):
        out[f"{prefix}_radius_px"] = np.hypot(out[f"{prefix}_row"] - 128, out[f"{prefix}_col"] - 128)
        out[f"{prefix}_q_inv_A"] = a7.DQ * out[f"{prefix}_radius_px"]
    return out


def radial_sums(spots: pd.DataFrame, intensity: np.ndarray, alpha: int) -> pd.DataFrame:
    """Accumulate full-frame decisions and detector pixels in half-open annuli, including corners.

    .. code-block:: python

        bands = radial_sums(spots, data_meas, 4)
    """
    from bragg_spotiflow.data import disk_radius_px
    from bragg_spotiflow.labels import geometric_mask

    radius = spots.ref_radius_px.fillna(spots.pred_radius_px)
    outside = RADIUS > disk_radius_px(alpha) + 1
    rows = []
    for lo, hi in zip([0, 32, 64, 96, 128], [32, 64, 96, 128, np.inf], strict=True):
        band = spots[(radius >= lo) & (radius < hi)]
        pixels = (RADIUS >= lo) & (RADIUS < hi)
        counts = band.classification.value_counts()
        rows.append({"r_min_px": lo, "TP": counts.get("TP", 0), "FP": counts.get("FP", 0), "FN": counts.get("FN", 0),
                     "eligible_px": np.count_nonzero(pixels & geometric_mask(alpha)),
                     "I_G": band.I_G.sum(), "missed_I_G": band.loc[band.classification == "FN", "I_G"].sum(),
                     "measured_intensity_ex_beam": intensity[pixels & outside].sum(dtype=np.float64)})
    sums = pd.DataFrame(rows)
    for kind in ("TP", "FP", "FN"):
        require(sums[kind].sum() == (spots.classification == kind).sum(), f"radial {kind} conservation")
    return sums


def radial_metrics(sums: pd.DataFrame) -> pd.DataFrame:
    """Normalize additive totals within each case or the pooled six. Undefined ratios stay null.

    .. code-block:: python

        radial_metrics(radial_sums(spots, data_meas, 1))
    """
    t = sums.copy()
    t["r_max_px_exclusive"] = [32, 64, 96, 128, np.inf]
    t["q_min_inv_A"], t["q_max_inv_A_exclusive"] = t.r_min_px * a7.DQ, t.r_max_px_exclusive * a7.DQ
    t["precision"] = t.TP / (t.TP + t.FP).replace(0, np.nan)
    t["recall"] = t.TP / (t.TP + t.FN).replace(0, np.nan)
    t["FP_per_1000_eligible_px"] = 1000 * t.FP / t.eligible_px.replace(0, np.nan)
    for col in ("FP", "FN", "I_G", "measured_intensity_ex_beam"):
        t[f"share_{col}"] = t[col] / (t[col].sum() or np.nan)
    t["missed_fraction_of_total_I_G"] = t.missed_I_G / (t.I_G.sum() or np.nan)
    t["within_band_fraction_I_G_missed"] = t.missed_I_G / t.I_G.replace(0, np.nan)
    t["TP_at_or_beyond_r_min"] = t.TP[::-1].cumsum()[::-1]
    t["I_G_at_or_beyond_r_min"] = t.I_G[::-1].cumsum()[::-1]
    return t


def score(s: Settings, archive: Path, frames: pd.DataFrame, rows: pd.DataFrame, records: list[dict],
          planes: list[dict], checks: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Reproduce cached inputs, overlay windows, references, candidate decisions and radial accounting.

    .. code-block:: python

        spots, radial, viewer = score(s, archive, frames, cases, crystals, planes, checks)
    """
    import base64

    import pyarrow.parquet as pq

    from bragg_spotiflow.data import disk_radius_px
    from bragg_spotiflow.labels import label_key
    from bragg_spotiflow.round2.figures import frame_view

    lock = json.loads(s.layout.lock_path.read_text())
    pred = s.layout.root / "evaluation/predictions" / f"{RUN}_test.parquet"
    raw = pred.with_name(f"{RUN}_test_raw.parquet")
    side = json.loads(pred.with_suffix(".json").read_text())
    cutoff = lock["cutoffs"][RUN]["f1"]["cutoff"]
    require(lock["matching"]["ranked_radius_px"] == 2 and cutoff == 0.0532100573182106
            and RUN in lock["test_checkpoints"], "checkpoint, radius or cutoff changed")
    pt = s.layout.fits / "E1-s0/epochs/e007.pt"
    require(sha256_file(pt) == side["checkpoint_sha256"] == lock["checkpoints"][RUN]["sha256"], "checkpoint digest")
    require(side["frame_ids_sha256"] == checks["frame_order_sha256"] and side["frames"] == len(frames),
            "test prediction sidecar order")
    require(sha256_file(pred) == side["sha256"], "test prediction file digest")
    require(json.loads(s.layout.split_record.read_text())["split_sha256"] == checks["split_sha256"], "split identity")
    checks.update(cutoff=cutoff, checkpoint_sha256=side["checkpoint_sha256"], prediction_sha256=side["sha256"])
    refs_paths = {}
    paths = {"experiment_yaml": Path(s.v2["_config_path"]),
             "round2_yaml": Path(os.environ.get("BRAGG_ROUND2_CONFIG") or DEFAULT_ROUND2),
             "split_record": s.layout.split_record, "prompt": s.layout.project / PROMPT,
             "manifest": s.layout.manifest_path,
             "lock": s.layout.lock_path, "test_cache_sidecar": s.layout.inputs / "test.json",
             "prediction_sidecar": pred.with_suffix(".json"), "raw_maxima": raw,
             "catalog": Path(s.v2["paths"]["data_root"]) / s.v2["data"]["catalog"],
             "overlay": s.layout.project / OVERLAY}
    checks["sha256"] = {name: sha256_file(p) for name, p in paths.items()}
    cache = inputs.open_inputs(s.layout, "test", frames)
    filters = [("frame", "in", rows.test_index.to_list())]
    columns = ["frame", "rank", "logit", "anchor_row", "anchor_col", "refined_row", "refined_col"]
    candidates = pq.read_table(pred, filters=filters, columns=columns, use_threads=False).to_pandas()
    maxima = pq.read_table(raw, filters=filters, columns=["frame", "row", "col"], use_threads=False).to_pandas()
    all_spots, sums, viewer = [], [], []
    for (_, r), crystal, arrays in zip(rows.iterrows(), records, planes, strict=True):
        case = r["case"]
        f, a = int(r.test_index), int(r.alpha_mrad)
        path = s.layout.labels / s.v2["a7"]["label_version"] / r.uuid / f"{r.sim_id}.parquet"
        meta = pq.read_schema(path).metadata
        digests = meta[b"pots_digests"].decode().split(",")
        require(digests[r.depth_index] == r.pots_digest and meta[b"label_key"].decode() ==
                label_key(r.rel_path, a, digests, s.v2["a7"]["label_version"]), f"{case}: label source mismatch")
        refs_paths[case] = sha256_file(path)
        refs = pd.read_parquet(path, filters=[("depth_index", "==", r.depth_index), ("kind", "==", "peak")],
                               columns=["ordinal", "row", "col", "z", "I_G"]).sort_values("ordinal", ignore_index=True)
        np.testing.assert_array_equal(refs.ordinal, np.arange(len(refs)))
        rank = refs.I_G.rank(method="first", ascending=False)
        refs["weak"] = (rank - .5) / len(refs) > s.v2["evaluation"]["weak_percentile"]
        spots = decisions(candidates[candidates.frame == f], maxima[maxima.frame == f], refs, cutoff)
        spots.insert(0, "case", case)
        spots.insert(1, "frame_id", r.frame_id)
        count = {k: int((spots.classification == k).sum()) for k in ("TP", "FP", "FN")}
        require(count == {k: r[k] for k in count} and len(refs) == r.A7 == count["TP"] + count["FN"]
                and spots.prediction_id.count() == count["TP"] + count["FP"], f"{case}: full-frame counts {count}")
        all_spots.append(spots)
        sums.append(radial_sums(spots, arrays["dataMeas"], a).assign(case=case))
        fixed = inputs.log_window(arrays["dataMeas"], s.v2["inputs"]["log_offset"], s.v2["inputs"]["log_ceiling"])
        require(s.v2["inputs"]["log_offset"] == 7.55e-5 and s.v2["inputs"]["log_ceiling"] == 2.02,
                "network window constants changed")
        np.testing.assert_array_equal(fixed, cache[f])
        view = frame_view(s, r, fixed, refs)
        require(view.box[2] == 72, "prior crop size")
        tp = spots[spots.classification == "TP"].iloc[0]
        pr, pc = round(tp.pred_row), round(tp.pred_col)
        evidence = {"prediction_id": int(tp.prediction_id), "reference_id": int(tp.reference_id),
                    "pred_rc": [float(tp.pred_row), float(tp.pred_col)], "ref_rc": [tp.ref_row, tp.ref_col],
                    "pixel_rc": [pr, pc], "linear": float(arrays["dataMeas"][pr, pc]), "fixed": float(cache[f, pr, pc]),
                    "adaptive": float(np.clip((fixed[pr, pc] - view.meas_limits[0]) / np.ptp(view.meas_limits), 0, 1)),
                    "pots_raw": float(arrays["dataPots"][pr, pc]), "pots_display": float(np.clip(
                        (view.pots[pr, pc] - view.pots_limits[0]) / np.ptp(view.pots_limits), 0, 1))}
        checks["cases"][case].update(counts=count, A7=len(refs), selected=count["TP"] + count["FP"],
                                     cached_window_bitwise=True, known_spot_pixel=evidence, crop=list(view.box),
                                     fixed_digest=_plane_digest(fixed))
        # Store the same ledger order in the NPZ; NaN represents an endpoint absent for FP or FN.
        pred_rc = spots[["pred_row", "pred_col"]].to_numpy(float)
        ref_rc = spots[["ref_row", "ref_col"]].to_numpy(float)
        np.savez_compressed(archive / crystal["npz"], **arrays, metadata=json.dumps(crystal), fixed=fixed,
                            pred_rc=pred_rc, ref_rc=ref_rc, classification=spots.classification.to_numpy(dtype="U2"),
                            prediction_rank=spots.prediction_id.to_numpy(dtype=float, na_value=np.nan),
                            reference_ordinal=spots.reference_id.to_numpy(dtype=float, na_value=np.nan),
                            rejected_rc=view.rejected)
        payload = {k: base64.b64encode(v.astype("<f4", copy=False).tobytes()).decode() for k, v in
                   (("linear", arrays["dataMeas"]), ("fixed", fixed), ("pots", arrays["dataPots"]))}
        fields = ["classification", "pred_row", "pred_col", "ref_row", "ref_col", "I_G"]
        band_metrics = radial_metrics(sums[-1])
        outer = band_metrics[band_metrics.r_min_px >= 96].sum(numeric_only=True)
        outer96 = {k: int(outer[k]) for k in ("TP", "FP", "FN")}
        outer96.update(strength=float(outer.share_I_G), intensity=float(outer.share_measured_intensity_ex_beam))
        points = json.loads(spots[fields].to_json(orient="values", double_precision=15))
        viewer.append(dict(outer96=outer96, crystal=crystal, **payload, counts=count, spots=points,
            rejected=view.rejected.tolist(), crop=list(view.box),
            adaptive_limits=list(view.meas_limits), pots_limits=list(view.pots_limits), beam=disk_radius_px(a) + 1,
            maximum=float(arrays["dataMeas"].max()), known=evidence))
    checks["sha256"]["labels_by_case"] = refs_paths
    together = pd.concat(sums)
    pooled = together.drop(columns="case").groupby("r_min_px", as_index=False).sum().assign(case="all")
    radial = pd.concat([radial_metrics(g) for _, g in pd.concat([together, pooled]).groupby("case", sort=False)])
    return pd.concat(all_spots, ignore_index=True), radial, viewer


def readback(s: Settings, archive: Path, records: list[dict], spots: pd.DataFrame, checks: dict) -> None:
    """Reopen every saved file and verify native values, paired coordinates and source identities.

    .. code-block:: python

        readback(settings, archive, crystals, saved_spots, checks)
    """
    root = Path(s.v2["paths"]["data_root"])
    for r in records:
        case = r["case"]
        require(sha256_file(archive / r["archived_xyz"]) == sha256_file(root / r["structure"]) == r["xyz_sha256"],
                f"{case}: archived source structure digest")
        atoms, _ = read_xyz(archive / r["archived_xyz"])
        require(Counter(element_symbols[int(z) - 1] for z in atoms[:, 0]) == r["xyz_counts"],
                f"{case}: archived XYZ counts differ from crystal table")
        with np.load(archive / r["npz"], allow_pickle=False) as z, h5py.File(root / r["stack"], "r") as h:
            require(json.loads(z["metadata"].item()) == r, f"{case}: NPZ crystal metadata")
            t = r["depth_index"]
            for k in ("dataMeas", "dataPots", "dataProbe", "qx", "qy"):
                if k not in h:
                    continue
                original = h[k][:, :, t] if k in ("dataPots", "dataMeas") else h[k][()]
                np.testing.assert_array_equal(z[k], original, strict=True)
            np.testing.assert_array_equal(tifffile.imread(archive / r["tiff"]), z["dataMeas"], strict=True)
            frame = spots[spots.case == case]
            np.testing.assert_array_equal(z["classification"], frame.classification)
            for prefix in ("pred", "ref"):
                np.testing.assert_allclose(z[f"{prefix}_rc"], frame[[f"{prefix}_row", f"{prefix}_col"]],
                                           rtol=0, atol=1e-12)
            paired = frame[frame.classification == "TP"]
            distance = np.hypot(paired.pred_row - paired.ref_row, paired.pred_col - paired.ref_col)
            np.testing.assert_allclose(distance, paired.distance_px, rtol=0, atol=1e-12)
            require(paired.distance_px.max() <= 2 and not frame.reference_id.dropna().duplicated().any()
                    and not frame.prediction_id.dropna().duplicated().any(), f"{case}: readback assignment")
            checks["cases"][case]["readback"] = "NPZ and TIFF equal source. Metadata, endpoints and distances pass."
    require(records[0]["catalog_counts"] == records[4]["catalog_counts"] and
            records[0]["xyz_sha256"] == records[4]["xyz_sha256"] and records[0]["parent_cell"] ==
            records[4]["parent_cell"] and records[0]["sim_id"] != records[4]["sim_id"], "shared specimen cross-check")


def readme(records: list[dict], radial: pd.DataFrame, checks: dict, command: str) -> str:
    """Write the audit handoff using the actual numerical totals and observed verification status.

    .. code-block:: python

        text = readme(crystals, radial, checks, command)
    """
    lines = ["# E1 six-frame CBED and crystal audit", "",
             ("| Case | Material | Source formula | Crystal system | Parent H–M (No.) | Legacy periodic H–M (No.) "
             "| Parent composition, at.% | mrad / Å | TP / FP / FN |"),
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        p = r["parent_cell"]
        written = f"{p['written_periodic_sg_symbol']} ({p['written_periodic_sg_number']})" if p else "unavailable"
        composition = ", ".join(f"{e} {v:.2f}" for e, v in r["atomic_percent"].items())
        counts = " / ".join(str(n) for n in checks["cases"][r["case"]]["counts"].values())
        lines.append(f"| {r['case']} | {r['material_id']} | {r['source_formula']} | {r['crystal_system']} | "
                     f"{r['sg_symbol']} ({r['sg_number']}) | {written} | {composition} | "
                     f"{r['semiangle_mrad']} / {r['thickness_A']} | {counts} |")
    g = radial[radial.case == "all"]
    outer = g[g.r_min_px >= 96].sum(numeric_only=True)
    family_count = len({r["family"] for r in records})
    lines.extend(["", "## Crystal and acquisition evidence", "",
                  ("The original master_simulation.pkl supplies each material ID, formula, parent system, number, "
                  "Hermann–Mauguin symbol, acquisition recipe and parent atomic numbers. Counts from atomic_numbers "
                  "agree with full_formula. Parent percentages are 100 × element count / all parent atoms. "
                  "crystals.json and crystals.csv list the reduced ratios, full finite-XYZ counts, percentages, "
                  "both UUIDs, family, stack, catalog row, zero-based depth, thickness, energy and q spacing."),
                  "", ("The local generation shards store periodic parent unit cells. For each UUID the parent sites "
                  "and atomic numbers were checked against the catalog. spglib used 0.01 Å and 5° tolerances. "
                  "parent_cell gives the original lattice matrix and the standardized conventional cell lengths (Å) "
                  "and angles (degrees). The full-site parent CIFs preserve the input setting. Each was reopened and "
                  "its symmetry and composition were recalculated. The original Prismatic XYZ files are also included "
                  "in the ZIP. structures/ paths resolve from the unpacked archive."),
                  "", ("The legacy builder transposed the parent lattice. A prior UUID-based fit to the "
                  "supercell positions selected this convention. Its measured fit fraction and evidence path are in "
                  "parent_cell. We independently recalculated the two periodic symmetries. Cases 01 and 05 give P-1 "
                  "(2) and case 06 gives P2_1/m (11) in the legacy geometry. The other three agree with their parents. "
                  "These assignments describe periodic models. The XYZ files are finite crops with occupancies and "
                  "thermal amplitude recorded separately. The finite composition can differ from the bulk even when "
                  "every site has occupancy one."),
                  "", "## Missing fields and limits", "",
                  ("The six catalog rows record “unrotated” with empty orientation fields. A zone axis and "
                  "structure prototype are absent from the simulation catalog. The lattice scan and source matrix "
                  "place the legacy beam line along [001] (unsigned, in the legacy basis) in these five specimens. "
                  "For the distorted cases this is a statement about the simulated geometry. "
                  "The HDF5s supply native scalar values without absolute intensity "
                  "unit attributes. dataProbe is a per-stack 256 × 256 plane with no depth index. Row indexes qx, "
                  "column indexes qy, and row increases downward in the viewer. All probes and reciprocal axes "
                  "are included. CIFs describe the parent. No images, labels or predictions were regenerated."),
                  "", (f"Cases 01 and 05 share specimen {records[0]['uuid']}. Their simulations are "
                  f"{records[0]['sim_id']} and {records[4]['sim_id']}. Both thickness and semiangle change. Across "
                  f"these six deliberately selected examples there are {family_count} leakage families and five "
                  "specimens. The pooled numbers describe the six frames, with no population uncertainty estimate."),
                  "", "## Distant errors", "",
                  (f"At r ≥ 96 px (|q| ≥ 1.92 Å⁻¹), {int(outer.FP)} of {int(g.FP.sum())} false positives "
                  f"({outer.share_FP:.1%}) and {int(outer.FN)} of {int(g.FN.sum())} misses ({outer.share_FN:.1%}) "
                  f"occur outside the radius. This region contains {outer.share_I_G:.1%} of A7 strength and "
                  f"{outer.share_measured_intensity_ex_beam:.1%} of off-beam CBED intensity. An aperture there would "
                  f"also exclude {int(outer.TP)} of {int(g.TP.sum())} true positives. High-angle positions "
                  "can constrain lattice measurements. The six frames do not establish a universal cutoff or assign "
                  "a physical origin to an A7 disagreement."), "",
                  ("Radial bands use [lo, hi) and include corners. Assignments use saved ranks and reference ordinals, "
                  "with inclusive 2 px matching over the entire detector before binning. TP and FN use the reference "
                  "position and FP the refined prediction. FP density uses geometric_mask (beam and border cuts). "
                  "Measured intensity uses detector pixels at r > disk_radius_px(alpha) + 1, including "
                  "border pixels. "
                  "Strength shares use all A7 I_G. Each missed_fraction_of_total_I_G uses the whole-frame or pooled "
                  "strength denominator. Empty denominators give blank entries. Tail columns count r ≥ lo. "
                  "The combined row group pools numerators and denominators across frames."), "",
                  "## Files and reproduction", "",
                  (f"Open [{HTML}]({HTML}) locally. spots.csv has one row per TP, FP or FN, with zero-based candidate "
                  "rank and reference ordinal, raw logit, its sigmoid, I_G, z, weak flag and decode-stage miss reason "
                  "where applicable. Empty endpoints are null. The NPZ files use the same ledger order and preserve "
                  "both endpoints. Rejected overlays use candidates with 4 ≤ z < 7 and never enter the ledger."),
                  "", (f"Run from the project root at {checks['source_revision']}. The script loads both YAMLs and "
                  "honors their configured data and run roots. The spotiflow interpreter uses the installed adjacent "
                  "abTEM crystallography libraries for the legacy parent pickles. scripts/ and tests/ in the ZIP "
                  "contain the audit sources. checks.json records their hashes, inputs, run environment, "
                  "case measurements, known spots and pixels, and browser results. SHA256SUMS covers the bundle."),
                  "", "```bash", command, "```", "", f"Offline browser verification: {checks['browser']}.",
                  "", "The trial radius, exposure, marker switches and crop affect display and diagnostics only.", ""])
    lines.extend(["## Per-frame source and cell details", "",
                  "| Case | Full frame ID | Family | Catalog row | Depth | HDF5 path from data root |",
                  "|---|---|---|---:|---:|---|"])
    for r in records:
        lines.append(f"| {r['case']} | {r['frame_id']} | {r['family']} | {r['catalog_row']} | "
                     f"{r['depth_index']} | {r['stack']} |")
    lines.extend(["", ("| Case | Conventional a, b, c (Å) | α, β, γ (°) | Centering | Reduced ratio "
                  "| Occupied simulation atoms, by element | Original XYZ from data root |"),
                  "|---|---|---|---|---|---|---|"])
    for r in records:
        cell = r["parent_cell"] or {}
        abc = ", ".join(f"{n:.5f}" for n in cell.get("lengths_A", [])) or "unavailable"
        angles = ", ".join(f"{n:.4f}" for n in cell.get("angles_deg", [])) or "unavailable"
        atoms = ", ".join(f"{e} {r['xyz_counts'][e]}" for e in r["ratio"])
        lines.append(f"| {r['case']} | {abc} | {angles} | {r['centering']} | {r['reduced_formula']} | "
                     f"{atoms} | {r['structure']} |")
    lines.extend(["", ("The full-frame ID consists of specimen UUID / simulation ID / depth tag. All frames used "
                  "300 kV, 0.02 Å⁻¹ per pixel and the unrotated recipe. Divide thickness in Å by ten for nm. "
                  "The XYZ site counts include the finite crop; for example, the SO5 parent has 16.67 at.% S and "
                  "its simulation box has 17.24 at.% S."), ""])
    if checks.get("parent_issue"):
        lines.extend([f"Parent structure verification incomplete: {checks['parent_issue']}", ""])
    return "\n".join(lines)


def bundle(archive: Path, portable: Path, sources: list[Path], records: list[dict], project: Path) -> Path:
    """Build a bounded archive, then reopen and verify every member including native TIFF and NPZ payloads.

    .. code-block:: python

        zip_path = bundle(archive, portable, sources, crystals, project)
    """
    members = []
    for name in ("README.md", "crystals.csv", "crystals.json", "spots.csv", "radial_metrics.csv", "checks.json", HTML):
        shutil.copyfile(portable / name, archive / name)
        members.append(name)
    for path in sources:
        rel = path.relative_to(project)
        (archive / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, archive / rel)
        members.append(str(rel))
    for r in records:
        members.extend([r["tiff"], r["npz"], r["archived_xyz"]])
        if r["parent_cell"]:
            members.append(r["parent_cell"]["archived_cif"])
    hashes = {k: sha256_file(archive / k) for k in sorted(set(members))}
    (archive / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))
    zip_path = archive.parent / "E1_six_frame_review.zip"
    temp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name in [*hashes, "SHA256SUMS"]:
            z.write(archive / name, name)
    import hashlib

    with zipfile.ZipFile(temp) as z:
        require(z.testzip() is None and set(z.namelist()) == {*hashes, "SHA256SUMS"}, "ZIP membership or CRC failure")
        for name, expected in hashes.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == expected, f"ZIP payload differs: {name}")
        for r in records:
            with np.load(io.BytesIO(z.read(r["npz"])), allow_pickle=False) as n:
                tiff = tifffile.imread(io.BytesIO(z.read(r["tiff"])))
                np.testing.assert_array_equal(tiff, n["dataMeas"], strict=True)
    temp.replace(zip_path)
    return zip_path


def main() -> None:
    """Export and verify the requested six cases without changing scientific source files.

    .. code-block:: bash

        python scripts/export_e1_six_frame_review.py
    """
    from importlib.metadata import version

    from e1_review_parents import recover_parents

    s = load_settings()
    project, archive = s.layout.project, s.layout.root / NAME
    portable = project / "reports" / s.layout.root.name / NAME
    frames, rows, records, planes, checks = primary(s, archive, portable)
    try:
        recover_parents(s, records, archive)
    except (OSError, ImportError, ValueError) as exc:
        checks["parent_issue"] = f"{type(exc).__name__}: {exc}"
    save_crystals(portable, records)
    script = Path(__file__).resolve()
    command = f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 {sys.executable} scripts/{script.name}"
    sources = [script, script.with_name("e1_review_parents.py"), script.with_name("e1_review_viewer.html"),
               script.with_name("e1_review_browser.py"), project / "tests/e1_review_controls.js",
               project / "tests/test_e1_six_frame_review.py"]
    checks.update(source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip(),
                  audit_sources={str(p.relative_to(project)): sha256_file(p) for p in sources},
                  source_state="audit scripts, template and tests added locally to the source revision",
                  python=platform.python_version(), host=platform.node(), environment=s.v2["environment"]["name"],
                  versions={k: version(k) for k in ("numpy", "scipy", "pandas", "pyarrow", "py4DSTEM", "tifffile")},
                  model_seed=0, epoch=7, policy="validation F1", reproduction_command=command)
    try:
        spots, radial, viewer = score(s, archive, frames, rows, records, planes, checks)
        spots.to_csv(portable / "spots.csv", index=False)
        radial.to_csv(portable / "radial_metrics.csv", index=False)
        readback(s, archive, json.loads((portable / "crystals.json").read_text()),
                 pd.read_csv(portable / "spots.csv", dtype={"case": str}), checks)
        page = sources[2].read_text().replace("__DATA__", json.dumps(viewer, separators=(",", ":"), allow_nan=False))
        html = portable / HTML
        html.write_text(page)
        if shutil.which("Xvfb") and Path("/usr/lib64/libwebkit2gtk-4.0.so.37").is_file():
            run = subprocess.run([sys.executable, sources[3], html, sources[4]], capture_output=True, text=True,
                                 timeout=65, check=False)
            checks["browser"] = ("PASS · local WebKitGTK: six frames, four pixel values and TP marker positions per "
                                 "frame, FP/FN/rejected toggles, contrast/reset, full/weak/corner crops, cursor, "
                                 "radial counts and shares" if run.returncode == 0 and "PASS-six-frames" in run.stdout
                                 else f"FAILED: {run.stderr[-600:]} {run.stdout[-200:]}")
        else:
            checks["browser"] = "unrun: local WebKitGTK/Xvfb unavailable"
        write_json(portable / "checks.json", checks)
        (portable / "README.md").write_text(readme(records, radial, checks, command))
        path = bundle(archive, portable, sources, records, project)
        print(f"{html}\n{path}\nZIP verified {sha256_file(path)}\n{checks['browser']}")
        require(not checks["browser"].startswith("FAILED") and "parent_issue" not in checks,
                "review has incomplete checks; see checks.json")
    except Exception as exc:
        checks["errors"]["downstream"] = f"{type(exc).__name__}: {exc}"
        write_json(portable / "checks.json", checks)
        raise


if __name__ == "__main__":
    main()
