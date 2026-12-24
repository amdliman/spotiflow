"""Portable numerical package for the later visual review: plain CSV and JSON, relative paths, no rendering.

The package is assembled in scratch, verified on a clean temporary copy by a separate process that may not open
scratch, data or report files (:mod:`bragg_spotiflow.a8.verify`), and only then placed in ``reports/``.
``COMPLETE.json`` is written after that verification; without it the package is not valid.

.. code-block:: python

    export_package(s, workers=32)
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow.a8.archived import archived_case, radial_transitions, read_spots, rescore, transition_counts
from bragg_spotiflow.a8.cases import development_cases, historical_cases
from bragg_spotiflow.a8.checks import Checks, all_checks
from bragg_spotiflow.a8.cohort import a7_fates, frame_counts, read_specimen, specimen_paths, triplet_planes
from bragg_spotiflow.a8.examples import example_sites
from bragg_spotiflow.a8.package_text import COLUMNS, README, UNITS
from bragg_spotiflow.a8.rule import (
    ANGLES,
    LABELS,
    PEAK,
    REASONS,
    eligible_sites,
    frame_masks,
    interior_path,
    label_mean,
    mean_plane,
    score_at,
    smooth,
    study_geometry,
)
from bragg_spotiflow.a8.scoring import band_index
from bragg_spotiflow.a8.settings import Settings, implementation, process_pool, utc
from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.labels import geometric_mask

SCHEMA = "sf-bragg-a8-visual-review/1.0"
BAND_SERIES = ("a7", "a7_retained", "peaks", "added", "unresolved")


# ---------------------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------------------


def write_plane(path: Path, plane: np.ndarray) -> None:
    """One 256 x 256 plane as CSV without header; float32 values use the shortest text that restores them exactly.

    .. code-block:: python

        write_plane(folder / "mean.csv", mean)
    """
    path.write_text("\n".join(",".join(row) for row in plane.astype(str)) + "\n")


def write_table(path: Path, table: pd.DataFrame) -> None:
    """Tidy CSV with header, empty cells for missing values and exactly restorable floats.

    .. code-block:: python

        write_table(folder / "a8_sites.csv", sites)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")


def site_names(sites: pd.DataFrame) -> pd.Series:
    """Stable site ID within a triplet: the nearest pixel, ``r<row>c<col>``.

    .. code-block:: python

        site_names(sites).iloc[0]   # 'r096c160'
    """
    return pd.Series([f"r{r:03d}c{c:03d}" for r, c in zip(sites["pixel_row"], sites["pixel_col"], strict=True)],
                     index=sites.index, dtype=object)


# ---------------------------------------------------------------------------------------------------------------------
# One case
# ---------------------------------------------------------------------------------------------------------------------


def pair_tables(sites: pd.DataFrame, blur: np.ndarray, within: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every tested close pair and its ordered pixel path, enough to rebuild each dip by hand.

    A pair is tested when the site has ``z >= 5`` and its nearest brighter qualifying neighbor lies within ``within``.

    .. code-block:: python

        pairs, profiles = pair_tables(sites, smooth(mean), 5.0)
    """
    tested = sites[np.isin(sites["reason"], (2, 4)) & (sites["separation_px"] <= within)]
    pairs, steps = [], []
    for row in tested.itertuples():
        other = sites.loc[row.neighbor]
        start, end = (row.pixel_row, row.pixel_col), (int(other["pixel_row"]), int(other["pixel_col"]))
        rows, cols = interior_path(start, end)
        path = [(*start, "start"), *((r, c, "interior") for r, c in zip(rows, cols, strict=True)), (*end, "end")]
        lowest = int(np.argmin(blur[rows, cols])) if len(rows) else None
        pairs.append({"site_id": row.site_id, "neighbor_id": other["site_id"], "separation_px": row.separation_px,
                      "start_pixel_row": start[0], "start_pixel_col": start[1], "end_pixel_row": end[0],
                      "end_pixel_col": end[1], "start_height": float(blur[start]), "end_height": float(blur[end]),
                      "interior_pixels": len(rows),
                      "interior_min": None if lowest is None else float(blur[rows[lowest], cols[lowest]]),
                      "interior_min_row": None if lowest is None else int(rows[lowest]),
                      "interior_min_col": None if lowest is None else int(cols[lowest]),
                      "ring_spread": row.ring_spread, "dip": row.dip, "passes": row.label == PEAK})
        steps += [{"site_id": row.site_id, "step": k, "pixel_row": int(r), "pixel_col": int(c),
                   "height": float(blur[r, c]), "role": role} for k, (r, c, role) in enumerate(path)]
    pair_columns = ["site_id", "neighbor_id", "separation_px", "start_pixel_row", "start_pixel_col", "end_pixel_row",
                    "end_pixel_col", "start_height", "end_height", "interior_pixels", "interior_min",
                    "interior_min_row", "interior_min_col", "ring_spread", "dip", "passes"]
    out = pd.DataFrame(pairs, columns=pair_columns)
    out[["interior_min_row", "interior_min_col"]] = out[["interior_min_row", "interior_min_col"]].astype("Int64")
    return out, pd.DataFrame(steps, columns=["site_id", "step", "pixel_row", "pixel_col", "height", "role"])


def stored_labels_agree(s: Settings, case: Mapping[str, Any], sites: pd.DataFrame, masks: Mapping[int, np.ndarray]
                        ) -> bool:
    """Whether a development case recomputed for export equals the frozen cohort labels.

    .. code-block:: python

        stored_labels_agree(s, case, sites, masks)
    """
    sites_path, ignore_path, _ = specimen_paths(s.root, case["uuid"])
    stored = pd.read_parquet(sites_path)
    stored = stored[stored["depth_index"] == case["depth_index"]]
    fresh = sites[sites["label"] > 0]
    packed = np.load(ignore_path)[int(case["depth_index"])]
    return (all(np.array_equal(stored[c].to_numpy(), fresh[c].to_numpy(), equal_nan=True)
                for c in ("row", "col", "z", "I_G", "separation_px", "dip", "label", "reason"))
            and all(np.array_equal(packed[k], np.packbits(masks[a], axis=1)) for k, a in enumerate(ANGLES)))


def export_case(args: tuple[Settings, dict[str, Any], Path]) -> dict[str, Any]:
    """Write one ``cases/<id>/`` folder and return its rows for the summary tables.

    Test planes are read here for the first time, one depth of three stacks, through the access guard.

    .. code-block:: python

        result = export_case((s, case, staging))
    """
    s, case, package = args
    rule, edges, outer = s.a8["rule"], s.a8["radial_edges_px"], s.a8["outer_px"]
    folder = package / "cases" / case["case_id"]
    folder.mkdir(parents=True)
    alpha = int(case["alpha_mrad"])
    stacks, problems = read_specimen(s, pd.DataFrame([case]), whole=False)
    if problems:
        raise ValueError(f"case {case['case_id']}: {'; '.join(problems)}")
    planes = triplet_planes(stacks, 0, case)
    mean = mean_plane(planes)
    blur = smooth(mean)
    sites = label_mean(mean, rule)
    sites.insert(0, "site_id", site_names(sites))
    for a, plane in zip(ANGLES, planes, strict=True):
        write_plane(folder / f"dataPots_{a}mrad.csv", plane)
        sites[f"z_{a}mrad"] = score_at(plane, sites["row"], sites["col"])
        sites[f"eligible_{a}mrad"] = eligible_sites(sites["row"], sites["col"], a)
    write_plane(folder / "mean.csv", mean)
    write_plane(folder / "mean_smoothed.csv", blur)
    write_table(folder / "axes.csv", pd.DataFrame({"index": np.arange(a7.SHAPE[0]), "q_row_inv_A": stacks[0]["qx"],
                                                   "q_col_inv_A": stacks[0]["qy"]}))
    a7_parts, masks, label_rows, geometry_rows = [], {}, [], []
    for a, plane, stack in zip(ANGLES, planes, stacks, strict=True):
        strict, study = frame_masks(sites, a, rule["ignore_radius_px"])
        masks[a] = strict
        write_plane(folder / f"eligible_{a}mrad.csv", geometric_mask(a).astype(np.uint8))
        write_plane(folder / f"ignore_{a}mrad.csv", strict.astype(np.uint8))
        old = a7.detect_a7(plane, qx=stack["qx"], qy=stack["qy"], alpha_mrad=float(a), energy_kV=a7.ENERGY_KV).peaks
        points = old[["row", "col"]].to_numpy()
        fates = a7_fates(sites, points, a, s.a8["association_px"])
        radius = np.hypot(points[:, 0] - a7.CENTER[0], points[:, 1] - a7.CENTER[1])
        partner = fates["partner"].to_numpy()
        # Text also when there are no centers: an empty list would become a numeric column.
        names = pd.Series([f"a7_{a}mrad_{k:04d}" for k in range(len(old))], dtype=object)
        a7_parts.append(pd.DataFrame({
            "a7_id": names, "alpha_mrad": a, "ordinal": np.arange(len(old)), "row": old["row"], "col": old["col"],
            "radius_px": radius, "q_inv_A": radius * a7.DQ, "radial_band": band_index(radius, edges), "z": old["z"],
            "I_G": old["I_G"], "fate": fates["fate"],
            "a8_site_id": sites["site_id"].reindex(partner).reset_index(drop=True).where(partner >= 0),
            "displacement_px": fates["displacement_px"], "ambiguous": fates["ambiguous"]}))
        reverse = pd.Series(names.to_numpy(), index=partner, dtype=object)
        sites[f"a7_id_{a}mrad"] = reverse[reverse.index >= 0].reindex(sites.index)
        counts = frame_counts(s, sites, points, a)
        geometry_rows.append({"case_id": case["case_id"], "alpha_mrad": a, "selected": a == alpha,
                              "a7": counts["a7"], "peaks": counts["peaks"], "unresolved": counts["unresolved"],
                              **{k: counts[k] for k in ("unresolved_score", "unresolved_shoulder", "close_peaks",
                                                        "added", "added_outer", "near_threshold",
                                                        "ambiguous_associations")},
                              **{k: v for k, v in counts.items() if k.startswith("a7_") and "band" not in k},
                              "eligible_px": int(geometric_mask(a).sum()), "ignored_px": int(strict.sum()),
                              "ignored_px_study_geometry": int(study.sum())})
        label_rows += band_rows({"case_id": case["case_id"], "alpha_mrad": a, "selected": a == alpha}, counts, edges,
                                outer)
    a7_sites = pd.concat(a7_parts, ignore_index=True)
    table = sites.rename(columns={"height": "smoothed_height"}).assign(
        order=np.arange(len(sites)), q_inv_A=sites["radius_px"] * a7.DQ,
        radial_band=band_index(sites["radius_px"], edges), label=sites["label"].map(LABELS),
        reason=sites["reason"].map(REASONS), separation_px=sites["separation_px"].replace(np.inf, np.nan),
        neighbor_id=sites["site_id"].reindex(sites["neighbor"]).reset_index(drop=True).where(sites["neighbor"] >= 0))
    table = table[["site_id", "order", "row", "col", "pixel_row", "pixel_col", "radius_px", "q_inv_A", "radial_band",
                   "z", *(f"z_{a}mrad" for a in ANGLES), "ring_median", "ring_spread", "smoothed_height", "I_G",
                   "label", "reason", "neighbor_id", "separation_px", "dip", *(f"eligible_{a}mrad" for a in ANGLES),
                   *(f"a7_id_{a}mrad" for a in ANGLES)]]
    background = table["label"] == "background"
    write_table(folder / "a8_sites.csv", table[~background])
    rejected, size = table[background], s.a8["checks"]["background_rows_per_file"]
    for k, start in enumerate(range(0, max(len(rejected), 1), size)):
        write_table(folder / f"a8_background_{k}.csv", rejected.iloc[start:start + size])
    write_table(folder / "a7_sites.csv", a7_sites)
    pairs, profiles = pair_tables(sites, blur, rule["prominence_within_px"])
    write_table(folder / "close_pairs.csv", pairs)
    write_table(folder / "profiles.csv", profiles)
    write_table(folder / "example_sites.csv", example_sites(s, table, a7_sites, alpha))
    result: dict[str, Any] = {"case_id": case["case_id"], "angles": geometry_rows, "labels": label_rows,
                              "mean_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
                              "agrees_with_cohort": None, "transitions": None, "radial": []}
    if case["selection"] == "historical_test":
        pred, refs = archived_case(read_spots(s.review_dir / "spots.csv"), case["case_id"])
        mine = a7_sites[a7_sites["alpha_mrad"] == alpha]
        result["archived_a7_identical"] = all(np.array_equal(mine[a].to_numpy(), refs[b].to_numpy()) for a, b in (
            ("row", "ref_row"), ("col", "ref_col"), ("z", "z"), ("I_G", "I_G")))
        predictions, missed = rescore(pred, refs, sites, alpha, s.a8["scoring"], edges)
        write_table(folder / "e1_predictions.csv", predictions)
        write_table(folder / "e1_unmatched_references.csv", missed)
        result["transitions"] = {"case_id": case["case_id"]} | transition_counts(predictions, missed)
        result["radial"] = [{"case_id": case["case_id"]} | r for r in radial_transitions(predictions, edges, outer)]
    else:
        result["agrees_with_cohort"] = stored_labels_agree(s, case, sites, masks)
    return result


def band_rows(head: Mapping[str, Any], counts: Mapping[str, Any], edges: Sequence[float], outer: float
              ) -> list[dict[str, Any]]:
    """Label counts per radial band with the outer subtotal and the total, from ``<series>_band<k>`` counts.

    .. code-block:: python

        band_rows({"split": "train"}, totals, [0, 32, 64, 96, 128], 96)[0]["region"]   # 'band_0'
    """
    groups = [(f"band_{k}", [k], low, high) for k, (low, high) in enumerate(zip(edges, [*edges[1:], None],
                                                                              strict=True))]
    first_outer = list(edges).index(outer)
    groups += [("outer_subtotal", list(range(first_outer, len(edges))), outer, None),
               ("all", list(range(len(edges))), 0, None)]
    return [{**head, "region": name, "r_min_px": low, "r_max_px_exclusive": high, "q_min_inv_A": low * a7.DQ,
             "q_max_inv_A_exclusive": None if high is None else high * a7.DQ,
             **{series: int(sum(counts[f"{series}_band{k}"] for k in bands)) for series in BAND_SERIES}}
            for name, bands, low, high in groups]


# ---------------------------------------------------------------------------------------------------------------------
# Cohort summaries
# ---------------------------------------------------------------------------------------------------------------------


def cohort_tables(s: Settings, frames: pd.DataFrame, package: Path) -> None:
    """Per-file rows (in parts), totals per split and angle, per thickness, and per radial band.

    .. code-block:: python

        cohort_tables(s, frames, staging)
    """
    out = package / "summaries"
    counted = [c for c in frames.columns if c not in ("uuid", "split", "depth_index", "thickness_A", "alpha_mrad",
                                                      "frame_id", "family_id", "a7_from_cache")]
    listed = frames[["split", "frame_id", "thickness_A", "alpha_mrad", *counted]]
    size = s.a8["checks"]["cohort_rows_per_file"]
    for k, start in enumerate(range(0, len(listed), size)):
        write_table(out / "cohort_frames" / f"part_{k:03d}.csv", listed.iloc[start:start + size])

    def totals(by: list[str]) -> pd.DataFrame:
        g = frames.groupby(by, sort=True)
        table = pd.concat([g.size().rename("frames"), g["uuid"].nunique().rename("specimens"), g[counted].sum()],
                          axis=1).reset_index()
        for column in ("ignored_px", "ignored_px_study_geometry", "a7_ignored_px"):
            table[f"{column}_fraction"] = table[column] / table["eligible_px"]
        return table

    write_table(out / "cohort_totals.csv", totals(["split", "alpha_mrad"]))
    write_table(out / "cohort_by_thickness.csv", totals(["split", "alpha_mrad", "thickness_A"]))
    edges, radial = s.a8["radial_edges_px"], []
    rows, cols = np.indices(a7.SHAPE)
    band = band_index(np.hypot(rows - a7.CENTER[0], cols - a7.CENTER[1]), edges)
    for (split, alpha), g in frames.groupby(["split", "alpha_mrad"], sort=True):
        per_band = np.bincount(band[geometric_mask(alpha)], minlength=len(edges))
        for row in band_rows({"split": split, "alpha_mrad": alpha, "frames": len(g)}, g[counted].sum(), edges,
                             s.a8["outer_px"]):
            name = row["region"]
            pixels = (per_band.sum() if name == "all" else per_band[list(edges).index(s.a8["outer_px"]):].sum()
                      if name == "outer_subtotal" else per_band[int(name[-1])])
            radial.append(row | {"eligible_px_per_frame": int(pixels)})
    write_table(out / "cohort_radial.csv", pd.DataFrame(radial))
    write_table(out / "geometry_difference.csv", pd.DataFrame([{
        "alpha_mrad": a, "beam_radius_px": a7.direct_beam_radius_px(float(a)),
        "eligible_px": int(geometric_mask(a).sum()), "eligible_px_study_geometry": int(study_geometry(a).sum()),
        "frames": len(g), "frames_with_different_ignore_mask": int((g["ignored_px"]
                                                                    != g["ignored_px_study_geometry"]).sum()),
        "ignored_px": int(g["ignored_px"].sum()), "ignored_px_study_geometry": int(g["ignored_px_study_geometry"].sum())
    } for a, g in frames.groupby("alpha_mrad", sort=True)]))


def test_results(root: Path) -> pd.DataFrame:
    """Outcome of every automated test of this run from the JUnit file (empty when it is missing).

    .. code-block:: python

        test_results(s.root).status.value_counts()
    """
    path, rows = root / "tests" / "junit.xml", []
    for case in ET.parse(path).iter("testcase") if path.is_file() else ():
        children = {child.tag for child in case}
        status = "fail" if children & {"failure", "error"} else "unavailable" if "skipped" in children else "pass"
        rows.append({"test": f"{case.get('classname')}::{case.get('name')}", "status": status,
                     "seconds": float(case.get("time", 0))})
    return pd.DataFrame(rows, columns=["test", "status", "seconds"])


# ---------------------------------------------------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------------------------------------------------


def package_files(package: Path) -> list[str]:
    """All files of a package as sorted relative paths.

    .. code-block:: python

        package_files(package)[0]   # 'COMPLETE.json'
    """
    return sorted(p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file())


def write_checksums(package: Path) -> None:
    """``SHA256SUMS`` over every other file (``sha256sum -c`` format); the list does not include itself.

    .. code-block:: python

        write_checksums(package)
    """
    names = [n for n in package_files(package) if n != "SHA256SUMS"]
    (package / "SHA256SUMS").write_text("".join(f"{sha256_file(package / n)}  {n}\n" for n in names))


def write_manifest(s: Settings, package: Path, cases: pd.DataFrame, comparison: Mapping[str, Any]) -> None:
    """``manifest.json``: scope, digests, settings, units, column descriptions and the index of all assets.

    .. code-block:: python

        write_manifest(s, staging, cases, comparison)
    """
    labels, lock = read_json(s.root / "labels.json"), read_json(s.lock_path)
    caches = {k: read_json(s.root / "training_cache" / k / "cache.json") for k in s.a8["splits"]}
    revision = code_revision(s.source.project)
    used: set[str] = set()
    assets = []
    for name in package_files(package):
        path = package / name
        asset = {"path": name, "kind": "/".join(["cases", *name.split("/")[2:]]) if name.startswith("cases/") else name,
                 "case_id": name.split("/")[1] if name.startswith("cases/") else None, "bytes": path.stat().st_size,
                 "sha256": sha256_file(path), "rows": None, "columns": None}
        if name.endswith(".csv"):
            lines = path.read_text().splitlines()
            header = lines[0].split(",")
            plane = Path(name).stem.split("_")[0] in ("dataPots", "mean", "eligible", "ignore")
            asset |= {"rows": len(lines) - (0 if plane else 1), "columns": 256 if plane else header}
            used |= set() if plane else set(header)
        assets.append(asset)
    undocumented = sorted(c for c in used if c not in COLUMNS)
    if undocumented:
        raise ValueError(f"columns without a description: {undocumented}")
    write_json(package / "manifest.json", {
        "schema": SCHEMA, "experiment_id": s.root.name, "created_utc": utc(),
        "validity": "valid only together with COMPLETE.json, which is written after verification",
        "implementation": implementation(s) | {"git_commit": revision["commit"],
                                               "uncommitted_changes": bool(revision["status"])},
        "settings": {k: s.a8[k] for k in ("rule", "scoring", "association_px", "radial_edges_px", "outer_px",
                                          "development", "splits")}
        | {"review": {k: v for k, v in s.a8["review"].items() if k != "directory"}},
        "settings_sha256": json_sha256({k: v for k, v in s.a8.items() if k != "package"}),
        "geometry": {"shape": list(a7.SHAPE), "center_row_col": list(a7.CENTER), "dq_inv_A_per_px": a7.DQ,
                     "energy_kV": a7.ENERGY_KV, "wavelength_A": float(a7.WAVELENGTH_A),
                     "beam_radius_px": {str(a): a7.direct_beam_radius_px(float(a)) for a in ANGLES},
                     "axes": "zero-based (row, column); row increases downward and follows qx, column follows qy; "
                             "no transpose with respect to the source arrays"},
        "candidate_finder": {k: v for k, v in a7.MAXIMA_OPTIONS.items()} | {
            "minSpacing": s.a8["rule"]["min_spacing_px"]},
        "run": {"status": "complete" if not labels["triplets_rejected"] else "partial",
                "coverage": {k: v for k, v in labels.items() if k != "profile"},
                "rule_locked_utc": lock["created_utc"], "study_comparison": comparison,
                "training_cache": {k: {n: c[n] for n in ("frames", "frames_with_labels", "peaks", "unresolved",
                                                         "frame_order_sha256", "sha256")} for k, c in caches.items()}},
        "exclusions": ["withheld families: never opened",
                       ("test families: only the six reviewed specimens and depths, three angle planes each, opened "
                        "after the rule was locked"),
                       "dataMeas, probe images and model outputs: not used for any label",
                       "rejected triplets: summaries/failures.csv"],
        "cases": cases["case_id"].tolist(), "units": UNITS, "columns": {c: COLUMNS[c] for c in sorted(used)},
        "assets": assets})


def build_package(s: Settings, checks: Checks, comparison: Mapping[str, Any], package: Path, workers: int) -> None:
    """Assemble every file of the package except ``COMPLETE.json`` and record the review checks.

    .. code-block:: python

        build_package(s, checks, comparison, staging, workers=32)
    """
    frames = pd.read_parquet(s.root / "tables" / "frames.parquet")
    cases = pd.concat([historical_cases(s), development_cases(s, frames)], ignore_index=True)
    cases["case_id"] = cases["case_id"].astype(str)
    jobs = [(s, c, package) for c in cases.to_dict("records")]
    with process_pool(min(workers, len(jobs))) as pool:
        results = list(pool.map(export_case, jobs))
    raw = pd.read_pickle(Path(s.v2["paths"]["data_root"]) / s.v2["data"]["catalog"])
    crystal = raw.assign(uuid=raw["uuid"].astype(str)).drop_duplicates("uuid").set_index("uuid")
    selected = {r["case_id"]: next(a for a in r["angles"] if a["selected"]) for r in results}
    described = pd.DataFrame({
        "case_id": cases["case_id"], "selection": cases["selection"], "category": cases["category"],
        "selection_reason": cases["selection_reason"], "split": cases["split"], "uuid": cases["uuid"],
        "material_id": cases["uuid"].map(crystal["mat_id"].astype(str)),
        "formula": cases["uuid"].map(crystal["pretty_formula"].astype(str)),
        "crystal_system": cases["uuid"].map(crystal["space_group_system"].astype(str)),
        "space_group_number": cases["uuid"].map(crystal["space_group_number"].astype(int)),
        "space_group_symbol": cases["uuid"].map(crystal["space_group_symbol"].astype(str)),
        "crystallography_source": "simulation catalog (parent structure); the simulated periodic cell can differ",
        "selected_alpha_mrad": cases["alpha_mrad"],
        "selected_frame_id": [c[f"frame_id_{c['alpha_mrad']}"] for c in cases.to_dict("records")],
        **{f"frame_id_{a}mrad": cases[f"frame_id_{a}"] for a in ANGLES},
        "thickness_A": cases["thickness_A"], "depth_index": cases["depth_index"], "rows": a7.SHAPE[0],
        "cols": a7.SHAPE[1], "center_row": a7.CENTER[0], "center_col": a7.CENTER[1], "dq_inv_A": a7.DQ,
        "energy_kV": a7.ENERGY_KV, **{f"beam_radius_px_{a}mrad": a7.direct_beam_radius_px(float(a)) for a in ANGLES},
        "axis_convention": "zero-based (row, col); row down = qx; col right = qy",
        **{f"pots_digest_{a}mrad": cases[f"pots_digest_{a}"] for a in ANGLES},
        "mean_sha256": [r["mean_sha256"] for r in results],
        **{k: [selected[c][k] for c in cases["case_id"]] for k in ("a7", "peaks", "unresolved", "added")}})
    write_table(package / "cases.csv", described)
    out = package / "summaries"
    write_table(out / "case_angles.csv", pd.DataFrame([a for r in results for a in r["angles"]]))
    write_table(out / "case_label_radial.csv", pd.DataFrame([x for r in results for x in r["labels"]]))
    transitions = pd.DataFrame([r["transitions"] for r in results if r["transitions"]])
    total = {"case_id": "all"} | transitions.drop(columns="case_id").sum().astype(int).to_dict()
    write_table(out / "e1_transitions.csv", pd.concat([transitions, pd.DataFrame([total])], ignore_index=True))
    write_table(out / "e1_radial_transitions.csv", pd.DataFrame([x for r in results for x in r["radial"]]))
    cohort_tables(s, frames, package)
    shutil.copyfile(s.root / "tables" / "rejected.csv", out / "failures.csv")
    if (s.root / "tables" / "study_comparison.csv").is_file() and comparison["available"]:
        shutil.copyfile(s.root / "tables" / "study_comparison.csv", out / "study_comparison.csv")
    write_table(out / "tests.csv", test_results(s.root))
    write_json(out / "runtime_profile.json", {
        "labels": read_json(s.root / "labels.json")["profile"], "stages": read_json(s.root / "profile.json"),
        "note": "wall seconds; export and verification run after this file is written and are in the local run log"})

    bad = [r["case_id"] for r in results if r["agrees_with_cohort"] is False]
    checks.add("development_cases_match_cohort", not bad, f"{len(results) - len(transitions)} development cases "
               "recomputed for export equal the frozen labels and ignore masks", bad)
    differs = [r["case_id"] for r in results if r.get("archived_a7_identical") is False]
    checks.add("archived_a7_reproduced", not differs, f"A7 recomputed on {len(transitions)} reviewed planes equals the "
               "archived reference centers, scores and strengths", differs)
    anchor = s.a8["review"]["anchor"]
    row = transitions.set_index("case_id").loc[anchor["case"]]
    found = {"a7": selected[anchor["case"]]["a7"], **{k: int(row[f"old_{k}"]) for k in ("TP", "FP", "FN")}}
    checks.add("anchor_case_totals", all(found[k] == anchor[k] for k in found),
               f"case {anchor['case']}: {found}", [])
    archived = read_json(s.review_dir / "checks.json")["cases"]
    wrong = [c for c, t in transitions.set_index("case_id").iterrows()
             if any(int(t[f"old_{k}"]) != archived[c]["counts"][k] for k in ("TP", "FP", "FN"))
             or t[[f"FP_to_{b}" for b in ("TP", "ignored", "FP")]].sum() != t["old_FP"]
             or t[[f"TP_to_{b}" for b in ("TP", "ignored", "FP")]].sum() != t["old_TP"]]
    checks.add("archived_transitions_reconcile", not wrong, "original totals reproduced and every original detection "
               f"accounted for in {len(transitions)} cases", wrong)
    checks.save()
    write_table(out / "checks.csv", pd.DataFrame([c | {"affected": " | ".join(c["affected"])}
                                                  for c in all_checks(s.root)]))
    (package / "README.md").write_text(README)
    write_manifest(s, package, described, comparison)
    write_checksums(package)


def verify_copy(s: Settings, package: Path, workers: int) -> dict[str, Any]:
    """Run the verifier in a new process on a temporary copy, with scratch, data and reports off limits.

    .. code-block:: python

        verify_copy(s, staging, workers=32)["problems"]   # []
    """
    forbidden = [str(s.v2["paths"]["data_root"]), str(s.root), str(s.source.root), str(s.source.project / "reports")]
    with tempfile.TemporaryDirectory(prefix="a8-package-") as tmp:
        copy = Path(tmp) / "package"
        shutil.copytree(package, copy)
        report = Path(tmp) / "verification.json"
        run = subprocess.run([sys.executable, "-m", "bragg_spotiflow.a8.verify", str(copy), "--out", str(report),
                              "--workers", str(workers), "--max-file-bytes",
                              str(s.a8["checks"]["max_file_bytes"]), "--forbid", *forbidden], cwd=tmp, check=False,
                             env=os.environ | {"BRAGG_SPOTIFLOW_RUNS": "/nonexistent",
                                               "BRAGG_SPOTIFLOW_DATA": "/nonexistent"})
        if not report.is_file():
            return {"problems": [f"the verifier stopped with exit code {run.returncode}"]}
        return read_json(report)


def publish(s: Settings, staged: Path) -> None:
    """Move the verified package to ``reports/``; an earlier package of this tool is kept in scratch, not deleted.

    Raises
    ------
    FileExistsError
        If the target exists and is not a package written by this tool.

    .. code-block:: python

        publish(s, staging)
    """
    target = s.package
    if target.exists():
        manifest = target / "manifest.json"
        if not manifest.is_file() or read_json(manifest).get("schema") != SCHEMA:
            raise FileExistsError(f"{target} holds files that this export did not write")
        old = s.root / "replaced_packages" / utc().replace(":", "")
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(target, old)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staged, target)


def git_visibility(package: Path, project: Path) -> tuple[bool | None, str, list[str]]:
    """Whether Git would accept every package file (nothing is staged); unavailable outside the repository.

    .. code-block:: python

        ok, detail, ignored = git_visibility(s.package, s.source.project)
    """
    if not package.is_relative_to(project):
        return None, "the package lies outside the repository", []
    names = [str((package / n).relative_to(project)) for n in package_files(package)]
    run = subprocess.run(["git", "-C", str(project), "check-ignore", "--no-index", "--stdin"], text=True,
                         input="\n".join(names), capture_output=True, check=False)
    if run.returncode not in (0, 1):
        return None, f"git check-ignore failed: {run.stderr.strip()}", []
    ignored = run.stdout.split()
    return not ignored, f"{len(names) - len(ignored)} of {len(names)} package files are visible to Git", ignored


def write_commit_list(s: Settings) -> Path:
    """Repository-relative paths that the PI may commit: the package and the new or changed A8 source files.

    .. code-block:: python

        write_commit_list(s)   # <root>/commit_paths.txt
    """
    project = s.source.project
    source = ["README.md", "reports/STATUS.md", "configs/a8.yaml", "slurm/launch_a8.sh", "slurm/a8_cpu.sbatch",
              "src/bragg_spotiflow/a8", "tests"]
    listed = subprocess.run(["git", "-C", str(project), "status", "--porcelain", "-uall", "--", *source],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    paths = sorted(line[3:] for line in listed)
    if s.package.is_relative_to(project):
        paths += [str((s.package / n).relative_to(project)) for n in package_files(s.package)]
    out = s.root / "commit_paths.txt"
    out.write_text("\n".join(paths) + "\n")
    return out


def export_package(s: Settings, comparison: Mapping[str, Any], workers: int) -> dict[str, Any]:
    """Build, verify, publish, and only then mark complete.

    Raises
    ------
    RuntimeError
        If verification finds a problem; the unverified package then stays in scratch with ``INCOMPLETE.json``.

    .. code-block:: python

        export_package(s, comparison, workers=32)["status"]
    """
    staged = s.root / "package.tmp"
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    review = Checks(s.root, "review")
    build_package(s, review, comparison, staged, workers)
    result = verify_copy(s, staged, workers)
    if result["problems"]:
        write_json(staged / "INCOMPLETE.json", result)
        raise RuntimeError(f"{len(result['problems'])} problems in the package, kept unpublished in {staged}: "
                           + "; ".join(result["problems"][:5]))
    failed = [c["check"] for c in all_checks(s.root) if c["status"] == "fail"]
    coverage = read_json(staged / "manifest.json")["run"]["status"]
    status = "complete_with_failed_checks" if failed else "complete" if coverage == "complete" else "partial"
    write_json(staged / "COMPLETE.json", {
        "status": status, "failed_checks": failed, "coverage": coverage, "completed_utc": utc(),
        "verified": result["verified"], "manifest_sha256": sha256_file(staged / "manifest.json"),
        "note": "written after every file was read back and recomputed from a clean copy"})
    write_checksums(staged)
    publish(s, staged)
    export = Checks(s.root, "export")
    export.add("package_verified", True, f"{len(package_files(staged))} files, "
               f"{sum((staged / n).stat().st_size for n in package_files(staged)) / 1e6:.1f} MB: {result['verified']}")
    lines = (s.package / "SHA256SUMS").read_text().splitlines()
    wrong = [n for h, n in (line.split("  ", 1) for line in lines) if sha256_file(s.package / n) != h]
    export.add("published_checksums", not wrong, f"{len(lines)} files checked in place", wrong)
    visible, detail, ignored = git_visibility(s.package, s.source.project)
    export.add("git_visibility", visible, detail, ignored)
    export.save()
    if wrong or visible is False:
        (s.package / "COMPLETE.json").unlink()
        raise RuntimeError("the published package failed its final check; COMPLETE.json was removed")
    shutil.rmtree(staged)
    return {"status": status, "failed_checks": failed, "package": str(s.package),
            "commit_list": str(write_commit_list(s))}
