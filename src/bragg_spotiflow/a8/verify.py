"""Independent verification of a portable package from its own files.

Runs as a separate process on a copy of the package. Every open of a file below a ``--forbid`` directory raises, so a
hidden dependence on scratch, data or report files fails here. Planes are checked against the source digests; mean,
smoothing, scores, labels, masks, A7 centers, profiles, matching and all summaries are recomputed and compared exactly.

.. code-block:: bash

    python -m bragg_spotiflow.a8.verify PACKAGE --out result.json --forbid /path/to/scratch
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import (
    ANGLES,
    LABELS,
    REASONS,
    eligible_sites,
    frame_masks,
    label_mean,
    mean_plane,
    score_at,
    smooth,
)
from bragg_spotiflow.a8.scoring import STATUS, match_three_classes
from bragg_spotiflow.a8.settings import process_pool
from bragg_spotiflow.data import _plane_digest
from bragg_spotiflow.labels import geometric_mask

PLANES = [*(f"dataPots_{a}mrad.csv" for a in ANGLES), "mean.csv", "mean_smoothed.csv",
          *(f"{k}_{a}mrad.csv" for k in ("eligible", "ignore") for a in ANGLES)]
TABLES = ["axes.csv", "a8_sites.csv", "a8_background_0.csv", "a7_sites.csv", "close_pairs.csv", "profiles.csv",
          "example_sites.csv"]
ARCHIVED = ["e1_predictions.csv", "e1_unmatched_references.csv"]
OUTSIDE = {"manifest.json", "SHA256SUMS"}
# Machine paths, hosts and remote addresses must not appear in a portable file.
PRIVATE = re.compile(r"/(?:pscratch|global|home|homes|mnt|opt|tmp|Users)/|git@|https?://|\.nersc\.gov")


def forbid(roots: Sequence[str]) -> None:
    """Make every later attempt to open a file below ``roots`` raise ``PermissionError`` in this process.

    .. code-block:: python

        forbid(["/path/to/scratch/run"])
    """
    closed = tuple(os.path.realpath(r) + os.sep for r in roots)

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and isinstance(args[0], str | bytes | os.PathLike):
            path = os.path.realpath(os.fsdecode(args[0]))
            if path.startswith(closed):
                raise PermissionError(f"the package check tried to read {path}")

    sys.addaudithook(hook)


def read_plane(path: Path, dtype: Any) -> np.ndarray:
    """One headerless plane.

    .. code-block:: python

        read_plane(folder / "mean.csv", np.float32)
    """
    return np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2).astype(dtype)


def read_table(path: Path) -> pd.DataFrame:
    """One CSV table with exact floats; IDs stay text.

    .. code-block:: python

        read_table(package / "cases.csv")
    """
    return pd.read_csv(path, dtype={"case_id": str}, low_memory=False)


def check_files(package: Path, manifest: Mapping[str, Any], limit: int) -> list[str]:
    """File index, sizes, checksums, links, private text and strict JSON.

    .. code-block:: python

        check_files(package, manifest, 1_000_000)   # []
    """
    problems = []
    listed = {a["path"]: a for a in manifest["assets"]}
    present = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if not p.is_dir()}
    if set(listed) != set(present) - OUTSIDE:
        problems.append(f"index and files differ: {sorted(set(listed) ^ (set(present) - OUTSIDE))[:5]}")
    sums = dict(reversed(line.split("  ", 1)) for line in (package / "SHA256SUMS").read_text().splitlines())
    if set(sums) != set(present) - {"SHA256SUMS"}:
        problems.append("SHA256SUMS does not list exactly the other files")
    for name, path in present.items():
        if path.is_symlink():
            problems.append(f"{name} is a link")
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if name in listed and (listed[name]["sha256"] != digest or listed[name]["bytes"] != len(data)):
            problems.append(f"{name}: size or digest differs from the manifest")
        if name in sums and sums[name] != digest:
            problems.append(f"{name}: digest differs from SHA256SUMS")
        if len(data) > limit:
            problems.append(f"{name}: {len(data)} bytes exceed {limit}")
        text = data.decode()
        if found := PRIVATE.search(text):
            problems.append(f"{name}: contains machine-specific text {found.group()!r}")
        if name.endswith(".json"):
            json.loads(text, parse_constant=lambda v, n=name: problems.append(f"{n}: non-standard number {v}"))
    return problems


def check_case(args: tuple[Path, dict[str, Any], dict[str, Any]]) -> tuple[list[str], dict[str, int]]:
    """Recompute one case from its three planes and compare every table; returns problems and counts.

    .. code-block:: python

        problems, counts = check_case((package, case_row, manifest["settings"]))
    """
    package, case, settings = args
    folder, rule, name = package / "cases" / case["case_id"], settings["rule"], f"case {case['case_id']}"
    archived = case["selection"] == "historical_test"
    missing = [f for f in [*PLANES, *TABLES, *(ARCHIVED if archived else [])] if not (folder / f).is_file()]
    if missing:
        return [f"{name}: missing {missing}"], {}
    problems: list[str] = []

    def expect(condition: bool, message: str) -> None:
        if not condition:
            problems.append(f"{name}: {message}")

    planes = [read_plane(folder / f"dataPots_{a}mrad.csv", np.float32) for a in ANGLES]
    for a, plane in zip(ANGLES, planes, strict=True):
        expect(plane.shape == a7.SHAPE and _plane_digest(plane) == str(case[f"pots_digest_{a}mrad"]),
               f"the {a} mrad plane does not match its source digest")
    mean, blur = (read_plane(folder / f, np.float32) for f in ("mean.csv", "mean_smoothed.csv"))
    expect(np.array_equal(mean, mean_plane(planes)), "mean.csv is not the mean of the three planes")
    expect(hashlib.sha256(mean.tobytes()).hexdigest() == case["mean_sha256"], "mean digest differs")
    expect(np.array_equal(blur, smooth(mean)), "mean_smoothed.csv is not the smoothed mean")
    axes = read_table(folder / "axes.csv")
    expect(np.allclose(axes[["q_row_inv_A", "q_col_inv_A"]], a7.EXPECTED_Q[:, None], rtol=0, atol=1e-9), "axes differ")

    stored = read_table(folder / "a8_sites.csv")
    background = pd.concat([read_table(p) for p in sorted(folder.glob("a8_background_*.csv"))])
    expect((background["label"] == "background").all() and (stored["label"] != "background").all(), "labels mixed")
    sites = pd.concat([stored, background]).sort_values("order", ignore_index=True)
    fresh = label_mean(mean, rule)
    ids = [f"r{r:03d}c{c:03d}" for r, c in zip(fresh["pixel_row"], fresh["pixel_col"], strict=True)]
    fresh_ids = pd.Series(ids, dtype=object)
    expect(len(sites) == len(fresh) and sites["site_id"].tolist() == ids and sites["site_id"].is_unique,
           "candidate list differs from a new run of the rule")
    if problems:
        return problems, {}
    for column, value in (("row", "row"), ("col", "col"), ("radius_px", "radius_px"), ("z", "z"), ("I_G", "I_G"),
                          ("ring_median", "ring_median"), ("ring_spread", "ring_spread"),
                          ("smoothed_height", "height"), ("dip", "dip")):
        expect(np.array_equal(sites[column].to_numpy(np.float64), fresh[value].to_numpy(), equal_nan=True),
               f"column {column} differs from a new run of the rule")
    separation = fresh["separation_px"].replace(np.inf, np.nan).to_numpy()
    expect(np.array_equal(sites["separation_px"].to_numpy(np.float64), separation, equal_nan=True), "separation")
    expect(sites["label"].tolist() == fresh["label"].map(LABELS).tolist()
           and sites["reason"].tolist() == fresh["reason"].map(REASONS).tolist(), "labels or reasons differ")
    neighbor = fresh_ids.reindex(fresh["neighbor"]).where(fresh["neighbor"].to_numpy() >= 0).fillna("").tolist()
    expect(sites["neighbor_id"].fillna("").tolist() == neighbor, "neighbor IDs differ")

    old = read_table(folder / "a7_sites.csv")
    counts: dict[str, int] = {"candidates": len(sites)}
    for a, plane in zip(ANGLES, planes, strict=True):
        eligible = eligible_sites(fresh["row"], fresh["col"], a)
        expect(np.array_equal(sites[f"z_{a}mrad"], score_at(plane, fresh["row"], fresh["col"])), f"z at {a} mrad")
        expect(np.array_equal(sites[f"eligible_{a}mrad"], eligible), f"site eligibility at {a} mrad")
        expect(np.array_equal(read_plane(folder / f"eligible_{a}mrad.csv", bool), geometric_mask(a)),
               f"pixel geometry at {a} mrad")
        mask = read_plane(folder / f"ignore_{a}mrad.csv", bool)
        expect(np.array_equal(mask, frame_masks(fresh, a, rule["ignore_radius_px"])[0]), f"ignore mask at {a} mrad")
        mine = old[old["alpha_mrad"] == a]
        again = a7.detect_a7(plane, qx=a7.EXPECTED_Q, qy=a7.EXPECTED_Q, alpha_mrad=float(a), energy_kV=a7.ENERGY_KV)
        expect(np.array_equal(mine[a7.PEAK_COLUMNS].to_numpy(np.float64), again.peaks.to_numpy()), f"A7 at {a} mrad")
        linked = mine[mine["a8_site_id"].notna()].set_index("a8_site_id")["a7_id"]
        back = sites[sites[f"a7_id_{a}mrad"].notna()].set_index("site_id")[f"a7_id_{a}mrad"]
        expect(linked.index.is_unique and linked.to_dict() == back.to_dict(),
               f"A7 associations at {a} mrad are not one-to-one")
        ok = mine["displacement_px"].dropna() <= settings["association_px"]
        expect(bool(ok.all()), f"an association at {a} mrad exceeds the limit")
        peak, unresolved = eligible & (sites["label"] == "peak"), eligible & (sites["label"] == "unresolved")
        counts |= {f"a7_{a}": len(mine), f"peaks_{a}": int(peak.sum()), f"unresolved_{a}": int(unresolved.sum()),
                   f"added_{a}": int((peak & sites[f"a7_id_{a}mrad"].isna()).sum()), f"ignored_{a}": int(mask.sum())}

    pairs, profiles = read_table(folder / "close_pairs.csv"), read_table(folder / "profiles.csv")
    tested = sites[sites["reason"].isin(["dip_above_2", "shoulder_dip_at_most_2"])]
    expect(pairs["site_id"].tolist() == tested["site_id"].tolist(), "tested pairs are incomplete")
    expect(np.array_equal(profiles["height"].to_numpy(np.float64), blur[profiles["pixel_row"], profiles["pixel_col"]]
                          .astype(np.float64)), "a profile differs from the smoothed mean")
    by_site = dict(iter(profiles.groupby("site_id")))
    for pair in pairs.to_dict("records"):
        steps = by_site[pair["site_id"]].sort_values("step")
        inner = steps.loc[steps["role"] == "interior", "height"]
        dip = (steps["height"].iloc[0] - inner.min()) / pair["ring_spread"] if len(inner) and pair["ring_spread"] else (
            math.inf if len(inner) else 0.0)
        expect(dip == pair["dip"] and (dip > rule["min_dip"]) == pair["passes"], f"dip of {pair['site_id']}")
    known, known_a7 = set(sites["site_id"]), set(old["a7_id"])
    examples = read_table(folder / "example_sites.csv")
    expect(set(pairs["neighbor_id"]) <= known and set(old["a8_site_id"].dropna()) <= known
           and set(examples["site_id"].dropna()) <= known and set(examples["a7_id"].dropna()) <= known_a7,
           "an ID does not resolve")
    alpha = int(case["selected_alpha_mrad"])
    for column in ("a7", "peaks", "unresolved", "added"):
        expect(int(case[column]) == counts[f"{column}_{alpha}"], f"{column} in cases.csv")
    if archived:
        _check_archived(folder, sites, old, alpha, settings, expect, counts)
    return problems, counts


def _check_archived(folder: Path, sites: pd.DataFrame, old: pd.DataFrame, alpha: int, settings: Mapping[str, Any],
                    expect: Any, counts: dict[str, int]) -> None:
    pred, missed = (read_table(folder / f) for f in ARCHIVED)
    keep = sites[f"eligible_{alpha}mrad"]
    peaks = sites[keep & (sites["label"] == "peak")].reset_index(drop=True)
    unresolved = sites[keep & (sites["label"] == "unresolved")].reset_index(drop=True)
    expect(pred["rank"].tolist() == list(range(len(pred))) and (np.diff(pred["logit"]) <= 0).all(), "rank order")
    out = match_three_classes(pred[["row", "col"]].to_numpy(), peaks[["row", "col"]].to_numpy(),
                              unresolved[["row", "col"]].to_numpy(), settings["scoring"]["match_radius_px"],
                              settings["scoring"]["ignore_radius_px"])
    expect(pred["new_status"].tolist() == [STATUS[int(k)] for k in out["status"]], "new status of a detection")
    chosen = [peaks["site_id"][p] if p >= 0 else unresolved["site_id"][u] if u >= 0 else ""
              for p, u in zip(out["peak"], out["site"], strict=True)]
    expect(pred["new_site_id"].fillna("").tolist() == chosen, "matched site of a detection")
    expect(np.array_equal(pred["new_distance_px"].to_numpy(np.float64), out["distance"], equal_nan=True), "distance")
    expect(np.array_equal(pred["duplicate"], out["duplicate"]), "duplicate flag")
    mine = old[old["alpha_mrad"] == alpha].set_index("a7_id")
    matched = pred[pred["old_status"] == "TP"]
    gap = np.hypot(*(matched[["row", "col"]].to_numpy() - mine.loc[matched["old_a7_id"], ["row", "col"]].to_numpy()).T)
    expect(np.allclose(gap, matched["old_distance_px"], rtol=0, atol=1e-9), "archived match distances")
    old_missed = missed[(missed["reference_set"] == "A7")]
    expect(set(old_missed["reference_id"]) | set(matched["old_a7_id"]) == set(mine.index)
           and len(old_missed) + len(matched) == len(mine), "archived A7 centers do not add up")
    new_missed = missed[(missed["reference_set"] == "A8") & (missed["status"] == "false_negative")]
    claimed = pred.loc[pred["new_status"] == "TP", "new_site_id"]
    expect(set(new_missed["reference_id"]) | set(claimed) == set(peaks["site_id"])
           and len(new_missed) + len(claimed) == len(peaks), "A8 peaks do not add up")
    for a in ("TP", "FP"):
        counts[f"old_{a}"] = int((pred["old_status"] == a).sum())
        for b in STATUS.values():
            counts[f"{a}_to_{b}"] = int(((pred["old_status"] == a) & (pred["new_status"] == b)).sum())
    counts["old_FN"], counts["new_FN"] = len(old_missed), len(new_missed)


def check_summaries(package: Path, cases: pd.DataFrame, counts: Mapping[str, Mapping[str, int]],
                    manifest: Mapping[str, Any]) -> list[str]:
    """Summary tables against the case tables, and cohort totals against the per-file rows.

    .. code-block:: python

        check_summaries(package, cases, counts, manifest)   # []
    """
    problems, folder = [], package / "summaries"
    angles = read_table(folder / "case_angles.csv")
    for row in angles.to_dict("records"):
        have = counts[row["case_id"]]
        for column, key in (("a7", "a7"), ("peaks", "peaks"), ("unresolved", "unresolved"), ("added", "added"),
                            ("ignored_px", "ignored")):
            if int(row[column]) != have[f"{key}_{row['alpha_mrad']}"]:
                problems.append(f"case_angles {row['case_id']} {row['alpha_mrad']} mrad: {column}")
    radial = read_table(folder / "case_label_radial.csv")
    whole = radial[radial["region"] == "all"].set_index(["case_id", "alpha_mrad"])
    bands = radial[radial["region"].str.startswith("band_")].groupby(["case_id", "alpha_mrad"])
    for series in ("a7", "peaks", "unresolved", "added"):
        table = angles.set_index(["case_id", "alpha_mrad"])[series]
        if not (whole[series].reindex(table.index) == table).all() or not (
                bands[series].sum().reindex(table.index) == table).all():
            problems.append(f"case_label_radial: {series} does not add up")
    transitions = read_table(folder / "e1_transitions.csv").set_index("case_id")
    archived = cases.loc[cases["selection"] == "historical_test", "case_id"]
    columns = [c for c in transitions if c in counts[archived.iloc[0]]]
    for c in archived:
        problems += [f"e1_transitions {c}: {k}" for k in columns if int(transitions.loc[c, k]) != counts[c][k]]
        if sum(counts[c][f"FP_to_{b}"] for b in STATUS.values()) != counts[c]["old_FP"]:
            problems.append(f"case {c}: original false positives do not add up")
    if not (transitions.drop(index="all").sum() == transitions.loc["all"]).all():
        problems.append("e1_transitions: totals")
    by_radius = read_table(folder / "e1_radial_transitions.csv")
    regions = by_radius[by_radius["region"].str.startswith("band_")].groupby("case_id")
    for k in ("old_FP", "FP_to_TP", "FP_to_ignored", "FP_to_FP"):
        if not (regions[k].sum() == transitions.drop(index="all")[k]).all():
            problems.append(f"e1_radial_transitions: {k}")

    listed = pd.concat([read_table(p) for p in sorted((folder / "cohort_frames").glob("*.csv"))], ignore_index=True)
    if len(listed) != manifest["run"]["coverage"]["frames_labelled"] or listed["frame_id"].duplicated().any():
        problems.append("cohort_frames does not hold every labelled file once")
    if set(listed["split"]) - set(manifest["settings"]["splits"]):
        problems.append("cohort_frames holds files of a closed split")
    if not ((listed["unresolved_score"] + listed["unresolved_shoulder"]) == listed["unresolved"]).all():
        problems.append("cohort_frames: unresolved reasons do not add up")
    fates = [f"a7_{f}" for f in ("retained", "to_unresolved_score", "to_unresolved_shoulder", "to_background",
                                 "a8_ineligible", "no_a8_candidate")]
    if not (listed[fates].sum(axis=1) == listed["a7"]).all():
        problems.append("cohort_frames: A7 fates do not add up")
    numbers = [c for c in listed if c not in ("split", "frame_id", "thickness_A", "alpha_mrad")]
    for file, by in (("cohort_totals.csv", ["split", "alpha_mrad"]),
                     ("cohort_by_thickness.csv", ["split", "alpha_mrad", "thickness_A"])):
        table, sums = read_table(folder / file).set_index(by), listed.groupby(by)[numbers].sum()
        if not (table.loc[sums.index, numbers] == sums).all().all() or int(table["frames"].sum()) != len(listed):
            problems.append(f"{file} does not match cohort_frames")
    cohort = read_table(folder / "cohort_radial.csv")
    for region, group in cohort.groupby("region"):
        totals = group.set_index(["split", "alpha_mrad"])
        wanted = {"all": range(5), "outer_subtotal": (3, 4)}.get(region) or (int(region[-1]),)
        for series in ("a7", "a7_retained", "peaks", "added", "unresolved"):
            sums = listed.groupby(["split", "alpha_mrad"])[[f"{series}_band{k}" for k in wanted]].sum().sum(axis=1)
            if not (totals[series].reindex(sums.index) == sums).all():
                problems.append(f"cohort_radial {region}: {series}")
    return problems


def verify_package(package: Path, limit: int, workers: int, closed: Sequence[str] = ()) -> dict[str, Any]:
    """All checks of one package; worker processes refuse files below ``closed`` too.

    .. code-block:: python

        verify_package(Path("visual_review_data"), 1_000_000, workers=8)["problems"]
    """
    manifest = json.loads((package / "manifest.json").read_text())
    problems = check_files(package, manifest, limit)
    cases = read_table(package / "cases.csv")
    if cases["case_id"].tolist() != manifest["cases"] or cases["case_id"].duplicated().any():
        problems.append("cases.csv and the manifest list different cases")
    jobs = [(package, c, manifest["settings"]) for c in cases.to_dict("records")]
    if workers > 1:
        with process_pool(min(workers, len(jobs)), forbid, (closed,)) as pool:
            results = list(pool.map(check_case, jobs))
    else:
        results = [check_case(j) for j in jobs]
    problems += [p for found, _ in results for p in found]
    if not problems:
        problems += check_summaries(package, cases, dict(zip(cases["case_id"], (c for _, c in results), strict=True)),
                                    manifest)
    return {"problems": problems, "verified": f"{len(manifest['assets'])} indexed files, {len(cases)} cases recomputed "
            "from their three planes, all IDs, profiles, matches and summaries reconciled"}


def main(argv: list[str] | None = None) -> int:
    """Command line; exit code 1 when a problem was found.

    .. code-block:: python

        main([str(package), "--out", "result.json"])
    """
    p = argparse.ArgumentParser(prog="bragg_spotiflow.a8.verify")
    p.add_argument("package", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-file-bytes", type=int, default=1_000_000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--forbid", nargs="*", default=[])
    a = p.parse_args(argv)
    forbid(a.forbid)
    result = verify_package(a.package.resolve(), a.max_file_bytes, a.workers, a.forbid)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"package check: {len(result['problems'])} problems; {result['verified']}")
    for problem in result["problems"][:20]:
        print("  " + problem)
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
