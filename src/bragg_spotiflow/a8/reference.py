"""Read-only comparison with the label study's functions and published results, on the inputs both projects share.

The study's checkout lives in the scratch runs root (``reference/label_study``; the expected revision is in
``reference/label_study.json``). Its functions run from a private shadow directory whose settings point to the local
data; nothing of it enters the package. Specimens that our split policy closes (test, withheld) are not opened and are
reported as unavailable.

Three independent comparisons:

1. functions: every candidate of every shared triplet, value by value;
2. published tables: counts and mask area of every shared file (mask area also from float32 coordinates, which the
   study used);
3. published per-site arrays: their coordinate table is missing, so each triplet's block is located by its content
   (sequence of neighbor distances) and accepted only if it occurs exactly once and all values agree.

.. code-block:: python

    compare_with_study(s, checks, workers=64)
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow.a8.checks import Checks
from bragg_spotiflow.a8.cohort import a7_stack_table, load_triplets, read_specimen, triplet_planes
from bragg_spotiflow.a8.rule import ANGLES, eligible_sites, frame_masks, label_mean, mean_plane, nearest_pixels
from bragg_spotiflow.a8.settings import Settings, process_pool
from bragg_spotiflow.config import read_json, write_json

SETS = ("confirmation", "thickness", "dense")
# Published column -> our frame-table column.
TABLE_COLUMNS = {"a7_peaks": "a7", "peaks": "peaks", "unresolved": "unresolved",
                 "unresolved_by_prominence": "unresolved_shoulder", "candidates_below_3_all_files": "background",
                 "masked_px_r2.0": "ignored_px_study_geometry"}
MASK = "difference_ignored_px_study_geometry"


def study_root(s: Settings) -> tuple[Path | None, str]:
    """``followup_v2`` of the study checkout if it is present, unmodified and at the expected revision; else a reason.

    .. code-block:: python

        root, reason = study_root(s)
    """
    checkout = Path(s.v2["paths"]["runs_root"]) / "reference" / "label_study"
    expected = checkout.with_suffix(".json")
    if not (checkout / "followup_v2").is_dir() or not expected.is_file():
        return None, "no local checkout of the label study"

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, check=True
                              ).stdout.strip()

    try:
        head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError) as exc:
        return None, f"cannot verify the revision of the study checkout ({type(exc).__name__})"
    if not head.startswith(read_json(expected)["commit"]) or dirty:
        return None, "the study checkout is modified or not at the reviewed revision"
    return checkout / "followup_v2", "unmodified checkout at the reviewed revision"


def shadow_study(s: Settings, study: Path) -> Path:
    """Copy of the study's two function modules with settings that point to the local data (scratch only).

    .. code-block:: python

        sys.path.insert(0, str(shadow_study(s, study)))
    """
    shadow = s.root / "study_shadow" / "code"
    shadow.mkdir(parents=True, exist_ok=True)
    settings = json.loads((study / "code" / "settings.json").read_text())
    settings["data_root"] = str(s.v2["paths"]["data_root"]).rstrip("/") + "/"
    settings["a7_code"] = str(study.parent / "labels" / "a7_28ccdd4.py")
    write_json(shadow / "settings.json", settings)
    for name in ("common.py", "scoring_a8.py"):
        shutil.copyfile(study / "code" / name, shadow / name)
    return shadow


def study_module(shadow: str, name: str) -> Any:
    """Import one shadowed study module (inside a worker process).

    .. code-block:: python

        common = study_module(shadow, "common")
    """
    if shadow not in sys.path:
        sys.path.insert(0, shadow)
    return importlib.import_module(name)


def shared_files(s: Settings, study: Path) -> pd.DataFrame:
    """The study's per-file tables of all sets, with our split of each specimen and whether it may be opened.

    .. code-block:: python

        shared_files(s, study).groupby(["set", "split"]).size()
    """
    tables = [pd.read_csv(study / "results" / f"masks_files_{k}.csv").assign(set=k) for k in SETS]
    out = pd.concat(tables, ignore_index=True).rename(columns={"crystal": "uuid", "alpha": "alpha_mrad"})
    out["alpha_mrad"] = out["alpha_mrad"].astype(int)
    split = pd.read_parquet(s.source.manifest_path, columns=["uuid", "split"]).drop_duplicates()
    out["split"] = out["uuid"].map(split.set_index("uuid")["split"])
    out["open"] = out["split"].isin(s.a8["splits"])
    return out


def compare_triplets(args: tuple[Settings, pd.DataFrame, str]) -> list[dict[str, Any]]:
    """Our labels against the study's functions for all shared triplets of one specimen.

    Also measures what the study's float32 storage of coordinates and scores would change, recomputes A7 on the three
    planes, and returns the per-site values in the study's storage format for the block search.

    .. code-block:: python

        compare_triplets((s, triplets_of_one_uuid, shadow))[0]["identical"]
    """
    s, triplets, shadow = args
    common = study_module(shadow, "common")
    rule = s.a8["rule"]
    stacks, problems = read_specimen(s, triplets, whole=True)
    if problems:
        raise ValueError("; ".join(problems))
    cached = [a7_stack_table(s, triplets, a, stack) for a, stack in zip(ANGLES, stacks, strict=True)]
    out = []
    for triplet in triplets.to_dict("records"):
        depth = int(triplet["depth_index"])
        planes = triplet_planes(stacks, depth, triplet)
        sites = label_mean(mean_plane(planes), rule)
        # The study's own path on the same planes.
        mean = (planes[0].astype(np.float64) + planes[1] + planes[2]) / 3
        blur = common.blur(mean.astype(np.float32))
        r, c, z, strength = common.candidates(mean, spacing=1)
        keep = common.in_discovery_region(r, c)
        r, c, z, strength = r[keep], c[keep], z[keep], strength[keep]
        _, _, median, spread = common.ring_scores(blur, r, c)
        distance, dip = common.prominence(blur.astype(np.float64), r, c, z, spread, rule["peak_z"],
                                          rule["prominence_within_px"])
        theirs = {"row": r, "col": c, "z": z, "I_G": strength, "ring_median": median, "ring_spread": spread,
                  "separation_px": distance, "dip": dip, "label": common.label_class(z, distance, dip)}
        differs = [k for k, v in theirs.items() if not np.array_equal(sites[k].to_numpy(), v, equal_nan=True)]
        # Float32 storage of the coordinate table, as the study's prominence step read it.
        kept = sites[sites["z"] >= 2]
        r4, c4, z4 = (kept[k].to_numpy(np.float32).astype(np.float64) for k in ("row", "col", "z"))
        _, _, _, spread4 = common.ring_scores(blur, r4, c4)
        distance4, dip4 = common.prominence(blur.astype(np.float64), r4, c4, z4, spread4, rule["peak_z"],
                                            rule["prominence_within_px"])
        label4 = common.label_class(z4, distance4, dip4)
        moved = (np.stack(nearest_pixels(r4, c4)) != kept[["pixel_row", "pixel_col"]].to_numpy().T).any(axis=0)
        beam = sum(int((eligible_sites(r4, c4, a) != eligible_sites(kept["row"], kept["col"], a)).sum())
                   for a in ANGLES)
        as_float32 = kept.assign(row=r4, col=c4, label=label4)
        areas = {a: int(frame_masks(as_float32, a, rule["ignore_radius_px"])[1].sum()) for a in ANGLES}
        a7_same = True
        for a, plane, stack, (table, _) in zip(ANGLES, planes, stacks, cached, strict=True):
            fresh = a7.detect_a7(plane, qx=stack["qx"], qy=stack["qy"], alpha_mrad=float(a), energy_kV=a7.ENERGY_KV)
            saved = table[(table["depth_index"] == depth) & (table["kind"] == "peak")]
            a7_same &= np.array_equal(fresh.peaks.to_numpy(), saved[a7.PEAK_COLUMNS].to_numpy())
        out.append({"uuid": triplet["uuid"], "thickness_A": int(triplet["thickness_A"]), "sites": len(sites),
                    "identical": not differs, "differs": ", ".join(differs), "a7_identical": bool(a7_same),
                    "a7_cached": all(x[1] for x in cached),
                    "float32_label_changes": int((label4 != kept["label"].to_numpy()).sum()),
                    "float32_pixel_changes": int(moved.sum()), "float32_beam_changes": beam,
                    "float32_mask_px": areas,
                    "stored": np.column_stack([distance4, dip4, label4]).astype(np.float32)})
    return out


def locate_block(published: np.ndarray, block: np.ndarray) -> list[int]:
    """Start rows at which ``block`` occurs in ``published`` with every value equal (NaN equals NaN).

    .. code-block:: python

        locate_block(np.array([[1.0], [2.0], [3.0]]), np.array([[2.0], [3.0]]))   # [1]
    """
    finite = np.flatnonzero(np.isfinite(block[:, 0]))
    if not len(finite):
        return []
    anchor = finite[0]
    starts = np.flatnonzero(published[:, 0] == block[anchor, 0]) - anchor
    return [int(p) for p in starts if 0 <= p <= len(published) - len(block)
            and np.array_equal(published[p:p + len(block)], block, equal_nan=True)]


def _run(s: Settings, triplets: pd.DataFrame, shadow: Path, workers: int) -> list[dict[str, Any]]:
    jobs = [(s, g.reset_index(drop=True), str(shadow)) for _, g in triplets.groupby("uuid", sort=True)]
    with process_pool(min(workers, len(jobs))) as pool:
        return [r for part in pool.map(compare_triplets, jobs) for r in part]


def quick_check(s: Settings, checks: Checks, workers: int) -> None:
    """Small numerical comparison before the full run; raises when a comparison was made and failed.

    .. code-block:: python

        quick_check(s, Checks(s.root, "quick"), workers=6)
    """
    study, reason = study_root(s)
    checks.add("study_checkout", True if study else None, reason)
    if study is None:
        return
    shared = shared_files(s, study)
    wanted = shared[shared["open"]].drop_duplicates("uuid")[["uuid", "thickness_A"]]
    _, triplets, _ = load_triplets(s)
    picked = triplets.merge(wanted, on=["uuid", "thickness_A"])
    picked = picked.iloc[np.unique(np.linspace(0, len(picked) - 1, s.a8["checks"]["quick_triplets"]).astype(int))]
    results = _run(s, picked, shadow_study(s, study), workers)
    bad = [f"{r['uuid']} {r['thickness_A']} A: {r['differs']}" for r in results if not r["identical"]]
    if not checks.add("quick_function_parity", not bad, f"{len(results)} triplets, every candidate value compared",
                      bad):
        checks.save()
        raise RuntimeError("the A8 rule differs from the reference functions; nothing was labelled")


def compare_with_study(s: Settings, checks: Checks, workers: int) -> dict[str, Any]:
    """All three comparisons on every shared triplet; writes ``tables/study_comparison.csv`` (differences only).

    .. code-block:: python

        compare_with_study(s, Checks(s.root, "reference"), workers=64)["files_identical"]
    """
    study, reason = study_root(s)
    checks.add("study_checkout", True if study else None, reason)
    if study is None:
        for name in ("function_parity", "published_counts", "published_mask_area", "published_site_arrays"):
            checks.add(name, None, reason)
        return {"available": False, "reason": reason}
    shared = shared_files(s, study)
    closed = shared[~shared["open"]]
    checks.add("closed_specimens", None, f"{len(closed)} of {len(shared)} published files belong to specimens that our "
               "split keeps closed (test or withheld); not opened, not compared")
    frames = pd.read_parquet(s.root / "tables" / "frames.parquet")
    ours = frames.set_index(["uuid", "thickness_A", "alpha_mrad"])
    joined = shared[shared["open"]].join(ours[list(TABLE_COLUMNS.values())].add_suffix("_ours"),
                                         on=["uuid", "thickness_A", "alpha_mrad"])
    result = joined[["set", "uuid", "thickness_A", "alpha_mrad", "split"]].copy()
    for theirs, mine in TABLE_COLUMNS.items():
        result[f"difference_{mine}"] = joined[f"{mine}_ours"] - joined[theirs]
    delta = result.filter(like="difference_")
    result["status"] = np.where(delta.isna().any(axis=1), "unavailable",
                                np.where((delta == 0).all(axis=1), "identical", "different"))
    result.to_csv(s.root / "tables" / "study_comparison.csv", index=False)
    files = (result["uuid"] + " " + result["thickness_A"].astype(str) + " A " + result["alpha_mrad"].astype(str)
             + " mrad")
    missing = result["status"] == "unavailable"
    bad_counts = ~missing & (delta.drop(columns=MASK) != 0).any(axis=1)
    checks.add("published_counts", not bad_counts.any() if (~missing).any() else None,
               f"{int((~missing).sum())} files compared on A7 count, peaks, unresolved, prominence failures and "
               f"background count; {int(missing.sum())} not labelled here", files[bad_counts].tolist())

    _, triplets, _ = load_triplets(s)
    wanted = shared[shared["open"]][["uuid", "thickness_A", "set", "spec_id"]].drop_duplicates()
    results = _run(s, triplets.merge(wanted[["uuid", "thickness_A"]].drop_duplicates(), on=["uuid", "thickness_A"]),
                   shadow_study(s, study), workers)
    name = {(r["uuid"], r["thickness_A"]): f"{r['uuid']} {r['thickness_A']} A" for r in results}
    checks.add("function_parity", all(r["identical"] for r in results), f"{len(results)} triplets, "
               f"{sum(r['sites'] for r in results)} candidates: coordinates, score, strength, ring, neighbor distance, "
               "dip and class equal bit for bit to the reference functions",
               [f"{name[r['uuid'], r['thickness_A']]}: {r['differs']}" for r in results if not r["identical"]])
    checks.add("a7_unchanged", all(r["a7_identical"] for r in results), f"A7 recomputed on {3 * len(results)} planes "
               "equals the v2 label cache bit for bit",
               [name[r["uuid"], r["thickness_A"]] for r in results if not r["a7_identical"]])
    # Mask area: a pixel exactly at the 2 px limit can change side when coordinates are rounded to float32.
    areas = {(r["uuid"], r["thickness_A"], a): n for r in results for a, n in r["float32_mask_px"].items()}
    keys = list(zip(joined["uuid"], joined["thickness_A"], joined["alpha_mrad"], strict=True))
    unexplained = ~missing & np.array([areas.get(k, -1) != n for k, n in zip(keys, joined["masked_px_r2.0"],
                                                                            strict=True)])
    moved_px = delta[MASK].fillna(0).abs()
    checks.add("published_mask_area", not unexplained.any() if (~missing).any() else None,
               f"areas recomputed from float32 coordinates equal the published ones; with our float64 coordinates "
               f"{int((moved_px > 0).sum())} files differ, by at most {int(moved_px.max())} px",
               files[unexplained].tolist())
    changes = {k: sum(r[k] for r in results) for k in ("float32_label_changes", "float32_pixel_changes",
                                                       "float32_beam_changes")}
    checks.add("float32_storage_measured", True, "sites whose class, nearest pixel or beam eligibility would change "
               f"if coordinates and scores were stored as float32 first (we do not): {changes}",
               [name[r["uuid"], r["thickness_A"]] for r in results if any(r[k] for k in changes)])
    by_key: Mapping[tuple[str, int], np.ndarray] = {(r["uuid"], r["thickness_A"]): r["stored"] for r in results}
    located, lost, sites = 0, [], 0
    for set_name, group in wanted.groupby("set"):
        published = np.load(study / "results" / f"prominence_{set_name}.npz")["p"]
        previous = -1
        # Blocks follow the study's specimen order, so their start rows must also increase.
        for _, row in group.sort_values("spec_id").iterrows():
            block = by_key.get((row["uuid"], row["thickness_A"]))
            if block is None:
                continue
            starts = locate_block(published, block)
            if len(starts) == 1 and starts[0] > previous:
                located, previous, sites = located + 1, starts[0], sites + len(block)
            else:
                lost.append(f"{set_name} {row['uuid']} {row['thickness_A']} A: {len(starts)} matching blocks")
    checks.add("published_site_arrays", not lost, f"{located} triplets ({sites} sites): the block of neighbor "
               "distances, dips and classes occurs exactly once, in the study's order, with every value equal", lost)
    return {"available": True, "files_compared": int((~missing).sum()), "files_closed": len(closed),
            "files_identical": int((result["status"] == "identical").sum()),
            "files_with_other_mask_area": int((moved_px > 0).sum()), "triplets_compared": len(results),
            "candidates_compared": sum(r["sites"] for r in results), **changes}
