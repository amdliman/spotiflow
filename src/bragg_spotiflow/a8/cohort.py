"""Labels of every eligible training and validation triplet, in parallel over specimens and resumable.

A *triplet* is one specimen (``uuid``) at one depth with exactly one map at each of 1, 2 and 4 mrad. One process
handles one specimen: it opens each of its three stacks once and reads ``dataPots``, the axes and the thickness list,
nothing else. Results of one specimen:

- ``sites/<uuid>.parquet``: peaks and unresolved sites (``z >= 3``), one list per triplet, eligibility per angle;
- ``ignore/<uuid>.npy``: ``(25 depths, 3 angles, 256, 32)`` packed ignore masks (``np.packbits`` along columns);
- ``frames/<uuid>.parquet``: counts and mask areas of each of its files, and the timing. It is written last and holds
  the key of its inputs, so a rerun keeps finished specimens and recomputes the others.

.. code-block:: python

    triplets, rejected = group_triplets(frames, catalog)
    summary = label_cohort(s, workers=64)
"""

from __future__ import annotations

import json
import resource
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import ANGLES, PEAK, UNRESOLVED, eligible_sites, frame_masks, label_mean, mean_plane
from bragg_spotiflow.a8.scoring import associate, band_counts
from bragg_spotiflow.a8.settings import Settings, check_access, digest_arrays, label_digest, process_pool
from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.data import _plane_digest, read_catalog
from bragg_spotiflow.labels import _label_path, compute_stack_labels, geometric_mask, label_key
from bragg_spotiflow.round2.sources import check_membership

# What became of an A7 center in the A8 list of the same file (association within 0.75 px, any A8 class).
A7_FATES = ("retained", "to_unresolved_score", "to_unresolved_shoulder", "to_background", "a8_ineligible",
            "no_a8_candidate")
SITE_TABLE = ["row", "col", "radius_px", "z", "I_G", "height", "ring_median", "ring_spread", "label", "reason",
              "separation_px", "dip"]


# ---------------------------------------------------------------------------------------------------------------------
# Triplets
# ---------------------------------------------------------------------------------------------------------------------


def group_triplets(frames: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exactly one map per angle for every ``(uuid, depth_index)``; everything else is rejected with its reason.

    A triplet is also rejected when its maps disagree on split, family or thickness, repeat a simulation, or when a
    catalog row differs from the unrotated 300 kV recipe. Nothing is ever substituted.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Triplets (``uuid, depth_index, thickness_A, split, family_id`` and ``frame_id_<a>``, ``rel_path_<a>``,
        ``pots_digest_<a>`` per angle) and rejected groups (``uuid, depth_index, split, reason``).

    .. code-block:: python

        triplets, rejected = group_triplets(manifest[manifest.split == "train"], read_catalog(cfg))
    """
    frames = frames.sort_values(["uuid", "depth_index", "alpha_mrad", "frame_id"]).reset_index(drop=True)
    recipe_ok = catalog.set_index("sim_id")["recipe_ok"]
    frames["recipe_ok"] = frames["sim_id"].map(recipe_ok).eq(True)
    keys = ["uuid", "depth_index"]
    g = frames.groupby(keys, sort=True)
    angles = g["alpha_mrad"].agg(tuple)
    problems = pd.DataFrame({
        "angles are not exactly 1, 2 and 4 mrad": angles != ANGLES,
        "maps disagree on the split": g["split"].nunique() != 1,
        "maps disagree on the family": g["family_id"].nunique() != 1,
        "maps disagree on the thickness": g["thickness_A"].nunique() != 1,
        "a simulation occurs twice": g["sim_id"].nunique() != g.size(),
        "catalog recipe is not the unrotated 300 kV recipe": ~g["recipe_ok"].all(),
    })
    bad = problems.any(axis=1)
    reasons = problems[bad].apply(lambda r: "; ".join(problems.columns[r.to_numpy(bool)]), axis=1)
    rejected = pd.DataFrame({"split": g["split"].first()[bad], "reason": reasons.astype(object)}).reset_index()
    good = frames.set_index(keys)[~bad.reindex(pd.MultiIndex.from_frame(frames[keys])).to_numpy()].reset_index()
    base = good.drop_duplicates(keys)[[*keys, "thickness_A", "split", "family_id"]].reset_index(drop=True)
    for a in ANGLES:
        part = good[good["alpha_mrad"] == a].set_index(keys)[["frame_id", "rel_path", "pots_digest"]]
        base = base.join(part.add_suffix(f"_{a}"), on=keys, validate="one_to_one")
    return base, rejected


def load_triplets(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verified manifest of the labelled splits, its triplets and the rejected groups.

    Raises
    ------
    RuntimeError
        If the manifest or split hashes differ from the recorded ones.

    .. code-block:: python

        frames, triplets, rejected = load_triplets(s)
    """
    manifest = pd.read_parquet(s.source.manifest_path)
    problems = check_membership(manifest, read_json(s.source.split_record), s.a8["source"])
    if problems:
        raise RuntimeError("; ".join(problems))
    frames = manifest[manifest["split"].isin(s.a8["splits"])].reset_index(drop=True)
    if s.a8.get("only_uuids"):                      # tests restrict the run to a few specimens
        frames = frames[frames["uuid"].isin(s.a8["only_uuids"])].reset_index(drop=True)
    triplets, rejected = group_triplets(frames, read_catalog(s.v2))
    return frames, triplets, rejected


# ---------------------------------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------------------------------


def read_potential(path: Path, depths: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """``dataPots`` (all depths, or the given ones only), both axes and the thickness list of one stack.

    .. code-block:: python

        stack = read_potential(root / rel_path, np.array([15]))
        stack["pots"].shape   # (256, 256, 1)
    """
    with h5py.File(path, "r") as f:
        pots = f["dataPots"]
        if pots.shape != (*a7.SHAPE, len(f["thicknesses"])) or pots.dtype != np.float32:
            raise ValueError(f"dataPots is {pots.dtype} {pots.shape}")
        data = pots[()] if depths is None else pots[:, :, depths]
        return {"pots": data, "qx": f["qx"][()].ravel(), "qy": f["qy"][()].ravel(), "thicknesses": f["thicknesses"][()]}


def read_specimen(s: Settings, triplets: pd.DataFrame, whole: bool) -> tuple[list[dict[str, np.ndarray]], list[str]]:
    """The three stacks of one specimen's triplets and the reasons why they do not fit together (empty if they do).

    ``whole=False`` reads only the requested depth planes; used for the reviewed test frames.

    .. code-block:: python

        stacks, problems = read_specimen(s, triplets[triplets.uuid == uuid], whole=True)
    """
    first = triplets.iloc[0]
    depths = triplets["depth_index"].to_numpy(np.int64)
    check_access(s, first["split"], first["uuid"], depths)
    root = Path(s.v2["paths"]["data_root"])
    stacks = [read_potential(root / first[f"rel_path_{a}"], None if whole else depths) for a in ANGLES]
    problems = []
    for a, stack in zip(ANGLES, stacks, strict=True):
        for axis in ("qx", "qy"):
            if not np.allclose(stack[axis], a7.EXPECTED_Q, rtol=0, atol=1e-9):
                problems.append(f"{axis} of the {a} mrad stack is not the 0.02 1/A grid with zero at pixel 128")
            if not np.array_equal(stack[axis], stacks[0][axis]):
                problems.append(f"{axis} differs between the 1 and {a} mrad stacks")
        if not np.array_equal(stack["thicknesses"], stacks[0]["thicknesses"]):
            problems.append(f"thickness list differs between the 1 and {a} mrad stacks")
        if not np.array_equal(stack["thicknesses"][depths], triplets["thickness_A"]):
            problems.append(f"thickness list of the {a} mrad stack differs from the manifest")
    return stacks, problems


def triplet_planes(stacks: Sequence[Mapping[str, np.ndarray]], position: int, triplet: Mapping[str, Any]
                   ) -> list[np.ndarray]:
    """The 1, 2 and 4 mrad planes at one stored depth position, checked against the manifest digests.

    Raises
    ------
    ValueError
        If a plane is not a valid A7 plane or its digest differs from the manifest.

    .. code-block:: python

        planes = triplet_planes(stacks, 15, triplets.iloc[15])
    """
    planes = []
    for a, stack in zip(ANGLES, stacks, strict=True):
        plane = np.ascontiguousarray(stack["pots"][:, :, position])
        a7.validate_plane(plane, stack["qx"], stack["qy"], a7.ENERGY_KV)
        if _plane_digest(plane) != triplet[f"pots_digest_{a}"]:
            raise ValueError(f"dataPots digest of the {a} mrad plane differs from the manifest")
        planes.append(plane)
    return planes


def a7_stack_table(s: Settings, triplets: pd.DataFrame, alpha: int, stack: Mapping[str, np.ndarray]
                   ) -> tuple[pd.DataFrame, bool]:
    """A7 labels of one stack from the read-only v2 cache, or computed in memory when the cache does not match.

    .. code-block:: python

        table, cached = a7_stack_table(s, triplets, 2, stacks[1])
    """
    rel, tag = triplets[f"rel_path_{alpha}"].iloc[0], s.v2["a7"]["label_version"]
    path = _label_path(s.source, tag, rel)
    digests = [_plane_digest(stack["pots"][:, :, t]) for t in range(stack["pots"].shape[2])]
    if path.is_file() and (pq.read_schema(path).metadata or {}).get(b"label_key", b"").decode() == label_key(
            rel, alpha, digests, tag):
        return pq.read_table(path).to_pandas(), True
    return compute_stack_labels(stack["pots"], stack["qx"], stack["qy"], alpha), False


# ---------------------------------------------------------------------------------------------------------------------
# One frame, one specimen
# ---------------------------------------------------------------------------------------------------------------------


def a7_fates(sites: pd.DataFrame, a7_rc: np.ndarray, alpha: int, radius: float) -> pd.DataFrame:
    """What became of every A7 center of one file (:data:`A7_FATES`), with partner, displacement and ambiguity.

    ``sites`` must hold every candidate, including background, so that a center that only lost score is told apart
    from one without any A8 candidate nearby.

    .. code-block:: python

        fates = a7_fates(sites, a7_peaks[["row", "col"]].to_numpy(), 4, 0.75)
    """
    partner, displacement, ambiguous = associate(a7_rc, sites[["row", "col"]].to_numpy(), radius)
    found = partner >= 0
    reason = np.where(found, sites["reason"].to_numpy()[partner] if len(sites) else 0, -1)
    eligible = np.zeros(len(partner), bool)
    if len(sites):
        eligible = found & eligible_sites(sites["row"], sites["col"], alpha)[partner]
    fate = np.select([~found, ~eligible, reason == 1, reason == 2, reason == 0],
                     ["no_a8_candidate", "a8_ineligible", "to_unresolved_score", "to_unresolved_shoulder",
                      "to_background"], "retained")
    return pd.DataFrame({"partner": partner, "displacement_px": displacement, "ambiguous": ambiguous, "fate": fate})


def frame_counts(s: Settings, sites: pd.DataFrame, a7_rc: np.ndarray, alpha: int) -> dict[str, Any]:
    """Counts of one file: labels, A7 correspondence, radial bands, close pairs and near-threshold sites.

    Bands use reference radii: the A8 center for A8 sites, the A7 center for A7 sites.

    .. code-block:: python

        frame_counts(s, sites, a7_rc, 1)["peaks"]
    """
    edges, dev, rule = s.a8["radial_edges_px"], s.a8["development"], s.a8["rule"]
    keep = eligible_sites(sites["row"], sites["col"], alpha)
    label, reason, radius = (sites[c].to_numpy() for c in ("label", "reason", "radius_px"))
    peak, unresolved = keep & (label == PEAK), keep & (label == UNRESOLVED)
    fates = a7_fates(sites, a7_rc, alpha, s.a8["association_px"])
    known = np.zeros(len(sites), bool)
    known[fates["partner"][fates["partner"] >= 0]] = True
    added = peak & ~known
    a7_radius = np.hypot(a7_rc[:, 0] - a7.CENTER[0], a7_rc[:, 1] - a7.CENTER[1])
    margin, z, dip = dev["near_threshold_margin"], sites["z"].to_numpy(), sites["dip"].to_numpy()
    near = keep & ((np.abs(z - rule["peak_z"]) <= margin) | (np.abs(z - rule["unresolved_z"]) <= margin)
                   | ((z >= rule["peak_z"]) & (np.abs(dip - rule["min_dip"]) <= margin)))
    out = {"a7": len(a7_rc), "peaks": int(peak.sum()), "unresolved": int(unresolved.sum()),
           "unresolved_score": int((keep & (reason == 1)).sum()),
           "unresolved_shoulder": int((keep & (reason == 2)).sum()), "close_peaks": int((keep & (reason == 4)).sum()),
           "added": int(added.sum()), "added_outer": int((added & (radius >= s.a8["outer_px"])).sum()),
           "near_threshold": int(near.sum()), "ambiguous_associations": int(fates["ambiguous"].sum())}
    out |= {f"a7_{f}": int((fates["fate"] == f).sum()) for f in A7_FATES}
    out["a7_moved_to_unresolved"] = out["a7_to_unresolved_score"] + out["a7_to_unresolved_shoulder"]
    out["a7_unsupported"] = out["a7_to_background"] + out["a7_no_a8_candidate"]
    for name, values in (("a7", a7_radius), ("a7_retained", a7_radius[fates["fate"] == "retained"]),
                         ("peaks", radius[peak]), ("added", radius[added]), ("unresolved", radius[unresolved])):
        out |= {f"{name}_band{k}": int(n) for k, n in enumerate(band_counts(values, edges))}
    return out


def specimen_paths(root: Path, uuid: str) -> tuple[Path, Path, Path]:
    """Site table, packed ignore masks and frame table of one specimen.

    .. code-block:: python

        sites, ignore, frames = specimen_paths(s.root, uuid)
    """
    return root / "sites" / f"{uuid}.parquet", root / "ignore" / f"{uuid}.npy", root / "frames" / f"{uuid}.parquet"


def specimen_key(digest: str, triplets: pd.DataFrame) -> str:
    """Key of one specimen's labels: rule, sources and library versions plus the identity of every input plane.

    .. code-block:: python

        specimen_key(label_digest(s), triplets[triplets.uuid == uuid])
    """
    columns = ["depth_index", "thickness_A", *(f"{c}_{a}" for a in ANGLES for c in ("frame_id", "pots_digest"))]
    return json_sha256({"labels": digest, "triplets": triplets[columns].to_dict("records")})


def label_specimen(args: tuple[Settings, pd.DataFrame, str]) -> dict[str, Any]:
    """Label every triplet of one specimen, write its three files and return its record.

    A stack-level inconsistency rejects all its triplets, a plane-level one only that triplet; both are logged.

    .. code-block:: python

        record = label_specimen((s, triplets[triplets.uuid == uuid], key))
    """
    s, triplets, key = args
    start = time.perf_counter()
    clock = dict.fromkeys(("read", "a7", "label", "masks", "compare", "write"), 0.0)
    uuid = triplets["uuid"].iloc[0]
    base = {"uuid": uuid, "split": triplets["split"].iloc[0]}
    try:
        stacks, problems = read_specimen(s, triplets, whole=True)
    except (OSError, KeyError, ValueError) as exc:
        stacks, problems = [], [f"unreadable: {type(exc).__name__}: {exc}"]
    clock["read"] = time.perf_counter() - start
    rejected, site_parts, frame_rows = [], [], []
    packed = np.zeros((int(s.v2["data"]["n_depths"]), len(ANGLES), a7.SHAPE[0], a7.SHAPE[1] // 8), np.uint8)
    tables = {}
    if not problems:
        t = time.perf_counter()
        for a, stack in zip(ANGLES, stacks, strict=True):
            table, cached = a7_stack_table(s, triplets, a, stack)
            tables[a] = (table, cached)
        clock["a7"] = time.perf_counter() - t
    for triplet in triplets.to_dict("records"):
        depth = int(triplet["depth_index"])
        if problems:
            rejected.append(base | {"depth_index": depth, "reason": "; ".join(problems)})
            continue
        t0 = time.perf_counter()
        try:
            sites = label_mean(mean_plane(triplet_planes(stacks, depth, triplet)), s.a8["rule"])
        except ValueError as exc:
            rejected.append(base | {"depth_index": depth, "reason": str(exc)})
            continue
        t1 = time.perf_counter()
        clock["label"] += t1 - t0
        eligible = {}
        for k, a in enumerate(ANGLES):
            t2 = time.perf_counter()
            strict, study = frame_masks(sites, a, s.a8["rule"]["ignore_radius_px"])
            packed[depth, k] = np.packbits(strict, axis=1)
            t3 = time.perf_counter()
            # Empty for a plane without any A7 center or ignored pixel (a simulated slice without atoms).
            reference = tables[a][0][tables[a][0]["depth_index"] == depth]
            a7_rc = reference.loc[reference["kind"] == "peak", ["row", "col"]].to_numpy(np.float64)
            old = reference.loc[reference["kind"] == "ignore", ["row", "col"]].to_numpy(np.int64)
            geometry = geometric_mask(a)
            frame_rows.append(base | {
                "depth_index": depth, "thickness_A": int(triplet["thickness_A"]), "alpha_mrad": a,
                "frame_id": triplet[f"frame_id_{a}"], "family_id": triplet["family_id"],
                "candidates": len(sites), "background": int((sites["label"] == 0).sum()),
                **frame_counts(s, sites, a7_rc, a), "eligible_px": int(geometry.sum()),
                "ignored_px": int(strict.sum()), "ignored_px_study_geometry": int(study.sum()),
                "a7_ignored_px": int(geometry[old[:, 0], old[:, 1]].sum()), "a7_from_cache": tables[a][1]})
            eligible[f"eligible_{a}mrad"] = eligible_sites(sites["row"], sites["col"], a)
            clock["masks"] += t3 - t2
            clock["compare"] += time.perf_counter() - t3
        stored = sites["label"].to_numpy() > 0
        # Pixel index of the nearest pixel: unique within a triplet and independent of the candidate order.
        pixel = sites["pixel_row"].to_numpy() * a7.SHAPE[1] + sites["pixel_col"].to_numpy()
        neighbor = sites["neighbor"].to_numpy()
        table = pd.DataFrame({"depth_index": np.int16(depth), "site": pixel.astype(np.int32),
                              "order": np.arange(len(sites), dtype=np.int32)})
        table[SITE_TABLE] = sites[SITE_TABLE]
        table["neighbor_site"] = np.where(neighbor >= 0, pixel[neighbor], -1).astype(np.int32)
        site_parts.append(table.assign(**eligible)[stored])
    t4 = time.perf_counter()
    sites_path, ignore_path, frames_path = specimen_paths(s.root, uuid)
    all_sites = pd.concat(site_parts, ignore_index=True) if site_parts else pd.DataFrame()
    content = digest_arrays(packed, *(all_sites[c].to_numpy() for c in all_sites))
    tmp = ignore_path.with_suffix(".tmp.npy")
    np.save(tmp, packed)
    tmp.replace(ignore_path)
    _write_table(all_sites, sites_path, {"key": key})
    clock["write"] = time.perf_counter() - t4
    record = base | {"triplets": len(triplets), "rejected": rejected, "content_sha256": content, "seconds": clock,
                     "busy_s": time.perf_counter() - start, "bytes_read": sum(x["pots"].nbytes for x in stacks),
                     "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    _write_table(pd.DataFrame(frame_rows), frames_path, {"key": key, "record": json.dumps(record)})
    return record


def _write_table(table: pd.DataFrame, path: Path, metadata: Mapping[str, str]) -> None:
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    arrow = arrow.replace_schema_metadata({**(arrow.schema.metadata or {}), **metadata})
    tmp = path.with_suffix(".tmp")
    pq.write_table(arrow, tmp, compression="zstd")
    tmp.replace(path)


def finished_record(root: Path, uuid: str, key: str) -> dict[str, Any] | None:
    """The saved record of a specimen whose files exist and belong to ``key``; otherwise None.

    .. code-block:: python

        finished_record(s.root, uuid, key) is not None
    """
    sites, ignore, frames = specimen_paths(root, uuid)
    if not (sites.is_file() and ignore.is_file() and frames.is_file()):
        return None
    metadata = pq.read_schema(frames).metadata or {}
    if metadata.get(b"key") != key.encode() or (pq.read_schema(sites).metadata or {}).get(b"key") != key.encode():
        return None
    return json.loads(metadata[b"record"])


# ---------------------------------------------------------------------------------------------------------------------
# Whole cohort
# ---------------------------------------------------------------------------------------------------------------------


def label_cohort(s: Settings, workers: int) -> dict[str, Any]:
    """Label all triplets of the configured splits, reuse finished specimens, and write the cohort tables.

    Writes ``tables/frames.parquet`` (one row per file), ``tables/triplets.parquet``, ``tables/rejected.csv`` and
    ``labels.json`` with coverage, content digest and the runtime profile.

    .. code-block:: python

        label_cohort(s, workers=64)["triplets_labelled"]
    """
    for name in ("sites", "ignore", "frames", "tables"):
        (s.root / name).mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    frames, triplets, rejected = load_triplets(s)
    digest = label_digest(s)
    groups = [(u, g.reset_index(drop=True)) for u, g in triplets.groupby("uuid", sort=True)]
    keys = {u: specimen_key(digest, g) for u, g in groups}
    records = {u: finished_record(s.root, u, keys[u]) for u, _ in groups}
    todo = [(s, g, keys[u]) for u, g in groups if records[u] is None]
    # One specimen per task: each stack is opened once, and tasks stay short enough to balance.
    pool_start = time.perf_counter()
    if workers > 1 and len(todo) > 1:
        with process_pool(min(workers, len(todo))) as pool:
            fresh = list(pool.map(label_specimen, todo, chunksize=1))
    else:
        fresh = [label_specimen(job) for job in todo]
    pool_wall = time.perf_counter() - pool_start
    records.update({r["uuid"]: r for r in fresh})
    failures = [r for rec in records.values() for r in rec["rejected"]]
    rejected = pd.concat([rejected, pd.DataFrame(failures, columns=["uuid", "split", "depth_index", "reason"])],
                         ignore_index=True)
    rejected.to_csv(s.root / "tables" / "rejected.csv", index=False)
    triplets.to_parquet(s.root / "tables" / "triplets.parquet", index=False)
    table = pd.concat([pq.read_table(specimen_paths(s.root, u)[2]).to_pandas() for u, _ in groups], ignore_index=True)
    # Manifest order, which is also the order of the v2 input caches.
    order = pd.Series(np.arange(len(frames)), index=frames["frame_id"])
    table = table.iloc[np.argsort(table["frame_id"].map(order).to_numpy())].reset_index(drop=True)
    table.to_parquet(s.root / "tables" / "frames.parquet", index=False)
    used = min(workers, len(todo)) if todo else 0
    busy = sum(r["busy_s"] for r in fresh)
    summary = {
        "label_sha256": digest, "specimens": len(groups), "triplets": len(triplets),
        "triplets_labelled": len(table) // len(ANGLES), "triplets_rejected": len(rejected),
        "frames_in_splits": len(frames), "frames_labelled": len(table),
        "content_sha256": json_sha256({u: records[u]["content_sha256"] for u in sorted(records)}),
        "profile": {"wall_s": round(time.perf_counter() - start, 2), "pool_wall_s": round(pool_wall, 2),
                    "workers": used, "specimens_computed": len(fresh), "specimens_reused": len(groups) - len(fresh),
                    "worker_busy_s": round(busy, 2),
                    "parallel_efficiency": round(busy / (pool_wall * used), 3) if used else None,
                    "triplets_per_s": round(sum(r["triplets"] for r in fresh) / pool_wall, 2) if fresh else None,
                    "gigabytes_read": round(sum(r["bytes_read"] for r in fresh) / 1e9, 3),
                    "worker_max_rss_mb": round(max((r["max_rss_mb"] for r in fresh), default=0.0), 1),
                    "worker_seconds_by_step": {k: round(sum(r["seconds"][k] for r in fresh), 2)
                                               for k in ("read", "a7", "label", "masks", "compare", "write")}}}
    if len(table) == 0:
        raise RuntimeError("no triplet could be labelled")
    write_json(s.root / "labels.json", summary)
    return summary


def clear_partial_files(root: Path) -> None:
    """Remove temporary files left in this run by an interrupted job.

    .. code-block:: python

        clear_partial_files(s.root)
    """
    for name in ("sites", "ignore", "frames"):
        for path in (root / name).glob("*.tmp*"):
            path.unlink()
    shutil.rmtree(root / "package.tmp", ignore_errors=True)
