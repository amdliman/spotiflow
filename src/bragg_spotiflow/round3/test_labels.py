"""A8 labels of the project test split, made only after the shared lock, in an evaluation-only folder.

The frozen rule functions, configuration and cache writer of :mod:`bragg_spotiflow.a8` are called unchanged; a changed
source file or library changes the label digest and stops the stage. The A8 run itself is not touched. No A7 label is
read or computed.

.. code-block:: python

    build_test_labels(s, workers=64)["peaks"]
    load_labels(s, "test")
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow.a8 import settings as A8
from bragg_spotiflow.a8.cohort import group_triplets, read_potential, specimen_paths, triplet_planes
from bragg_spotiflow.a8.rule import ANGLES, PEAK, UNRESOLVED, eligible_sites, frame_masks, label_mean, mean_plane
from bragg_spotiflow.a8.training_cache import build_split
from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.data import read_catalog
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.round3.frames import cache_directory, load_manifest, split_frames, verify_cache
from bragg_spotiflow.round3.settings import Settings, require_open


def _label_specimen(job: tuple[str, dict[str, Any], str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Label every triplet of one specimen and write its site table and packed ignore masks; returns frame counts."""
    data_root, rule, out, triplets = job
    first, uuid = triplets.iloc[0], triplets["uuid"].iloc[0]
    stacks = [read_potential(Path(data_root) / first[f"rel_path_{a}"]) for a in ANGLES]
    for a, stack in zip(ANGLES, stacks, strict=True):
        if not np.array_equal(stack["thicknesses"][triplets["depth_index"].to_numpy()], triplets["thickness_A"]):
            raise ValueError(f"{uuid}: thickness list of the {a} mrad stack differs from the manifest")
    packed = np.zeros((stacks[0]["pots"].shape[2], len(ANGLES), a7.SHAPE[0], a7.SHAPE[1] // 8), np.uint8)
    tables, rows = [], []
    for triplet in triplets.to_dict("records"):
        depth = int(triplet["depth_index"])
        # triplet_planes checks the axes, the values and the digest of every plane against the manifest.
        sites = label_mean(mean_plane(triplet_planes(stacks, depth, triplet)), rule)
        sites = sites[sites["label"].isin([PEAK, UNRESOLVED])].reset_index(drop=True)
        for k, a in enumerate(ANGLES):
            keep = eligible_sites(sites["row"], sites["col"], a)
            sites[f"eligible_{a}mrad"] = keep
            packed[depth, k] = np.packbits(frame_masks(sites, a, rule["ignore_radius_px"])[0], axis=1)
            rows.append({"frame_id": triplet[f"frame_id_{a}"], "peaks": int((keep & (sites["label"] == PEAK)).sum()),
                         "unresolved": int((keep & (sites["label"] == UNRESOLVED)).sum())})
        tables.append(sites.assign(depth_index=depth))
    sites_path, ignore_path, _ = specimen_paths(Path(out), uuid)
    pd.concat(tables, ignore_index=True).to_parquet(sites_path, index=False, compression="zstd")
    np.save(ignore_path, packed)
    return rows


def build_test_labels(s: Settings, workers: int) -> dict[str, Any]:
    """Label the test split with the frozen rule; a finished, verified cache is kept.

    Raises
    ------
    PermissionError
        Before the shared lock.
    RuntimeError
        If the rule, its code or its libraries differ from the frozen A8 run, or a triplet cannot be labelled.

    .. code-block:: python

        build_test_labels(s, 64)
    """
    require_open(s, "test")
    frames, root = split_frames(load_manifest(s), "test"), s.layout.test_labels
    if (cache_directory(s, "test") / "cache.json").is_file():
        return verify_cache(s, "test", frames)
    a8 = A8.load_settings()
    digest = A8.label_digest(a8)
    if digest != s.r3["a8"]["label_sha256"]:
        raise RuntimeError("the A8 rule, its code or its libraries differ from the frozen training labels")
    triplets, rejected = group_triplets(frames, read_catalog(s.v2))
    if len(rejected):
        raise RuntimeError(f"{len(rejected)} test triplets cannot be labelled: {rejected['reason'].iloc[0]}")
    for name in ("sites", "ignore"):
        (root / name).mkdir(parents=True, exist_ok=True)
    jobs = [(s.v2["paths"]["data_root"], a8.a8["rule"], str(root), t) for _, t in triplets.groupby("uuid", sort=True)]
    with A8.process_pool(workers) as pool:
        table = pd.DataFrame([r for rows in pool.map(_label_specimen, jobs) for r in rows])
    write_json(root / "labels.json", {"label_sha256": digest, "content_sha256": json_sha256(
        table.sort_values("frame_id").to_dict("list")), "triplets": len(triplets), "lock": read_json(
        s.layout.lock_path)["content_sha256"], "frame_order_sha256": frame_order_sha256(frames),
        "scope": "evaluation only; never read by training, calibration or selection"})
    build_split(replace(a8, root=root), "test", frames, table, threads=min(workers, 16))
    return verify_cache(s, "test", frames)
