"""Verification of the saved v2 caches before Round 2 uses them: membership, inputs, labels and source files.

.. code-block:: python

    problems = check_membership(manifest, read_json(layout.split_record), s.r2["source"])
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bragg_spotiflow.config import frame_table_sha256, read_json
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS, _plane_digest
from bragg_spotiflow.inputs import frame_order_sha256, log_window
from bragg_spotiflow.labels import _label_path, label_key
from bragg_spotiflow.round2.settings import Settings


def check_membership(manifest: pd.DataFrame, record: Mapping[str, Any], expected: Mapping[str, Any]) -> list[str]:
    """Problems with split membership: hashes against the stored record and the expected v2 values, counts, overlap.

    .. code-block:: python

        assert not check_membership(manifest, read_json(layout.split_record), s.r2["source"])
    """
    problems = []
    ordered = manifest.sort_values("frame_id")
    split_sha = frame_table_sha256(ordered, MANIFEST_HASH_COLUMNS)
    manifest_sha = frame_table_sha256(ordered, list(ordered.columns))
    for name, got, stored in (("split", split_sha, record["split_sha256"]),
                              ("manifest", manifest_sha, record["manifest_sha256"])):
        want = expected.get(f"{name}_sha256")
        if got != stored or (want and got != want):
            problems.append(f"{name} hash {got[:12]} differs from the record {stored[:12]} or the v2 value {want}")
    for key, column in (("frames", None), ("families", "family_id")):
        for split, want in (expected.get(key) or {}).items():
            sub = manifest[manifest["split"] == split]
            got = len(sub) if column is None else sub[column].nunique()
            if got != want:
                problems.append(f"{split}: {got} {key}, expected {want}")
    scored = manifest[manifest["split"] != "withheld"]
    if (scored.groupby("family_id")["split"].nunique() > 1).any():
        problems.append("a family occurs in two splits")
    return problems


def check_stack(args: tuple[str, str, pd.DataFrame, str, np.ndarray, str, float, float, str, int]) -> list[str]:
    """Problems of one stack: plane digests, cached input rows against ``dataMeas``, and the label-cache key.

    A swapped or shifted frame changes a digest or a cached window, so either comparison catches it.

    .. code-block:: python

        check_stack((root, rel, frames, inputs_path, positions, label_path, offset, ceiling, version, alpha))
    """
    root, rel, frames, inputs_path, positions, label_path, offset, ceiling, version, alpha = args
    problems = []
    with h5py.File(Path(root) / rel, "r") as f:
        meas, pots = f["dataMeas"][()], f["dataPots"][()]
    cache = np.load(inputs_path, mmap_mode="r")
    for (_, row), pos in zip(frames.iterrows(), positions, strict=True):
        t = int(row["depth_index"])
        plane = np.ascontiguousarray(meas[:, :, t])
        if _plane_digest(plane) != row["meas_digest"]:
            problems.append(f"{row['frame_id']}: dataMeas digest differs")
        if _plane_digest(pots[:, :, t]) != row["pots_digest"]:
            problems.append(f"{row['frame_id']}: dataPots digest differs")
        if not np.array_equal(np.asarray(cache[pos]), log_window(plane, offset, ceiling)):
            problems.append(f"{row['frame_id']}: cached input is not this frame's window")
    digests = [_plane_digest(pots[:, :, t]) for t in range(pots.shape[2])]
    key = label_key(rel, alpha, digests, version)
    if not Path(label_path).is_file() or (pq.read_schema(label_path).metadata or {}).get(b"label_key") != key.encode():
        problems.append(f"{rel}: label cache missing or for other data")
    return problems


def verify_sources(s: Settings, splits: tuple[str, ...] = ("train", "validation"), workers: int = 8,
                   sample: int | None = None) -> dict[str, Any]:
    """Check the v2 manifest, input caches and label caches against the original files; raises on any problem.

    ``sample`` restricts the per-stack check to every n-th stack such that about ``sample`` stacks are read. Test
    stacks are read only after the Round 2 lock.

    Raises
    ------
    PermissionError
        If ``test`` is requested before the lock.
    RuntimeError
        Listing the first problems found.

    .. code-block:: python

        verify_sources(s, workers=64)["stacks"]
    """
    layout, cfg = s.layout, s.v2
    if "withheld" in splits or ("test" in splits and not layout.lock_path.is_file()):
        raise PermissionError("withheld frames stay closed; test frames open after the Round 2 lock")
    manifest = pd.read_parquet(layout.manifest_path)
    problems = check_membership(manifest, read_json(layout.split_record), s.r2["source"])
    jobs = []
    for split in splits:
        frames = manifest[manifest["split"] == split].reset_index(drop=True)
        if read_json(layout.inputs / f"{split}.json")["frame_order_sha256"] != frame_order_sha256(frames):
            problems.append(f"{split}: input cache order differs from the manifest")
            continue
        for rel, g in frames.groupby("rel_path", sort=True):
            jobs.append((cfg["paths"]["data_root"], rel, g[["frame_id", "depth_index", "meas_digest", "pots_digest"]],
                         str(layout.inputs / f"{split}.f32"), g.index.to_numpy(),
                         str(_label_path(layout, cfg["a7"]["label_version"], rel)), cfg["inputs"]["log_offset"],
                         cfg["inputs"]["log_ceiling"], cfg["a7"]["label_version"], int(g["alpha_mrad"].iloc[0])))
    if sample is not None:
        jobs = jobs[:: max(1, len(jobs) // sample)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(check_stack, jobs, chunksize=4))
    else:
        found = [check_stack(j) for j in jobs]
    problems += [p for ps in found for p in ps]
    if problems:
        raise RuntimeError(f"{len(problems)} problems in the v2 sources: " + "; ".join(problems[:5]))
    return {"splits": list(splits), "stacks": len(jobs), "sampled": sample is not None,
            "split_sha256": read_json(layout.split_record)["split_sha256"],
            "manifest_sha256": read_json(layout.split_record)["manifest_sha256"], "problems": 0}
