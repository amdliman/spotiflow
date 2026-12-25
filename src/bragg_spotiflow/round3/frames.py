"""Verified A8 labels as split tables, raw diffraction planes and probes, and fixed frame selections.

``Labels`` presents one A8 cache in the shape the shared metrics expect: ``references`` (``frame_id, ordinal, row, col,
z, I_G``, brightest first as in the A8 site table) and ``unresolved`` (with its reason). ``ordinal`` is the stable
position of a center within its frame and breaks every tie.

.. code-block:: python

    labels = load_labels(s, "validation")
    labels.references.groupby("frame").size(), labels.unresolved["reason"].value_counts()
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from bragg_spotiflow.a8.training_cache import ARRAYS, LabelCache
from bragg_spotiflow.config import json_sha256, read_json, sha256_file
from bragg_spotiflow.data import _plane_digest
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.round2.sources import check_membership
from bragg_spotiflow.round3.settings import SPLITS, Settings, require_open

# Mismatched-probe control, as in the 16_ModelComparison audit: a clearly different convergence angle.
WRONG_ALPHA = {1: 4, 2: 4, 4: 1}


def load_manifest(s: Settings) -> pd.DataFrame:
    """The frozen frame manifest after checking its hashes, frame and family counts and family disjointness.

    Raises
    ------
    RuntimeError
        On any difference from the recorded split.

    .. code-block:: python

        load_manifest(s)["split"].value_counts()
    """
    manifest = pd.read_parquet(s.layout.manifest_path)
    problems = check_membership(manifest, read_json(s.layout.split_record), s.r3["source"])
    if problems:
        raise RuntimeError("; ".join(problems))
    return manifest


def split_frames(manifest: pd.DataFrame, split: str) -> pd.DataFrame:
    """Frames of one split in manifest order with ``frame`` (position) and ``family`` (index of the sorted families).

    Raises
    ------
    PermissionError
        For the withheld families.

    .. code-block:: python

        split_frames(manifest, "validation")[["frame", "frame_id", "family"]]
    """
    if split not in SPLITS:
        raise PermissionError(f"{split} families stay closed")
    frames = manifest[manifest["split"] == split].reset_index(drop=True)
    families = sorted(frames["family_id"].unique())
    return frames.assign(frame=np.arange(len(frames)),
                         family=frames["family_id"].map({f: i for i, f in enumerate(families)}).astype(np.int64))


@dataclass
class Labels:
    """A8 labels of one split: frames, accepted centers, unresolved sites and the cache they came from.

    .. code-block:: python

        labels = load_labels(s, "train")
        labels.cache.frame(0)
    """

    split: str
    frames: pd.DataFrame
    references: pd.DataFrame
    unresolved: pd.DataFrame
    cache: LabelCache


def cache_directory(s: Settings, split: str) -> Path:
    """Folder of a split's label cache: the A8 run for training and validation, Round 3's own folder for test.

    .. code-block:: python

        cache_directory(s, "validation")
    """
    return (s.layout.test_labels if split == "test" else s.a8_root) / "training_cache" / split


def verify_cache(s: Settings, split: str, frames: pd.DataFrame) -> dict[str, Any]:
    """Check a label cache against its record, the frozen rule and the frame order; returns the record.

    Raises
    ------
    RuntimeError
        If a file, the rule digest, the frame order or the coverage differs.

    .. code-block:: python

        verify_cache(s, "train", split_frames(manifest, "train"))["peaks"]
    """
    folder = cache_directory(s, split)
    record = read_json(folder / "cache.json")
    with ThreadPoolExecutor(8) as pool:
        digests = dict(zip(ARRAYS, pool.map(lambda k: sha256_file(folder / f"{k}.npy"), ARRAYS), strict=True))
    problems = [f"{k}.npy changed" for k, v in digests.items() if record["sha256"][k] != v]
    if s.r3["a8"]["label_sha256"] and record["label_sha256"] != s.r3["a8"]["label_sha256"]:
        problems.append("labels were made by another rule or code version")
    if split != "test" and s.r3["a8"]["content_sha256"] and (
            record["labels_content_sha256"] != s.r3["a8"]["content_sha256"]):
        problems.append("label content differs from the frozen A8 run")
    if record["frame_order_sha256"] != frame_order_sha256(frames):
        problems.append("frame order differs from the manifest")
    if record["frames_with_labels"] != len(frames):
        problems.append(f"{len(frames) - record['frames_with_labels']} frames without labels")
    if problems:
        raise RuntimeError(f"A8 {split} cache: " + "; ".join(problems))
    return record


def load_labels(s: Settings, split: str, frames: pd.DataFrame | None = None) -> Labels:
    """A8 labels of an open split as tables (the arrays were verified once by the ``checks`` stage).

    .. code-block:: python

        labels = load_labels(s, "validation")
    """
    require_open(s, split)
    if frames is None:
        frames = split_frames(load_manifest(s), split)
    cache = LabelCache(cache_directory(s, split))
    if cache.record["frame_order_sha256"] != frame_order_sha256(frames):
        raise RuntimeError(f"A8 {split} cache order differs from the manifest")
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
    unresolved = table("unresolved", {"reason": np.asarray(cache.array("unresolved_reason"))})
    return Labels(split, frames, references, unresolved, cache)


def take_frames(labels: Labels, positions: Sequence[int]) -> Labels:
    """The same labels restricted to some frames, renumbered in the given (ascending) order; keeps family indices.

    .. code-block:: python

        panel = take_frames(labels, [0, 5, 9])
    """
    positions = np.asarray(positions, dtype=np.int64)
    if np.any(np.diff(positions) <= 0):
        raise ValueError("frame positions must be strictly ascending")
    lookup = np.full(len(labels.frames), -1, np.int64)
    lookup[positions] = np.arange(len(positions))
    frames = labels.frames.iloc[positions].reset_index(drop=True).assign(frame=np.arange(len(positions)))

    def keep(table: pd.DataFrame) -> pd.DataFrame:
        new = lookup[table["frame"].to_numpy()]
        out = table[new >= 0].reset_index(drop=True)
        return out.assign(frame=new[new >= 0].astype(np.int32))

    return Labels(labels.split, frames, keep(labels.references), keep(labels.unresolved), labels.cache)


# ---------------------------------------------------------------------------------------------------------------------
# Raw planes for FCU-Net and the examples
# ---------------------------------------------------------------------------------------------------------------------


def read_raw(s: Settings, frames: pd.DataFrame, keys: Iterable[str] = ("dataMeas",), threads: int = 8
             ) -> dict[str, np.ndarray]:
    """Original linear planes ``(n, 256, 256)`` of open frames, checked against the manifest digests, and the probes.

    Nothing is clipped, scaled or transposed. ``dataProbe`` is returned per frame as stored in the frame's own file.

    Raises
    ------
    PermissionError
        For closed splits.
    ValueError
        If a plane differs from the manifest digest or is not finite.

    .. code-block:: python

        raw = read_raw(s, panel.frames, ("dataMeas", "dataPots"))
        raw["dataMeas"].shape, raw["dataProbe"].shape
    """
    for split in frames["split"].unique():
        require_open(s, split)
    keys = tuple(keys)
    out = {k: np.empty((len(frames), 256, 256), np.float32) for k in (*keys, "dataProbe")}
    digest = {"dataMeas": "meas_digest", "dataPots": "pots_digest"}
    root = Path(s.v2["paths"]["data_root"])

    def work(item: tuple[str, np.ndarray]) -> None:
        rel, rows = item
        with h5py.File(root / rel, "r") as f:
            probe = f["dataProbe"][()]
            stacks = {k: f[k][()] for k in keys}
        for i in rows:
            row = frames.iloc[i]
            out["dataProbe"][i] = probe
            for k, stack in stacks.items():
                plane = np.ascontiguousarray(stack[:, :, int(row["depth_index"])])
                if _plane_digest(plane) != row[digest[k]] or not np.isfinite(plane).all():
                    raise ValueError(f"{row['frame_id']}: {k} differs from the manifest or is not finite")
                out[k][i] = plane

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, frames.groupby("rel_path", sort=False).indices.items()))
    return out


def probes_by_angle(s: Settings, manifest: pd.DataFrame) -> dict[int, np.ndarray]:
    """The probe of each convergence angle, from the first validation file of that angle.

    .. code-block:: python

        probes_by_angle(s, manifest)[2].max()   # 1.0
    """
    frames = manifest[manifest["split"] == "validation"].drop_duplicates("alpha_mrad")
    root = Path(s.v2["paths"]["data_root"])
    out = {}
    for row in frames.itertuples():
        with h5py.File(root / row.rel_path, "r") as f:
            out[int(row.alpha_mrad)] = f["dataProbe"][()]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Fixed selections
# ---------------------------------------------------------------------------------------------------------------------


def hashed(frame_ids: Iterable[str], text: str) -> np.ndarray:
    """A sort key per frame that depends on its ID and a fixed text only.

    .. code-block:: python

        np.argsort(hashed(frames.frame_id, "round3-panel"))
    """
    return np.array([json_sha256([text, str(f)]) for f in frame_ids])


def cell_panel(labels: Labels, thicknesses: Sequence[int], per_cell: int, text: str) -> np.ndarray:
    """Positions of a fixed panel: every angle and thickness, half ordinary and half crowded frames.

    In each cell one half comes from the most crowded quarter (accepted A8 centers) and the other from the rest,
    chosen by ID hash and from different families where possible.

    .. code-block:: python

        cell_panel(validation, [20, 260, 500], 2, "round3-fcunet-panel")
    """
    count = np.bincount(labels.references["frame"], minlength=len(labels.frames))
    f = labels.frames.assign(count=count, key=hashed(labels.frames["frame_id"], text))
    chosen, used = [], set()
    for (_, _), cell in f[f["thickness_A"].isin(thicknesses)].groupby(["alpha_mrad", "thickness_A"]):
        cell = cell.sort_values("key")
        crowded = cell["count"] >= cell["count"].quantile(0.75)
        for k in range(per_cell):
            part = cell[crowded if k % 2 else ~crowded]
            part = part[~part["frame"].isin(chosen)]
            fresh = part[~part["family"].isin(used)]
            row = (fresh if len(fresh) else part).iloc[0]
            chosen.append(int(row["frame"]))
            used.add(int(row["family"]))
    return np.sort(np.asarray(chosen, np.int64))
