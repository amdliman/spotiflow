"""A7 reference labels per stack, cached by source identity, depth, geometry and labeling version.

Each stack's labels are one Parquet file ``labels/<version>/<uuid>/<sim_id>.parquet`` with one row per accepted
center (``kind='peak'``: float ``row, col``, ``z``, ``I_G`` and the A7 ``ordinal``) and one row per ignored pixel
(``kind='ignore'``: integer ``row, col``). The file's key-value metadata records the per-depth ``dataPots`` digest,
the angle and the label version; a cached file whose key differs is recomputed, never reused.

Reference-derived content (peaks, strengths, ignore pixels) is used only for loss masks and evaluation. The detector
input never sees it. Geometry from acquisition alone (beam radius from the nominal angle, A7 edge rule) is
:func:`geometric_mask`.

.. code-block:: python

    table = stack_labels(cfg, layout, "uuid/sim_training.h5", alpha_mrad=2)
    peaks = table[table.kind == "peak"]
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bragg_spotiflow import a7
from bragg_spotiflow.config import Layout, json_sha256

LABEL_COLUMNS = ["depth_index", "kind", "ordinal", "row", "col", "z", "I_G"]


@lru_cache(maxsize=8)
def geometric_mask(alpha_mrad: float) -> np.ndarray:
    """A7's inclusive edge cut and strict beam cut at integer pixel centers: True where a center may be reported.

    Uses acquisition geometry only (nominal semiangle, 300 kV, 0.02 1/A), so it is valid at inference.

    .. code-block:: python

        m = geometric_mask(2.0)
        assert not m[134, 128] and m[135, 128] and not m[1, 100] and m[2, 100]
    """
    rows, cols = np.indices(a7.SHAPE)
    mask = a7.accepted_sites(rows.astype(np.float64), cols.astype(np.float64), a7.Z_MIN,
                             a7.direct_beam_radius_px(float(alpha_mrad)))
    mask.setflags(write=False)
    return mask


def label_key(rel_path: str, alpha_mrad: int, pots_digests: Sequence[str], version: str) -> str:
    """Cache key: SHA-256 of the stack path, angle, per-depth dataPots digests and the label version.

    .. code-block:: python

        label_key("u/s_training.h5", 2, digests, "a7-v1")
    """
    return json_sha256({"rel_path": rel_path, "alpha_mrad": int(alpha_mrad), "pots": list(pots_digests),
                        "version": version, "a7": {"options": a7.MAXIMA_OPTIONS, "z_min": a7.Z_MIN}})


def compute_stack_labels(pots: np.ndarray, qx: np.ndarray, qy: np.ndarray, alpha_mrad: float) -> pd.DataFrame:
    """A7 on every depth plane of a ``(256, 256, 25)`` potential stack.

    .. code-block:: python

        table = compute_stack_labels(f["dataPots"][()], f["qx"][()].ravel(), f["qy"][()].ravel(), 2)
    """
    parts = []
    for t in range(pots.shape[2]):
        plane = np.ascontiguousarray(pots[:, :, t])
        res = a7.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=float(alpha_mrad), energy_kV=a7.ENERGY_KV)
        p = res.peaks
        parts.append(pd.DataFrame({"depth_index": t, "kind": "peak", "ordinal": np.arange(len(p)),
                                   "row": p["row"].to_numpy(), "col": p["col"].to_numpy(),
                                   "z": p["z"].to_numpy(), "I_G": p["I_G"].to_numpy()}))
        ir, ic = np.nonzero(res.ignore_mask)
        parts.append(pd.DataFrame({"depth_index": t, "kind": "ignore", "ordinal": np.arange(len(ir)),
                                   "row": ir.astype(np.float64), "col": ic.astype(np.float64),
                                   "z": np.nan, "I_G": np.nan}))
    table = pd.concat(parts, ignore_index=True)
    table["depth_index"] = table["depth_index"].astype(np.int16)
    table["ordinal"] = table["ordinal"].astype(np.int32)
    return table[LABEL_COLUMNS]


def _label_path(layout: Layout, version: str, rel_path: str) -> Path:
    uuid, name = rel_path.split("/")
    return layout.labels / version / uuid / name.replace("_training.h5", ".parquet")


def stack_labels(cfg: Mapping[str, Any], layout: Layout, rel_path: str, alpha_mrad: int) -> pd.DataFrame:
    """Cached A7 labels of one stack; recomputed if absent or if the stored key differs from the source.

    .. code-block:: python

        table = stack_labels(cfg, layout, rel_path, 4)
    """
    version = cfg["a7"]["label_version"]
    path = _label_path(layout, version, rel_path)
    with h5py.File(Path(cfg["paths"]["data_root"]) / rel_path, "r") as f:
        pots = f["dataPots"][()]
        qx, qy = f["qx"][()].ravel(), f["qy"][()].ravel()
    digests = [hashlib.blake2b(np.ascontiguousarray(pots[:, :, t]).tobytes(), digest_size=8).hexdigest()
               for t in range(pots.shape[2])]
    key = label_key(rel_path, alpha_mrad, digests, version)
    if path.is_file():
        meta = pq.read_schema(path).metadata or {}
        if meta.get(b"label_key", b"").decode() == key:
            return pq.read_table(path).to_pandas()
    table = compute_stack_labels(pots, qx, qy, alpha_mrad)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    arrow = arrow.replace_schema_metadata({"label_key": key, "rel_path": rel_path, "alpha_mrad": str(alpha_mrad),
                                           "version": version, "pots_digests": ",".join(digests)})
    tmp = path.with_suffix(".tmp")
    pq.write_table(arrow, tmp, compression="zstd")
    tmp.replace(path)
    return table


def frame_positions(column: pd.Series, index: pd.Series) -> np.ndarray:
    """Position of each row's frame in ``index`` (``frame_id -> position``); -1 where the frame is absent.

    Fast for the categorical ``frame_id`` of :func:`split_labels` (maps categories once, then codes).

    .. code-block:: python

        pos = frame_positions(refs["frame_id"], pd.Series(np.arange(len(frames)), index=frames["frame_id"]))
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        per_cat = index.reindex(column.cat.categories).to_numpy(dtype=np.float64)
        codes = column.cat.codes.to_numpy()
        pos = np.where(codes >= 0, per_cat[np.maximum(codes, 0)], np.nan)
    else:
        pos = column.map(index).to_numpy(dtype=np.float64)
    return np.where(np.isnan(pos), -1, pos).astype(np.int64)


def _stack_job(args: tuple[Mapping[str, Any], Layout, str, int, np.ndarray, np.ndarray]
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg, layout, rel_path, alpha, depths, positions = args
    table = stack_labels(cfg, layout, rel_path, alpha)
    lookup = np.full(int(cfg["data"]["n_depths"]), -1, np.int64)
    lookup[depths] = positions
    pos = lookup[table["depth_index"].to_numpy()]
    kind = table["kind"].to_numpy()
    peak, ign = (kind == "peak") & (pos >= 0), (kind == "ignore") & (pos >= 0)
    peaks = pd.DataFrame({"_f": pos[peak].astype(np.int32),
                          "ordinal": table["ordinal"].to_numpy()[peak].astype(np.int32),
                          **{c: table[c].to_numpy(np.float64)[peak] for c in ("row", "col", "z", "I_G")}})
    ignore = pd.DataFrame({"_f": pos[ign].astype(np.int32), "row": table["row"].to_numpy()[ign].astype(np.int16),
                           "col": table["col"].to_numpy()[ign].astype(np.int16)})
    return peaks, ignore


def split_labels(cfg: Mapping[str, Any], layout: Layout, manifest: pd.DataFrame, split: str, workers: int = 1
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """References and ignore pixels of every frame of one split, in manifest frame order.

    ``frame_id`` is categorical (categories = the split's frame IDs in manifest order), so the training split
    (~24 M references, ~130 M ignore pixels) stays at a few GB.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``references``: ``frame_id, ordinal, row, col, z, I_G`` (A7 order inside each frame);
        ``ignore``: ``frame_id, row, col`` (int16 pixels).

    Raises
    ------
    PermissionError
        If ``split`` is ``test`` and the evaluation lock does not exist, or ``split`` is ``withheld``.

    .. code-block:: python

        refs, ignore = split_labels(cfg, layout, manifest, "train", workers=32)
    """
    if split == "withheld":
        raise PermissionError("withheld families are never labelled")
    if split == "test" and not layout.lock_path.is_file():
        raise PermissionError("test labels are opened only after the evaluation lock")
    frames = manifest[manifest["split"] == split].reset_index(drop=True)
    jobs = [(cfg, layout, rel, int(g["alpha_mrad"].iloc[0]), g["depth_index"].to_numpy(np.int64),
             g.index.to_numpy(np.int64)) for rel, g in frames.groupby("rel_path", sort=False)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_stack_job, jobs, chunksize=4))
    else:
        parts = [_stack_job(j) for j in jobs]
    dtype = pd.CategoricalDtype(frames["frame_id"].to_numpy())
    out = []
    for k, sort_cols in ((0, ["_f", "ordinal"]), (1, ["_f"])):
        table = pd.concat([p[k] for p in parts], ignore_index=True)
        f = table["_f"].to_numpy()
        # Stacks arrive in manifest order and depths in order, so the tables are normally already sorted.
        if np.any(np.diff(f) < 0):
            table = table.sort_values(sort_cols, kind="stable", ignore_index=True)
        table.insert(0, "frame_id", pd.Categorical.from_codes(table["_f"].to_numpy(), dtype=dtype))
        out.append(table.drop(columns="_f"))
    return out[0], out[1]
