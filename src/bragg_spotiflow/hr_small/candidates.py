"""Every candidate that the A8 rule considered on the validation views, also those that it did not keep as a site.

The labels keep accepted and unresolved sites only. For the inspection of bright unmatched detections it matters
whether a weaker candidate lies there, so this step runs the pinned finder again on the same three verified potential
planes and saves all its candidates with their continuous score in a table of its own. The table is written before any
prediction exists. Only the module ``unmatched`` reads it: labels, masks, training and scores do not depend on it.

.. code-block:: python

    keep_candidates(s, workers=64)["below_3"]
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.a8.rule import LABELS, PEAK, UNRESOLVED, eligible_sites, label_mean, mean_plane
from bragg_spotiflow.hr_small.settings import HRStudy, receipt, write_receipt
from bragg_spotiflow.rotated.integrity import start_worker
from bragg_spotiflow.round7 import integrity as I7
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table

SHOULDER = 2                                      # reason of a strong candidate on the shoulder of a brighter one


def path(s: HRStudy) -> Path:
    """The table of all candidates, apart from labels and references.

    .. code-block:: python

        path(s).name        # 'candidates.parquet'
    """
    return s.layout.root / "analysis" / "candidates.parquet"


def table_of(sites: pd.DataFrame, child: str, depth: int) -> pd.DataFrame:
    """All candidates of one view and depth: position, score, class, shoulder flag and eligibility at every angle.

    .. code-block:: python

        table_of(label_mean(mean, s.rule), "child", 3)["z"].min()        # may lie far below 3
    """
    return pd.DataFrame({
        "child_uuid": child, "depth_index": np.int16(depth), "row": sites["row"].to_numpy(np.float64),
        "col": sites["col"].to_numpy(np.float64), "z": sites["z"].to_numpy(np.float64),
        "label": sites["label"].to_numpy(np.int8), "reason": sites["reason"].to_numpy(np.int8),
        "shoulder": sites["reason"].to_numpy() == SHOULDER,
        **{f"eligible_{a}mrad": eligible_sites(sites["row"], sites["col"], a) for a in ANGLES}})


def view_candidates(item: tuple[str, str, Sequence[str], Sequence[Sequence[str]]]) -> pd.DataFrame:
    """The candidates of all depths of one view from its three potential stacks (a pool task).

    Raises
    ------
    RuntimeError
        If a plane is not the one that was labelled.

    .. code-block:: python

        view_candidates(("rotated_main", child, files, digests))
    """
    root, child, files, digests = item
    s, guard = I7.WORKER["s"], I7.WORKER["guard"]
    stacks = [guard.read(root, f, ("dataPots",), "labels")["dataPots"] for f in files]
    tables = []
    for depth, known in enumerate(digests):
        planes = [np.ascontiguousarray(p[:, :, depth]) for p in stacks]
        if [I7._plane_digest(p) for p in planes] != list(known):
            raise RuntimeError(f"{child} depth {depth}: a potential plane changed since the integrity scan")
        tables.append(table_of(label_mean(mean_plane(planes), s.rule), child, depth))
    return pd.concat(tables, ignore_index=True)


def disagreements(candidates: pd.DataFrame, frames: pd.DataFrame) -> list[str]:
    """Frames whose accepted or unresolved sites are not as many as in the labels.

    .. code-block:: python

        disagreements(candidates, primary)        # []
    """
    out = []
    for a in ANGLES:
        own = candidates[candidates[f"eligible_{a}mrad"]].groupby(["child_uuid", "depth_index"])["label"]
        rows = frames[frames["alpha_mrad"] == a].set_index(["child_uuid", "depth_index"])
        for column, code in (("peaks", PEAK), ("unresolved", UNRESOLVED)):
            count = own.agg(lambda v, c=code: int((v == c).sum())).reindex(rows.index, fill_value=0)
            out += rows.loc[count != rows[column], "frame_id"].tolist()
    return out


def keep_candidates(s: HRStudy, workers: int) -> dict[str, Any]:
    """Write the candidates of all validation views once and compare them with the frozen labels.

    Raises
    ------
    Blocked
        If accepted or unresolved sites differ in number from those of the labels.

    .. code-block:: python

        keep_candidates(s, 64)["candidates"]
    """
    done = receipt(s, "candidates", hashes=True)
    if done is not None:
        return done["record"]
    frames, items = pd.read_parquet(s.layout.manifest / "primary.parquet"), []
    for (root, child), g in frames.groupby(["root_key", "child_uuid"], sort=True):
        files = [g.loc[g["alpha_mrad"] == a, "rel_path"].iloc[0] for a in ANGLES]
        digests = g.pivot(index="depth_index", columns="alpha_mrad", values="pots_digest").sort_index()
        items.append((root, child, files, digests[list(ANGLES)].to_numpy().tolist()))
    with ProcessPoolExecutor(min(workers, len(items)), initializer=start_worker, initargs=(s, "eligible")) as pool:
        table = pd.concat(pool.map(view_candidates, items), ignore_index=True)
    wrong = disagreements(table, frames)
    if wrong:
        raise Blocked(f"the candidates do not give the sites of the labels in {len(wrong)} frames, first {wrong[0]}")
    out = path(s)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = table["label"].value_counts()
    record = {"candidates": len(table), **{name: int(counts.get(k, 0)) for k, name in LABELS.items()},
              "below_3": int((table["z"] < s.rule["unresolved_z"]).sum()), "shoulders": int(table["shoulder"].sum()),
              "use": "inspection of bright unmatched detections only"}
    write_receipt(s, "candidates", "hr-prepare", [write_table(out, table)], record, after=["labels"])
    return record


__all__ = ["SHOULDER", "disagreements", "keep_candidates", "path", "table_of", "view_candidates"]
