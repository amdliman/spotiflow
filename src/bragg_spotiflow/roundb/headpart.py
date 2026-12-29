"""The reserved head families as a prepared part: the only stacks that Round B opens beyond those of Round A.

Round A's census already joined, checked and excluded the parents of these families; its only reason not to open them
was their reserved role. They pass the integrity checks of Round A with its frozen registration cutoffs, the same rule
picks one original, one zone and one free view per parent, and the same A8 code labels them. Everything is written
below ``head-part``; no file of Round A changes, and the guard of this part refuses every other role.

.. code-block:: python

    prepare_head(b, workers=64)["frames"]
    part = load_head_part(b)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round3.frames import frame_order_sha256
from bragg_spotiflow.round7 import integrity as I
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.arrays import Part, label_views, part_labels, write_inputs, write_label_arrays
from bragg_spotiflow.round7.census import Blocked, write_table
from bragg_spotiflow.round7.guard import COLUMNS
from bragg_spotiflow.round7.integrity import KEY
from bragg_spotiflow.round7.panels import choose_views, part_frames
from bragg_spotiflow.roundb.settings import RoundB, receipt, write_receipt

RESERVED = "reserved_role"


def head_views(b: RoundB) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Census rows of the head views whose reserved role is the only reason that kept them closed, and their stacks.

    .. code-block:: python

        views, allowed = head_views(b)
    """
    folder = b.a.layout.manifest
    views, stacks = pd.read_parquet(folder / "views.parquet"), pd.read_parquet(folder / "stacks.parquet")
    views = views[(views["reason"] == RESERVED) & (views["role"] == "head")].reset_index(drop=True)
    if views.empty:
        raise Blocked("the census of Round A holds no usable head view")
    if views["distorted"].astype("boolean").fillna(True).any():
        raise Blocked("a head view of a distorted parent passed the census")
    allowed = views.drop(columns=["stacks"]).merge(stacks, on=KEY, validate="one_to_many")[COLUMNS]
    return views, allowed


def check_families(b: RoundB, families: set[str]) -> None:
    """Refuse the part if a head family was used by the detectors or for the evaluation.

    .. code-block:: python

        check_families(b, set(frames["family_id"]))
    """
    for name in ("train", "primary", "additional"):
        used = set(pd.read_parquet(b.a.layout.manifest / f"{name}.parquet", columns=["family_id"])["family_id"])
        if used & families:
            raise Blocked(f"{len(used & families)} head families occur in the {name} part of Round A")


def inspect_head(b: RoundB, workers: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Integrity of all head views under the cutoffs that Round A froze on detector training alone.

    .. code-block:: python

        scanned, planes, allowed = inspect_head(b, 64)
    """
    s, out = b.head, b.head.layout.manifest
    views, allowed = head_views(b)
    out.mkdir(parents=True, exist_ok=True)
    # The guard reads its lists only through the receipts of these two steps.
    S7.write_receipt(s, "census", "census", [write_table(out / "allowed_scan.parquet", allowed)],
                     {"views": len(views), "source": "views.parquet and stacks.parquet of Round A"})
    scan = I.scan_views(s, allowed, workers)
    scanned, planes = scan["views"], scan["planes"]
    summary = I.registration_summary(scan["pairs"], scanned)
    cutoffs = read_json(b.a.layout.manifest / "integrity_cutoffs.json")
    summary["registration"] = I.registration_failures(summary, cutoffs)
    copies = I.resolve_duplicates(planes, scanned[scanned["reasons"] == ""])
    # A plane that also occurs in Round A would be a leak between the scorers and the detector or the evaluation.
    known = set(pd.read_parquet(b.a.layout.manifest / "planes.parquet", columns=["meas_digest"])["meas_digest"])
    shared = set(planes.loc[planes["meas_digest"].isin(known), "child_uuid"])
    scanned = scanned.merge(summary.drop(columns=["kind", "role"]), on=KEY, validate="one_to_one")
    scanned = scanned.merge(copies[[*KEY, "outcome"]], on=KEY, how="left", validate="one_to_one")
    scanned["technical"] = [";".join(t for t in ("technical" if r else "", "registration" if g else "", o,
                                                 "shared with Round A" if c in shared else "") if t)
                            for r, g, o, c in zip(scanned["reasons"], scanned["registration"],
                                                  scanned["outcome"].fillna(""), scanned["child_uuid"], strict=True)]
    good = scanned[scanned["technical"] == ""]
    outputs = [write_table(out / "integrity.parquet", scanned), write_table(out / "planes.parquet", planes),
               write_table(out / "allowed_eligible.parquet", allowed.merge(good[KEY], on=KEY)[COLUMNS])]
    S7.write_receipt(s, "integrity", "prepare", outputs, {"scanned": len(scanned), "eligible": len(good),
                                                          "cutoffs": cutoffs})
    return scanned, planes, pd.read_parquet(out / "allowed_eligible.parquet")


def prepare_head(b: RoundB, workers: int) -> dict[str, Any]:
    """Check, choose, label and cache the head part; finished work is recognized by its receipt.

    .. code-block:: python

        prepare_head(b, workers=64)["families"]
    """
    done = receipt(b, "head-part")
    if done is not None:
        return done["record"]
    s, depths = b.head, int(b.a.v2["data"]["n_depths"])
    scanned, planes, allowed = inspect_head(b, workers)
    facts = head_views(b)[0][[*KEY, "system", "formula"]]
    scanned = scanned.merge(facts, on=KEY, validate="one_to_one")
    failed: dict[str, str] = {}
    results: dict[str, dict[str, Any]] = {}
    while True:                                    # a view that cannot be labelled is replaced by the same rule
        good = scanned[(scanned["technical"] == "") & ~scanned["child_uuid"].isin(failed)]
        # The rule calls one view of each kind per matched detector parent "train"; head parents follow it unchanged.
        chosen = choose_views(good.assign(role="detector"), s.r7["panels"]["text"])
        need = chosen[(chosen["panel"] == "train") & ~chosen["child_uuid"].isin(results)]
        if need.empty:
            break
        for r in label_views(s, need, allowed, planes, workers):
            results[r["child_uuid"]] = r
            if r["failures"]:
                failed[r["child_uuid"]] = "; ".join(r["failures"])
    if not (chosen["panel"] == "train").any():
        raise Blocked("no matched head parent is left")
    counts = pd.DataFrame([c for r in results.values() if not r["failures"] for c in r["counts"]])
    frames = part_frames(chosen, allowed, planes, "train", depths)
    frames = frames.merge(counts, on=["child_uuid", "depth_index", "alpha_mrad"], validate="one_to_one")
    frames = frames.sort_values("frame", ignore_index=True)
    check_families(b, set(frames["family_id"]))
    outputs = [write_table(s.layout.manifest / "head.parquet", frames),
               *write_label_arrays(s, "head", frames, min(workers, 32))]
    with ProcessPoolExecutor(min(workers, 32), initializer=I.start_worker, initargs=(s, "eligible")) as pool:
        record, files = write_inputs(s, "head", frames, pool)
    rejected = scanned.loc[scanned["technical"] != "", ["child_uuid", "technical"]]
    record |= {"families": int(frames["family_id"].nunique()), "parents": int(frames["parent_uuid"].nunique()),
               "views": int(frames["child_uuid"].nunique()), "peaks": int(frames["peaks"].sum()),
               "label_failures": failed,
               "rejected_views": rejected.to_dict("records")}
    write_receipt(b, "head-part", "head", [*outputs, *files], record)
    return record


def load_head_part(b: RoundB) -> Part:
    """Open the prepared head part.

    .. code-block:: python

        load_head_part(b).frames["family_id"].nunique()
    """
    record = receipt(b, "head-part")
    if record is None:
        raise RuntimeError("the head part is missing or stale; run the preparation")
    s, c = b.head, b.a.v2["inputs"]
    frames = pd.read_parquet(s.layout.manifest / "head.parquet")
    if record["record"]["frame_order_sha256"] != frame_order_sha256(frames):
        raise RuntimeError("the head part has another frame order")
    return Part("head", frames, part_labels(s, "head", frames), s.layout.root / "cache" / "head",
                float(c["log_offset"]), float(c["log_ceiling"]))


def alphas_of(part: Part) -> np.ndarray:
    """Semiangle of every frame of a part.

    .. code-block:: python

        alphas_of(load_head_part(b))[:3]        # [1.0, 1.0, 1.0]
    """
    return part.frames["alpha_mrad"].to_numpy(np.float64)


__all__ = ["alphas_of", "check_families", "head_views", "inspect_head", "load_head_part", "prepare_head"]
