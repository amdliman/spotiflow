"""Technical checks of the rotated stacks, registration of the three label planes and duplicates.

The checks are those of Round 7. What differs: the registration cutoffs come from rotated detector-training views only
and are written before the first validation stack is opened, and no original counterpart is read for comparison. In the
confirmation the cutoffs of Run 1 are applied, and its planes take part in the search for copies across roles.

.. code-block:: python

    run_integrity(s, workers=128)["cutoffs"]["shift_px"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.rotated.guard import COLUMNS, RotatedGuard
from bragg_spotiflow.rotated.settings import KINDS, Study, finished, receipt, write_receipt
from bragg_spotiflow.round7 import integrity as I7
from bragg_spotiflow.round7.census import Blocked, write_table
from bragg_spotiflow.round7.integrity import KEY


def start_worker(s: Study, which: str) -> None:
    """Give a worker process the guard of the study; the reused functions of Round 7 read only through it.

    .. code-block:: python

        ProcessPoolExecutor(8, initializer=start_worker, initargs=(s, "scan"))
    """
    I7.WORKER.update(s=s, guard=RotatedGuard.load(s, which))


def scan_views(s: Study, table: pd.DataFrame, workers: int) -> dict[str, Any]:
    """Inspect the views of an allow-list table in parallel; returns the tables of stacks, planes, pairs and views.

    .. code-block:: python

        scan_views(s, allowed[allowed.role == "detector"], 64)["views"]
    """
    items = [(root, child, sorted(zip(g["alpha_mrad"].tolist(), g["rel_path"], strict=True)))
             for (root, child), g in table.groupby(KEY, sort=True)]
    with ProcessPoolExecutor(min(workers, len(items)), initializer=start_worker, initargs=(s, "scan")) as pool:
        results = list(pool.map(I7.inspect_view, items, chunksize=2))
    views = pd.DataFrame([{k: v for k, v in r["view"].items() if k not in ("reasons", "signature")}
                          | {"reasons": "; ".join(r["view"]["reasons"])} for r in results])
    views = views.merge(table.drop_duplicates(KEY)[[*KEY, "role", "parent_uuid", "family_id", "kind"]], on=KEY,
                        validate="one_to_one")
    return {"views": views, "signatures": np.stack([r["view"]["signature"] for r in results]),
            **{k: pd.DataFrame([row for r in results for row in r[k]]) for k in ("stacks", "planes", "pairs")}}


def freeze_cutoffs(summary: pd.DataFrame, pairs: pd.DataFrame, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The bounded registration cutoffs of Round 7, from rotated detector-training views alone.

    .. code-block:: python

        freeze_cutoffs(summary, scan["pairs"], cfg)["displacement_px"]        # 0.5 for well registered views
    """
    own = summary[(summary["role"] == "detector") & summary["kind"].isin(KINDS)
                  & (summary["assessed_depths"] >= cfg["min_depths"])]
    if not len(own):
        raise Blocked("no rotated detector-training view can be used to freeze the registration cutoffs")
    columns = ["shift_row", "shift_col", "peak_shift_row", "peak_shift_col"]
    named = pairs[pairs["assessed"]].merge(own[[*KEY, "kind"]], on=KEY)
    coherent = named.groupby(["kind", "pair"])[columns].median().reset_index()
    limits = {k: float(min(cfg["ceiling_px"], max(cfg["floor_px"], own[k].max())))
              for k in ("shift_px", "displacement_px")}
    return limits | {"min_depths": int(cfg["min_depths"]), "views": len(own),
                     "views_sha256": json_sha256(sorted(own["child_uuid"])),
                     "largest": {k: float(own[k].max()) for k in limits}, "coherent": coherent.to_dict("records"),
                     "largest_coherent_px": float(np.nanmax(np.abs(coherent[columns].to_numpy())))}


def _stop_if_shifted(cutoffs: Mapping[str, Any], limit: float) -> None:
    if cutoffs["largest_coherent_px"] > limit:
        raise Blocked(f"a coherent shift of {cutoffs['largest_coherent_px']:.3f} px between angle planes")


def _pilot(s: Study, usable: pd.DataFrame, allowed: pd.DataFrame, workers: int) -> dict[str, Any]:
    """A few detector-training views first, so that a systematic problem stops the job after seconds."""
    cfg = s.r7["integrity"]
    chosen = I7.pilot_views(usable, cfg["pilot"])
    views = scan_views(s, allowed.merge(chosen[KEY], on=KEY), workers)["views"]
    failed = views[views["reasons"] != ""]
    record = {"views": len(chosen), "failed": len(failed),
              "reasons": failed[["child_uuid", "reasons"]].to_dict("records")}
    if len(failed) > cfg["pilot_failures"] * len(chosen):
        raise Blocked(f"{len(failed)} of {len(chosen)} pilot views fail the technical checks: {record['reasons']}")
    return record


def _join(scans: Sequence[Mapping[str, Any]], name: str) -> pd.DataFrame:
    return pd.concat([x[name] for x in scans], ignore_index=True)


def run_integrity(s: Study, workers: int) -> dict[str, Any]:
    """Scan all admitted views and write eligibility, digests, registration and duplicate tables.

    Raises
    ------
    Blocked
        For a failed pilot, a coherent shift, or a measured plane that occurs in two roles or with two labels.

    .. code-block:: python

        run_integrity(s, workers=128)["eligible"]
    """
    done = receipt(s, "integrity", hashes=True)
    if done is not None:
        return done["record"]
    finished(s, "census")
    out, cfg = s.layout.manifest, s.r7["integrity"]
    allowed, views = (pd.read_parquet(out / f"{k}.parquet") for k in ("allowed_scan", "views"))
    usable = views[views["reason"] == ""]
    pilot, known = None, {}
    if s.mode == "compare":
        pilot = _pilot(s, usable, allowed, workers)
        scans = [scan_views(s, allowed[allowed["role"] == "detector"], workers)]
        summary = I7.registration_summary(scans[0]["pairs"], scans[0]["views"])
        cutoffs = freeze_cutoffs(summary, scans[0]["pairs"], cfg["registration"])
        write_json(out / "integrity_cutoffs.json", cutoffs)          # before the first validation stack is opened
        _stop_if_shifted(cutoffs, cfg["registration"]["coherent_px"])
        scans.append(scan_views(s, allowed[allowed["role"] == "validation"], workers))
    else:
        finished(s.first, "integrity", hashes=True)
        cutoffs = read_json(s.first.layout.manifest / "integrity_cutoffs.json")
        write_json(out / "integrity_cutoffs.json", cutoffs)
        known = {k: pd.read_parquet(s.first.layout.manifest / f"{k}.parquet") for k in ("planes", "integrity")}
        scans = [scan_views(s, allowed, workers)]
    planes, scanned = _join(scans, "planes"), _join(scans, "views")
    summary = I7.registration_summary(_join(scans, "pairs"), scanned)
    summary["registration"] = I7.registration_failures(summary, cutoffs)
    good = scanned[scanned["reasons"] == ""]               # planes of a failed view are no evidence of a copy
    columns = [*KEY, "kind", "role"]
    earlier = known["integrity"].query("technical == ''")[columns] if known else good.iloc[:0][columns]
    duplicates = I7.resolve_duplicates(pd.concat([planes, *([known["planes"]] if known else [])], ignore_index=True),
                                       pd.concat([good[columns], earlier], ignore_index=True))
    scanned = scanned.merge(summary.drop(columns=["kind", "role"]), on=KEY, validate="one_to_one")
    scanned = scanned.merge(duplicates[[*KEY, "outcome", "copy_of"]], on=KEY, how="left", validate="one_to_one")
    scanned["technical"] = [";".join(t for t in (("technical" if r else ""), ("registration" if g else ""), o) if t)
                            for r, g, o in zip(scanned["reasons"], scanned["registration"],
                                               scanned["outcome"].fillna(""), strict=True)]
    facts = usable[[*KEY, "direction", "system", "formula"]]
    scanned = scanned.merge(facts, on=KEY, validate="one_to_one")
    near = I7.near_duplicates(np.concatenate([x["signatures"] for x in scans]), scanned,
                              cfg["near_duplicate"]["correlation"])
    eligible = scanned[scanned["technical"] == ""]
    admitted = allowed.merge(eligible[KEY], on=KEY)[COLUMNS]
    RotatedGuard(s.root("rotated_main"), admitted, None, s.roles)
    outputs = [write_table(out / f"{k}.parquet", v) for k, v in {
        "integrity": scanned, "stack_checks": _join(scans, "stacks"), "planes": planes,
        "registration": _join(scans, "pairs"), "duplicates": duplicates, "near_duplicates": near,
        "allowed_eligible": admitted}.items()]
    conflicts = duplicates[duplicates["outcome"] == "conflict"]
    record = {"scanned": len(scanned), "eligible": len(eligible), "pilot": pilot, "cutoffs": cutoffs,
              "quarantined": scanned.loc[scanned["technical"] != "", [*KEY, "role", "kind", "technical", "reasons"]]
              .to_dict("records"), "duplicate_views": len(duplicates), "conflicts": len(conflicts),
              "near_duplicate_candidates": int(near["candidate"].sum()),
              "unassessed_views": int((scanned["assessed_depths"] < cutoffs["min_depths"]).sum())}
    write_json(out / "integrity.json", record)
    if len(conflicts):
        raise Blocked(f"{len(conflicts)} views share a measured plane across roles or with another label")
    write_receipt(s, "integrity", "prepare", [*outputs, out / "integrity.json", out / "integrity_cutoffs.json"], record,
                  after=["census"])
    return record


__all__ = ["freeze_cutoffs", "run_integrity", "scan_views", "start_worker"]
