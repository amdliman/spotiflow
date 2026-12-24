"""Frames for detailed export: the six historical test cases in their order, and a reproducible development selection.

Development frames come from training and validation only. They are chosen from the label counts of
``tables/frames.parquet`` with fixed rules; model predictions are never consulted. Ties go to the smaller frame ID.

.. code-block:: python

    cases = pd.concat([historical_cases(s), development_cases(s, frames)])
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from bragg_spotiflow.a8.cohort import group_triplets
from bragg_spotiflow.a8.rule import ANGLES
from bragg_spotiflow.a8.settings import Settings, reviewed_planes
from bragg_spotiflow.data import read_catalog

# Counts that describe an ordinary frame; compared within one angle and thickness group.
ORDINARY = ["a7", "peaks", "added", "added_outer", "unresolved", "ignored_px"]


def historical_cases(s: Settings) -> pd.DataFrame:
    """Cases 01-06 from the archived review, joined to their triplets and verified against the test manifest.

    Raises
    ------
    ValueError
        If a frame ID, depth, angle, thickness, the shared crystal or the anchor case differs from the record.

    .. code-block:: python

        historical_cases(s)[["case_id", "alpha_mrad", "thickness_A"]]
    """
    known = pd.read_csv(s.review_dir / "crystals.csv", dtype={"case": str})
    manifest = pd.read_parquet(s.source.manifest_path)
    planes = pd.MultiIndex.from_tuples(sorted(reviewed_planes(s)), names=["uuid", "depth_index"])
    frames = manifest[pd.MultiIndex.from_frame(manifest[["uuid", "depth_index"]]).isin(planes)]
    triplets, rejected = group_triplets(frames, read_catalog(s.v2))
    if len(rejected) or len(triplets) != len(known):
        raise ValueError(f"reviewed triplets are incomplete: {rejected.to_dict('records')}")
    selected = manifest.set_index("frame_id").reindex(known["frame_id"]).reset_index()
    for column, archived in (("depth_index", "depth_index"), ("alpha_mrad", "semiangle_mrad"),
                             ("thickness_A", "thickness_A"), ("uuid", "uuid"), ("mat_id", "material_id")):
        if not (selected[column].to_numpy() == known[archived].to_numpy()).all():
            raise ValueError(f"archived {archived} differs from the manifest")
    cases = pd.DataFrame({"case_id": known["case"], "selection": "historical_test",
                          "category": "archived E1 example", "uuid": known["uuid"],
                          "depth_index": known["depth_index"], "alpha_mrad": known["semiangle_mrad"],
                          "selection_reason": "previously reviewed test frame, kept in its original order"})
    by_id = cases.set_index("case_id")
    first, second = (by_id.loc[c] for c in s.a8["review"]["same_crystal"])
    if first["uuid"] != second["uuid"] or (first["depth_index"], first["alpha_mrad"]) == (
            second["depth_index"], second["alpha_mrad"]):
        raise ValueError("the two frames of one crystal do not match the record")
    anchor = s.a8["review"]["anchor"]
    row = known.set_index("case").loc[anchor["case"]]
    if (row["material_id"], row["semiangle_mrad"], row["thickness_A"], row["depth_index"]) != (
            anchor["material_id"], anchor["alpha_mrad"], anchor["thickness_A"], anchor["depth_index"]):
        raise ValueError(f"case {anchor['case']} is not the recorded frame")
    return cases.merge(triplets, on=["uuid", "depth_index"], validate="many_to_one")


def development_cases(s: Settings, frames: pd.DataFrame) -> pd.DataFrame:
    """Follow-up examples, one ordinary frame per angle and thickness group, and targeted frames, as ``D01`` onward.

    - Follow-up: the study's example specimens that our split leaves open.
    - Ordinary: in each group the frame closest to the group medians (:data:`ORDINARY`, scaled by the interquartile
      range), among the crystal systems used least so far.
    - Targeted: the frame whose count is closest to a fixed quantile over all labelled frames.

    Every frame after the follow-up examples comes from a leakage family not used before.

    .. code-block:: python

        development_cases(s, pd.read_parquet(s.root / "tables" / "frames.parquet"))
    """
    dev = s.a8["development"]
    catalog = read_catalog(s.v2).drop_duplicates("uuid").set_index("uuid")
    frames = frames.sort_values("frame_id").reset_index(drop=True)
    frames["system"] = frames["uuid"].map(catalog["space_group_system"])
    chosen: list[dict[str, Any]] = []

    def take(row: pd.Series, selection: str, category: str, reason: str) -> None:
        chosen.append({"case_id": f"D{len(chosen) + 1:02d}", "selection": selection, "category": category,
                       "selection_reason": reason, "uuid": row["uuid"], "depth_index": int(row["depth_index"]),
                       "alpha_mrad": int(row["alpha_mrad"]), "system": row["system"], "family_id": row["family_id"]})

    def unused() -> pd.DataFrame:
        return frames[~frames["family_id"].isin({c["family_id"] for c in chosen})]

    for item in dev["followup"]:
        match = frames[(frames["uuid"] == item["uuid"]) & (frames["thickness_A"] == item["thickness_A"])
                       & (frames["alpha_mrad"] == item["alpha_mrad"])]
        if len(match):
            take(match.iloc[0], "follow_up_example", item["category"],
                 "specimen and thickness shown as an example in the label study; open under our split")
    for alpha in ANGLES:
        for name, (low, high) in dev["thickness_groups_A"].items():
            group = frames[(frames["alpha_mrad"] == alpha) & frames["thickness_A"].between(low, high)]
            free = group[group.index.isin(unused().index)]
            if not len(free):
                continue
            spread = (group[ORDINARY].quantile(0.75) - group[ORDINARY].quantile(0.25)).clip(lower=1)
            distance = ((free[ORDINARY] - group[ORDINARY].median()).abs() / spread).sum(axis=1)
            used = pd.Series([c["system"] for c in chosen]).value_counts()
            rarity = free["system"].map(used).fillna(0)
            distance = distance[rarity == rarity.min()]
            take(free.loc[distance.idxmin()], "ordinary", f"ordinary_{alpha}mrad_{name}",
                 f"closest to the medians of {len(group)} frames at {alpha} mrad and {low}-{high} A (summed distance "
                 f"{distance.min():.3f} interquartile ranges) among the crystal systems used least so far")
    for item in dev["targeted"]:
        free, column = unused(), item["column"]
        if not len(free):
            continue
        target = float(frames[column].quantile(item["quantile"]))
        row = free.loc[(free[column] - target).abs().idxmin()]
        take(row, "targeted", item["category"], f"{column} = {int(row[column])}, closest to the "
             f"{item['quantile']:.2f} quantile ({target:g}) of {len(frames)} labelled frames")
    out = pd.DataFrame(chosen).drop(columns=["system", "family_id"])
    triplets = pd.read_parquet(s.root / "tables" / "triplets.parquet")
    return out.merge(triplets, on=["uuid", "depth_index"], validate="many_to_one")
