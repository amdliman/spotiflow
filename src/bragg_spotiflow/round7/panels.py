"""Which view of every parent is used, in which panel, and the frame tables of the three parts.

For every parent the Z and the F views are ordered once by ``SHA-256("r7-view-v1|parent|kind|child")``, then UUID, and
the first of each is taken. The choice depends on nothing else, so it is the same for all depths, angles, seeds, fits
and resumed runs. Parts: ``train`` (U and the chosen Z and F of matched detector parents), ``primary`` (the same for
validation parents) and ``additional`` (their other Z and F views, scored only after the primary results are sealed).

.. code-block:: python

    chosen = choose_views(eligible)
    frames = part_frames(chosen, stacks, planes, "primary", 25)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from bragg_spotiflow.round7.census import ANGLES, REASONS, Blocked, attrition
from bragg_spotiflow.round7.integrity import KEY, stable_key
from bragg_spotiflow.round7.settings import KINDS

PARTS = ("train", "primary", "additional")
ROLE = {"train": "detector", "primary": "validation", "additional": "validation"}
FRAME_COLUMNS = ["frame", "frame_id", "family", "kind", "alpha_mrad", "depth_index", "thickness_A", "family_id",
                 "parent_uuid", "child_uuid", "sim_id", "root_key", "rel_path", "system", "formula", "matched",
                 "meas_digest", "pots_digest", "meas_max", "clipped"]


def choose_views(views: pd.DataFrame, text: str) -> pd.DataFrame:
    """Rank and panel of every eligible open view; unmatched parents keep the panel ``unmatched``.

    ``view_rank`` is the position in the stable order of one parent and kind. A parent is matched if it has U, a Z and
    an F view. Nothing replaces a missing view.

    .. code-block:: python

        choose_views(eligible, "r7-view-v1")["panel"].value_counts()
    """
    v = views.reset_index(drop=True).copy()
    v["view_key"] = [stable_key(text, p, k, c) for p, k, c in zip(v["parent_uuid"], v["kind"], v["child_uuid"],
                                                                  strict=True)]
    v = v.sort_values(["parent_uuid", "kind", "view_key", "child_uuid"], ignore_index=True)
    v["view_rank"] = v.groupby(["parent_uuid", "kind"]).cumcount()
    if ((v["kind"] == "U") & (v["view_rank"] > 0)).any():
        raise Blocked("a parent has two original views")
    v["matched"] = v.groupby("parent_uuid")["kind"].transform("nunique") == len(KINDS)
    first, detector = v["view_rank"] == 0, v["role"] == "detector"
    v["panel"] = np.select([~v["matched"], detector & first, detector, first], ["unmatched", "train", "unused",
                                                                               "primary"], "additional")
    return v


def part_views(chosen: pd.DataFrame, part: str) -> pd.DataFrame:
    """The views of one part. Unmatched validation views join ``additional`` and stay marked for a separate table.

    .. code-block:: python

        part_views(chosen, "primary").groupby("parent_uuid").size().unique()        # [3]
    """
    if part == "additional":
        unmatched = (chosen["panel"] == "unmatched") & (chosen["role"] == "validation")
        return chosen[(chosen["panel"] == "additional") | unmatched]
    return chosen[chosen["panel"] == part]


def part_frames(chosen: pd.DataFrame, allowed: pd.DataFrame, planes: pd.DataFrame, part: str, depths: int
                ) -> pd.DataFrame:
    """One row per frame of a part, ordered by parent, kind (U, Z, F), view, angle and depth.

    ``frame`` is the position in every cache and table of the part; ``family`` indexes its sorted families.

    .. code-block:: python

        part_frames(chosen, allowed, planes, "train", 25).shape
    """
    views = part_views(chosen, part)
    if (views["role"] != ROLE[part]).any():
        raise Blocked(f"the {part} part holds another role")
    stacks = views[[*KEY, "system", "formula", "matched", "view_rank"]].merge(allowed, on=KEY, validate="one_to_many")
    if len(stacks) != len(ANGLES) * len(views):
        raise Blocked(f"the {part} part has views without exactly three allowed stacks")
    stacks["sim_id"] = stacks["rel_path"].str.split("/").str[1].str.removesuffix("_training.h5")
    frames = stacks.merge(planes[[*KEY, "alpha_mrad", "depth_index", "meas_digest", "pots_digest", "meas_max",
                                  "clipped"]], on=[*KEY, "alpha_mrad"], validate="one_to_many")
    if len(frames) != depths * len(stacks):
        raise Blocked(f"the {part} part misses depths")
    frames["order"] = frames["kind"].map({k: i for i, k in enumerate(KINDS)})
    frames = frames.sort_values(["parent_uuid", "order", "view_rank", "alpha_mrad", "depth_index"], ignore_index=True)
    families = sorted(frames["family_id"].unique())
    frames["frame"], frames["thickness_A"] = np.arange(len(frames)), 20 * (frames["depth_index"] + 1)
    frames["family"] = frames["family_id"].map({f: i for i, f in enumerate(families)}).astype(np.int64)
    frames["frame_id"] = frame_ids(frames)
    if frames["frame_id"].duplicated().any():
        raise Blocked(f"repeated frames in the {part} part")
    return frames[FRAME_COLUMNS]


def frame_ids(frames: pd.DataFrame) -> list[str]:
    """``<namespace>/<child>/<sim_id>/tNN`` of every row.

    .. code-block:: python

        frame_ids(frames)[0]        # 'unrotated_main/<uuid>/<sim_id>/t00'
    """
    return [f"{r}/{c}/{m}/t{t:02d}" for r, c, m, t in zip(frames["root_key"], frames["child_uuid"], frames["sim_id"],
                                                        frames["depth_index"], strict=True)]


def spread_frames(frames: pd.DataFrame, text: str, count: int, bands: Sequence[Sequence[int]]) -> np.ndarray:
    """Up to ``count`` frames per kind and angle, spread over families and thickness bands, as ascending positions.

    Families follow each other in hash order and each visit takes the next thickness band, so a small panel covers as
    many families and depth ranges as possible. The same parents and depths are taken for U, Z and F.

    .. code-block:: python

        spread_frames(primary, "r7-progress-v1", 64, [[20, 100], [120, 300], [320, 500]])
    """
    out = []
    for angle in sorted(frames["alpha_mrad"].unique()):
        slots = frames.loc[frames["alpha_mrad"] == angle, ["family_id", "parent_uuid", "depth_index", "thickness_A"]]
        slots = slots.drop_duplicates(["parent_uuid", "depth_index"])
        slots["key"] = [stable_key(text, angle, p, t) for p, t in zip(slots["parent_uuid"], slots["depth_index"],
                                                                      strict=True)]
        slots["band"] = np.select([slots["thickness_A"].between(*b) for b in bands], range(len(bands)), -1)
        waiting = {(f, b): list(zip(g["parent_uuid"], g["depth_index"], strict=True))
                   for (f, b), g in slots.sort_values("key").groupby(["family_id", "band"])}
        families = sorted(slots["family_id"].unique(), key=lambda f: stable_key(text, angle, f))
        chosen: list[tuple[str, int]] = []
        turn = 0
        while len(chosen) < count and any(waiting.values()):
            for i, family in enumerate(families):
                for step in range(len(bands)):                  # an exhausted band passes its turn to the next one
                    queue = waiting.get((family, (turn + i + step) % len(bands)))
                    if queue:
                        chosen.append(queue.pop(0))
                        break
                if len(chosen) == count:
                    break
            turn += 1
        keys = pd.MultiIndex.from_tuples(chosen, names=["parent_uuid", "depth_index"])
        here = frames[(frames["alpha_mrad"] == angle)
                      & pd.MultiIndex.from_frame(frames[["parent_uuid", "depth_index"]]).isin(keys)]
        out.append(here["frame"].to_numpy(np.int64))
    return np.sort(np.concatenate(out))


def full_manifest(views: pd.DataFrame, stacks: pd.DataFrame, planes: pd.DataFrame, checks: pd.DataFrame,
                  chosen: pd.DataFrame, depths: int, version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per frame of every catalogued stack of all roles, and the views with their final reasons.

    Closed roles appear with their catalog metadata only: no digest, no intensity and no thickness check exists for
    them, because their files were never opened.

    .. code-block:: python

        manifest, final = full_manifest(views, stacks, planes, stack_checks, chosen, 25, "native-v1")
    """
    status = chosen[[*KEY, "view_rank", "view_key", "matched", "panel", "later_reason"]]
    final = views.merge(status, on=KEY, how="left", validate="one_to_one")
    final["panel"] = final["panel"].fillna("excluded")
    unmatched = np.where(final["panel"] == "unmatched", "unmatched_parent", "")
    unused = np.where(final["panel"] == "unused", "extra_training_view", "")
    final["reasons"] = [";".join(x for x in parts if x) for parts in zip(
        final["reason"], final["later_reason"].fillna(""), unmatched, unused, strict=True)]
    final["eligible"] = (final["reason"] == "") & (final["later_reason"].fillna("") == "")
    columns = [*KEY, "kind", "parent_uuid", "row_id", "family_id", "role", "system", "u", "v", "w", "direction",
               "theta_1", "phi", "theta_2", "orientation_seed", "eligible", "reasons", "panel", "view_rank"]
    present = stacks[stacks["file_present"]][[*KEY, "sim_id", "alpha_mrad", "rel_path"]]
    present = present.merge(final[columns], on=KEY, validate="many_to_one")
    present = present.merge(checks[["root_key", "rel_path", "file_sha256"]], on=["root_key", "rel_path"], how="left")
    frames = present.loc[present.index.repeat(depths)].reset_index(drop=True)
    frames["depth_index"] = np.tile(np.arange(depths), len(present))
    frames = frames.merge(planes[[*KEY, "alpha_mrad", "depth_index", "meas_digest", "pots_digest"]],
                          on=[*KEY, "alpha_mrad", "depth_index"], how="left", validate="one_to_one")
    frames["thickness_A"] = 20 * (frames["depth_index"] + 1)
    frames["frame_id"], frames["dataset_version"] = frame_ids(frames), version
    return frames, final


def final_attrition(final: pd.DataFrame, depths: int) -> pd.DataFrame:
    """The attrition table with the technical, duplicate, matching and selection steps after the metadata reasons.

    .. code-block:: python

        final_attrition(final, 25).query("role == 'detector' and system == 'all' and kind == 'all'")
    """
    known = {*REASONS, "technical", "registration", "duplicate", "conflict", "label_failure", "unmatched_parent",
             "extra_training_view"}
    unknown = {r for text in final["reasons"] for r in text.split(";") if r} - known
    if unknown:
        raise ValueError(f"unknown exclusion reasons {sorted(unknown)}")
    return attrition(final, "reasons", depths)


__all__ = ["FRAME_COLUMNS", "PARTS", "choose_views", "final_attrition", "frame_ids", "full_manifest", "part_frames",
           "part_views", "spread_frames"]
