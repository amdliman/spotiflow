"""The training stream: alternating zone and free views, cycled siblings, one order for all systems.

A *triplet* is one detector-training parent at one depth; it holds three *slots*, one per angle. In every pass each
retained slot is shown once. Half of the triplets start with a zone view, half with a free view, and every pass switches
them. Whenever a triplet shows a kind again, it takes the next of that parent's views of this kind in a fixed shuffled
order, so no view repeats before all its siblings were used. The three slots of a triplet always share one view.

The pass number counts from the first pass of the shared fit and goes on after the fork, so the further passes show
siblings that the shared passes have not used yet.

.. code-block:: python

    schedule = SiblingSchedule(triplets, train.frames, "rotated-sibling-v1", "sf-bragg-rotated-r4-seed0")
    schedule.positions(seed=0, index=4)          # cache positions of the first pass after four shared ones
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.rotated.settings import FITTED, KINDS
from bragg_spotiflow.round7.census import ANGLES, Blocked
from bragg_spotiflow.round7.integrity import stable_key
from bragg_spotiflow.round7.sampler import slot_order, stream_sha256


class SiblingSchedule:
    """Maps the slots of a pass to positions in the training cache. It knows no system, so all systems get one stream.

    Raises
    ------
    Blocked
        If a scheduled parent lacks a kind of view, or a view lacks one of the scheduled frames.

    .. code-block:: python

        SiblingSchedule(triplets, frames, text, experiment_id).digest(0, 23)[:12]
    """

    def __init__(self, triplets: pd.DataFrame, frames: pd.DataFrame, text: str, experiment_id: str) -> None:
        self.triplets, self.experiment_id = triplets.reset_index(drop=True), experiment_id
        key = ["child_uuid", "depth_index", "alpha_mrad"]
        if frames.duplicated(key).any():
            raise Blocked("a frame occurs twice in the training part")
        lookup = pd.Series(frames["frame"].to_numpy(np.int64), index=pd.MultiIndex.from_frame(frames[key]))
        children = frames.drop_duplicates("child_uuid").groupby(["parent_uuid", "kind"])["child_uuid"].agg(list)
        self.phase = np.arange(len(self.triplets)) % len(KINDS)
        # siblings[k][i]: positions (views, angles) of kind k for triplet i, in the order in which they are cycled.
        self.siblings: list[list[np.ndarray]] = []
        for kind in KINDS:
            own = []
            for parent, depth in zip(self.triplets["parent_uuid"], self.triplets["depth_index"], strict=True):
                if (parent, kind) not in children.index:
                    raise Blocked(f"parent {parent} has no {kind} view for training")
                order = sorted(children[parent, kind], key=lambda c: (stable_key(text, parent, depth, kind, c), c))
                own.append([(c, depth, a) for c in order for a in ANGLES])
            found = lookup.reindex(pd.MultiIndex.from_tuples([k for row in own for k in row], names=key))
            if found.isna().any():
                raise Blocked(f"{int(found.isna().sum())} scheduled {kind} frames are not in the training part")
            ends = np.cumsum([len(row) for row in own])
            self.siblings.append([p.reshape(-1, len(ANGLES)) for p in np.split(found.to_numpy(np.int64), ends[:-1])])

    @property
    def slots(self) -> int:
        return len(self.triplets) * len(ANGLES)

    def shown(self, index: int) -> np.ndarray:
        """Cache positions ``(triplets, angles)`` of pass ``index`` before shuffling."""
        kind = (self.phase + index) % len(KINDS)
        use = index // len(KINDS)                          # how often this kind of the triplet was shown before
        return np.stack([self.siblings[k][i][use % len(self.siblings[k][i])] for i, k in enumerate(kind)])

    def positions(self, seed: int, index: int) -> np.ndarray:
        """Cache positions of one pass in training order, the same for every system.

        .. code-block:: python

            schedule.positions(0, 3).shape        # (slots,)
        """
        return self.shown(index).reshape(-1)[slot_order(self.slots, seed, index, self.experiment_id)]

    def digest(self, seed: int, index: int) -> str:
        """SHA-256 of the positions of a pass; the training loop compares it with what the loader delivered."""
        return stream_sha256(self.positions(seed, index))


def schedule_record(schedule: SiblingSchedule, frames: pd.DataFrame, dropped: pd.DataFrame, batch: int,
                    seed: int, plans: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Digests of every pass up to the longest plan and what each plan shows, with the checks that a pass must satisfy.

    A frame can only repeat after all sibling views of its parent and kind were used. ``distinct_frames`` and
    ``repeats`` add up to the frames that one system sees from the first shared pass to its last.

    Raises
    ------
    Blocked
        If a pass is no sequence of full batches, is not balanced over kinds and angles, or repeats a frame.

    .. code-block:: python

        schedule_record(schedule, frames, dropped, 16, 0, [[4, 20]])["plans"]["4+20"]["repeats"]
    """
    if schedule.slots % batch:
        raise Blocked("a pass does not consist of full batches")
    kind, angle, child = (frames[c].to_numpy() for c in ("kind", "alpha_mrad", "child_uuid"))
    most = max(sum(p) for p in plans)
    streams, passes = {}, []
    for j in range(most):
        p = schedule.shown(j)
        per = pd.crosstab(angle[p.reshape(-1)], kind[p.reshape(-1)]).reindex(columns=list(KINDS), fill_value=0)
        if len(np.unique(p)) != p.size or np.ptp(per.to_numpy()) > 1 or (child[p] != child[p[:, :1]]).any():
            raise Blocked(f"pass {j} repeats a frame, mixes views in a triplet or is not balanced: {per.to_dict()}")
        passes.append(p)
        streams[f"s{seed}-p{j}"] = schedule.digest(seed, j)
    shown = {}
    for shared, further in plans:
        used = np.concatenate(passes[:shared + further]).reshape(-1)
        unique, times = np.unique(used, return_counts=True)
        shown[f"{shared}+{further}"] = {
            "frames_shown": len(used), "distinct_frames": len(unique), "repeats": len(used) - len(unique),
            "distinct_views": len(set(child[unique])),
            "times_shown": {str(k): int(n) for k, n in zip(*np.unique(times, return_counts=True), strict=True)},
            "further_updates_per_system": further * schedule.slots // batch,
            "updates": (shared + len(FITTED) * further) * schedule.slots // batch}
    names = schedule.triplets[["parent_uuid", "depth_index"]].itertuples(index=False)
    return {"triplets": len(schedule.triplets), "slots": schedule.slots, "updates_per_pass": schedule.slots // batch,
            "dropped": dropped.to_dict("records"), "dropped_slots": 3 * len(dropped),
            "dropped_parents": int(dropped["parent_uuid"].nunique()), "plans": shown, "streams": streams,
            "schedule_sha256": stable_key(*(f"{p}:{d}" for p, d in names), *sorted(streams.values()))}


__all__ = ["SiblingSchedule", "schedule_record"]
