"""The paired training schedule: identical slots, order and learning rate in both arms; only the shown view differs.

A *triplet* is one matched detector parent at one depth; it holds three frame *slots*, one per angle. Retained triplets
get the phases 0, 1, 2, 3 cyclically. In pass ``j`` the Mixed arm shows the view ``[U, Z, U, F][(phase + j) mod 4]`` of
every slot and the Original arm always U. After four passes every slot was used four times in both arms: four times U,
or twice U, once Z and once F.

.. code-block:: python

    triplets, dropped = make_triplets(parents, 25, 16, s.r7["panels"])
    order = pass_order(triplets, frames, "Mixed", seed=0, index=2, s=s)       # positions in the training cache
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round7.census import ANGLES, Blocked
from bragg_spotiflow.round7.integrity import stable_key
from bragg_spotiflow.round7.settings import KINDS, Settings

CYCLE = 4


def make_triplets(parents: Sequence[str], depths: int, multiple: int, texts: Mapping[str, str]
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retained triplets in schedule order with their phase, and the dropped tail.

    The number kept is the largest multiple of ``multiple``. The tail is taken once, from different parents in hash
    order, so no parent disappears.

    Raises
    ------
    Blocked
        If a parent would be lost or nothing remains.

    .. code-block:: python

        kept, dropped = make_triplets([f"p{i}" for i in range(16)], 25, 16, texts)
        len(kept), len(dropped)          # (400, 0)
    """
    names = sorted(set(parents), key=lambda p: (stable_key(texts["parent_text"], p), p))
    if len(names) != len(parents):
        raise ValueError("a parent occurs twice")
    rows = [(p, t) for p in names for t in sorted(range(depths), key=lambda t: stable_key(texts["depth_text"], p, t))]
    table = pd.DataFrame(rows, columns=["parent_uuid", "depth_index"])
    tail = len(table) % multiple
    # Every round of the drop takes at most one depth per parent.
    keys = [stable_key(texts["drop_text"], p, t) for p, t in rows]
    order = table.assign(key=keys).sort_values(["parent_uuid", "key"])
    order["round"] = order.groupby("parent_uuid").cumcount()
    drop = order.sort_values(["round", "key"]).index[:tail]
    kept = table.drop(index=drop).reset_index(drop=True)
    if kept["parent_uuid"].nunique() != len(names) or not len(kept) or len(kept) % multiple:
        raise Blocked(f"{len(table)} triplets cannot form complete batches with every parent")
    kept["phase"] = np.arange(len(kept)) % CYCLE
    return kept, table.loc[np.sort(drop)].reset_index(drop=True)


def view_shown(pattern: Sequence[str], phase: np.ndarray, index: int) -> np.ndarray:
    """Kind of view of every triplet in pass ``index``.

    .. code-block:: python

        view_shown(["U", "Z", "U", "F"], np.arange(4), 1)        # ['Z', 'U', 'F', 'U']
    """
    if len(pattern) != CYCLE:
        raise ValueError("the pattern needs four passes")
    return np.asarray(pattern)[(np.asarray(phase) + index) % CYCLE]


def slot_order(slots: int, seed: int, index: int, experiment_id: str) -> np.ndarray:
    """Permutation of the slots of one seed and pass. It knows neither the arm nor the shown views.

    .. code-block:: python

        slot_order(1200, 0, 1, "sf-bragg-round7")[:4]
    """
    return np.random.default_rng(stream_seed(experiment_id, seed, "slot-order", index)).permutation(slots)


class Schedule:
    """Maps the slots of a pass to positions in the training cache.

    .. code-block:: python

        schedule = Schedule(triplets, frames, s.r7["training"]["pattern"], "sf-bragg-round7")
        schedule.positions("Mixed", seed=0, index=0)
    """

    def __init__(self, triplets: pd.DataFrame, frames: pd.DataFrame, patterns: Mapping[str, Sequence[str]],
                 experiment_id: str, angles: Sequence[int] = ANGLES) -> None:
        self.triplets, self.patterns, self.experiment_id = triplets, patterns, experiment_id
        self.angles = tuple(angles)
        key = pd.MultiIndex.from_frame(frames[["parent_uuid", "depth_index", "alpha_mrad", "kind"]])
        if key.has_duplicates:
            raise Blocked("a parent has two views of one kind in the training part")
        lookup = pd.Series(frames["frame"].to_numpy(np.int64), index=key)
        # position[triplet, angle, kind]; a missing view would show up as a missing key.
        want = [(p, t, a, k) for p, t in zip(triplets["parent_uuid"], triplets["depth_index"], strict=True)
                for a in self.angles for k in KINDS]
        found = lookup.reindex(pd.MultiIndex.from_tuples(want, names=key.names))
        if found.isna().any():
            raise Blocked(f"{int(found.isna().sum())} scheduled frames are not in the training part")
        self.position = found.to_numpy(np.int64).reshape(len(triplets), len(self.angles), len(KINDS))

    @property
    def slots(self) -> int:
        return len(self.triplets) * len(self.angles)

    def positions(self, arm: str, seed: int, index: int) -> np.ndarray:
        """Cache positions of one pass in training order.

        .. code-block:: python

            schedule.positions("Original", 0, 3).shape        # (slots,)
        """
        order = slot_order(self.slots, seed, index, self.experiment_id)
        triplet, angle = order // len(self.angles), order % len(self.angles)
        kind = view_shown(self.patterns[arm], self.triplets["phase"].to_numpy(), index)
        code = np.array([KINDS.index(k) for k in kind])
        return self.position[triplet, angle, code[triplet]]

    def digest(self, arm: str, seed: int, index: int) -> str:
        """SHA-256 of the positions of a pass; the training loop compares it with what the loader delivered.

        .. code-block:: python

            schedule.digest("Mixed", 1, 0)[:12]
        """
        return stream_sha256(self.positions(arm, seed, index))


def stream_sha256(positions: np.ndarray) -> str:
    """Digest of a sequence of cache positions.

    .. code-block:: python

        stream_sha256(np.array([3, 1, 2]))[:12]
    """
    return hashlib.sha256(np.asarray(positions, np.int64).tobytes()).hexdigest()


def exposures(schedule: Schedule, arm: str, seed: int, passes: int) -> pd.DataFrame:
    """How often each slot showed each kind of view over all passes, one row per slot.

    .. code-block:: python

        exposures(schedule, "Mixed", 0, 4)[["U", "Z", "F"]].drop_duplicates()        # 2, 1, 1
    """
    counts = np.zeros((schedule.slots, len(KINDS)), np.int64)
    # Position -> (slot, kind) is one to one, so counting positions counts what was really shown.
    flat = schedule.position.reshape(-1)
    inverse = pd.Series(np.arange(len(flat)), index=flat)
    for j in range(passes):
        where = inverse.reindex(schedule.positions(arm, seed, j)).to_numpy(np.int64)
        np.add.at(counts, (where // len(KINDS), where % len(KINDS)), 1)
    return pd.DataFrame(counts, columns=list(KINDS))


def schedule_record(s: Settings, schedule: Schedule, dropped: pd.DataFrame, frames: pd.DataFrame) -> dict[str, Any]:
    """Digests, slot counts and exposures of both arms and all seeds, with the checks that make the arms comparable.

    Raises
    ------
    Blocked
        If any slot is not shown exactly as planned.

    .. code-block:: python

        schedule_record(s, schedule, dropped, frames)["updates_per_fit"]
    """
    t = s.r7["training"]
    passes, batch = len(next(iter(t["pattern"].values()))), int(s.v2["train"]["effective_batch"])
    if schedule.slots % batch:
        raise Blocked("a pass does not consist of full batches")
    streams, summary = {}, {}
    want = {arm: [pattern.count(k) for k in KINDS] for arm, pattern in t["pattern"].items()}
    for arm in t["arms"]:
        for seed in t["seeds"]:
            shown = exposures(schedule, arm, seed, passes)
            if not (shown.to_numpy() == want[arm]).all():
                raise Blocked(f"{arm} seed {seed}: some slots do not get the planned views")
            for j in range(passes):
                p = schedule.positions(arm, seed, j)
                kinds = frames["kind"].to_numpy()[p]
                angle = frames["alpha_mrad"].to_numpy()[p]
                streams[f"{arm}-s{seed}-p{j}"] = stream_sha256(p)
                per = pd.crosstab(angle, kinds)
                share = {k: per[k].tolist() if k in per else [0] * len(per) for k in KINDS}
                expected = np.array(want[arm]) * schedule.slots / passes / len(schedule.angles)
                if any(share[k] != [round(e)] * len(per) for k, e in zip(KINDS, expected, strict=True)):
                    raise Blocked(f"{arm} seed {seed} pass {j}: views are not balanced over the angles")
        used = np.concatenate([schedule.positions(arm, seed, j) for j in range(passes)])
        unique, times = np.unique(used, return_counts=True)
        shown = zip(*np.unique(times, return_counts=True), strict=True)
        summary[arm] = {"exposures": len(used), "unique_frames": len(unique),
                        "times_shown": {str(k): int(n) for k, n in shown},
                        "views_per_slot": dict(zip(KINDS, want[arm], strict=True))}
    return {"triplets": len(schedule.triplets), "dropped": dropped.to_dict("records"), "slots": schedule.slots,
            "passes": passes, "updates_per_pass": schedule.slots // batch,
            "updates_per_fit": passes * schedule.slots // batch,
            "phases": np.bincount(schedule.triplets["phase"], minlength=CYCLE).tolist(),
            "schedule_sha256": stable_key(*(f"{p}:{d}:{k}" for p, d, k in schedule.triplets.itertuples(index=False))),
            "streams": streams, "arms": summary}


__all__ = ["CYCLE", "Schedule", "exposures", "make_triplets", "schedule_record", "slot_order", "stream_sha256",
           "view_shown"]
