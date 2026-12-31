"""What lies at the bright counted false positives of every system. An inspection after the decision, on the CPU.

It reads saved lists, frozen cutoffs, labels and measured planes, and it writes tables and pictures of its own. Labels,
model inputs, training, cutoffs, scores and the recommendation are finished before it starts and stay as they are.

For every bright false positive of the refined list at its real cutoff it records

- the nearest A8 candidate, of any score, and which kind lies within 2 px: an accepted site that a better detection has
  already claimed, an unresolved site that has already absorbed one, a candidate below 3, only a candidate outside the
  valid region of this angle, or nothing;
- whether it lies on the disk of an accepted site although it is more than 2 px from the center;
- a retained detection within 1 px in every other system on the same frame, and in the same system at the other two
  convergence angles of the same view and depth, where the grids agree and the position is valid at that angle;
- the contrast of the calibrated disk against its rim, and the distances to the beam mask and to the detector edge.

Brightness always belongs to the original maximum (the integer anchor), coordinates to the refined position. Bright
ignored detections are kept apart. Bright found sites of the same frames, at most as many as there are false positives,
are the control sample.

In dense regions two lists also agree at unrelated places. So every comparison is repeated at eight positions 6 px away:
the *local control*. For every partner two bytes keep at which of the eight it holds a detection and at which the
position is valid. The other systems saw the same image and the other angles the same specimen, so their detections
coincide in space. Hence no rates are multiplied: all partners together, or at least one of them, are counted at the
same positions, those valid for every partner of the detection.

A rate above the local control ties an agreement to its position. It does not show what causes the feature, does not
prove dynamical diffraction, and is no new label.

.. code-block:: python

    inspect(load_study(), workers=64)["classes"]
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import PEAK, UNRESOLVED, eligible_sites
from bragg_spotiflow.config import write_json
from bragg_spotiflow.hr_small import candidates as C
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, finished, receipt, write_receipt
from bragg_spotiflow.rotated import scorecard as SC
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7.census import ANGLES, write_table
from bragg_spotiflow.round7.integrity import stable_key
from bragg_spotiflow.round7.settings import fit_name

POPULATIONS = {"bright_fp": FP, "bright_ignored": IGNORED, "bright_found": TP}
CLASSES = ("claimed", "absorbed", "below_3", "masked", "absent")
OUTCOME = {TP: "found", FP: "false", IGNORED: "ignored"}
UNAVAILABLE = ("no frame", "not aligned", "masked")                   # reasons why another angle cannot be compared
PARTNERS = {"model": tuple(f"model_{k}" for k in SYSTEMS), "angle": tuple(f"angle_{a}" for a in ANGLES)}
SAME_PX = 1e-3                                                        # coordinates of one site in two label tables
FAR = 1e4                                                             # keeps the lists of two frames apart in a tree
AROUND = np.array([(math.sin(k * math.pi / 4), math.cos(k * math.pi / 4)) for k in range(8)])
COLUMNS = ["frame", "site", "row", "col", "anchor_row", "anchor_col", "logit", "status", "ref", "I", "C", "valid_C",
           "bright"]


# ---------------------------------------------------------------------------------------------------------------------
# Neighbors
# ---------------------------------------------------------------------------------------------------------------------


class Neighbors:
    """The closest of some points in the same group, for many positions at once.

    .. code-block:: python

        Neighbors(group, points).nearest(other_group, positions)        # (index or -1, distance or inf)
    """

    def __init__(self, group: np.ndarray, points: np.ndarray, workers: int = 1) -> None:
        self.tree = cKDTree(self._place(group, points)) if len(points) else None
        self.workers = workers

    @staticmethod
    def _place(group: np.ndarray, points: np.ndarray) -> np.ndarray:
        return np.column_stack([np.asarray(points, np.float64).reshape(-1, 2), FAR * np.asarray(group, np.float64)])

    def nearest(self, group: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(points)
        if self.tree is None or not n:
            return np.full(n, -1), np.full(n, np.inf)
        distance, index = self.tree.query(self._place(group, points), workers=self.workers)
        other = distance >= FAR / 2                                   # only points of another group exist
        return np.where(other, -1, index), np.where(other, np.inf, distance)


def displaced(group: np.ndarray, points: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """Eight positions around every point at a distance of ``px``: groups and points, eight in a row for each.

    .. code-block:: python

        displaced(frames, points, 6.0)[1].reshape(-1, 8, 2)
    """
    return np.repeat(group, 8), (np.asarray(points, np.float64)[:, None] + px * AROUND[None]).reshape(-1, 2)


def share_of(hit: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """For every point the share of its valid displaced positions with a hit; NaN if none is valid.

    .. code-block:: python

        share_of(np.ones(8, bool), np.ones(8, bool))        # array([1.])
    """
    hit, valid = (np.asarray(x, bool).reshape(-1, 8) for x in (hit, valid))
    n = valid.sum(axis=1)
    return np.divide((hit & valid).sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0)


def packed(flags: np.ndarray) -> np.ndarray:
    """Eight flags in a row for every point as one byte; bit ``k`` belongs to the displaced position ``k``.

    .. code-block:: python

        packed(np.array([1, 0, 1, 0, 0, 0, 0, 0], bool))        # array([5], dtype=uint8)
    """
    return np.packbits(np.asarray(flags, bool).reshape(-1, 8), axis=1, bitorder="little")[:, 0]


def bit_share(hits: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Share of the positions in ``valid`` that are also in ``hits``, for bytes of :func:`packed`; NaN if none is valid.

    .. code-block:: python

        bit_share(np.array([15], np.uint8), np.array([255], np.uint8))        # array([0.5])
    """
    n = np.bitwise_count(valid)
    return np.divide(np.bitwise_count(hits & valid), n, out=np.full(len(n), np.nan), where=n > 0)


def shared_positions(valid: np.ndarray, included: np.ndarray) -> np.ndarray:
    """The displaced positions that are valid for every included partner; none without a partner.

    ``valid`` holds a byte and ``included`` a flag for every detection (row) and partner (column).

    .. code-block:: python

        shared_positions(np.array([[15, 60]], np.uint8), np.array([[True, True]]))        # array([12], dtype=uint8)
    """
    out = np.bitwise_and.reduce(np.where(included, valid, np.uint8(255)), axis=1)
    return np.where(included.any(axis=1), out, np.uint8(0))


def joint_control(hits: np.ndarray, valid: np.ndarray, included: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of the shared displaced positions where all included partners hit, and where at least one does.

    Both are NaN without a partner or without a shared position. With one partner both are its own rate.

    .. code-block:: python

        joint_control(np.array([[15, 60]], np.uint8), np.full((1, 2), 255, np.uint8), np.ones((1, 2), bool))
        # (array([0.25]), array([0.75]))
    """
    shared = shared_positions(valid, included)
    every = np.bitwise_and.reduce(np.where(included, hits, np.uint8(255)), axis=1)
    some = np.bitwise_or.reduce(np.where(included, hits, np.uint8(0)), axis=1)
    return bit_share(every, shared), bit_share(some, shared)


# ---------------------------------------------------------------------------------------------------------------------
# Views and depths
# ---------------------------------------------------------------------------------------------------------------------


def siblings(frames: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The number of the view and depth of every frame, and the frame of each angle there (-1 if there is none).

    Raises
    ------
    RuntimeError
        If frames of one view and depth differ in parent, orientation or thickness, or an angle occurs twice.

    .. code-block:: python

        place, table = siblings(frames)
        table[place[frame], ANGLES.index(4)]
    """
    groups = frames.groupby(["child_uuid", "depth_index"], sort=True)
    if (groups[["parent_uuid", "kind", "thickness_A"]].nunique() > 1).any(axis=None):
        raise RuntimeError("one view and depth holds frames of another parent, orientation or thickness")
    place = groups.ngroup().to_numpy()
    if frames.assign(place=place).duplicated(["place", "alpha_mrad"]).any():
        raise RuntimeError("an angle occurs twice in one view and depth")
    table = np.full((place.max() + 1 if len(place) else 0, len(ANGLES)), -1)
    table[place, [ANGLES.index(int(a)) for a in frames["alpha_mrad"]]] = np.arange(len(frames))
    return place, table


def aligned_with(frames: pd.DataFrame, sites: pd.DataFrame, table: np.ndarray, place: np.ndarray) -> np.ndarray:
    """Whether the detector grid of every frame agrees with that of each angle of its view and depth.

    Both label tables come from the same sites, so those that are valid at both angles must have equal coordinates.
    Without a common site the agreement cannot be verified, and the answer is no.

    .. code-block:: python

        aligned_with(frames, sites, table, place)[frame, ANGLES.index(2)]
    """
    points, angles = sites[["row", "col"]].to_numpy(np.float64), frames["alpha_mrad"].to_numpy()
    edges = np.searchsorted(sites["frame"].to_numpy(), np.arange(len(frames) + 1))
    valid = {a: eligible_sites(points[:, 0], points[:, 1], a) for a in ANGLES}

    def shared(frame: int, angle: int) -> np.ndarray:
        own = slice(edges[frame], edges[frame + 1])
        p = points[own][valid[angle][own]]
        return p[np.lexsort((p[:, 1], p[:, 0]))]

    out = np.zeros((len(frames), len(ANGLES)), bool)
    for i in range(len(frames)):
        for k, angle in enumerate(ANGLES):
            j = table[place[i], k]
            if j >= 0:
                a, b = shared(i, angle), shared(j, int(angles[i]))
                out[i, k] = 0 < len(a) == len(b) and bool(np.abs(a - b).max() <= SAME_PX)
    return out


def read_candidates(path: Path, frames: pd.DataFrame, place: np.ndarray) -> pd.DataFrame:
    """All A8 candidates of the validation views with the number of their view and depth.

    .. code-block:: python

        read_candidates(candidates.path(s), frames, place)["z"].min()
    """
    t = pq.read_table(path, read_dictionary=["child_uuid"]).to_pandas()
    keys = pd.MultiIndex.from_arrays([frames["child_uuid"], frames["depth_index"].astype(int)])
    number = pd.Series(place, index=keys).groupby(level=[0, 1]).first()
    code = np.full((len(t["child_uuid"].cat.categories), int(frames["depth_index"].max()) + 1), -1)
    known = {c: i for i, c in enumerate(t["child_uuid"].cat.categories)}
    for (child, depth), n in number.items():
        if child in known:
            code[known[child], depth] = n
    where = code[t["child_uuid"].cat.codes.to_numpy(), t["depth_index"].to_numpy(np.int64)]
    return t.assign(place=where)[where >= 0].reset_index(drop=True)


def check_candidates(table: pd.DataFrame, frames: pd.DataFrame, sites: pd.DataFrame, place: np.ndarray) -> None:
    """Refuse a candidate table whose accepted sites are not exactly those of the labels, in number and position.

    Raises
    ------
    RuntimeError
        If a reference site has no accepted candidate at its coordinates, or the numbers differ.

    .. code-block:: python

        check_candidates(table, frames, sites, place)
    """
    frame, angles = sites["frame"].to_numpy(), frames["alpha_mrad"].to_numpy()
    for a in ANGLES:
        own, here = table[(table["label"] == PEAK) & table[f"eligible_{a}mrad"]], angles[frame] == a
        _, d = Neighbors(own["place"].to_numpy(), own[["row", "col"]].to_numpy()).nearest(
            place[frame[here]], sites.loc[here, ["row", "col"]].to_numpy())
        used = np.unique(place[angles == a])
        if (d > SAME_PX).any() or int(np.isin(own["place"], used).sum()) != int(here.sum()):
            raise RuntimeError(f"the candidates at {a} mrad do not hold the accepted sites of the labels")


# ---------------------------------------------------------------------------------------------------------------------
# One detection after the other
# ---------------------------------------------------------------------------------------------------------------------


def retained(s: HRStudy, system: str, cutoffs: Mapping[str, float], kind: np.ndarray) -> pd.DataFrame:
    """The refined list of a system at its real cutoffs.

    .. code-block:: python

        retained(s, "hrformer_s", choices["cutoffs"]["hrformer_s-s0"], frames["kind"].to_numpy())["bright"].sum()
    """
    t = pd.read_parquet(SC.paths(s, system, s.seed)["events"], columns=COLUMNS)
    limit = np.array([cutoffs[k] for k in kind])[t["frame"].to_numpy()]
    return t[t["logit"].to_numpy(np.float64) >= limit].reset_index(drop=True)


def chosen_detections(t: pd.DataFrame, seed: int) -> pd.DataFrame:
    """All bright false positives and all bright ignored detections of a list, and as control in every frame at most as
    many bright found sites as it has bright false positives, drawn with fixed random numbers.

    .. code-block:: python

        chosen_detections(retained(...), 7)["population"].value_counts()
    """
    status, bright = t["status"].to_numpy(), t["bright"].to_numpy(bool)
    parts = [t[bright & (status == POPULATIONS[k])].assign(population=k) for k in ("bright_fp", "bright_ignored")]
    count = parts[0].groupby("frame").size()
    found = t[bright & (status == TP)]
    turn = found.assign(key=np.random.default_rng(seed).random(len(found))).sort_values(["frame", "key"], kind="stable")
    order = turn.groupby("frame").cumcount().to_numpy()
    keep = order < turn["frame"].map(count).fillna(0).to_numpy()
    return pd.concat([*parts, turn[keep].drop(columns="key").assign(population="bright_found")], ignore_index=True)


def candidate_columns(own: pd.DataFrame, place: np.ndarray, angle: np.ndarray, table: pd.DataFrame, reach: float,
                      control: float, workers: int) -> dict[str, np.ndarray]:
    """The nearest A8 candidate of every detection, the class of what lies within ``reach``, and whether the detection
    lies on the disk of an accepted site but beyond ``reach`` from its center.

    The first kind that lies there decides, in the order of :data:`CLASSES`. A claimed site was matched to a better
    detection and an absorbed one is an unresolved site that already took a detection out of the count.

    .. code-block:: python

        candidate_columns(own, place, angle, table, 2.0, 6.0, 8)["candidate_class"]
    """
    n, points = len(own), own[["row", "col"]].to_numpy(np.float64)
    spots, group = table[["row", "col"]].to_numpy(np.float64), table["place"].to_numpy()
    label = table["label"].to_numpy()
    out: dict[str, np.ndarray] = {"candidate_px": np.full(n, np.inf), "candidate_z": np.full(n, np.nan),
                                  "candidate_shoulder": np.zeros(n, bool), "candidate_valid": np.zeros(n, bool),
                                  "site_px": np.full(n, np.inf), "on_disk": np.zeros(n, bool)}
    at, distance = Neighbors(group, spots, workers).nearest(place, points)
    some = at >= 0
    out["candidate_px"] = distance
    out["candidate_z"][some] = table["z"].to_numpy()[at[some]]
    out["candidate_shoulder"][some] = table["shoulder"].to_numpy(bool)[at[some]]
    kind, near_control, disk_control = np.full(n, "absent", object), np.full(n, np.nan), np.full(n, np.nan)
    for a in ANGLES:
        disk = a7.direct_beam_radius_px(float(a)) - 1.0
        here, valid = np.flatnonzero(angle == a), table[f"eligible_{a}mrad"].to_numpy(bool)
        out["candidate_valid"][here] = some[here] & valid[at[here]]
        near = {}
        for name, members in (("claimed", valid & (label == PEAK)), ("absorbed", valid & (label == UNRESOLVED)),
                              ("below_3", valid & (label != PEAK) & (label != UNRESOLVED)), ("masked", ~valid)):
            near[name] = Neighbors(group[members], spots[members], workers).nearest(place[here], points[here])[1]
        kind[here] = np.select([near[k] <= reach for k in CLASSES[:-1]], CLASSES[:-1], "absent")
        out["site_px"][here] = near["claimed"]
        out["on_disk"][here] = (near["claimed"] > reach) & (near["claimed"] <= disk)
        around, moved = displaced(place[here], points[here], control)
        aside = Neighbors(group[valid & (label == PEAK)], spots[valid & (label == PEAK)], workers).nearest(
            around, moved)[1]
        disk_control[here] = share_of((aside > reach) & (aside <= disk), eligible_sites(moved[:, 0], moved[:, 1], a))
        close = Neighbors(group[valid], spots[valid], workers).nearest(around, moved)[1] <= reach
        near_control[here] = share_of(close, eligible_sites(moved[:, 0], moved[:, 1], a))
    return out | {"candidate_class": kind.astype(str), "candidate_control": near_control,
                  "on_disk_control": disk_control}


def compared(own: pd.DataFrame, target: np.ndarray, other: pd.DataFrame, own_angle: np.ndarray, angle: np.ndarray,
             reach: float, control: float, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What another list holds within ``reach`` of every detection in the frame ``target``: ``found``, ``false``,
    ``ignored`` or ``none``. Then, as bytes of :func:`packed`, the displaced positions where it holds a detection, and
    those that are valid at both angles; a hit at a position that is not valid does not count.

    .. code-block:: python

        compared(own, own["frame"].to_numpy(), other_list, angle, angle, 1.0, 6.0, 8)[0]
    """
    lists = Neighbors(other["frame"].to_numpy(), other[["row", "col"]].to_numpy(np.float64), workers)
    at, distance = lists.nearest(target, own[["row", "col"]].to_numpy(np.float64))
    word = np.full(len(own), "none", object)
    near = distance <= reach
    word[near] = [OUTCOME[int(k)] for k in other["status"].to_numpy()[at[near]]]
    around, moved = displaced(target, own[["row", "col"]].to_numpy(np.float64), control)
    valid = np.ones(len(moved), bool)
    for angles in (own_angle, angle):
        each = np.repeat(angles, 8)
        for a in ANGLES:
            valid[each == a] &= eligible_sites(moved[each == a, 0], moved[each == a, 1], a)
    return word.astype(str), packed((lists.nearest(around, moved)[1] <= reach) & valid), packed(valid)


def describe(s: HRStudy, lists: Mapping[str, pd.DataFrame], frames: pd.DataFrame, sites: pd.DataFrame,
             table: pd.DataFrame, kernels: Kernels, workers: int) -> pd.DataFrame:
    """One row per chosen detection of every system with its candidate, its counterparts, contrast and place.

    Columns ``model_<system>`` and ``angle_<mrad>`` hold the outcome of the counterpart, ``none`` without one, or the
    reason why there is no comparison; they are empty for the own system and the own angle. Beside each, ``_hits`` and
    ``_valid`` hold the displaced positions as bytes, both 0 without a comparison. ``model_partners`` and
    ``angle_partners`` count the partners of a detection, ``model_shared`` and ``angle_shared`` hold the displaced
    positions that are valid for all of them.

    .. code-block:: python

        describe(s, lists, frames, sites, table, kernels, 8).query("population == 'bright_fp'")
    """
    rule, angle_of = s.cfg["unmatched"], frames["alpha_mrad"].to_numpy(np.int64)
    reach, near, control = (float(rule[k]) for k in ("candidate_px", "peer_px", "control_px"))
    place, sibling = siblings(frames)
    aligned, parts = aligned_with(frames, sites, sibling, place), []
    check_candidates(table, frames, sites, place)
    radius = np.array([a7.direct_beam_radius_px(float(a)) for a in ANGLES])
    for system in SYSTEMS:
        own = chosen_detections(lists[system], int(stable_key(rule["text"], system)[:12], 16))
        frame = own["frame"].to_numpy()
        angle, points = angle_of[frame], own[["row", "col"]].to_numpy(np.float64)
        order = np.array([ANGLES.index(a) for a in angle], np.int64)
        limit = np.array([kernels.visible[a] for a in ANGLES])[order] if len(own) else np.empty(0)
        out = own.assign(
            system=system, frame_id=frames["frame_id"].to_numpy()[frame], view=frames["kind"].to_numpy()[frame],
            alpha_mrad=angle, depth_index=frames["depth_index"].to_numpy()[frame],
            thickness_A=frames["thickness_A"].to_numpy()[frame],
            thickness_band=frames["thickness_band"].to_numpy()[frame], family=frames["family"].to_numpy()[frame],
            above_visibility=own["valid_C"].to_numpy(bool) & (np.nan_to_num(own["C"].to_numpy(np.float64),
                                                                          nan=-np.inf) > limit),
            beam_px=np.hypot(points[:, 0] - a7.CENTER[0], points[:, 1] - a7.CENTER[1]) - radius[order],
            edge_px=np.minimum(points, np.array(a7.SHAPE) - 1 - points).min(axis=1),
            **candidate_columns(own, place[frame], angle, table, reach, control, workers))
        for other in SYSTEMS:
            word, hits, valid = np.full(len(own), "", object), *np.zeros((2, len(own)), np.uint8)
            if other != system:
                word, hits, valid = compared(own, frame, lists[other], angle, angle, near, control, workers)
            out[f"model_{other}"] = word.astype(str)
            out[f"model_{other}_hits"], out[f"model_{other}_valid"] = hits, valid
        for k, a in enumerate(ANGLES):
            target = sibling[place[frame], k]
            # The position must exist there at all, lie on the same grid and outside of the mask of that angle.
            reasons = [angle == a, target < 0, ~aligned[frame, k], ~eligible_sites(points[:, 0], points[:, 1], a)]
            word, *masks = compared(own, target, lists[system], angle, np.full(len(own), a), near, control, workers)
            out[f"angle_{a}"] = np.select(reasons, ["", *UNAVAILABLE], word)
            for name, mask in zip(("hits", "valid"), masks, strict=True):
                out[f"angle_{a}_{name}"] = np.where(np.any(reasons, axis=0), np.uint8(0), mask)
        for group in PARTNERS:
            _, included, _, valid = partners(out, group)
            out[f"{group}_partners"], out[f"{group}_shared"] = included.sum(axis=1), shared_positions(valid, included)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------------


def partners(t: pd.DataFrame, group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For every detection (row) and column of a group: agreement, whether it is a partner, and its two bytes.

    A partner is fixed at the detection itself: not its own list, a frame that exists on the same grid, and a position
    that is valid there.

    .. code-block:: python

        agrees, included, hits, valid = partners(records, "angle")
    """
    words = t[list(PARTNERS[group])].to_numpy(object)
    hits, valid = (t[[f"{c}_{x}" for c in PARTNERS[group]]].to_numpy(np.uint8) for x in ("hits", "valid"))
    return np.isin(words, tuple(OUTCOME.values())), ~np.isin(words, ("", *UNAVAILABLE)), hits, valid


def features(t: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Every yes-or-no statement on some detections as ``(yes, comparable, local control)``.

    The control of a single partner covers its own valid displaced positions, that of a joint statement the positions
    shared by all partners. It is NaN where it is not defined, and never replaced by zero.

    .. code-block:: python

        yes, valid, control = features(records)["any_angle"]
    """
    every, no = np.ones(len(t), bool), np.full(len(t), np.nan)
    kind = t["candidate_class"].to_numpy()
    out = {f"class_{k}": (kind == k, every, no) for k in CLASSES}
    out["candidate_within"] = (np.isin(kind, ("claimed", "absorbed", "below_3")), every,
                               t["candidate_control"].to_numpy(np.float64))
    out["on_disk"] = t["on_disk"].to_numpy(bool), every, t["on_disk_control"].to_numpy(np.float64)
    out["above_visibility"] = (t["above_visibility"].to_numpy(bool), t["valid_C"].to_numpy(bool), no)
    for group, columns in PARTNERS.items():
        yes, included, hits, valid = partners(t, group)
        for i, c in enumerate(columns):
            out[c] = yes[:, i], included[:, i], bit_share(hits[:, i], valid[:, i])
            for name in OUTCOME.values():
                out[f"{c}_{name}"] = t[c].to_numpy() == name, included[:, i], no
        some, (all_hit, one_hits) = included.any(axis=1), joint_control(hits, valid, included)
        out[f"every_{group}"] = (yes | ~included).all(axis=1) & some, some, all_hit
        out[f"any_{group}"] = (yes & included).any(axis=1), some, one_hits
    return out


def groupings(t: pd.DataFrame, frames: pd.DataFrame, edges: Sequence[float]
              ) -> dict[str, tuple[np.ndarray, Callable[[Any], int]]]:
    """The groups of the summary: a label for every detection, and the eligible frames of every label.

    Every frame can hold detections at any distance from the mask or the edge, so all frames count there.

    .. code-block:: python

        label, count = groupings(records, frames, [0, 5, 15, 40, 200])["thickness_A"]
    """
    def distance(column: str) -> np.ndarray:
        bounds = [f"{a:g} to {b:g}" for a, b in itertools.pairwise(edges)]
        at = np.clip(np.searchsorted(edges, t[column].to_numpy(np.float64), side="right") - 1, 0, len(bounds) - 1)
        return np.array(bounds, object)[at] if len(t) else np.empty(0, object)

    whole = len(frames)
    out: dict[str, tuple[np.ndarray, Callable[[Any], int]]] = {"all": (np.full(len(t), "all", object), lambda _: whole)}
    for name, column in (("view", "kind"), ("alpha_mrad", "alpha_mrad"), ("thickness_A", "thickness_A"),
                         ("thickness_band", "thickness_band")):
        count = frames[column].value_counts()
        out[name] = t[name].to_numpy(), lambda v, c=count: int(c.get(v, 0))
    pair = frames["kind"] + " " + frames["alpha_mrad"].astype(int).astype(str) + " mrad"
    cells = pair.value_counts()
    out["view_angle"] = ((t["view"] + " " + t["alpha_mrad"].astype(int).astype(str) + " mrad").to_numpy(),
                         lambda v: int(cells.get(v, 0)))
    return out | {k: (distance(k), lambda _: whole) for k in ("beam_px", "edge_px")}


def summarize(t: pd.DataFrame, frames: pd.DataFrame, edges: Sequence[float]) -> pd.DataFrame:
    """Shares of every statement by angle, thickness, view and distance, over the comparisons that were possible.

    ``per_frame`` counts per eligible frame and is empty for the found sites, which are a sample. ``share`` covers all
    ``comparable`` detections; ``excluded`` ones have no comparison. ``control`` is the mean local control of the
    ``supported`` detections, those that have one, and ``share_supported`` the share of the same detections, to be read
    beside it. ``partners_1`` and ``partners_2`` count the comparable detections with one and with two partners.

    .. code-block:: python

        summarize(records, frames, [0, 5, 15, 40, 200]).query("by == 'thickness_A' and feature == 'any_angle'")
    """
    rows = []
    for (population, system), own in t.groupby(["population", "system"], sort=False):
        own = own.reset_index(drop=True)
        said = features(own)
        number = {f"{x}_{g}": own[f"{g}_partners"].to_numpy() for g in PARTNERS for x in ("every", "any")}
        number |= {c: np.ones(len(own), int) for columns in PARTNERS.values() for c in columns}
        for by, (label, count) in groupings(own, frames, edges).items():
            for value in pd.unique(pd.Series(label)):
                here, n = label == value, count(value)
                size = int(here.sum())
                head = {"population": population, "system": system, "by": by, "value": str(value), "frames": n,
                        "detections": size,
                        "per_frame": size / n if n and population != "bright_found" else math.nan}
                for name, (yes, valid, control) in said.items():
                    use = here & valid
                    both, k, hits = use & np.isfinite(control), int(use.sum()), int((yes & use).sum())
                    m = int(both.sum())
                    rows.append(head | {"feature": name, "comparable": k, "excluded": size - k, "count": hits,
                                        "share": hits / k if k else math.nan, "supported": m,
                                        "share_supported": int((yes & both).sum()) / m if m else math.nan,
                                        "control": float(control[both].mean()) if m else math.nan,
                                        **{f"partners_{n}": int((use & (number[name] == n)).sum()) if name in number
                                           else 0 for n in (1, 2)}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------------------------------------------------


def cases(t: pd.DataFrame) -> dict[str, np.ndarray]:
    """The contrasting cases of the pictures, as masks of the bright false positives.

    .. code-block:: python

        {k: int(v.sum()) for k, v in cases(records).items()}
    """
    said, kind = features(t), t["candidate_class"].to_numpy()
    every = {k: said[f"every_{k}"][0] for k in ("model", "angle")}
    none = {k: said[f"any_{k}"][1] & ~said[f"any_{k}"][0] for k in ("model", "angle")}
    return {"no candidate, in all systems and at all angles": (kind == "absent") & every["model"] & every["angle"],
            "no candidate, in this system and at this angle only": (kind == "absent") & none["model"] & none["angle"],
            "a candidate below 3 within 2 px": kind == "below_3",
            "an accepted site within 2 px, claimed by a better detection": kind == "claimed",
            "an unresolved site within 2 px, absorbed by a better detection": kind == "absorbed",
            "within 5 px of the beam mask": t["beam_px"].to_numpy(np.float64) < 5}


def pick_examples(t: pd.DataFrame, text: str, count: int) -> pd.DataFrame:
    """One bright false positive for every case that occurs, chosen by a stable key and never by its look.

    .. code-block:: python

        pick_examples(records, "hr-small-unmatched-v1", 6)[["case", "system", "frame"]]
    """
    own = t[t["population"] == "bright_fp"].reset_index(drop=True)
    key = np.array([stable_key(text, r.system, r.frame_id, str(r.site)) for r in own.itertuples()])
    rows, used = [], set()
    for name, mask in list(cases(own).items())[:count] if len(own) else []:
        order = [i for i in np.flatnonzero(mask)[np.argsort(key[mask], kind="stable")] if i not in used]
        if order:
            used.add(order[0])
            rows.append(own.iloc[order[0]].to_dict() | {"case": name, "cases": int(mask.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------------


def paths(s: HRStudy) -> dict[str, Path]:
    """The files of the inspection, apart from everything that the decision used.

    .. code-block:: python

        paths(s)["summary"].name        # 'unmatched_summary.parquet'
    """
    folder = s.layout.root / "analysis"
    return {"records": folder / "unmatched.parquet", "summary": folder / "unmatched_summary.parquet",
            "examples": folder / "unmatched_examples.parquet", "record": folder / "unmatched.json"}


def inspect(s: HRStudy, workers: int) -> dict[str, Any]:
    """Run the inspection once, after the recount agreed, and verify that it changed no label, match or decision.

    .. code-block:: python

        inspect(s, 64)["unavailable"]
    """
    done = receipt(s, "unmatched", hashes=True)
    if done is not None:
        return done["record"]
    before = ["references", "calibration", "candidates", "choices", "decisions", "recount",
              *(f"scored-{fit_name(k, s.seed)}" for k in SYSTEMS)]
    choices = finished(s, "choices")["record"]["cutoffs"]
    finished(s, "candidates", hashes=True)
    finished(s, "recount")
    folder, rule = s.layout.references, s.cfg["unmatched"]
    frames, sites = (pd.read_parquet(folder / f"primary_{k}.parquet") for k in ("frames", "sites"))
    lists = {k: retained(s, k, choices[fit_name(k, s.seed)], frames["kind"].to_numpy()) for k in SYSTEMS}
    table = read_candidates(C.path(s), frames, siblings(frames)[0])
    records = describe(s, lists, frames, sites, table, Kernels.load(s.layout.measure / "kernels.npz"), workers)
    summary = summarize(records, frames, rule["mask_px"])
    examples = pick_examples(records, rule["text"], int(rule["overlays"]))
    own = records[records["population"] == "bright_fp"]
    record = {
        "use": "inspection only: no label, input, cutoff, score or decision depends on it",
        "detections": {k: {x: int(n) for x, n in g["population"].value_counts().items()} for k, g in
                       records.groupby("system")},
        "classes": {k: {c: int((g["candidate_class"] == c).sum()) for c in CLASSES} for k, g in own.groupby("system")},
        "unavailable": {k: {f"{a}": {r: int((g[f"angle_{a}"] == r).sum()) for r in UNAVAILABLE} for a in ANGLES}
                        for k, g in own.groupby("system")},
        "joint_control": {k: {x: {"partners": {f"{n}": int((g[f"{x}_partners"] == n).sum()) for n in (0, 1, 2)},
                                  "no_shared_position": int(((g[f"{x}_partners"] > 0) & (g[f"{x}_shared"] == 0)).sum())}
                              for x in PARTNERS} for k, g in own.groupby("system")},
        "examples": examples[["case", "cases", "system", "frame", "site"]].to_dict("records") if len(examples) else []}
    p = paths(s)
    outputs = [write_table(p[k], v) for k, v in (("records", records), ("summary", summary), ("examples", examples))]
    write_json(p["record"], record)
    for name in before:                                               # labels, matches and decision are what they were
        finished(s, name, hashes=True)
    write_receipt(s, "unmatched", "hr-unmatched", [*outputs, p["record"]], record, after=before)
    return record


__all__ = ["CLASSES", "OUTCOME", "PARTNERS", "POPULATIONS", "UNAVAILABLE", "Neighbors", "aligned_with", "bit_share",
           "candidate_columns", "cases", "check_candidates", "chosen_detections", "compared", "describe", "displaced",
           "features", "inspect", "joint_control", "packed", "partners", "paths", "pick_examples", "read_candidates",
           "retained", "share_of", "shared_positions", "siblings", "summarize"]
