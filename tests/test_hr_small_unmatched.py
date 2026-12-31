"""The inspection of bright false positives by hand: kinds of A8 candidates, counterparts in other systems and at other
angles, reasons why a comparison is impossible, the local control, denominators and the choice of examples."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hr_small_helpers import tiny_study

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import PEAK, UNRESOLVED, eligible_sites
from bragg_spotiflow.hr_small import unmatched as U
from bragg_spotiflow.hr_small.candidates import SHOULDER, table_of
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7.census import ANGLES

EDGES = [0, 5, 15, 40, 200]
# Accepted, unresolved by score, unresolved as a shoulder, below 3, and one inside the beam mask of 4 mrad only.
RADIUS = {a: a7.direct_beam_radius_px(float(a)) for a in ANGLES}
INNER = (128.0, 128.0 + RADIUS[4] - 1.5)
CANDIDATES = [(60.0, 60.0, 9.0, PEAK, 3), (60.0, 90.0, 4.0, UNRESOLVED, 1), (60.0, 120.0, 8.0, UNRESOLVED, SHOULDER),
              (60.0, 150.0, 1.5, 0, 0), (*INNER, 9.0, PEAK, 3), (90.0, 60.0, 9.0, PEAK, 3)]


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    return tiny_study(tmp_path_factory.mktemp("study"))


def frames_of(views: Sequence[tuple[str, int]], angles: Sequence[int] = ANGLES) -> pd.DataFrame:
    """One frame per angle of every ``(child, depth)``; all views belong to one parent."""
    rows = [{"child_uuid": c, "depth_index": d, "alpha_mrad": a, "parent_uuid": "p", "kind": "Z", "family": 0,
             "thickness_A": 20 * (d + 1), "thickness_band": "20-100 A", "frame_id": f"{c}/{d}/{a}"}
            for c, d in views for a in angles]
    return pd.DataFrame(rows).assign(frame=range(len(rows)))


def candidates_of(rows: Sequence[tuple] = CANDIDATES, child: str = "c", depth: int = 0) -> pd.DataFrame:
    return table_of(pd.DataFrame(rows, columns=["row", "col", "z", "label", "reason"]), child, depth)


def sites_of(frames: pd.DataFrame, tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The accepted sites of every frame, as the labels hold them."""
    parts = []
    for r in frames.itertuples():
        t = next(t for t in tables if (t["child_uuid"].iloc[0], t["depth_index"].iloc[0]) == (r.child_uuid,
                                                                                            r.depth_index))
        own = t[(t["label"] == PEAK) & t[f"eligible_{r.alpha_mrad}mrad"]]
        parts.append(own[["row", "col"]].assign(frame=r.frame))
    return pd.concat(parts, ignore_index=True)


def list_of(rows: Sequence[tuple], bright: bool | Sequence[bool] = True) -> pd.DataFrame:
    """Listed detections ``(frame, row, col, status)`` with their contrast at the integer anchor."""
    t = pd.DataFrame(rows, columns=["frame", "row", "col", "status"]).astype({"frame": int})
    return t.assign(site=np.arange(len(t)), anchor_row=t["row"].round().astype(int), I=1.0, C=0.5, valid_C=True,
                    anchor_col=t["col"].round().astype(int), logit=1.0, ref=-1, bright=bright)


def described(s: HRStudy, lists: dict[str, pd.DataFrame], frames: pd.DataFrame, tables: Sequence[pd.DataFrame],
              sites: pd.DataFrame | None = None) -> pd.DataFrame:
    place = U.siblings(frames)[0]
    order = {(r.child_uuid, r.depth_index): p for r, p in zip(frames.itertuples(), place, strict=True)}
    table = pd.concat([t.assign(place=order[t["child_uuid"].iloc[0], t["depth_index"].iloc[0]]) for t in tables],
                      ignore_index=True)
    kernels = Kernels.load(s.layout.measure / "kernels.npz")
    return U.describe(s, {k: lists.get(k, list_of([])) for k in SYSTEMS}, frames, sites_of(frames, tables) if sites is
                      None else sites, table, kernels, 1)


# ----------------------------------------------------------------------------------------------------------- neighbors


def test_neighbors_never_come_from_another_frame() -> None:
    n = U.Neighbors(np.array([0, 1]), np.array([[10.0, 10.0], [50.0, 50.0]]))
    index, distance = n.nearest(np.array([0, 1, 1, 2]), np.array([[10, 13], [50, 50], [10, 10], [10, 10]]))
    assert index.tolist() == [0, 1, 1, -1] and distance[:2].tolist() == [3.0, 0.0]
    assert distance[2] == pytest.approx(math.hypot(40, 40)) and distance[3] == math.inf
    index, distance = U.Neighbors(np.empty(0), np.empty((0, 2))).nearest(np.array([0]), np.array([[1.0, 1.0]]))
    assert index.tolist() == [-1] and distance.tolist() == [math.inf]


def test_the_local_control_follows_the_local_density() -> None:
    group, points = np.zeros(1, int), np.array([[100.0, 100.0]])
    around, moved = U.displaced(group, points, 6.0)
    assert np.hypot(*(moved - points).T) == pytest.approx(np.full(8, 6.0))
    assert len(np.unique(moved.round(6), axis=0)) == 8
    crowded = np.argwhere(np.ones((40, 40))) + 80.0                                       # a detection in every pixel
    for spots, level in ((crowded, 1.0), (points, 0.0), (points + np.array([0.0, 6.0]), 0.125)):
        d = U.Neighbors(np.zeros(len(spots), int), spots).nearest(around, moved)[1]
        assert U.share_of(d <= 1.0, np.ones(8, bool)).tolist() == [level]
        assert U.bit_share(U.packed(d <= 1.0), U.packed(np.ones(8))).tolist() == [level]
    # Positions that are not valid leave the denominator; without a valid one there is no level.
    assert U.share_of(np.ones(8), [1, 0, 0, 0, 0, 0, 0, 0]).tolist() == [1.0]
    assert np.isnan(U.share_of(np.ones(8), np.zeros(8))).all()


# ---------------------------------------------------------------------------------------------------------- candidates


def test_every_kind_of_candidate_at_a_false_positive(s: HRStudy) -> None:
    frames, table = frames_of([("c", 0)]), candidates_of()
    spots = [(60, 61.5), (60, 91), (60, 121), (60, 151), INNER, (200, 200), (60, 152.5)]
    four = list_of([(2, *p, FP) for p in spots])                                          # the frame at 4 mrad
    t = described(s, {"hrformer_s": four}, frames, [table]).set_index("site")
    assert t["candidate_class"].tolist() == ["claimed", "absorbed", "absorbed", "below_3", "masked", "absent", "absent"]
    assert t["candidate_px"].iloc[:4].tolist() == [1.5, 1.0, 1.0, 1.0] and t["candidate_px"].iloc[4] == 0
    assert t["candidate_z"].iloc[:4].tolist() == [9.0, 4.0, 8.0, 1.5]                     # the continuous score
    assert t["candidate_shoulder"].tolist() == [False, False, True, False, False, False, False]
    assert not t["candidate_valid"].iloc[4] and t["candidate_px"].iloc[5] > 2              # recorded although far away
    # At 1 mrad the inner site is valid, so a second detection there finds it claimed.
    one = described(s, {"hrformer_s": list_of([(0, *INNER, FP)])}, frames, [table])
    assert one["candidate_class"].tolist() == ["claimed"] and one["candidate_valid"].all()


def test_a_detection_on_a_known_disk_but_off_its_center(s: HRStudy) -> None:
    """The disk has a radius of 2.54, 5.08 and 10.16 px at 1, 2 and 4 mrad."""
    frames, table = frames_of([("c", 0)]), candidates_of([(60.0, 60.0, 9.0, PEAK, 3)])
    spots = [(k, 60.0, 60.0 + d, FP) for k in range(3) for d in (1.9, 2.5, 5.0, 10.0, 11.0)]
    t = described(s, {"spotiflow": list_of(spots)}, frames, [table])
    want = {1: [2.5], 2: [2.5, 5.0], 4: [2.5, 5.0, 10.0]}
    for a, own in t.groupby("alpha_mrad"):
        assert own.loc[own["on_disk"], "site_px"].tolist() == want[a]
        assert own["candidate_class"].tolist() == ["claimed", *["absent"] * 4]
    # At 4 mrad 6 px beside the last one: positions within 10.16 px of the center count for the local control.
    last = t[(t["alpha_mrad"] == 4) & (t["site_px"] == 11)].iloc[0]
    d = np.hypot(6 * np.sin(np.arange(8) * np.pi / 4), 11 + 6 * np.cos(np.arange(8) * np.pi / 4))
    assert last["on_disk_control"] == pytest.approx(((d > 2) & (d < 10.16)).mean())
    yes, valid, _ = U.features(t)["on_disk"]
    assert yes.sum() == 6 and valid.all()


def test_an_accepted_site_in_reach_comes_before_a_nearer_weak_candidate(s: HRStudy) -> None:
    frames = frames_of([("c", 0)])
    table = candidates_of([(60.0, 60.0, 9.0, PEAK, 3), (60.0, 62.0, 1.0, 0, 0)])
    t = described(s, {"spotiflow": list_of([(0, 60, 61.7, FP)])}, frames, [table])
    assert t["candidate_class"].tolist() == ["claimed"] and t["candidate_z"].tolist() == [1.0]


def test_a_candidate_table_of_other_labels_is_refused(s: HRStudy) -> None:
    frames, table = frames_of([("c", 0)]), candidates_of()
    good, empty = sites_of(frames, [table]), {"spotiflow": list_of([(0, 200, 200, FP)])}
    described(s, empty, frames, [table], good)
    for wrong in (good.iloc[1:], good.assign(row=good["row"] + 0.01 * (good.index == 0)),
                  pd.concat([good, good.iloc[:1]]).sort_values("frame", kind="stable")):
        with pytest.raises(RuntimeError, match="do not hold the accepted sites"):
            described(s, empty, frames, [table], wrong)


# -------------------------------------------------------------------------------------------------------- counterparts


def test_other_systems_agree_within_one_pixel_of_the_same_frame(s: HRStudy) -> None:
    frames, table = frames_of([("c", 0), ("d", 0)]), [candidates_of(), candidates_of(child="d")]
    own = list_of([(0, 200, 200, FP), (0, 180, 60, FP), (0, 170, 170, FP), (0, 40, 40, FP)])
    other = list_of([(0, 200, 201, FP), (0, 180, 60.5, IGNORED), (0, 170, 171.01, TP), (0, 170, 169, TP),
                     (3, 40, 40, FP)])                                                    # another view, equal position
    t = described(s, {"spotiflow": own, "hrvmamba_s": other}, frames, table)
    mine = t[t["system"] == "spotiflow"]
    assert mine["model_hrvmamba_s"].tolist() == ["false", "ignored", "found", "none"]
    assert set(mine["model_hrformer_s"]) == {"none"} and set(mine["model_spotiflow"]) == {""}
    assert (mine[["model_spotiflow_hits", "model_spotiflow_valid", "model_hrvmamba_s_hits"]] == 0).all(axis=None)
    assert (mine["model_hrvmamba_s_valid"] == 255).all() and (mine["model_partners"] == 2).all()
    said = U.features(mine)
    assert np.isnan(said["model_spotiflow"][2]).all() and (said["model_hrvmamba_s"][2] == 0).all()


def test_other_angles_need_the_same_view_and_depth_a_common_grid_and_a_valid_position(s: HRStudy) -> None:
    frames = frames_of([("c", 0), ("c", 1), ("d", 0)])
    tables = [candidates_of(depth=0), candidates_of(depth=1), candidates_of(child="d")]
    # The false positive at 1 mrad recurs at 2 mrad; at 4 mrad only another depth and another view hold it.
    rows = [(0, 200, 200, FP), (1, 200.5, 200, TP), (5, 200, 200, FP), (8, 200, 200, FP), (0, *INNER, FP),
            (1, *INNER, IGNORED)]
    t = described(s, {"spotiflow": list_of(rows)}, frames, tables)
    first = t[(t["frame"] == 0) & (t["row"] == 200)].iloc[0]
    assert (first["angle_1"], first["angle_2"], first["angle_4"]) == ("", "found", "none")
    inner = t[(t["frame"] == 0) & (t["row"] != 200)].iloc[0]
    assert (inner["angle_2"], inner["angle_4"]) == ("ignored", "masked") and inner["angle_4_valid"] == 0
    assert (first["angle_partners"], inner["angle_partners"]) == (2, 1)
    assert set(t.loc[t["frame"] == 5, "angle_1"]) == {"none"}

    # A frame that does not exist, and one whose label coordinates are shifted: no comparison, whatever is found there.
    few = frames[~((frames["child_uuid"] == "c") & (frames["alpha_mrad"] == 4))].reset_index(drop=True)
    few["frame"] = range(len(few))
    t = described(s, {"spotiflow": list_of([(0, 200, 200, FP)])}, few, tables)
    assert t["angle_4"].tolist() == ["no frame"] and t["angle_2"].tolist() == ["none"]
    sites = sites_of(frames, tables)
    place, table = U.siblings(frames)
    assert U.aligned_with(frames, sites, table, place).all()
    moved = sites.assign(col=sites["col"] + 0.5 * (sites["frame"] == 1))
    ok = U.aligned_with(frames, moved, table, place)
    assert ok[0].tolist() == [True, False, True] and ok[2].tolist() == [True, False, True] and ok[3:].all()
    assert not U.aligned_with(frames, sites.iloc[:0], table, place).any()                 # nothing to verify it with


def test_frames_of_one_view_must_share_parent_orientation_and_depth() -> None:
    frames = frames_of([("c", 0), ("c", 1)])
    place, table = U.siblings(frames)
    assert place.tolist() == [0, 0, 0, 1, 1, 1] and table.tolist() == [[0, 1, 2], [3, 4, 5]]
    for column, value in (("parent_uuid", "q"), ("kind", "F"), ("thickness_A", 7)):
        with pytest.raises(RuntimeError, match="another parent, orientation or thickness"):
            U.siblings(frames.assign(**{column: [value, *frames[column].iloc[1:]]}))
    with pytest.raises(RuntimeError, match="occurs twice"):
        U.siblings(frames.assign(alpha_mrad=[1, 1, 4, 1, 2, 4]))


def test_the_place_is_the_distance_to_the_mask_and_to_the_edge(s: HRStudy) -> None:
    frames, table = frames_of([("c", 0)]), candidates_of()
    rows = [(a, 128.0, 128.0 + RADIUS[ANGLES[a]] + 3, FP) for a in range(3)] + [(0, 250.0, 100.0, FP)]
    t = described(s, {"spotiflow": list_of(rows)}, frames, [table])
    assert t["beam_px"].iloc[:3].tolist() == pytest.approx([3.0] * 3) and t["edge_px"].iloc[3] == 5.0
    kernels = Kernels.load(s.layout.measure / "kernels.npz")
    assert t["above_visibility"].tolist() == [kernels.visible[int(a)] < 0.5 for a in t["alpha_mrad"]]
    blind = described(s, {"spotiflow": list_of(rows).assign(valid_C=False)}, frames, [table])
    assert not blind["above_visibility"].any() and U.features(blind)["above_visibility"][1].sum() == 0


# -------------------------------------------------------------------------------------------------- choice and summary


def test_ignored_detections_stay_apart_and_the_control_follows_the_frames() -> None:
    rows = [(f, 10 * k, 10, FP) for f, n in ((0, 2), (1, 1)) for k in range(n)] + [(0, 5, 5, IGNORED)]
    rows += [(f, 10 * k, 90, TP) for f in range(3) for k in range(1 if f == 0 else 6)]
    t = list_of(rows, bright=[True] * len(rows))
    t.loc[t.index[1], "bright"] = False                                                   # dark: not looked at
    out = U.chosen_detections(t, 3)
    assert out["population"].value_counts().to_dict() == {"bright_fp": 2, "bright_ignored": 1, "bright_found": 2}
    # One false positive in frame 0 and one in frame 1; frame 2 has none, so it gives no control.
    assert sorted(out.loc[out["population"] == "bright_found", "frame"]) == [0, 1]
    pd.testing.assert_frame_equal(out, U.chosen_detections(t, 3))
    assert (out.loc[out["population"] == "bright_fp", "status"] == FP).all()


def test_shares_use_the_possible_comparisons_and_rates_the_eligible_frames(s: HRStudy) -> None:
    frames = frames_of([("c", 0), ("c", 1)])
    tables = [candidates_of(depth=0), candidates_of(depth=1)]
    rows = [(0, 200, 200, FP), (0, *INNER, FP), (1, 200, 200, FP), (3, 200, 200, FP), (0, 60, 60, TP),
            (1, 60, 60, TP)]
    records = described(s, {"spotiflow": list_of(rows), "hrformer_s": list_of([(0, 200, 200, TP)])}, frames, tables)
    t = U.summarize(records, frames, EDGES).set_index(["population", "system", "by", "value", "feature"])

    def cell(by: str, value: str, feature: str, population: str = "bright_fp") -> pd.Series:
        return t.loc[(population, "spotiflow", by, value, feature)]

    whole = cell("all", "all", "angle_4")
    assert (whole["detections"], whole["frames"], whole["per_frame"]) == (4, 6, 4 / 6)
    assert (whole["comparable"], whole["count"], whole["share"]) == (3, 0, 0.0)           # one position is masked there
    thin, thick = (cell("thickness_A", x, "any_angle") for x in ("20", "40"))
    assert (thin["frames"], thin["per_frame"], thin["count"]) == (3, 1.0, 2) and thin["share"] == pytest.approx(2 / 3)
    assert (thick["detections"], thick["share"]) == (1, 0.0)
    assert cell("all", "all", "model_hrformer_s")["count"] == 1 and cell("all", "all", "class_masked")["count"] == 0
    assert cell("all", "all", "class_claimed")["count"] == 1                               # the inner one, at 1 mrad
    assert cell("beam_px", "40 to 200", "any_angle")["detections"] == 3
    control = cell("all", "all", "any_angle", "bright_found")
    assert control["share"] == 1.0 and math.isnan(control["per_frame"])                    # a sample has no rate


# ------------------------------------------------------------------------------ joint agreement at displaced positions


def bits(*offsets: int) -> int:
    """The byte of some displaced positions, numbered from 1 to 8."""
    return sum(1 << (k - 1) for k in offsets)


HALVES = [((1, 2, 3, 4), (1, 2, 3, 4), 0.5, 0.5), ((1, 2, 3, 4), (5, 6, 7, 8), 0.0, 1.0),
          ((1, 2, 3, 4), (3, 4, 5, 6), 0.25, 0.75)]


@pytest.mark.parametrize("group", ["model", "angle"])
@pytest.mark.parametrize(("a", "b", "both", "either"), HALVES)
def test_partners_are_compared_at_the_same_displaced_positions(s: HRStudy, group: str, a: tuple[int, ...],
                                                               b: tuple[int, ...], both: float, either: float) -> None:
    """The cases of the brief, from lists of detections: each partner holds 4 of the 8 positions around a detection."""
    frames, table = frames_of([("c", 0)]), candidates_of()
    _, around = U.displaced(np.zeros(1, int), np.array([[200.0, 200.0]]), 6.0)
    where = [[(*around[k - 1], FP) for k in offsets] for offsets in (a, b)]
    if group == "model":
        lists = {"spotiflow": list_of([(0, 200, 200, FP)]), "hrformer_s": list_of([(0, *x) for x in where[0]]),
                 "hrvmamba_s": list_of([(0, *x) for x in where[1]])}
        partners = ("model_hrformer_s", "model_hrvmamba_s")
    else:
        lists = {"spotiflow": list_of([(0, 200, 200, FP), *((1, *x) for x in where[0]), *((2, *x) for x in where[1])])}
        partners = ("angle_2", "angle_4")
    t = described(s, lists, frames, [table])
    own = t[(t["system"] == "spotiflow") & (t["frame"] == 0)]
    assert len(own) == 1 and [int(own[f"{c}_hits"].iloc[0]) for c in partners] == [bits(*a), bits(*b)]
    assert (own[f"{group}_partners"].iloc[0], own[f"{group}_shared"].iloc[0]) == (2, 255)
    said = U.features(own)
    assert [said[c][2][0] for c in partners] == [0.5, 0.5]                                # the rates of each one stay
    assert (said[f"every_{group}"][2][0], said[f"any_{group}"][2][0]) == (both, either)
    row = U.summarize(own, frames, EDGES).query("by == 'alpha_mrad' and value == '1'").set_index("feature")
    assert row.loc[f"every_{group}", "control"] == both and row.loc[f"any_{group}", "control"] == either
    assert (row.loc[f"every_{group}", ["partners_1", "partners_2", "supported"]] == [0, 1, 1]).all()


def with_masks(records: pd.DataFrame, *cases: tuple[str, str, int, int, int, int]) -> pd.DataFrame:
    """One detection at 1 mrad per case ``(angle 2, angle 4, hits, valid, hits, valid)`` with its counts."""
    t = pd.concat([records.iloc[:1]] * len(cases), ignore_index=True)
    t["angle_1"], t["angle_1_hits"], t["angle_1_valid"] = "", np.uint8(0), np.uint8(0)
    for i, name in enumerate(("angle_2", "angle_4")):
        t[name] = [c[i] for c in cases]
        t[f"{name}_hits"] = np.array([c[2 + 2 * i] for c in cases], np.uint8)
        t[f"{name}_valid"] = np.array([c[3 + 2 * i] for c in cases], np.uint8)
    _, included, _, valid = U.partners(t, "angle")
    return t.assign(angle_partners=included.sum(axis=1), angle_shared=U.shared_positions(valid, included))


def test_only_positions_valid_for_every_partner_enter_the_joint_control(s: HRStudy) -> None:
    frames, table = frames_of([("c", 0)]), candidates_of()
    records = described(s, {"spotiflow": list_of([(0, 200, 200, FP)])}, frames, [table])
    t = with_masks(
        records,
        ("found", "none", bits(1, 2, 3), bits(1, 2, 3, 4), bits(3, 4, 5), bits(3, 4, 5, 6)),      # they share 3 and 4
        ("found", "masked", bits(1), bits(1, 2, 3, 4), 0, 0),                                     # one partner
        ("no frame", "masked", 0, 0, 0, 0),                                                       # none
        ("found", "false", bits(1, 2), bits(1, 2, 3, 4), bits(5), bits(5, 6, 7, 8)),              # nothing is shared
        ("none", "none", 0, 0, 0, 0))                                                             # nothing is valid
    said = U.features(t)
    assert t["angle_partners"].tolist() == [2, 1, 0, 2, 2]
    assert t["angle_shared"].tolist() == [bits(3, 4), bits(1, 2, 3, 4), 0, 0, 0]
    np.testing.assert_equal(said["every_angle"][2], [0.5, 0.25, np.nan, np.nan, np.nan])
    np.testing.assert_equal(said["any_angle"][2], [1.0, 0.25, np.nan, np.nan, np.nan])
    # Each partner keeps the rate over its own valid positions.
    np.testing.assert_equal(said["angle_2"][2], [0.75, 0.25, np.nan, 0.5, np.nan])
    np.testing.assert_equal(said["angle_4"][2], [0.75, np.nan, np.nan, 0.25, np.nan])
    assert said["any_angle"][0].tolist() == [True, True, False, True, False]
    assert said["every_angle"][0].tolist() == [False, True, False, True, False]
    assert said["every_angle"][1].tolist() == [True, True, False, True, True]

    # The table: 4 of 5 can be compared, 2 of them have a control, and both rates beside it cover these 2.
    rows = U.summarize(t, frames, EDGES).query("by == 'all'").set_index("feature")
    every, some = rows.loc["every_angle"], rows.loc["any_angle"]
    for r in (every, some):
        assert (r["detections"], r["comparable"], r["excluded"], r["supported"]) == (5, 4, 1, 2)
        assert (r["partners_1"], r["partners_2"]) == (1, 3)
    assert (every["count"], every["share"], every["share_supported"], every["control"]) == (2, 0.5, 0.5, 0.375)
    assert (some["count"], some["share"], some["share_supported"], some["control"]) == (3, 0.75, 1.0, 0.625)
    # Without any support there is no control, never a zero.
    none = U.summarize(t.iloc[3:], frames, EDGES).query("by == 'all'").set_index("feature").loc["any_angle"]
    assert (none["comparable"], none["supported"]) == (2, 0) and none["share"] == 0.5
    assert np.isnan(none["control"]) and np.isnan(none["share_supported"])


def test_a_position_in_the_mask_of_one_angle_leaves_the_joint_control_of_all(s: HRStudy) -> None:
    """A detection 3 px outside the mask of 4 mrad: some of its displaced positions are valid at 1 and 2 mrad only."""
    frames, table = frames_of([("c", 0)]), candidates_of()
    at = (128.0, 128.0 + RADIUS[4] + 3)
    _, around = U.displaced(np.zeros(1, int), np.array([at]), 6.0)
    ok = eligible_sites(around[:, 0], around[:, 1], 4)
    assert 0 < ok.sum() < 8 and eligible_sites(around[:, 0], around[:, 1], 2).all()
    lists = {"spotiflow": list_of([(0, *at, FP), *((f, *p, FP) for f in (1, 2) for p in around)])}
    t = described(s, lists, frames, [table])
    one = t[t["frame"] == 0].iloc[0]
    assert (one["angle_2_valid"], one["angle_4_valid"]) == (255, one["angle_shared"]) and one["angle_4_hits"] == \
        one["angle_4_valid"] == int(U.packed(ok)[0])
    # Seen from 4 mrad the same positions are not valid in the own frame either.
    four = described(s, {"spotiflow": list_of([(2, *at, FP)])}, frames, [table]).iloc[0]
    assert four["angle_1_valid"] == four["angle_2_valid"] == four["model_shared"] == one["angle_shared"]


def test_examples_follow_a_key_and_cover_different_cases(s: HRStudy) -> None:
    frames, table = frames_of([("c", 0)]), candidates_of()
    everywhere = [(f, 200, 200, FP) for f in range(3)]
    rows = [*everywhere, (0, 60, 61, FP), (0, 60, 91, FP), (0, 60, 151, FP), (0, 170, 40, FP), (0, 171.5, 40, FP)]
    records = described(s, {"spotiflow": list_of(rows), "hrformer_s": list_of(everywhere),
                            "hrvmamba_s": list_of(everywhere)}, frames, [table])
    out = U.pick_examples(records, "text", 6)
    assert out["case"].tolist() == list(U.cases(records))[:5]                             # nothing lies near the mask
    assert out["cases"].tolist() == [9, 2, 1, 1, 1] and not out.duplicated(["system", "site"]).any()
    pd.testing.assert_frame_equal(out, U.pick_examples(records.sample(frac=1, random_state=0), "text", 6))
    assert len(U.pick_examples(records, "text", 2)) == 2
    assert U.pick_examples(records.iloc[:0], "text", 6).empty


def test_the_candidate_table_keeps_scores_below_three_and_shoulders(tmp_path: Path) -> None:
    frames = frames_of([("c", 0), ("d", 1)])
    path = tmp_path / "candidates.parquet"
    pd.concat([candidates_of(), candidates_of(child="d", depth=1), candidates_of(child="other")]).to_parquet(path)
    place = U.siblings(frames)[0]
    t = U.read_candidates(path, frames, place)
    assert len(t) == 2 * len(CANDIDATES) and sorted(t["place"].unique()) == [0, 1]        # no view of another study
    own = t[t["place"] == 0]
    assert own["z"].min() == 1.5 and own["shoulder"].sum() == 1
    inner = own[own["col"] == INNER[1]].iloc[0]
    assert [bool(inner[f"eligible_{a}mrad"]) for a in ANGLES] == [True, True, False]
    assert (own["eligible_1mrad"] == eligible_sites(own["row"], own["col"], 1)).all()
