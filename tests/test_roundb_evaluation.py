"""Known answers for the quantities that Round B adds to the evaluation of Round 7."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from round7_helpers import NOTHING, World, frames_table, sites_table, table_of
from roundb_helpers import tiny_roundb

from bragg_spotiflow.round7 import decisions as D
from bragg_spotiflow.round7 import evaluate as E7
from bragg_spotiflow.roundb import evaluate as E
from bragg_spotiflow.roundb import frozen as F
from bragg_spotiflow.roundb.report import points_table
from bragg_spotiflow.roundb.settings import RoundB

ROWS = np.vstack([np.ones((1, 4), int), [[2, 0, 1, 1], [0, 2, 1, 1]], 1 - np.eye(4, dtype=int)])


@pytest.fixture
def b(tmp_path: Path) -> RoundB:
    return tiny_roundb(tmp_path)


def context(sites: list[tuple[int, float, float]], kinds: str = "ZZFF", **groups: Any) -> Any:
    return World(frames_table(list(kinds)), sites_table(sites, **groups), NOTHING, table_of([(0, 1, 1, 0)])).context()


# ----------------------------------------------------------------------------------------- coverage with equal lengths


def test_more_candidates_alone_do_not_raise_the_coverage() -> None:
    t = context([(0, 50, 50), (0, 50, 60), (1, 80, 80), (2, 90, 90), (3, 90, 90)])
    old = table_of([(0, 50, 50, 5.0), (1, 80, 80, 5.0), (2, 90, 90, 5.0), (3, 20, 20, 5.0)])
    # The same candidates first, then many more; the second site of frame 0 is only found by the extra ones.
    extra = [(0, 50, 60, 1.0), (0, 10, 10, 0.5), (3, 90, 90, 1.0)]
    long = table_of([*old[["frame", "row", "col", "score"]].itertuples(index=False, name=None), *extra])
    long = long.sort_values(["frame", "score"], ascending=[True, False], ignore_index=True)
    new, ref = E.coverage_pair(t, long, old, ROWS, 2.0, None)
    # Z: sites 2 + 1, found 1 + 1. F: 1 + 1 sites, one found.
    assert new["coverage@equal|Z"][0] == ref["coverage@equal|Z"][0] == pytest.approx(2 / 3)
    assert new["coverage@equal|F"][0] == ref["coverage@equal|F"][0] == pytest.approx(1 / 2)
    better = table_of([(0, 50, 60, 5.0), (0, 50, 50, 4.0), (1, 80, 80, 5.0), (2, 90, 90, 5.0), (3, 90, 90, 5.0)])
    again = E.coverage_pair(t, better, old, ROWS, 2.0, None)
    assert again[0]["coverage@equal|F"][0] == 1.0 and again[0]["coverage@equal|Z"][0] == pytest.approx(2 / 3)
    # Family weights: twice family 0 (one of two found) without family 1 gives a half.
    assert again[0]["coverage@equal|Z"][1] == pytest.approx(1 / 2)


def test_two_sites_need_two_candidates_and_suppressed_ones_do_not_count() -> None:
    t = context([(0, 50, 50), (0, 50, 52.5), (2, 9, 9)])
    one = table_of([(0, 50, 51.2, 5.0), (0, 50, 51.4, 4.0)])
    new, _ = E.coverage_pair(t, one, one, ROWS, 2.0, None)
    assert new["coverage@equal|Z"][0] == 1.0
    new, _ = E.coverage_pair(t, one.assign(suppressor_2=[-1, 0]), one, ROWS, 2.0, None)
    assert new["coverage@equal|Z"][0] == pytest.approx(1 / 2)


# ------------------------------------------------------------------------------------------------ errors of fixed pairs


def test_errors_belong_to_the_pairs_of_the_unrefined_detector(b: RoundB) -> None:
    sites = [(0, 50, 50), (1, 60, 60), (2, 70, 70), (3, 80, 80)]
    found = [(0, 50, 51.0, 3.0), (1, 60, 61.0, 3.0), (2, 70, 70.5, 3.0), (3, 80, 81.5, 3.0), (3, 20, 20, 1.0)]
    w = World(frames_table(list("ZZFF")), sites_table(sites), NOTHING, table_of(found))
    t, events = w.matched(b.a)
    half = w.proposals.assign(col=[50.5, 60.5, 70.25, 80.75, 20])
    lost = w.proposals.assign(col=[50.0, 63.0, 70.5, 81.5, 20])                   # the pair of frame 1 is pushed away
    out = E.error_draws(t, events, {"same": w.proposals, "half": half, "lost": lost}, ROWS)
    near = E.ERROR_BIN
    assert out["same"]["p90|Z"][0] == pytest.approx(1.0, abs=near)
    assert out["same"]["median|F"][0] == pytest.approx(0.5, abs=near)
    assert out["half"]["p90|F"][0] == pytest.approx(0.75, abs=near)
    assert out["lost"]["p90|Z"][0] == pytest.approx(3.0, abs=near)                 # it still counts, with its new error
    assert out["lost"]["p90|Z"][1] == pytest.approx(0.0, abs=near)                 # family 1 is absent from this draw
    effects = E.paired(([out["half"]], [out["same"]]), ROWS)
    assert effects["p90", "ZF", "reduction"]["delta"] == pytest.approx(0.5, abs=0.01)
    with pytest.raises(RuntimeError, match="other candidates"):
        E.error_draws(t, events, {"new": w.proposals.assign(site=[0, 0, 0, 1, 0])}, ROWS)


def test_corrections_and_classes_come_from_the_matching(b: RoundB) -> None:
    unclear = pd.DataFrame({"frame": [0], "row": [120.0], "col": [120.0]})
    found = [(0, 50.5, 51.0, 5.0), (0, 50, 50, 4.0), (0, 120, 121, 3.0), (0, 200, 200, 2.0), (2, 70, 69.0, 1.0)]
    w = World(frames_table(list("ZZFF")), sites_table([(0, 50, 50), (2, 70, 70)]), unclear, table_of(found))
    table = w.proposals.assign(suppressor_2=[-1, 0, -1, -1, -1])
    target, shift, _ = F.candidate_targets(b, w.context().ctx, table)
    assert target.tolist() == [1, -1, -1, 0, 1]                    # match, suppressed, unresolved, error, match
    assert shift[0].tolist() == [-0.5, -1.0] and shift[4].tolist() == [0.0, 1.0]
    assert np.isnan(shift[1:4]).all()


# --------------------------------------------------------------------------------------------- interaction and decision


def constant(value: float) -> dict[str, np.ndarray]:
    return {f"weak@50|{x}": np.full(len(ROWS), value) for x in ("Z", "F")}


def test_set_detectors_against_the_reference_are_descriptive() -> None:
    roles = {stage: {pair: E.role_of(stage, *pair) for pair in pairs} for stage, pairs in E.COMPARISONS.items()}
    assert all(list(r.values()).count("primary") == 1 for r in roles.values())
    described = {(stage, *pair) for stage, r in roles.items() for pair, role in r.items() if role == "descriptive"}
    assert described == {("set", "D1", E.REFERENCE), ("set", "D0", E.REFERENCE), ("diffusion", "D3", E.REFERENCE),
                         ("diffusion", "D2", E.REFERENCE)}
    assert roles["set"]["D1", "D0"] == roles["diffusion"]["D3", "D1"] == "primary"


def test_the_refiners_are_compared_with_each_other_and_with_a_plain_offset() -> None:
    assert {("flow_geodesic", "flow_chord"), ("flow_geodesic", "offset"), ("flow_geodesic", "flow_l1"),
            ("flow_l1", "offset")} <= set(E.COMPARISONS["refine"])


@pytest.mark.parametrize(("control", "reference", "replaced"), [
    ("adopt", "adopt", True), ("adopt", "keep the reference", False), ("keep the reference", "adopt", False)])
def test_a_gain_over_the_control_alone_does_not_replace_the_reference(control: str, reference: str, replaced: bool
                                                                      ) -> None:
    rows = [{"new": n, "compared_with": c, "recommendation": {"action": a}} for n, c, a in (
        ("attention", "conv", control), ("attention", E.REFERENCE, reference), ("conv", E.REFERENCE, "adopt"))]
    out = E.conclusion("context", rows)
    assert (out["candidate"], out["replace_reference"]) == ("attention", replaced)
    assert ("attention against conv: keep conv" in out["reason"]) is (control != "adopt")
    for stage, pairs in E.COMPARISONS.items():
        assert (pairs[0][0], E.REFERENCE) in pairs, stage                  # the candidate always meets the reference
        actions = [{"new": n, "compared_with": c, "recommendation": {
            "action": "none" if E.role_of(stage, n, c) == "descriptive" else "adopt"}} for n, c in pairs]
        last, described = E.conclusion(stage, actions), stage in ("set", "diffusion")
        assert last["replace_reference"] is not described and ("descriptive only" in last["reason"]) is described


def test_axis_shares_of_a_grid_and_of_random_directions() -> None:
    grid = np.array([(20.0 * i, 12.0 * j) for i in range(5) for j in range(5)])
    turned = grid @ np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    frame = np.repeat([1, 0], 25)
    assert E.axis_share(np.vstack([grid, grid]), frame, 3) == 1.0
    assert E.axis_share(np.vstack([turned, grid]), frame, 3) == pytest.approx(0.5)
    loose = np.random.default_rng(0).uniform(0, 250, (4000, 2))
    assert E.axis_share(loose, np.repeat(np.arange(40), 100), 40) == pytest.approx(10 / 90, abs=0.02)
    assert np.isnan(E.axis_share(loose[:4], np.zeros(4, int), 1))                             # too few for a statement


def test_unreachable_targets_are_named_and_undefined_values_are_empty() -> None:
    draws = {a: [{f"{q}|{x}": np.array([v]) for q in ("fp@recall", "bright_fp@recall", "weak@50") for x in "UZF"}
                 for v in (1.0, 2.0)] for a in (E.REFERENCE, "conv")}
    draws["conv"][1]["fp@recall|F"] = draws["conv"][1]["bright_fp@recall|F"] = np.array([np.nan])
    out = E.recall_record({"U": 0.5, "Z": 0.1, "F": 0.05}, draws, [0, 1])
    assert out["not_reached"] == ["conv-s1 on F"] and "two Original fits" in out["source"]
    points = E.operating_points(draws)
    rows = {(r["arm"], r["scope"]): r for r in points}
    assert rows["conv", "ZF"]["bright_fp@recall"] == [1.0, None] and rows["conv", "U"]["weak@50"] == [1.0, 2.0]
    json.dumps(points, allow_nan=False)
    assert "not reached" in " ".join(points_table(points))


def test_the_interaction_is_the_difference_of_differences() -> None:
    draws = {"D0": [constant(0.30)], "D1": [constant(0.35)], "D2": [constant(0.31)], "D3": [constant(0.40)]}
    assert E.interaction(draws, ROWS)["delta"] == pytest.approx((0.40 - 0.31) - (0.35 - 0.30))


@pytest.mark.parametrize(("coverage", "needed", "action"), [
    (0.02, True, "adopt"), (-0.02, True, "keep"), (-0.02, False, "adopt")])
def test_a_gain_without_new_coverage_is_not_adopted_for_candidate_formers(
        b: RoundB, coverage: float, needed: bool, action: str) -> None:
    m = E7.family_rows(b.a, 12)
    noise = np.random.default_rng(0).normal(0, 0.002, (2, 12))
    scopes = ("U", "Z", "F", "U_4", "Z_4", "F_4")

    def side(weak: float, cover: float, k: int) -> dict[str, np.ndarray]:
        own = (m @ noise[k]) / m.sum(axis=1)
        gain = {"weak@50": 0.4 + weak, "visible@50": 0.7, "bright_ref@50": 0.9, E.COVERED: 0.8 + cover,
                "bright_fp@50": 5.0}
        return {f"{q}|{x}": v + own * (weak > 0) for q, v in gain.items() for x in scopes}

    effects = E.paired(([side(0.06, coverage, k) for k in (0, 1)], [side(0, 0, k) for k in (0, 1)]), m)
    out = E.judge(b, "weak", effects, 12, needed)
    assert out["recommendation"]["action"].startswith(action), out["recommendation"]
    assert D.usable(effects["weak@50", "ZF", "difference"], 12) and out["endpoint"].startswith("weak@50")


def effects_of(values: dict[str, float], m: np.ndarray) -> dict[tuple[str, str, str], Any]:
    """Effects of one arm against another, in two seeds without noise: ``new`` = base + value."""
    base = {"weak@50": 0.4, "visible@50": 0.7, "bright_ref@50": 0.9, "visible@recall": 0.7, "bright_ref@recall": 0.9,
            "bright_fp@recall": 4.0, "bright_fp@50": 5.0, "median": 0.3, "p90": 1.0}
    old = {f"{q}|{x}": np.full(len(m), v) for q, v in base.items() for x in ("U", "Z", "F", "U_4", "Z_4", "F_4")}
    new = {k: v + values.get(k.split("|")[0], 0.0) for k, v in old.items()}
    known = {f"families:{q}|{x}": np.ones(m.shape[1], bool) for q in ("median", "p90") for x in "UZF"}
    return E.paired(([new | known] * 2, [old | known] * 2), m)


@pytest.mark.parametrize(("bright", "action"), [(-0.5, "adopt"), (0.0, "adopt"), (0.5, "hold for review")])
def test_a_weak_gain_with_more_bright_errors_is_held_for_review(b: RoundB, bright: float, action: str) -> None:
    out = E.judge(b, "weak", effects_of({"weak@50": 0.05, "bright_fp@50": bright}, E7.family_rows(b.a, 12)), 12, False)
    assert out["recommendation"]["action"] == action, out["recommendation"]


@pytest.mark.parametrize(("median", "p90", "action"), [
    (-0.06, -0.05, "adopt"), (-0.06, 0.05, "keep the reference"), (-0.01, -0.2, "keep the reference")])
def test_localization_is_judged_by_the_median_and_guarded_by_the_tail(
        b: RoundB, median: float, p90: float, action: str) -> None:
    m = E7.family_rows(b.a, 12)
    out = E.judge(b, "localization", effects_of({"median": median, "p90": p90}, m), 12, False)
    assert out["recommendation"]["action"] == action and out["endpoint"].startswith("median")


@pytest.mark.parametrize(("bright", "shuffled", "true_sites", "action"), [
    (-1.0, -0.4, 0.0, "adopt"), (-1.0, 0.1, 0.0, "keep the reference"), (-1.0, -0.4, -0.03, "keep the reference"),
    (-0.3, -0.4, 0.0, "keep the reference")])
def test_a_bright_gain_must_beat_the_shuffled_weights_and_keep_true_sites_at_common_recall(
        b: RoundB, bright: float, shuffled: float, true_sites: float, action: str) -> None:
    m = E7.family_rows(b.a, 12)
    effects = effects_of({"bright_fp@recall": bright, "bright_ref@recall": true_sites}, m)
    control = effects_of({"bright_fp@recall": shuffled}, m)
    assert E.judge(b, "bright", effects, 12, False, control)["recommendation"]["action"] == action


# ----------------------------------------------------------------------------------------------------------- lattices


def test_the_lattice_report_separates_grid_and_off_grid_sites(b: RoundB, monkeypatch: pytest.MonkeyPatch) -> None:
    grid = [(50.0 + 15 * i, 50.0 + 15 * j) for i in range(10) for j in range(10)]
    odd = [(57.0 + 30 * i, 58.0 + 30 * i) for i in range(4)]
    # Random scores: the strongest candidates, which carry the fit, must not all lie in one row of the lattice.
    score = np.random.default_rng(0).uniform(3, 5, len(grid))
    grid, score = [grid[i] for i in np.argsort(-score)], np.sort(score)[::-1]              # tables come in rank order
    found = [(0, r, c, z) for (r, c), z in zip(grid, score, strict=True)]
    found += [(0, 200.0, 50.0, 2.0), *((0, r, c, 1.0) for r, c in odd)]            # first an error on an empty node
    w = World(frames_table(["Z", "F"]), sites_table([(0, r, c) for r, c in [*grid, *odd]]), NOTHING, table_of(found))
    t, events = w.matched(b.a)
    monkeypatch.setattr(E, "prefix_cutoffs", lambda *_: dict.fromkeys("UZF", -np.inf))         # keep every candidate
    z = E.lattice_rows(b, t, w.proposals, {"R1": (events, None)}, 0, None).set_index("kind").loc["Z"]
    assert (z["weak_on_grid_sites"], z["weak_off_grid_sites"], z["weak_no_lattice_sites"]) == (100, 4, 0)
    assert (z["weak_on_grid_found"], z["weak_off_grid_found"], z["fp"], z["fp_near_node"]) == (100, 4, 1, 1)
