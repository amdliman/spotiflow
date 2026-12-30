"""Known answers for the metrics, the paired statistics and every branch of the decision rules."""

from __future__ import annotations

import inspect
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rotated_helpers import tiny_study
from round7_helpers import NOTHING, World, frames_table, sites_table, table_of

from bragg_spotiflow.rotated import decide as D
from bragg_spotiflow.rotated import evaluate as E
from bragg_spotiflow.rotated import recount as RC
from bragg_spotiflow.rotated import report as RP
from bragg_spotiflow.rotated import scorecard as SC
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.positions import view
from bragg_spotiflow.rotated.settings import FITTED, RAW, Study
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round7 import reference as R

RULES = {"gain": 0.02, "guard": 0.01, "bright_fp": 0.0}
ONE = np.ones((1, 1))


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> Study:
    return tiny_study(tmp_path_factory.mktemp("study"))


def world(sites: Sequence[tuple[int, float, float]], strength: Sequence[float], found: Sequence[tuple],
          families: Sequence[int] = (0,), unresolved: pd.DataFrame = NOTHING, level: Sequence[float] | None = None
          ) -> World:
    refs = sites_table(sites, quarter_2=False, quarter_3=False, I_G=np.asarray(strength, float), percentile=0.1)
    return World(frames_table(["Z"] * len(families), families), refs, unresolved, table_of(found, level))


def ranked(s: Study, w: World) -> TB.Ranked:
    t = w.context()
    return TB.Ranked.build(s, t, TB.match_list(s, t, w.proposals, 2.0), np.ones(len(w.frames), bool))


# ------------------------------------------------------------------------------------------------- count AP and IR-AP

SITES = [(0, 50.0, 50.0), (0, 100.0, 100.0)]
FAR = (0, 200.0, 200.0)


def test_areas_of_the_worked_example(s: Study) -> None:
    # Found (strength 9), false, found (strength 1): AP = 1/2 + 1/2 * 2/3, IR-AP = 9/10 + 1/10 * 2/3.
    w = world(SITES, [9, 1], [(0, 50, 50, 0.9), (*FAR, 0.8), (0, 100, 100, 0.7)])
    ap, irap = ranked(s, w).areas(ONE)
    assert ap[0] == pytest.approx(5 / 6) and irap[0] == pytest.approx(29 / 30)


def test_after_two_detections_strength_and_count_recall_differ(s: Study) -> None:
    w = world(SITES, [9, 1], [(0, 50, 50, 0.9), (*FAR, 0.8), (0, 100, 100, 0.7)])
    r = ranked(s, w)
    at = r.at_cutoff(ONE, float(r.c.scores[1]))
    assert (at["precision"][0], at["all"][0], at["strength"][0]) == pytest.approx((0.5, 0.5, 0.9))
    both = r.at_budget(ONE, 1.0)                                  # the third detection costs no false positive
    assert (both["all"][0], both["strength"][0]) == pytest.approx((1.0, 1.0))


def test_tied_scores_form_one_block(s: Study) -> None:
    w = world(SITES, [9, 1], [(0, 50, 50, 0.9), (*FAR, 0.9), (0, 100, 100, 0.7)])
    ap, irap = ranked(s, w).areas(ONE)
    assert ap[0] == pytest.approx(7 / 12) and irap[0] == pytest.approx(31 / 60)


def test_detections_on_unresolved_sites_change_nothing(s: Study) -> None:
    unresolved = pd.DataFrame({"frame": [0], "row": [150.0], "col": [150.0]})
    plain = [(0, 50, 50, 0.9), (*FAR, 0.8), (0, 100, 100, 0.7)]
    a = ranked(s, world(SITES, [9, 1], plain, unresolved=unresolved))
    b = ranked(s, world(SITES, [9, 1], [*plain, (0, 150, 151, 0.95)], unresolved=unresolved))
    assert np.array_equal(a.areas(ONE), b.areas(ONE)) and np.array_equal(a.c.scores, b.c.scores)


def test_an_unresolved_site_absorbs_only_one_detection(s: Study) -> None:
    unresolved = pd.DataFrame({"frame": [0], "row": [150.0], "col": [150.0]})
    w = world(SITES, [1, 1], [(0, 150, 150, 0.9), (0, 150, 151, 0.8), (0, 50, 50, 0.7)], unresolved=unresolved)
    status = TB.match_list(s, w.context(), w.proposals, 2.0).sort_values("logit", ascending=False)["status"]
    assert status.tolist() == [IGNORED, FP, TP]


def test_a_second_detection_of_a_site_is_false_and_the_radius_is_closed(s: Study) -> None:
    w = world(SITES, [1, 1], [(0, 50, 52, 0.9), (0, 50, 50, 0.8), (0, 100, 102.001, 0.7)])
    ev = TB.match_list(s, w.context(), w.proposals, 2.0).sort_values("logit", ascending=False)
    assert ev["status"].tolist() == [TP, FP, FP]                  # exactly 2 px still matches, a little more does not
    strict = TB.match_list(s, w.context(), w.proposals, 1.0).sort_values("logit", ascending=False)
    assert strict["status"].tolist() == [FP, TP, FP]


@pytest.mark.parametrize("radius", [0.5, 1.0, 2.0])
def test_every_matching_radius_is_closed_and_leaves_unresolved_sites_at_2_px(s: Study, radius: float) -> None:
    unresolved = pd.DataFrame({"frame": [0], "row": [150.0], "col": [150.0]})
    w = world(SITES, [1, 1], [(0, 50, 50 + radius, 0.9), (0, 100, 100 + radius + 1e-3, 0.8), (0, 150, 152, 0.7)],
              unresolved=unresolved)
    ev = TB.match_list(s, w.context(), w.proposals, radius).sort_values("logit", ascending=False)
    assert ev["status"].tolist() == [TP, FP, IGNORED]


def test_an_empty_frame_adds_to_the_denominator_of_the_rates(s: Study) -> None:
    r = ranked(s, world([(0, 50.0, 50.0)], [1], [(0, *FAR[1:], 0.9), (0, 50, 50, 0.8)], families=(0, 0)))
    out = r.at_cutoff(ONE, 0.0)
    assert out["fp"][0] == 0.5 and out["all"][0] == 1.0 and out["precision"][0] == 0.5


def test_families_count_equally_in_strength_recall(s: Study) -> None:
    # Family 0 has two frames, family 1 has one; only family 1 is found: half of the strength, not a third.
    sites = [(0, 50, 50), (1, 50, 50), (2, 50, 50)]
    r = ranked(s, world(sites, [4, 400, 1], [(2, 50, 50, 0.9)], families=(0, 0, 1)))
    assert r.at_cutoff(np.ones((1, 2)), 0.0)["strength"][0] == pytest.approx(0.5)
    assert r.areas(np.ones((1, 2)))[0][0] == pytest.approx(1 / 3)


def test_frames_without_strength_have_no_weight_but_their_errors_count(s: Study) -> None:
    sites = [(0, 50, 50), (1, 50, 50)]
    r = ranked(s, world(sites, [5, 0], [(0, 50, 50, 0.8), (1, 200, 200, 0.9)], families=(0, 1)))
    ap, irap = r.areas(np.ones((1, 2)))
    assert ap[0] == pytest.approx(0.25) and irap[0] == pytest.approx(0.5)
    assert r.eligible.tolist() == [1, 0]
    empty = ranked(s, world(sites, [0, 0], [(0, 50, 50, 0.8)], families=(0, 1)))
    assert math.isnan(empty.areas(np.ones((1, 2)))[1][0])


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_an_impossible_strength_is_refused(s: Study, bad: float) -> None:
    with pytest.raises(ValueError, match="finite and not negative"):
        ranked(s, world(SITES, [1, bad], [(0, 50, 50, 0.9)]))


def test_predicted_brightness_changes_no_main_number(s: Study) -> None:
    found = [(0, 50, 50, 0.9), (*FAR, 0.8), (0, 100, 100, 0.7)]
    a, b = (ranked(s, world(SITES, [9, 1], found, level=level)) for level in ([0, 0, 0], [5e3, np.nan, 7e3]))
    assert np.array_equal(a.areas(ONE), b.areas(ONE))
    x, y = (r.at_cutoff(ONE, 0.5) for r in (a, b))
    assert all(x[k] == y[k] for k in ("all", "precision", "strength", "fp", "f1"))


def test_a_detection_without_brightness_counts_but_is_not_bright(s: Study) -> None:
    r = ranked(s, world(SITES, [1, 1], [(*FAR, 0.9), (0, 200, 100, 0.8)], level=[np.nan, 0.0]))
    out = r.at_cutoff(ONE, 0.0)
    assert out["fp"][0] == 2 and out["undefined_fp"][0] == 1 and out["bright_fp"][0] == 0


def test_the_adapted_munshi_accuracy_exists_nowhere() -> None:
    import bragg_spotiflow.rotated as package
    from bragg_spotiflow.rotated import evaluate, figures, recount, report, scorecard

    assert package.__doc__
    for module in (TB, D, scorecard, evaluate, recount, report, figures):
        text = inspect.getsource(module).lower()
        assert "munshi" not in text and "operating_metrics" not in text and "intensity_accuracy" not in text


# --------------------------------------------------------------------------------------- false-positive marks and lists


def many(s: Study) -> TB.Ranked:
    # Rank: found, 2 false, found, 2 false, third site never found.
    sites = [(0, 20.0, 20.0), (0, 60.0, 60.0), (0, 100.0, 100.0)]
    found = [(0, 20, 20, 0.9), (0, 200, 20, 0.8), (0, 200, 60, 0.7), (0, 60, 60, 0.6), (0, 200, 100, 0.5),
             (0, 200, 140, 0.4)]
    return ranked(s, world(sites, [1, 1, 1], found))


def test_values_at_a_rate_are_interpolated_but_never_extended(s: Study) -> None:
    r = many(s)
    at = r.at_budget(ONE, 1.0)
    assert at["all"][0] == pytest.approx(1 / 3) and at["precision"][0] == pytest.approx(0.5)
    assert r.at_budget(ONE, 4.0)["all"][0] == pytest.approx(2 / 3)
    assert math.isnan(r.at_budget(ONE, 4.5)["all"][0]) and math.isnan(r.at_budget(ONE, 4.5)["strength"][0])


def test_a_real_cutoff_is_a_real_list_within_the_budget(s: Study) -> None:
    r = many(s)
    # Three false positives are allowed: the shortest list with the best recall ends at the second site.
    assert r.real_cutoff(3.0) == {"cutoff": pytest.approx(0.6, abs=1e-6), "fp_per_frame": 2.0,
                                  "recall": pytest.approx(2 / 3)}
    assert r.real_cutoff(1.0)["fp_per_frame"] == 0.0


def test_a_recall_that_is_never_reached_has_no_value(s: Study) -> None:
    r = many(s)
    assert r.at_recall(ONE, 1 / 3, ["fp"])["fp"][0] == pytest.approx(0.0)           # the plateau starts without errors
    assert math.isnan(r.at_recall(ONE, 0.9, ["fp"])["fp"][0])


def test_the_independent_replay_agrees_on_random_lists(s: Study) -> None:
    rng = np.random.default_rng(1)
    for k in range(6):
        families = [0, 0, 1, 2]
        sites = [(f, *p) for f in range(4) for p in rng.uniform(20, 230, (6, 2))]
        found = [(f, r + rng.normal(0, 1.2), c + rng.normal(0, 1.2), round(rng.uniform(), 1)) for f, r, c in sites
                 if rng.uniform() < 0.8]
        found += [(f, *rng.uniform(20, 230, 2), round(rng.uniform(), 1)) for f in range(4) for _ in range(5)]
        w = world(sites, rng.uniform(0, 5, len(sites)), found, families=families)
        r, replay = ranked(s, w), w.replay("Z")
        m = np.array([1, 1, 1])
        own = r.areas(m)
        # The replay wants the strength share that every counted detection finds, in rank order.
        ev = TB.match_list(s, w.context(), w.proposals, 2.0)
        ev = ev[ev["status"] != IGNORED].sort_values("logit", ascending=False, kind="stable")
        strength = w.sites["I_G"].to_numpy()
        share = strength / np.bincount(w.sites["frame"], weights=strength)[w.sites["frame"]]
        gain = np.where(ev["status"] == TP, share[ev["ref"]], 0.0)
        other = RC.areas(replay, gain, m, np.array([2, 1, 1]))
        assert np.allclose([x[0] for x in own], other, rtol=0, atol=1e-12), k
        assert RC.best_cutoff(replay, 2.0)["tp"] / len(sites) == pytest.approx(r.real_cutoff(2.0)["recall"])


# ------------------------------------------------------------------------------------------------ before and after flow


def moved(found: Sequence[tuple], raw: Sequence[tuple[float, float]], status: Sequence[int]) -> pd.DataFrame:
    """A list with refined positions ``found`` and the raw positions of the same candidates."""
    table = table_of(found)
    order = np.lexsort((-np.array([f[3] for f in found]), [f[0] for f in found]))
    at = np.array(raw, np.float32)[order]
    return table.assign(raw_row=at[:, 0], raw_col=at[:, 1], status=np.array(status, np.int8)[order])


def test_gains_losses_switches_and_unchanged_positions_of_the_flow(s: Study) -> None:
    # Candidates 1: improves, 2: gained, 3: lost, 4: moves from site 4 to site 5, 5: kept its raw position (fallback).
    sites = [(0, 50.0, 50.0), (0, 80.0, 80.0), (0, 110.0, 110.0), (0, 140.0, 140.0), (0, 140.0, 142.0),
             (0, 170.0, 170.0)]
    refined = [(0, 50.0, 50.25, 0.9), (0, 80.0, 80.5, 0.8), (0, 110.0, 111.25, 0.7), (0, 140.0, 141.9, 0.6),
               (0, 170.0, 170.0, 0.5), (0, 200.0, 60.0, 0.1)]
    raw = [(50.0, 51.0), (80.0, 81.5), (110.0, 111.0), (140.0, 140.8), (170.0, 170.0), (200.0, 60.0)]
    table = moved(refined, raw, [0, 0, 0, 0, 2, 1])
    w = world(sites, [1] * 6, refined)
    t = w.context()
    events = [TB.match_list(s, t, view(table, name), 1.0) for name in ("raw", "refined")]
    cut = float(np.sort(events[0]["logit"].to_numpy())[1])
    row = TB.flow_rows(t, *events, {"Z": cut, "F": cut}, 1.0, (0.0, 5.0), system="ordinary")[0]
    assert (row["eligible"], row["found_raw"], row["found_refined"]) == (6, 4, 4)
    assert (row["gained"], row["lost"], row["retained"], row["switched"]) == (2, 2, 2, 1)
    assert (row["candidates"], row["fallback_flow_not_finite"], row["fallback_offset_too_long"]) == (5, 1, 0)
    # The same candidate finds sites 1 and 6 before and after: errors 1 -> 0.25 px and 0 -> 0 px.
    assert row["same_matches"] == row["retained_same_candidate"] == 2
    assert row["mean_change_px"] == pytest.approx(-0.375) and row["nearer_fraction"] == 0.5
    assert (row["raw_mae_px"], row["refined_mae_px"]) == pytest.approx((0.5, 0.125))
    with pytest.raises(RuntimeError, match="different candidates"):
        TB.flow_rows(t, events[0].iloc[1:], events[1], {"Z": cut, "F": cut}, 1.0, (0.0, 5.0))


def test_a_close_pair_needs_both_sites_within_half_their_separation(s: Study) -> None:
    t = world([(0, 50.0, 50.0), (0, 50.0, 53.0)], [1, 1], [(0, 50, 50, 0.9)]).context()
    assert t.ctx.pairs["separation_px"].tolist() == [3.0]
    for errors, radius, found in (((1.5, 1.5), 2.0, True), ((1.5, 1.6), 2.0, False), ((1.0, 1.2), 1.0, False),
                                  ((0.2, np.nan), 2.0, False)):
        assert TB.pair_found(t, np.array(errors), radius).tolist() == [found]


def test_the_recount_may_leave_out_what_no_draw_can_reach() -> None:
    rng, cut = np.random.default_rng(0), 0
    for _ in range(40):
        n, frames = 400, np.array([3, 2, 4, 0])
        kind, family = rng.choice(3, n, p=[0.5, 0.3, 0.2]), rng.integers(0, 3, n)          # false, found, neither
        gains = {"fp": (kind == 0).astype(int), "all": (kind == 1).astype(int),
                 "bright_fp": ((kind == 0) & (rng.random(n) < 0.3)).astype(int)}
        totals = {"all": np.bincount(family[kind == 1], minlength=4) + rng.integers(1, 9, 4) * (frames > 0)}
        # Rounded scores make blocks of equal scores.
        r = R.build(rng.random(n).round(2), family, gains, frames, totals)
        budget, target, strength = rng.uniform(1, 12), rng.uniform(0.1, 0.5), rng.random(n)
        k = RC.needed(r, budget, target)
        short = R.Replay(r.score[:k], r.family[:k], {g: v[:k] for g, v in r.gains.items()}, r.ends[r.ends < k],
                         r.frames, r.totals)
        assert k == n or r.ends[r.ends < k][-1] == k - 1                 # whole blocks only
        cut += k < n
        for m in (np.ones(4, int), *rng.multinomial(4, [0.25] * 4, 20)):
            if not m @ frames:
                continue
            for ask in ({"budget": budget}, {"target": target}):
                a, b = (R.values(x, m, ["all", "bright_fp"], **ask) for x in (r, short))
                assert np.array_equal(a, b, equal_nan=True)
            a, b = (R.at_budget(R.prefix_counts(x, "fp", m[x.family]), float(m @ frames),
                                RC.strength_curve(x, strength[:len(x.score)], m, frames), budget) for x in (r, short))
            assert a == b or (math.isnan(a) and math.isnan(b))
    assert cut > 20
    assert RC.needed(r, 1e6) == n                                        # never reached: everything stays


def test_the_recount_moves_a_candidate_by_its_own_formula() -> None:
    from bragg_spotiflow.rotated.positions import refine

    rng = np.random.default_rng(3)
    for alpha in (1.0, 2.0, 4.0):
        raw = np.r_[rng.uniform(0, 255, (3000, 2)), rng.uniform(118, 138, (3000, 2))].astype(np.float32)
        flow = rng.normal(0, 0.8, (6000, 3)).astype(np.float32)
        flow[::50, 1], flow[1::50, 0] = np.nan, -1.0
        anchor = np.rint(raw)
        with np.errstate(all="ignore"):
            moved_to, status = refine(raw.astype(np.float64), anchor, flow, alpha, 1.0, 2**0.5)
        table = pd.DataFrame({"anchor_row": anchor[:, 0], "anchor_col": anchor[:, 1], "raw_row": raw[:, 0],
                              "raw_col": raw[:, 1], "flow_z": flow[:, 0], "flow_y": flow[:, 1], "flow_x": flow[:, 2]})
        again, used = RC.refined_again(table, np.full(len(raw), alpha), 1.0, 2**0.5)
        assert np.array_equal(used, status == 0) and set(np.unique(status)) == {0, 1, 2, 3, 4}
        assert np.allclose(again, moved_to, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------------------------------------- statistics


def draws(delta: float, low: float, high: float, n: int = 200) -> np.ndarray:
    return np.r_[delta, np.linspace(low, high, n)]


def test_an_effect_is_one_paired_difference_and_the_recount_agrees() -> None:
    e = D.effect(np.array([0.02, 0.01, 0.03, np.nan]))
    assert e["delta"] == 0.02 and "seeds" not in e
    assert (e["valid"], e["draws"]) == (2, 3) and not D.usable(e, 0.99)
    assert D.reverse(e)["low"] == -e["high"]
    # Known answer: the central 95% of 0, 0.001, ..., 0.1.
    even = np.r_[0.03, np.random.default_rng(0).permutation(101) / 1000]
    assert [D.effect(even)[k] for k in ("low", "high")] == pytest.approx([0.0025, 0.0975])
    for x in (even, np.where(np.arange(102) % 9 == 4, np.nan, even)):
        first, again = D.effect(x), RC.interval(x)
        assert set(again) == {"delta", "low", "high", "valid", "draws"}
        assert all(again[k] == pytest.approx(first[k], abs=1e-12) for k in again)


def test_simultaneous_intervals_are_wider_and_agree_with_the_recount() -> None:
    rng = np.random.default_rng(0)
    arrays = {k: np.r_[0.02, 0.02 + rng.normal(0, sd, 2000)]
              for k, sd in (("a", 0.01), ("b", 0.02), ("c", 0.005))}
    out = D.simultaneous(arrays, 0.99)
    for e in out.values():
        assert e["low"] < e["pointwise_low"] and e["high"] > e["pointwise_high"] and e["jointly_supported"]
    other = RC.joint_intervals(list(arrays.values()))
    assert np.allclose(other, [(e["low"], e["high"]) for e in out.values()], atol=1e-12)


def test_simultaneous_intervals_of_identical_and_of_degenerate_pairs() -> None:
    moving = np.r_[0.02, 0.02 + np.random.default_rng(0).normal(0, 0.01, 500)]
    arrays = {"same": np.zeros(501), "stuck": np.full(501, 0.03), "moving": moving}
    out = D.simultaneous(arrays, 0.99)
    assert out["same"]["low"] == out["same"]["high"] == 0.0 and out["same"]["identical"]
    assert out["stuck"]["degenerate"] and math.isnan(out["stuck"]["low"])
    alone = D.simultaneous({"moving": moving}, 0.99)["moving"]
    # Neither changes the interval of the others.
    assert alone["low"] == pytest.approx(out["moving"]["low"], abs=1e-15)
    again = RC.joint_intervals(list(arrays.values()))
    assert np.allclose(again, [(e["low"], e["high"]) for e in out.values()], atol=1e-12, equal_nan=True)


def test_each_guardrail_keeps_its_own_valid_draws_in_both_directions(s: Study) -> None:
    full = np.r_[0.03, 0.03 + np.random.default_rng(0).normal(0, 0.004, 200)]
    holes = np.where(np.arange(201) % 20 == 7, np.nan, full)                     # 5% of the draws have no value
    good = D.effect(full * 0 + 0.001)
    v = D.verdict(D.effect(full), {"visible": D.effect(holes), "bright_ref": good, "bright_fp": good | {"delta": -0.1}},
                  RULES, 0.99)
    assert v["guards"]["visible"]["valid"] == 190 and v["guards"]["bright_ref"]["valid"] == 200
    assert v["verdict"] == "unresolved" and v["unresolved_guards"] == ["visible"]
    # A clear verdict seen from the other side reads the same counts, not those of the primary difference.
    back = E.backwards(s, v | {"verdict": "useful gain"})
    assert back["guards"]["visible"]["valid"] == 190 and back["guards"]["visible"]["kept"] is None
    assert back["verdict"] == "worse"
    assert RC.negated(D.effect(holes))["valid"] == 190


def list_draws(rng: np.random.Generator, lift: float = 0.0) -> dict[str, np.ndarray]:
    keys = ("all@50", "visible@50", "bright_ref@50", "bright_fp@50", "weak@50", "strength@50", "irap",
            "bright_fp@recall")
    return {f"{k}|ZF": np.r_[0.4 + lift, 0.4 + lift + rng.normal(0, 0.01, 200)] for k in keys}


@pytest.mark.parametrize("mode", ["compare", "confirm"])
def test_an_unusable_fcunet_changes_nothing_for_the_learned_systems(s: Study, mode: str) -> None:
    rng = np.random.default_rng(5)
    draws = {k: list_draws(rng, 0.02 * i) for i, k in enumerate(FITTED)}
    alone = E.judge(s if mode == "compare" else s.confirmation, draws, [c for c in D.CONTRASTS if D.FCUNET not in c])
    wild = {k: np.where(np.arange(201) % 3 == 1, np.nan, v * 5) for k, v in list_draws(rng).items()}
    beside = E.judge(s if mode == "compare" else s.confirmation, draws | {D.FCUNET: wild}, D.CONTRASTS, "wrong probes")
    assert all(beside[c] == v for c, v in alone.items())
    against = [v for c, v in beside.items() if D.FCUNET in c]
    assert len(against) == 4 and all(v["verdict"] == "unresolved" and v["reason"] == "wrong probes" for v in against)
    counted = E.judge(s if mode == "compare" else s.confirmation, draws | {D.FCUNET: wild}, D.CONTRASTS)
    # Without the reason a confirmation would lose the joint support of every contrast: it must be excluded before.
    changed = any(counted[c]["verdict"] != v["verdict"] for c, v in alone.items())
    assert changed == (mode == "confirm")


# ----------------------------------------------------------------------------------------------------------- decisions


def judged(delta: float, low: float, high: float, visible: float = 0.0, bright: float = 0.0, errors: float = -0.1,
           valid: int = 200) -> dict[str, Any]:
    """The verdict of the study on these numbers; the recount must read the same word from them."""
    def one(d: float, lo: float, hi: float) -> dict[str, Any]:
        return {"delta": d, "low": lo, "high": hi, "valid": valid, "draws": 200}

    guards = {"visible": one(visible, visible, visible + 0.01), "bright_ref": one(bright, bright, bright + 0.01),
              "bright_fp": one(errors, errors - 1, errors + 1)}
    out = D.verdict(one(delta, low, high), guards, RULES, 0.99)
    assert RC.word(one(delta, low, high), *guards.values(), RULES) == out["verdict"]
    return out


@pytest.mark.parametrize(("case", "word"), [
    (judged(0.03, 0.01, 0.05), "useful gain"),
    (judged(0.02, 0.001, 0.05), "useful gain"),                              # exactly two points are enough
    (judged(math.nextafter(0.02, 0), 0.001, 0.05), "smaller gain"),          # and nothing below them
    (judged(0.03, 0.0, 0.05), "uncertain"),                                  # the lower bound must lie above zero
    (judged(0.015, 0.005, 0.03), "smaller gain"),
    (judged(0.03, -0.001, 0.06), "uncertain"),
    (judged(0.0, -0.01, 0.015), "useful gain excluded"),
    (judged(-0.03, -0.05, -0.01), "worse"),
    (judged(0.03, 0.01, 0.05, visible=-0.011), "trade-off"),
    (judged(0.03, 0.01, 0.05, visible=-0.01, bright=-0.01), "useful gain"),  # exactly one point may be lost
    (judged(0.03, 0.01, 0.05, bright=-0.02), "trade-off"),
    (judged(0.03, 0.01, 0.05, errors=0.001), "trade-off"),
    (judged(0.03, 0.01, 0.05, errors=0.0), "useful gain"),                    # no increase
    (judged(0.03, math.nan, 0.05), "unresolved"),
    (judged(0.03, 0.01, 0.05, valid=197), "unresolved"),
    (judged(0.03, 0.01, 0.05, valid=198), "useful gain"),
    (judged(0.03, 0.01, 0.05, errors=math.nan), "unresolved"),
    (judged(0.03, 0.01, 0.05, visible=math.nan), "unresolved")])
def test_every_word_of_the_rule(case: dict[str, Any], word: str) -> None:
    assert case["verdict"] == word and case["passed"] == (word == "useful gain")


def test_too_few_valid_draws_leave_a_comparison_open() -> None:
    e = D.effect(np.r_[0.03, np.full(98, 0.03), np.full(2, np.nan)])
    assert D.verdict(e, {}, RULES, 0.99)["verdict"] == "unresolved"


GAIN, NONE = judged(0.03, 0.01, 0.05), judged(0.0, -0.01, 0.015)


def chosen(passing: set[tuple[str, str]], scores: Sequence[float] = (0.40, 0.43, 0.44, 0.45)) -> dict[str, Any]:
    return D.select({c: GAIN if c in passing else NONE for c in D.CONTRASTS}, dict(zip(FITTED, scores, strict=True)))


BASE = "spotiflow"


@pytest.mark.parametrize(("passing", "selected"), [
    (set(), BASE),
    ({("ordinary", BASE)}, "ordinary"),
    # Diffusion beats Spotiflow but not ordinary refinement: the simpler set detector stays.
    ({("ordinary", BASE), ("diffusion", BASE), ("advanced", BASE)}, "ordinary"),
    ({("ordinary", BASE), ("diffusion", BASE), ("diffusion", "ordinary")}, "diffusion"),
    # Without a gain of ordinary refinement the next step is compared with Spotiflow only.
    ({("diffusion", BASE)}, "diffusion"),
    ({("diffusion", BASE), ("advanced", BASE)}, "diffusion"),
    ({("diffusion", BASE), ("advanced", BASE), ("advanced", "diffusion")}, "advanced"),
    # Only the combination wins: against ordinary refinement, which is the current choice.
    ({("ordinary", BASE), ("advanced", BASE), ("advanced", "ordinary")}, "advanced"),
    ({("advanced", "ordinary"), ("advanced", "diffusion")}, BASE)])
def test_the_simplest_sufficient_pipeline_is_selected(passing: set[tuple[str, str]], selected: str) -> None:
    out = chosen(passing)
    assert out["selected"] == selected and out["numerical_leader"] == "advanced"
    words = {f"{a} - {b}": (GAIN if (a, b) in passing else NONE)["verdict"] for a, b in D.CONTRASTS}
    assert RC.choice(words) == selected                           # the recount has its own implementation


def test_the_smallest_confirmation_keeps_the_claims_of_the_choice() -> None:
    verdicts, scores = dict.fromkeys(D.CONTRASTS, NONE), dict(zip(FITTED, (0.40, 0.42, 0.45, 0.43), strict=True))
    sets = D.confirmation_sets("advanced", scores, verdicts)
    assert sets["full"]["systems"] == list(FITTED) and len(sets["full"]["contrasts"]) == 10
    assert sets["minimum"]["systems"] == list(FITTED)
    ordinary = D.confirmation_sets("ordinary", scores, verdicts)["minimum"]
    assert ordinary["systems"] == [BASE, "ordinary"] and len(ordinary["contrasts"]) == 3
    without = D.confirmation_sets("diffusion", scores, verdicts, fcunet=False)
    assert all("fcunet" not in c for kind in without.values() for c in kind["contrasts"])
    assert without["minimum"]["systems"] == [BASE, "ordinary", "diffusion"] and not without["full"]["fcunet"]
    assert len(without["full"]["contrasts"]) == 6 and ["ordinary", "fcunet"] in without["full"]["omitted"]
    kept = D.confirmation_sets(BASE, scores, verdicts)["minimum"]
    assert kept["focus"] == "diffusion" and kept["systems"] == [BASE, "ordinary", "diffusion"]
    assert ["advanced", BASE] in kept["omitted"]


def test_only_a_repeated_useful_gain_is_confirmed() -> None:
    claims = {("ordinary", BASE): "useful gain", ("diffusion", "ordinary"): "useful gain",
              ("advanced", "diffusion"): "uncertain", ("advanced", BASE): "useful gain"}
    out = D.confirmed(claims, {("ordinary", BASE): GAIN, ("diffusion", "ordinary"): NONE,
                               ("advanced", "diffusion"): GAIN})
    assert [x["status"] for x in out] == ["confirmed", "unconfirmed", "no claim", "exploratory only"]


# ----------------------------------------------------------------------------------------------------- learning curves


def history(recall: Sequence[float], loss: Sequence[float], system: str = "ordinary") -> pd.DataFrame:
    """Rows of ``history.csv`` after four shared passes: ``recall`` starts before the first further pass."""
    return pd.DataFrame({"system": system, "seed": 0, "pass": np.arange(len(recall)) + 4, "val_all50": recall,
                         "train_loss": [math.nan, *loss], "train_overflow": 0.0})


@pytest.mark.parametrize(("end", "state"), [
    ((0.40, 0.404, 0.406), "steady"), ((0.40, 0.404, 0.42), "still improving"),
    ((0.40, 0.407, 0.414), "still improving"), ((0.42, 0.413, 0.406), "deteriorating"),
    ((0.40, 0.42, 0.40), "unstable"), ((0.40, math.nan, 0.41), "undefined"),
    ((0.38, 0.381, 0.38), "deteriorating")])                     # the last one lies far below further pass 8
def test_the_learning_table_reads_the_end_of_a_fit(s: Study, end: Sequence[float], state: str) -> None:
    recall = [0.2, 0.25, 0.3, 0.32, 0.34, 0.36, 0.38, 0.39, 0.40, 0.40, *end]             # 12 further passes
    loss = [3.0 - 0.1 * k for k in range(12)]
    shared = pd.DataFrame({"system": "shared", "seed": 0, "pass": range(5), "val_all50": 0.1, "train_loss": 9.0})
    row, = RP.learning_summary(pd.concat([shared, history(recall, loss)])).to_dict("records")
    assert (row["system"], row["further_passes"], row["state"]) == ("ordinary", 12, state)
    assert (row["recall_pass7"], row["recall_pass8"]) == (0.39, 0.40)
    assert row["recall_final"] == end[-1] and row["train_loss_final"] == pytest.approx(1.9)
    assert row["train_loss_change_last"] == pytest.approx(-0.1) == pytest.approx(row["train_loss_change_before_last"])
    flags = RP.warnings_of(s, history(recall, loss), {})
    assert any("ordinary-s0 was" in x for x in flags) == (state in ("still improving", "deteriorating", "unstable"))
    assert not any("train loss rose" in x for x in flags)


def test_a_short_schedule_has_no_pass_seven_and_a_rising_loss_is_flagged(s: Study) -> None:
    short = history([0.2, 0.3, 0.301, 0.302], [2.0, 2.1, 2.2])
    row, = RP.learning_summary(short).to_dict("records")
    assert math.isnan(row["recall_pass7"]) and math.isnan(row["recall_pass8"]) and row["state"] == "steady"
    flag, = RP.warnings_of(s, short, {})
    assert "train loss rose by 0.200 to 2.200" in flag
    text = "\n".join(RP.learning_text(RP.learning_summary(short), 384, {"ordinary": "Ordinary DETR"}))
    assert "Ordinary DETR | n/a | n/a | 30.2 | +0.1 / +0.1 | n/a | n/a | 2.200 | +0.100 / +0.100 | steady" in text
    assert "only describes the training" in text and "no earlier checkpoint was selected" in text


def test_a_raw_list_shares_the_proposals_and_the_cutoff_of_its_system(s: Study) -> None:
    lists = SC.lists_of([(k, 0) for k in (*FITTED, "fcunet")])
    assert len(lists) == 9 and lists[4] == ("fcunet", 0) and lists[5:] == [(RAW[k], 0) for k in FITTED]
    own, raw = SC.paths(s, "advanced", 0), SC.paths(s, RAW["advanced"], 0)
    assert own["proposals"] == raw["proposals"] and all(own[k] != raw[k] for k in own if k != "proposals")
    assert {k for k in own if k.startswith("events")} == {"events", "events_1px", "events_0.5px"}
    cutoffs = {"advanced-s0": {"Z": 0.25, "F": 0.5}}
    assert SC._cutoff(cutoffs, "advanced-raw", 0, "F") == RC.frozen_cutoff({"cutoffs": cutoffs}, "advanced-raw", 0, "F")
