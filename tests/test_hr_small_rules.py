"""Known answers for the metrics, the added tables and every branch of the decision between the three backbones."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hr_small_helpers import tiny_study
from round7_helpers import NOTHING, World, frames_table, sites_table, table_of

from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import misses as X
from bragg_spotiflow.hr_small import recount as RC
from bragg_spotiflow.hr_small import report as RP
from bragg_spotiflow.hr_small import rules as U
from bragg_spotiflow.hr_small.settings import BASE, CHALLENGERS, CONTRASTS, RAW, SYSTEMS, HRStudy
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.positions import view

ONE = np.ones((1, 1))
SITES = [(0, 50.0, 50.0), (0, 100.0, 100.0)]
FOUND = [(0, 50, 50, 0.9), (0, 200, 200, 0.8), (0, 100, 100, 0.7)]           # strength 9, false, strength 1
UNRESOLVED = pd.DataFrame({"frame": [0], "row": [150.0], "col": [150.0]})


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    return tiny_study(tmp_path_factory.mktemp("study"))


def world(sites: Sequence[tuple[int, float, float]], strength: Sequence[float], found: Sequence[tuple],
          families: Sequence[int] = (0,), unresolved: pd.DataFrame = NOTHING, level: Sequence[float] | None = None
          ) -> World:
    refs = sites_table(sites, quarter_2=False, quarter_3=False, I_G=np.asarray(strength, float), percentile=0.1)
    return World(frames_table(["Z"] * len(families), families), refs, unresolved, table_of(found, level))


def ranked(s: HRStudy, w: World, radius: float = 2.0) -> TB.Ranked:
    t = w.context()
    return TB.Ranked.build(s, t, TB.match_list(s, t, w.proposals, radius), np.ones(len(w.frames), bool), radius)


# ------------------------------------------------------------------------------------------- the example of the brief


@pytest.mark.parametrize("extra", [[], [(0, 150, 151, 0.95)], [(0, 150, 150, 0.75)]])
def test_the_worked_example_with_and_without_an_ignored_detection(s: HRStudy, extra: list[tuple]) -> None:
    r = ranked(s, world(SITES, [9, 1], [*FOUND, *extra], unresolved=UNRESOLVED))
    ap, irap = r.areas(ONE)
    assert ap[0] == pytest.approx(5 / 6) and irap[0] == pytest.approx(29 / 30)
    two = r.at_cutoff(ONE, 0.8 - 1e-6)
    assert (two["precision"][0], two["all"][0], two["strength"][0]) == pytest.approx((0.5, 0.5, 0.9))
    assert two["f1"][0] == pytest.approx(0.5) and two["fp"][0] == 1


def test_brightness_alone_changes_no_area_and_no_order(s: HRStudy) -> None:
    a, b = (ranked(s, world(SITES, [9, 1], FOUND, level=level)) for level in ([0, 0, 0], [0.2, 7.0, np.nan]))
    assert np.array_equal(a.areas(ONE), b.areas(ONE)) and np.array_equal(a.c.scores, b.c.scores)
    x, y = (r.at_cutoff(ONE, 0.0) for r in (a, b))
    assert (x["bright_fp"][0], y["bright_fp"][0]) == (0, 1) and x["fp"][0] == y["fp"][0]


def test_families_of_unequal_size_are_resampled_whole(s: HRStudy) -> None:
    # Family 0 has two frames with one site each, family 1 has one; only the site of family 1 is found.
    w = world([(0, 50, 50), (1, 50, 50), (2, 50, 50)], [1, 1, 1], [(2, 50, 50, 0.9)], families=(0, 0, 1))
    r = ranked(s, w)
    rows = np.array([[1, 1], [2, 0], [0, 2]])
    out = r.at_cutoff(rows, 0.0)
    assert out["all"] == pytest.approx([1 / 3, 0, 1]) and out["strength"] == pytest.approx([0.5, 0, 1])


def test_an_unreached_rate_has_no_value_and_a_real_cutoff_is_no_interpolation(s: HRStudy) -> None:
    # Two false detections share a score: a list with exactly one false detection does not exist.
    found = [(0, 50, 50, 0.9), (0, 200, 200, 0.8), (0, 200, 100, 0.8), (0, 100, 100, 0.8)]
    r = ranked(s, world(SITES, [1, 1], found))
    assert r.at_budget(ONE, 1.0)["all"][0] == pytest.approx(0.75)                  # half way along the block
    assert r.real_cutoff(1.0)["recall"] == 0.5 and r.real_cutoff(1.0)["fp_per_frame"] == 0
    assert math.isnan(r.at_budget(ONE, 2.5)["all"][0])


# ---------------------------------------------------------------------------------------------------- reasons of misses


def candidates(rows: Sequence[tuple]) -> pd.DataFrame:
    """Candidates ``(raw row, raw col, refined row, refined col, score, suppressor)`` of frame 0."""
    t = table_of([(0, *r[2:5]) for r in rows])
    return t.assign(raw_row=[float(r[0]) for r in rows], raw_col=[float(r[1]) for r in rows],
                    suppressor_2=[r[5] for r in rows])


def lists(s: HRStudy, t: Any, table: pd.DataFrame, radius: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    return tuple(TB.match_list(s, t, view(table, k), radius) for k in ("raw", "refined"))


def test_every_reason_of_a_miss_by_hand(s: HRStudy) -> None:
    sites = [(0, 40.0, 40.0),                          # no maximum in reach
             (0, 60.0, 60.0),                          # its only maximum was suppressed
             (0, 80.0, 80.0),                          # its candidate lies below the cutoff
             (0, 100.0, 100.0), (0, 100.0, 102.0),     # one candidate for two sites: the second one loses it
             (0, 130.0, 130.0)]                        # reached only after the flow
    table = candidates([(60, 60, 60, 60, 0.95, 5), (80, 80, 80, 80, 0.1, -1), (100, 100.5, 100, 100.5, 0.9, -1),
                        (130, 133, 130, 131, 0.8, -1), (200, 200, 200, 200, 0.7, -1)])
    w = World(frames_table(["Z"]), sites_table(sites, I_G=1.0, percentile=0.1, quarter_2=False, quarter_3=False),
              NOTHING, table)
    t, cut = w.context(), {"Z": 0.5, "F": 0.5}
    raw, refined = lists(s, t, table, 2.0)
    row = X.missed_rows(t, table, raw, refined, cut, 2.0, system="spotiflow", seed=0)[0]
    assert {k: row[k] for k in X.REASONS} == {"no_maximum": 2, "all_suppressed": 1, "below_cutoff": 1, "competition": 1}
    assert (row["sites"], row["tp_raw"], row["missed"], row["gained"], row["lost"], row["tp_refined"]) == (
        6, 1, 5, 1, 0, 2)
    counts = pd.DataFrame([x for name, ev in (("spotiflow", refined), (RAW["spotiflow"], raw))
                           for x in X.radius_rows(t, ev, cut, 2.0, system=name, seed=0)])
    z = counts[(counts["system"] == "spotiflow") & (counts["scope"] == "Z")].iloc[0]
    assert (z["detections"], z["tp"], z["fp"], z["fn"], z["ignored"]) == (3, 2, 1, 4, 0)
    assert z["precision"] == pytest.approx(2 / 3) and z["f1"] == pytest.approx(4 / 9)
    assert counts.loc[counts["scope"] == "F", ["precision", "recall", "f1"]].isna().all(axis=None)

    # The three tables describe the same lists; any wrong cell is a contradiction.
    flow = pd.DataFrame(TB.flow_rows(t, raw, refined, cut, 2.0, (2.5, 4.0), system="spotiflow", seed=0))
    missed = pd.DataFrame(X.missed_rows(t, table, raw, refined, cut, 2.0, system="spotiflow", seed=0))
    assert X.reconcile(counts, missed, flow, RAW) == []
    for frame, column in ((flow, "gained"), (flow, "found_raw"), (missed, "missed"), (missed, "tp_raw")):
        wrong = frame.assign(**{column: frame[column] + 1})
        args = (wrong, flow) if frame is missed else (missed, wrong)
        assert X.reconcile(counts, *args, RAW)


def test_duplicates_are_false_positives_in_reach_of_a_site(s: HRStudy) -> None:
    found = [(0, 50, 50, 0.9), (0, 50, 51.5, 0.8), (0, 150, 150, 0.7), (0, 150, 151, 0.6), (0, 200, 200, 0.5)]
    w = world(SITES[:1], [1], found, unresolved=UNRESOLVED)
    t = w.context()
    row = X.radius_rows(t, TB.match_list(s, t, w.proposals, 2.0), {"Z": 0.0, "F": 0.0}, 2.0)[0]
    assert (row["tp"], row["fp"], row["ignored"], row["duplicates"], row["fn"]) == (1, 3, 1, 2, 0)
    assert row["duplicates_per_frame"] == 2 and row["precision"] == 0.25


def test_position_errors_are_paired_over_identical_matches(s: HRStudy) -> None:
    sites = [(0, 50.0, 50.0), (0, 80.0, 80.0), (0, 80.0, 82.0), (0, 110.0, 110.0)]
    # Improves by 0.75 px; changes its site, so it is no pair; is lost.
    table = candidates([(50, 51, 50, 50.25, 0.9, -1), (80, 80.5, 80, 81.75, 0.8, -1), (110, 111, 110, 113, 0.7, -1)])
    t = World(frames_table(["Z"]), sites_table(sites, I_G=1.0, percentile=0.1), NOTHING, table).context()
    row = X.paired_rows(t, *lists(s, t, table, 2.0), {"Z": 0.0, "F": 0.0}, 2.0, system="spotiflow", seed=0)[0]
    assert row["matches"] == 1
    assert [row[f"{a}_{b}_px"] for a in ("raw", "refined") for b in ("mean", "rmse", "median", "p90")] == [
        1.0] * 4 + [0.25] * 4


@pytest.mark.parametrize("column", ["logit", "anchor_row", "I", "refinement"])
def test_the_raw_and_the_refined_list_may_differ_in_positions_only(s: HRStudy, column: str) -> None:
    table = candidates([(50, 51, 50, 50.25, 0.9, -1), (200, 200, 200, 200, 0.8, -1)])
    t = World(frames_table(["Z"]), sites_table(SITES, I_G=1.0, percentile=0.1), NOTHING, table).context()
    raw, refined = lists(s, t, table, 2.0)
    X.check_identity(raw, refined)
    with pytest.raises(RuntimeError, match=column):
        X.check_identity(raw, refined.assign(**{column: refined[column] + 1}))
    with pytest.raises(RuntimeError, match="length"):
        X.check_identity(raw, refined.iloc[1:])


# ---------------------------------------------------------------------------------------------------------- decision


KEYS = ("all@50", "visible@50", "bright_ref@50", "bright_fp@50", "weak@50", "strength@50", "irap", "bright_fp@recall")


def draws_of(**shift: float) -> dict[str, dict[str, np.ndarray]]:
    """Resamples of all systems; ``hrformer_s=0.03`` lifts its recalls by three points and lowers its bright FP."""
    noise = {k: np.random.default_rng(i).normal(0, 0.05, 400) for i, k in enumerate(KEYS)}
    out = {}
    for i, system in enumerate(SYSTEMS):
        own = np.random.default_rng(100 + i).normal(0, 0.002, 400)
        up = shift.get(system, 0.0)
        # The common noise of the families cancels in every paired difference.
        out[system] = {f"{k}|ZF": np.r_[0.4, 0.4 + noise[k] + own] + (-up if "bright_fp" in k else up) for k in KEYS}
    return out


def test_the_three_contrasts_are_locked_and_paired(s: HRStudy) -> None:
    assert CONTRASTS == (("hrformer_s", BASE), ("hrvmamba_s", BASE), ("hrvmamba_s", "hrformer_s"))
    v = E.judge(s, draws_of(hrformer_s=0.03, hrvmamba_s=-0.03))
    assert list(v) == ["hrformer_s - spotiflow", "hrvmamba_s - spotiflow", "hrvmamba_s - hrformer_s"]
    assert [e["verdict"] for e in v.values()] == ["useful gain", "worse", "worse"]
    first = v["hrformer_s - spotiflow"]["primary"]
    assert first["delta"] == pytest.approx(0.03) and first["high"] - first["low"] < 0.02          # not 0.2 as unpaired
    assert v["hrvmamba_s - hrformer_s"]["primary"]["delta"] == pytest.approx(-0.06)


def test_both_views_count_equally_and_a_missing_view_gives_no_mean(s: HRStudy) -> None:
    a = {"all@50|ZF": np.array([0.5, 0.5]), "all@50|Z": np.array([0.7, 0.7]), "all@50|F": np.array([0.3, 0.3])}
    d = {"hrformer_s": a, BASE: {k: v * np.nan if k != "all@50|Z" else v for k, v in a.items()}}
    assert np.isnan(E.difference(d, "hrformer_s", BASE, "all@50")).all()
    v = E.judge(s, {k: {q: x if k == BASE else x * np.nan for q, x in v.items()} for k, v in draws_of().items()})
    assert {e["verdict"] for e in v.values()} == {"unresolved"}


def test_a_gain_of_three_points_with_two_lost_on_the_weak_sites_does_not_qualify(s: HRStudy) -> None:
    """Under the former rule this case was a useful gain, with the weak sites only flagged beside it."""
    d = draws_of(hrformer_s=0.03)
    d["hrformer_s"]["weak@50|ZF"] = d[BASE]["weak@50|ZF"] - 0.02
    d["hrformer_s"]["bright_fp@recall|ZF"] = d[BASE]["bright_fp@recall|ZF"] + 1.0
    v = E.judge(s, d)
    one = v["hrformer_s - spotiflow"]
    assert (one["verdict"], one["passed"], one["gain_reached"]) == ("trade-off", False, True)
    assert one["primary"]["delta"] == pytest.approx(0.03) and one["guards"]["weak"]["delta"] == pytest.approx(-0.02)
    assert one["shown_harm"] == ["weak"] and one["guards"]["weak"]["state"] == "loss shown"
    assert one["worsened"] == ["bright FP per frame at equal recall"] and "weak-site recall" not in one["beside"]
    out = E.select(s, v, {}, {})
    assert out["viable"] == [BASE] and out["qualified"] == [] and not out["replace_unet"]


@pytest.mark.parametrize(("gains", "bright", "begins", "holds"), [
    ({}, {}, "**Keep the Spotiflow U-Net.**", ["useful gain excluded, 0.0"]),
    ({"hrformer_s": 0.03}, {}, "**Prefer HRFormer-Small.** Only this challenger",
     ["against HRFormer-Small: worse, -3.0", "HRFormer-Small has a useful gain over the other challenger."]),
    ({"hrformer_s": 0.03, "hrvmamba_s": 0.06}, {}, "**Prefer HRVMamba-Small.** Both challengers",
     ["useful gain, +3.0"]),
    ({"hrformer_s": 0.03, "hrvmamba_s": 0.03}, {}, "**HRFormer-Small and HRVMamba-Small are both viable.**", []),
    # Better than the other challenger, but not qualified against the U-Net.
    ({"hrvmamba_s": 0.03}, {"hrformer_s": 1.0, "hrvmamba_s": 1.0}, "**Keep the Spotiflow U-Net.**",
     ["which does not replace the missing one over the U-Net"])])
def test_the_recommendation_in_words(s: HRStudy, gains: dict[str, float], bright: dict[str, float], begins: str,
                                     holds: list[str]) -> None:
    d = draws_of(**gains)
    for k, v in bright.items():
        d[k]["bright_fp@50|ZF"] = d[BASE]["bright_fp@50|ZF"] + v
    v, names = E.judge(s, d), E.names_of(s)
    scores = {k: 0.2 + gains.get(k, 0.0) for k in SYSTEMS}
    text = RP.decision_text({"selection": E.select(s, v, scores, {}), "comparisons": v}, names)
    assert text.startswith(begins) and all(x in text for x in holds), text
    assert "Direct comparison of the challengers, HRVMamba-Small against HRFormer-Small" in text
    assert text.endswith("This recommendation is exploratory.") and "spotiflow" not in text and "_s" not in text


def test_a_direction_must_survive_the_joint_intervals(s: HRStudy) -> None:
    rng = np.random.default_rng(0)
    # A lower pointwise bound just above zero: the wider joint interval contains zero.
    d = {k: {"all@50|ZF": np.r_[m, rng.normal(m, 0.01, 2000)]} for k, m in zip(SYSTEMS, (0.0, 0.03, 0.10), strict=True)}
    out = E.joint(s, d)
    one = out["hrformer_s - spotiflow"]
    assert one["pointwise_excludes_zero"] and not one["joint_excludes_zero"] and not one["direction_holds"]
    assert out["hrvmamba_s - spotiflow"]["direction_holds"]
    assert all(e["low"] <= e["pointwise_low"] and e["high"] >= e["pointwise_high"] for e in out.values())


RULES = {"gain": 0.02, "guard": 0.01, "bright_fp": 0.0}


def effect_of(delta: float, low: float, high: float, valid: int = 2000) -> dict[str, Any]:
    return {"delta": delta, "low": low, "high": high, "valid": valid, "draws": 2000}


def guards_of(**change: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """All guards at zero change, except the given ones."""
    return dict.fromkeys(U.GUARDS, effect_of(0.0, 0.0, 0.0)) | change


def both_readings(primary: dict[str, Any], guards: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The verdict of the rule; the recount must find the same word and the same state of every guard."""
    v = U.read(primary, guards, RULES, 0.99)
    states = {k: RC.guard_state(k, e, RULES) for k, e in guards.items()}
    assert states == {k: g["state"] for k, g in v["guards"].items()}
    assert RC.reading(primary, states, RULES) == v["verdict"] and v["verdict"] in U.MEANING
    return v


LESS = math.nextafter


@pytest.mark.parametrize(("primary", "word"), [
    ((0.02, LESS(0.0, 1), 0.04), "useful gain"), ((0.02, 0.0, 0.04), "uncertain"),
    ((LESS(0.02, 0), 0.01, 0.04), "smaller gain"), ((0.03, 0.01, 0.05), "useful gain"),
    ((-0.01, -0.02, LESS(0.0, -1)), "worse"), ((-0.01, -0.02, 0.0), "useful gain excluded"),
    ((0.01, -0.01, LESS(0.02, 0)), "useful gain excluded"), ((0.01, -0.01, 0.02), "uncertain"),
    ((math.nan, 0.01, 0.05), "unresolved"), ((0.03, math.nan, math.nan), "unresolved")])
def test_the_limits_of_the_main_condition_are_exact(primary: tuple[float, float, float], word: str) -> None:
    v = both_readings(effect_of(*primary), guards_of())
    assert v["verdict"] == word and v["passed"] == (word == "useful gain")


@pytest.mark.parametrize("name", list(U.RECALLS))
@pytest.mark.parametrize(("change", "state", "word"), [
    ((0.0, -0.01, 0.01), "kept", "useful gain"), ((0.0, LESS(-0.01, -1), 0.01), "not shown", "gain without all guards"),
    ((-0.01, LESS(-0.01, -1), 0.0), "not shown", "gain without all guards"),
    ((-0.01, LESS(-0.01, -1), LESS(0.0, -1)), "loss shown", "trade-off"),
    ((-0.005, -0.009, -0.001), "kept", "useful gain"),               # a certain loss, but within one point
    ((math.nan, math.nan, math.nan), "unsupported", "unresolved")])
def test_every_recall_guard_needs_its_lower_bound(name: str, change: tuple[float, float, float], state: str, word: str
                                                  ) -> None:
    v = both_readings(effect_of(0.03, 0.01, 0.05), guards_of(**{name: effect_of(*change)}))
    assert (v["guards"][name]["state"], v["verdict"]) == (state, word)
    assert v["shown_harm"] == ([name] if state == "loss shown" else [])
    assert v["not_shown"] == ([name] if state == "not shown" else [])


@pytest.mark.parametrize(("change", "state", "word", "former"), [
    ((-0.5, -1.0, 0.0), "kept", "useful gain", True), ((0.0, 0.0, 0.0), "kept", "useful gain", True),
    ((-0.5, -1.0, LESS(0.0, 1)), "uncertain", "promising but inconclusive", True),    # not safe by its sign alone
    ((1e-6, -0.2, 0.2), "uncertain", "promising but inconclusive", False),            # nor harmful by its sign alone
    ((0.5, 0.0, 1.0), "uncertain", "promising but inconclusive", False),
    ((0.5, LESS(0.0, 1), 1.0), "increase shown", "trade-off", False),
    ((-0.5, math.nan, math.nan), "unsupported", "unresolved", True),
    ((math.nan, math.nan, math.nan), "unsupported", "unresolved", None)])
def test_the_interval_of_the_bright_false_positives_decides_not_its_estimate(
        change: tuple[float, float, float], state: str, word: str, former: bool | None) -> None:
    v = both_readings(effect_of(0.03, 0.01, 0.05), guards_of(bright_fp=effect_of(*change)))
    assert (v["guards"]["bright_fp"]["state"], v["verdict"]) == (state, word)
    assert v["guards"]["bright_fp"]["point_test"] is former                          # shown for comparison only


def test_the_support_of_1980_draws_is_needed_for_all_five_effects() -> None:
    good, few = effect_of(0.0, 0.0, 0.0, 1980), effect_of(0.0, 0.0, 0.0, 1979)
    gain = effect_of(0.03, 0.01, 0.05, 1980)
    assert both_readings(gain, dict.fromkeys(U.GUARDS, good))["passed"]
    assert both_readings(gain | {"valid": 1979}, guards_of())["verdict"] == "unresolved"
    for name in U.GUARDS:
        v = both_readings(gain, guards_of(**{name: few}))
        assert v["verdict"] == "unresolved" and v["unresolved_guards"] == [name]
    with pytest.raises(ValueError, match="needs the guards"):
        U.read(gain, {k: good for k in ("visible", "bright_ref", "bright_fp")}, RULES, 0.99)


def test_a_shown_harm_comes_before_a_failed_guard_and_that_before_missing_support() -> None:
    gain, nothing = effect_of(0.03, 0.01, 0.05), effect_of(math.nan, math.nan, math.nan, 0)
    loss, open_, unsure = effect_of(-0.03, -0.05, -0.01), effect_of(0.0, -0.02, 0.02), effect_of(0.1, -1.0, 1.0)
    for guards, word in ((guards_of(visible=loss, weak=open_, bright_ref=nothing, bright_fp=unsure), "trade-off"),
                         (guards_of(weak=open_, bright_ref=nothing, bright_fp=unsure), "gain without all guards"),
                         (guards_of(bright_ref=nothing, bright_fp=unsure), "unresolved"),
                         (guards_of(bright_fp=unsure), "promising but inconclusive")):
        assert both_readings(gain, guards)["verdict"] == word
    # Without a gain the word describes the main effect; what is lost stays visible beside it.
    v = both_readings(effect_of(0.0, -0.01, 0.01), guards_of(visible=loss))
    assert v["verdict"] == "useful gain excluded" and v["shown_harm"] == ["visible"]


def test_both_implementations_of_the_rule_agree_on_random_effects() -> None:
    rng, words = np.random.default_rng(0), set()

    def drawn(scale: float) -> dict[str, Any]:
        low, delta, high = np.sort(rng.normal(0, scale, 3)) + rng.choice([-1, 0, 1]) * scale
        return effect_of(float(delta), float(low), float(high), int(rng.choice([1979, 2000, 2000, 2000, 2000])))

    for _ in range(4000):
        gain = drawn(0.02) if rng.random() < 0.3 else effect_of(0.03, 0.01, 0.05)
        guards = {k: drawn(0.01) if rng.random() < 0.4 else effect_of(0.0, 0.0, 0.0) for k in U.GUARDS}
        v = both_readings(gain, guards)
        words.add(v["verdict"])
        # The other direction is the rule on the negated intervals.
        again = U.backwards(v, RULES, 0.99)
        negated = {k: {**e, "delta": -e["delta"], "low": -e["high"], "high": -e["low"]} for k, e in guards.items()}
        first = {**gain, "delta": -gain["delta"], "low": -gain["high"], "high": -gain["low"]}
        assert again == U.read(first, negated, RULES, 0.99)
    assert words == set(U.MEANING)


def one_verdict(word: str) -> dict[str, Any]:
    """Numbers that the rule reads as ``word``, with their guards."""
    numbers = {"useful gain": (0.03, 0.01, 0.05), "worse": (-0.03, -0.05, -0.01), "uncertain": (0.01, -0.01, 0.03),
               "smaller gain": (0.015, 0.005, 0.03), "useful gain excluded": (0.0, -0.01, 0.015),
               "unresolved": (math.nan, math.nan, math.nan), "small loss": (-0.015, -0.03, -0.005)}
    guards = {"trade-off": {"visible": effect_of(-0.02, -0.02, -0.02)},
              "gain without all guards": {"weak": effect_of(0.0, -0.02, 0.02)},
              "promising but inconclusive": {"bright_fp": effect_of(0.1, -0.2, 0.4)}}.get(word, {})
    out = U.read(effect_of(*numbers.get(word, numbers["useful gain"])), guards_of(**guards), RULES, 0.99)
    assert out["verdict"] == word or word == "small loss"
    return out


WORDS = ("useful gain", "worse", "uncertain", "smaller gain", "trade-off", "unresolved", "small loss",
         "promising but inconclusive", "gain without all guards")


@pytest.mark.parametrize(("against_unet", "direct", "viable", "deploy"), [
    (("uncertain", "worse"), "useful gain", [BASE], BASE),                    # nothing passes: the U-Net stays
    (("smaller gain", "trade-off"), "useful gain", [BASE], BASE),
    (("unresolved", "unresolved"), "unresolved", [BASE], BASE),
    (("useful gain", "uncertain"), "worse", ["hrformer_s"], "hrformer_s"),
    (("uncertain", "useful gain"), "uncertain", ["hrvmamba_s"], "hrvmamba_s"),
    (("trade-off", "useful gain"), "worse", ["hrvmamba_s"], "hrvmamba_s"),    # only one passes: no direct contest
    (("promising but inconclusive", "gain without all guards"), "useful gain", [BASE], BASE),
    (("promising but inconclusive", "useful gain"), "worse", ["hrvmamba_s"], "hrvmamba_s"),
    (("useful gain", "useful gain"), "promising but inconclusive", list(CHALLENGERS), "hrformer_s"),
    (("useful gain", "useful gain"), "useful gain", ["hrvmamba_s"], "hrvmamba_s"),
    (("useful gain", "useful gain"), "worse", ["hrformer_s"], "hrformer_s"),  # a useful gain the other way round
    (("useful gain", "useful gain"), "small loss", list(CHALLENGERS), "hrformer_s"),
    (("useful gain", "useful gain"), "uncertain", list(CHALLENGERS), "hrformer_s"),
    (("useful gain", "useful gain"), "unresolved", list(CHALLENGERS), "hrformer_s")])
def test_every_branch_of_the_recommendation(s: HRStudy, against_unet: tuple[str, str], direct: str, viable: list[str],
                                            deploy: str) -> None:
    v = dict(zip([f"{a} - {b}" for a, b in CONTRASTS], map(one_verdict, (*against_unet, direct)), strict=True))
    scores = {BASE: 0.40, "hrformer_s": 0.41, "hrvmamba_s": 0.45}
    out = E.select(s, v, scores, {BASE: 5.0, "hrformer_s": 60.0, "hrvmamba_s": 70.0})
    assert (out["viable"], out["deployment"]) == (viable, deploy)
    assert out["recommendation"] == (viable[0] if len(viable) == 1 else None)
    assert out["replace_unet"] == (viable != [BASE]) and out["numerical_leader"] == "hrvmamba_s"
    # Passing against the U-Net and beating the other challenger are two statements.
    assert out["qualified"] == [k for k, w in zip(CHALLENGERS, against_unet, strict=True) if w == "useful gain"]
    assert out["promising"] == [k for k, w in zip(CHALLENGERS, against_unet, strict=True) if w.startswith("promising")]
    assert out["better"] == {"useful gain": "hrvmamba_s", "worse": "hrformer_s"}.get(direct)


def test_a_tie_in_time_names_no_deployment_and_a_missing_time_neither(s: HRStudy) -> None:
    v = {f"{a} - {b}": one_verdict("uncertain" if (a, b) == CONTRASTS[2] else "useful gain") for a, b in CONTRASTS}
    for times in ({k: 60.0 for k in CHALLENGERS}, {"hrformer_s": 60.0}, {}):
        out = E.select(s, v, {}, times)
        assert out["deployment"] is None and out["viable"] == list(CHALLENGERS) and out["numerical_leader"] is None
    assert E.select(s, v, {}, {"hrformer_s": 60.0, "hrvmamba_s": 50.0})["deployment"] == "hrvmamba_s"


def test_the_recount_recommends_the_same_in_all_cases(s: HRStudy) -> None:
    times: Mapping[str, float]
    for words in itertools.product(WORDS, repeat=3):
        v = dict(zip([f"{a} - {b}" for a, b in CONTRASTS], map(one_verdict, words), strict=True))
        for times in ({"hrformer_s": 60.0, "hrvmamba_s": 50.0}, {k: 1.0 for k in CHALLENGERS}, {}):
            out = E.select(s, v, {}, times)
            again = RC.recommend({k: e["verdict"] for k, e in v.items()}, out["direct"]["backward"], times)
            assert again == (out["viable"], out["deployment"]), words


# ---------------------------------------------------------------------------- parts of a difference, ignored, residuals


def grouped(sites: Sequence[tuple], found: Sequence[tuple], unresolved: pd.DataFrame = NOTHING,
            families: Sequence[int] = (0,)) -> World:
    """Sites ``(frame, row, col, contrast, weak)`` with ``contrast`` in ``visible``, ``below`` and ``undefined``."""
    kinds = [x[3] for x in sites]
    refs = sites_table([x[:3] for x in sites], quarter_2=False, quarter_3=False, I_G=1.0, percentile=0.1,
                       visible=[k == "visible" for k in kinds], valid_C=[k != "undefined" for k in kinds],
                       weak=[bool(x[4]) for x in sites])
    return World(frames_table(["Z"] * len(families), families), refs, unresolved, table_of(found))


def split_of(s: HRStudy, w: World, budget: float, m: np.ndarray = ONE) -> dict[str, float]:
    t = w.context()
    own = replace(s, cfg=s.cfg | {"evaluation": s.cfg["evaluation"] | {"budget": budget}})
    values, _ = E.split_values(own, t, TB.match_list(s, t, w.proposals, 2.0), np.ones(len(w.frames), bool),
                               m.astype(np.int64))
    return {k: v[0] if len(v) == 1 else v for k, v in values.items()}


SEEN = [(0, 50.0, 50.0, "visible", 0), (0, 80.0, 80.0, "visible", 1), (0, 110.0, 110.0, "below", 1),
        (0, 140.0, 140.0, "undefined", 0)]


def test_the_parts_of_a_recall_by_hand_also_inside_a_block_of_equal_scores(s: HRStudy) -> None:
    # One false detection, then a block of equal scores with two hits and one false detection.
    found = [(0, 50, 50, 0.9), (0, 200, 200, 0.8), (0, 110, 110, 0.7), (0, 140, 140, 0.7), (0, 200, 60, 0.7)]
    w = grouped(SEEN, found)
    two = split_of(s, w, 2.0)
    assert (two["visible@2"], two["below_cutoff@2"], two["undefined@2"]) == (0.5, 1.0, 1.0)
    assert (two["visible_weak@2"], two["below_cutoff_weak@2"]) == (0.0, 1.0) and math.isnan(two["undefined_weak@2"])
    assert [two[f"{k}_part@2"] for k in E.VISIBILITY] == [0.25, 0.25, 0.25] and two["undefined_weak_part@2"] == 0
    # Half way along the block: half of its hits count, whatever their order in the file is.
    half = split_of(s, w, 1.5)
    assert [half[f"{k}_part@1.5"] for k in E.VISIBILITY] == [0.25, 0.125, 0.125] and half["below_cutoff@1.5"] == 0.5
    assert all(math.isnan(v) for v in split_of(s, w, 2.5).values())                        # the list ends before that


def test_an_ignored_detection_that_is_charged_moves_the_operating_point_only(s: HRStudy) -> None:
    sites = [(0, 50.0, 50.0, "visible", 0), (0, 100.0, 100.0, "visible", 0)]
    found = [(0, 50, 50, 0.9), (0, 150, 150, 0.8), (0, 100, 100, 0.7), (0, 200, 200, 0.6), (0, 30, 200, 0.5)]
    w = grouped(sites, found, UNRESOLVED)
    t = w.context()
    r = TB.Ranked.build(s, t, TB.match_list(s, t, w.proposals, 2.0), np.ones(1, bool))
    # Usual: both sites are found before the first false detection. Charged: the ignored one takes that place.
    assert r.at_budget(ONE, 1.0)["all"][0] == 1.0 and split_of(s, w, 1.0)[E.CHARGED] == 1.0
    w = grouped(sites, [f if f[3] != 0.7 else (0, 100, 100, 0.55) for f in found], UNRESOLVED)
    t = w.context()
    r = TB.Ranked.build(s, t, TB.match_list(s, t, w.proposals, 2.0), np.ones(1, bool))
    assert r.at_budget(ONE, 1.0)["all"][0] == 1.0 and split_of(s, w, 1.0)[E.CHARGED] == 0.5
    # In one block with the hit, the charged detection shares its step.
    w = grouped(sites, [(0, 50, 50, 0.9), (0, 150, 150, 0.7), (0, 100, 100, 0.7), (0, 200, 200, 0.6)], UNRESOLVED)
    assert split_of(s, w, 0.5)[E.CHARGED] == 0.75


def part_draws(rng: np.random.Generator) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Three systems whose recall in both views is the sum of its parts, and the sites of every group."""
    share, out = {"visible": 0.5, "below_cutoff": 0.3, "undefined": 0.2}, {}
    for x in SYSTEMS:
        out[x] = {}
        for k in "ZF":
            parts = {g: v * rng.uniform(0.2, 0.9, 5) for g, v in share.items()}
            out[x] |= {f"{g}_part@50|{k}": v for g, v in parts.items()} | {
                f"{g}_weak_part@50|{k}": v / 4 for g, v in parts.items()} | {f"all@50|{k}": sum(parts.values())}
        out[x] |= {f"{q[:-2]}|ZF": (v + out[x][f"{q[:-2]}|F"]) / 2 for q, v in list(out[x].items()) if q.endswith("Z")}
    points = pd.DataFrame([{"system": x, "scope": k, "group": f"{g}{w}", "point": "50", "radius_px": 2.0,
                            "total": round(1000 * v / (4 if w else 1))}
                           for x in SYSTEMS for k in "ZF" for g, v in share.items() for w in ("", "_weak")])
    return out, points


def test_the_contributions_add_up_to_the_difference_or_the_run_stops() -> None:
    draws, points = part_draws(np.random.default_rng(0))
    t = E.contributions(draws, points, {"Z": 1000, "F": 1000})
    for (new, reference, scope), own in t.groupby(["new", "reference", "scope"]):
        whole = draws[new][f"all@50|{scope}"][0] - draws[reference][f"all@50|{scope}"][0]
        assert own.set_index("group").loc[list(E.VISIBILITY), "delta"].sum() == pytest.approx(whole, abs=1e-12)
        assert ((own["hits_new"] - own["hits_reference"]) / own["all_sites"]).to_numpy() == pytest.approx(
            own["delta"].to_numpy())
    zf = t.query("scope == 'ZF' and group == 'undefined'")
    assert set(zf["sites"]) == {400} and set(zf["all_sites"]) == {2000}                 # kept as a group of its own
    draws["hrformer_s"]["undefined_part@50|ZF"] = draws["hrformer_s"]["undefined_part@50|ZF"] + 1e-6
    with pytest.raises(RuntimeError, match="do not add up"):
        E.contributions(draws, points, {"Z": 1000, "F": 1000})


def test_a_reversal_by_the_ignored_detections_is_reported(s: HRStudy) -> None:
    d = draws_of(hrformer_s=0.03, hrvmamba_s=0.03)
    for x, shift in ((BASE, 0.0), ("hrformer_s", -0.01), ("hrvmamba_s", 0.015)):
        d[x]["all@50_charged|ZF"] = d[BASE]["all@50|ZF"] + shift
    out = E.ignored_effects(s, d)
    first, second = out["hrformer_s - spotiflow"], out["hrvmamba_s - spotiflow"]
    assert first["reversed"] and first["gain_changes"] and first["charged"]["delta"] == pytest.approx(-0.01)
    assert not second["reversed"] and second["gain_changes"] and second["supported"]
    d[BASE]["all@50_charged|ZF"] = d[BASE]["all@50_charged|ZF"] * np.nan
    lost = E.ignored_effects(s, d)["hrformer_s - spotiflow"]
    assert not lost["supported"] and not lost["reversed"]


def test_signed_residuals_are_candidate_minus_site(s: HRStudy) -> None:
    sites = [(0, 50.0, 50.0), (0, 80.0, 80.0), (0, 110.0, 110.0)]
    # Up by 1 and right by 0.5, then only 0.25 right; the second is lost by the flow.
    table = candidates([(49, 50.5, 50, 50.25, 0.9, -1), (81, 80, 80, 85, 0.8, -1), (200, 200, 200, 200, 0.7, -1)])
    t = World(frames_table(["Z"]), sites_table(sites, I_G=1.0, percentile=0.1), NOTHING, table).context()
    rows = pd.DataFrame(X.residual_rows(t, *lists(s, t, table, 2.0), {"Z": 0.0, "F": 0.0}, 2.0, system="spotiflow",
                                        seed=0)).query("scope == 'Z'").set_index(["position", "matches"])
    assert rows["count"].to_dict() == {("raw", "all"): 2, ("raw", "same"): 1, ("refined", "all"): 1,
                                       ("refined", "same"): 1}
    assert rows.loc[("raw", "all"), ["row_mean_px", "col_mean_px", "row_sd_px"]].tolist() == [0.0, 0.25, 1.0]
    assert rows.loc[("raw", "same"), ["row_mean_px", "col_median_px"]].tolist() == [-1.0, 0.5]
    assert rows.loc[("refined", "same"), ["row_mean_px", "col_mean_px"]].tolist() == [0.0, 0.25]


# --------------------------------------------------------------------------------------------------------------- flow


def test_the_gain_of_the_flow_is_compared_in_the_same_resamples() -> None:
    keys = [f"all@{p}{end}|ZF" for p in ("cutoff", "50") for end in E.ENDS]
    noise = np.random.default_rng(0).normal(0, 0.05, 300)
    d = {x: {k: np.r_[0.4, 0.4 + noise] for k in keys} for x in (*SYSTEMS, *RAW.values())}
    d["hrformer_s"]["all@cutoff_1px|ZF"] = d["hrformer_s"]["all@cutoff_1px|ZF"] + 0.05
    t = E.flow_gains(d).set_index(["new", "reference", "point", "radius_px"])
    assert len(t) == 18
    one = t.loc[("hrformer_s", BASE, "cutoff", 1.0)]
    assert one[["gain_new", "gain_reference", "delta", "low", "high"]].tolist() == pytest.approx([0.05, 0, 0.05, 0.05,
                                                                                                0.05])
    assert t.loc[("hrvmamba_s", "hrformer_s", "cutoff", 1.0), "delta"] == pytest.approx(-0.05)
    assert t.loc[("hrformer_s", BASE, "50", 1.0), "delta"] == 0


def test_the_scorecard_leaves_an_unsupported_mean_empty(s: HRStudy) -> None:
    d = {k: {"all@50|ZF": np.array([0.4, 0.4]), "ap|ZF": np.array([np.nan, 0.1])} for k in SYSTEMS}
    latency = pd.DataFrame([{"system": k, "batch": b, "network_median_ms": 1.0, "network_p90_ms": 2.0,
                             "with_decoding_median_ms": 3.0 * b, "with_decoding_p90_ms": 4.0}
                            for k in SYSTEMS for b in (1, 8)])
    t = E.scorecard(s, d, latency).set_index("system")
    assert t["recall"].tolist() == [0.4] * 3 and t["count_ap"].isna().all() and t["weak_recall"].isna().all()
    assert t.loc[BASE, "with_decoding_median_ms_batch8"] == 24.0
