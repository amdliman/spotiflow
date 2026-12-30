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
from bragg_spotiflow.rotated import recount as RC
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.settings import FITTED, Study
from bragg_spotiflow.round4.froc import FP, IGNORED, TP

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


# ---------------------------------------------------------------------------------------------------------- statistics


def draws(delta: float, low: float, high: float, n: int = 200) -> np.ndarray:
    return np.r_[delta, np.linspace(low, high, n)]


def test_an_effect_averages_the_seeds_within_every_draw() -> None:
    e = D.effect([np.array([0.03, 0.02, 0.04, np.nan]), np.array([0.01, 0.00, 0.02, 0.5])])
    assert e["delta"] == pytest.approx(0.02) and e["seeds"] == [0.03, 0.01]
    assert (e["valid"], e["draws"]) == (2, 3) and not D.usable(e, 0.99)
    assert D.reverse(e)["low"] == -e["high"]


def test_simultaneous_intervals_are_wider_and_agree_with_the_recount() -> None:
    rng = np.random.default_rng(0)
    arrays = {k: [np.r_[0.02, 0.02 + rng.normal(0, sd, 2000)] for _ in range(2)]
              for k, sd in (("a", 0.01), ("b", 0.02), ("c", 0.005))}
    out = D.simultaneous(arrays, 0.99)
    for e in out.values():
        assert e["low"] < e["pointwise_low"] and e["high"] > e["pointwise_high"] and e["jointly_supported"]
    other = RC.joint_intervals(list(arrays.values()))
    assert np.allclose(other, [(e["low"], e["high"]) for e in out.values()], atol=1e-12)


def test_simultaneous_intervals_of_identical_and_of_degenerate_pairs() -> None:
    moving = [np.r_[0.02, 0.02 + np.random.default_rng(k).normal(0, 0.01, 500)] for k in range(2)]
    out = D.simultaneous({"same": [np.zeros(501)] * 2, "stuck": [np.full(501, 0.03)] * 2, "moving": moving}, 0.99)
    assert out["same"]["low"] == out["same"]["high"] == 0.0 and out["same"]["identical"]
    assert out["stuck"]["degenerate"] and math.isnan(out["stuck"]["low"])
    alone = D.simultaneous({"moving": moving}, 0.99)["moving"]
    assert alone["low"] == out["moving"]["low"]                   # neither changes the interval of the others


# ----------------------------------------------------------------------------------------------------------- decisions


def judged(delta: float, low: float, high: float, seeds: Sequence[float] | None = None, visible: float = 0.0,
           bright: float = 0.0, errors: float = -0.1) -> dict[str, Any]:
    def one(d: float, lo: float, hi: float, each: Sequence[float]) -> dict[str, Any]:
        return {"delta": d, "low": lo, "high": hi, "seeds": list(each), "valid": 200, "draws": 200}

    guards = {"visible": one(visible, visible, visible + 0.01, [visible] * 2),
              "bright_ref": one(bright, bright, bright + 0.01, [bright] * 2),
              "bright_fp": one(errors, errors - 1, errors + 1, [errors] * 2)}
    return D.verdict(one(delta, low, high, seeds or [delta, delta]), guards, RULES, 0.99)


@pytest.mark.parametrize(("case", "word"), [
    (judged(0.03, 0.01, 0.05), "useful gain"),
    (judged(0.02, 0.001, 0.05), "useful gain"),                              # exactly two points are enough
    (judged(0.03, 0.01, 0.05, seeds=[0.07, -0.01]), "smaller gain"),          # one seed loses
    (judged(0.015, 0.005, 0.03), "smaller gain"),
    (judged(0.03, -0.001, 0.06), "uncertain"),
    (judged(0.0, -0.01, 0.015), "useful gain excluded"),
    (judged(-0.03, -0.05, -0.01), "worse"),
    (judged(0.03, 0.01, 0.05, visible=-0.011), "trade-off"),
    (judged(0.03, 0.01, 0.05, bright=-0.02), "trade-off"),
    (judged(0.03, 0.01, 0.05, errors=0.001), "trade-off"),
    (judged(0.03, 0.01, 0.05, errors=0.0), "useful gain"),                    # no increase
    (judged(0.03, math.nan, 0.05), "unresolved"),
    (judged(0.03, 0.01, 0.05, visible=math.nan), "unresolved")])
def test_every_word_of_the_rule(case: dict[str, Any], word: str) -> None:
    assert case["verdict"] == word and case["passed"] == (word == "useful gain")


def test_too_few_valid_draws_leave_a_comparison_open() -> None:
    e = D.effect([np.r_[0.03, np.full(98, 0.03), np.full(2, np.nan)]] * 2)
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
    kept = D.confirmation_sets(BASE, scores, verdicts)["minimum"]
    assert kept["focus"] == "diffusion" and kept["systems"] == [BASE, "ordinary", "diffusion"]
    assert ["advanced", BASE] in kept["omitted"]


def test_only_a_repeated_useful_gain_is_confirmed() -> None:
    claims = {("ordinary", BASE): "useful gain", ("diffusion", "ordinary"): "useful gain",
              ("advanced", "diffusion"): "uncertain", ("advanced", BASE): "useful gain"}
    out = D.confirmed(claims, {("ordinary", BASE): GAIN, ("diffusion", "ordinary"): NONE,
                               ("advanced", "diffusion"): GAIN})
    assert [x["status"] for x in out] == ["confirmed", "unconfirmed", "no claim", "exploratory only"]
