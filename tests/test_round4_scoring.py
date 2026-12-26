"""The ranked estimands against brute force and materialized resamples, the decision rules and the selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.round4 import recount as RC
from bragg_spotiflow.round4.froc import FP, IGNORED, TP, Ranking, alert_4mrad, contrast, decide, deployment
from bragg_spotiflow.round4.selection import select
from bragg_spotiflow.round4.settings import load_settings

FAMILIES = 4


def ranking_case(seed: int) -> dict[str, np.ndarray]:
    """Random events with many tied scores, ignored ones, a family without weak sites and one without events."""
    rng = np.random.default_rng(seed)
    n = 400
    score = np.round(rng.normal(size=n), 1)
    status = rng.choice([FP, TP, IGNORED], size=n, p=[0.55, 0.35, 0.10])
    family = rng.integers(0, FAMILIES - 1, size=n)
    weak = (status == TP) & (rng.random(n) < 0.4) & (family != 0)
    frames = np.array([3, 4, 2, 5])
    refs = np.array([np.sum((status == TP) & (family == f)) + 7 for f in range(FAMILIES)])
    weak_total = np.array([np.sum(weak & (family == f)) + (3 if f else 0) for f in range(FAMILIES)])
    return {"score": score, "status": status, "weak": weak, "family": family, "frames": frames,
            "weak_total": weak_total, "refs": refs}


def brute(case: dict[str, np.ndarray], m: np.ndarray, budget: float) -> tuple[float, float]:
    """Weak recall at the budget and AP by walking every distinct threshold."""
    keep = case["status"] != IGNORED
    score, status, weak, family = (case[k][keep] for k in ("score", "status", "weak", "family"))
    w = m[family]
    frames, weak_total, ref_total = m @ case["frames"], m @ case["weak_total"], m @ case["refs"]
    points = {0.0: 0.0}
    ap, previous = 0.0, 0.0
    for t in np.unique(score)[::-1]:
        inside = score >= t
        fp, tp = w[inside & (status == FP)].sum(), w[inside & (status == TP)].sum()
        x, y = fp / frames, w[inside & weak].sum() / weak_total
        points[x] = max(points.get(x, 0.0), y)
        if tp > previous:
            ap += (tp - previous) * tp / (tp + fp)
            previous = tp
    xs = np.array(sorted(points))
    value = float("nan")
    if xs[-1] >= budget:
        value = float(np.interp(budget, xs, [points[x] for x in xs]))
    return value, ap / ref_total


def build(case: dict[str, np.ndarray]) -> Ranking:
    return Ranking.from_events(case["score"], case["status"], case["weak"], case["family"], case["frames"],
                               case["weak_total"], case["refs"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_froc_and_ap_match_brute_force_on_resampled_families(seed: int) -> None:
    case = ranking_case(seed)
    r = build(case)
    draws = np.vstack([np.ones(FAMILIES), MT.bootstrap_multiplicity(FAMILIES, 40, 0)])
    most = (case["status"] == FP).sum() / case["frames"].sum()
    for budget in (0.5, 3.0, 7.25, float(most), float(most) + 1.0):
        got = r.froc(draws, budget)
        for k, m in enumerate(draws):
            want, _ = brute(case, m.astype(np.int64), budget)
            np.testing.assert_allclose(got["y"][k], want, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(r.ap(draws), [brute(case, m.astype(np.int64), 1.0)[1] for m in draws], atol=1e-12)


def test_budget_exactly_attained_between_and_unattainable() -> None:
    # One frame; scores in blocks: TP, (FP, TP tied), FP, TP.
    score = np.array([5.0, 4.0, 4.0, 3.0, 2.0])
    status = np.array([TP, FP, TP, FP, TP])
    weak = np.array([True, False, True, False, True])
    r = Ranking.from_events(score, status, weak, np.zeros(5, int), np.array([1]), np.array([4]), np.array([4]))
    assert r.point(1.0)["y"] == 0.5 and r.point(1.0)["threshold_low"] == 4.0      # tied block is not split
    assert r.point(0.0)["y"] == 0.25                                              # best recall without an FP
    assert r.point(1.5)["y"] == pytest.approx(0.625)                              # linear between x = 1 and x = 2
    assert r.point(2.0)["y"] == 0.75
    beyond = r.point(3.0)
    assert not beyond["supported"] and np.isnan(beyond["y"]) and beyond["x_max"] == 2.0
    assert r.thresholds([1])["1"] == {"threshold": 4.0, "fp_per_frame": 1.0}
    assert r.thresholds([0.5])["0.5"] == {"threshold": 5.0, "fp_per_frame": 0.0}
    none = Ranking.from_events(score, np.full(5, FP), np.zeros(5, bool), np.zeros(5, int), np.array([1]),
                               np.array([0]), np.array([0]))
    assert np.isnan(none.point(1.0)["y"])                                          # no positives: undefined
    assert none.thresholds([0.5])["0.5"]["threshold"] == float("inf")              # the empty prediction


def test_ignored_detections_and_frames_without_events_only_move_denominators() -> None:
    case = ranking_case(3)
    extra = {k: np.r_[v, {"score": 9.0, "status": IGNORED, "weak": False, "family": 1}[k]] for k, v in case.items()
             if k in ("score", "status", "weak", "family")}
    assert build(case).point(5.0)["y"] == build(case | extra).point(5.0)["y"]
    empty = case | {"frames": case["frames"] + np.array([0, 0, 0, 10])}
    assert build(empty).point(5.0)["y"] >= build(case).point(5.0)["y"]              # more frames, fewer FP per frame


def test_independent_recount_agrees_with_the_evaluation_code() -> None:
    case = ranking_case(4)
    keep = case["status"] != IGNORED
    order = np.argsort(-case["score"][keep], kind="stable")
    score = case["score"][keep][order]
    tp = case["status"][keep][order] == TP
    data = {"tp": tp, "weak": case["weak"][keep][order] & tp, "family": case["family"][keep][order],
            "last": np.flatnonzero(np.r_[score[1:] != score[:-1], True])}
    totals = np.stack([case["frames"], case["weak_total"], case["refs"]]).astype(float)
    r = build(case)
    for m in MT.bootstrap_multiplicity(FAMILIES, 20, 1):
        value, ap = RC._one(data, totals, m, 6.0, True)
        np.testing.assert_allclose(value, r.froc(m, 6.0)["y"][0], atol=1e-12, equal_nan=True)
        assert ap == pytest.approx(r.ap(m)[0], abs=1e-12)


def part(delta: float, low: float, high: float, seeds: tuple[float, float] = (0.04, 0.05), valid: int = 2000
         ) -> dict[str, Any]:
    return {"delta": delta, "low": low, "high": high, "seeds": list(seeds), "valid": valid, "draws": 2000}


def test_verdicts_at_their_boundaries() -> None:
    rules = load_settings().r4["decision"]

    def verdict(weak: dict[str, Any], ap: dict[str, Any]) -> str:
        return decide(weak, ap, rules, 0.99)["decision"]

    good_ap = part(0.0, -0.010, 0.010, (0.0, 0.0))
    assert verdict(part(0.030, 0.001, 0.06), good_ap) == "Ranking gain supported"
    assert verdict(part(0.0299999, 0.001, 0.06), good_ap) == "Inconclusive"
    assert verdict(part(0.04, 0.001, 0.06), part(0.0, -0.0100001, 0.01, (0.0, 0.0))) == "Inconclusive"
    assert verdict(part(0.04, 0.001, 0.06, (0.08, 0.0)), good_ap) == "Inconclusive"           # seeds disagree
    assert verdict(part(0.01, -0.01, 0.0299), good_ap) == "Useful gain ruled out"
    assert verdict(part(0.01, -0.01, 0.030), good_ap) == "Inconclusive"
    assert verdict(part(0.04, 0.01, 0.06), part(-0.03, -0.04, -0.011, (-0.03, -0.03))) == "Material AP trade-off"
    assert verdict(part(0.04, 0.01, 0.06, valid=1979), good_ap) == "Unavailable"
    assert verdict(part(float("nan"), 0.01, 0.06), good_ap) == "Unavailable"
    assert not alert_4mrad({"delta": -0.010, "high": 0.0}, rules)
    assert alert_4mrad({"delta": -0.0100001, "high": 0.01}, rules)
    assert alert_4mrad({"delta": -0.001, "high": -0.0001}, rules)


def test_deployment_checks_at_the_band_edges() -> None:
    rules = load_settings().r4["decision"]
    m0 = {"fp": [59.0, 60.0], "weakFrozen": [0.20, 0.22]}

    def check(fp: list[float], weak: float) -> dict[str, Any]:
        return deployment({"fp": fp, "weakFrozen": [weak, weak]}, m0, rules)

    assert check([45.0, 45.0], 0.3)["transfer"] and check([55.0, 55.0], 0.3)["transfer"]
    assert not check([44.9, 44.9], 0.3)["transfer"] and not check([55.1, 55.1], 0.3)["transfer"]
    assert check([54.0, 57.0], 0.3)["seeds_outside_band"] == [1]
    lower = check([50.0, 50.0], 0.3)
    assert lower["frozen_improvement"] and lower["dominance"] and not lower["rates_matched"]
    assert not check([70.0, 70.0], 0.3)["frozen_improvement"]                # more FP than M0 allows
    assert not check([50.0, 50.0], 0.21)["frozen_improvement"]               # not above M0


def test_contrast_is_paired_within_draws() -> None:
    a = {"weak50": [0.3, 0.32]}
    b = {"weak50": [0.25, 0.28]}
    shared = np.linspace(-0.1, 0.1, 101)
    out = contrast(a, b, {"weak50": np.stack([0.3 + shared, 0.32 + shared])},
                   {"weak50": np.stack([0.25 + shared, 0.28 + shared])})["weak50"]
    assert out["delta"] == pytest.approx(0.045) and out["low"] == pytest.approx(0.045) == out["high"]


def test_selection_tie_break() -> None:
    rules = load_settings().r4["selection"]
    values = {"M1": {"weak50": [0.300, 0.300], "ap": [0.70, 0.70]},
              "M2": {"weak50": [0.350, 0.350], "ap": [0.689, 0.689]},       # AP outside the margin
              "M3": {"weak50": [0.319, 0.319], "ap": [0.70, 0.70]},
              "M4": {"weak50": [0.320, 0.320], "ap": [0.695, 0.695]}}       # within the tie width of M3
    latency, parameters = {"M1": 9, "M2": 1, "M3": 8, "M4": 9}, {"M1": 5, "M2": 5, "M3": 9, "M4": 3}
    winner, rows = select(list(values), values, latency, parameters, rules)
    assert winner == "M3" and not rows[1]["eligible"]                        # M3 is the faster of the tie
    assert select(list(values), values, latency | {"M3": 9}, parameters, rules)[0] == "M4"      # then fewer weights
