"""Ranked curves, matched recall, close pairs, audits and decision rules of Round 5 against brute force."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.round4.froc import Ranking
from bragg_spotiflow.round5 import audit as A
from bragg_spotiflow.round5 import decisions as D
from bragg_spotiflow.round5.curves import FP_GROUPS, SITE_GROUPS, Curves, pair_groups
from bragg_spotiflow.round5.evaluate import effect
from bragg_spotiflow.round5.settings import load_settings

S = load_settings()
E = S.r5["evaluation"]
RULES = S.r5["rules"]
FAMILIES = 5


def world(seed: int, tied: bool = True) -> tuple[pd.DataFrame, ...]:
    """Random events, references, pairs and frames of twelve frames in five families (one frame without sites)."""
    rng = np.random.default_rng(seed)
    frames = pd.DataFrame({"family": np.sort(rng.integers(0, FAMILIES, 12)), "alpha_mrad": np.tile([1, 2, 4], 4)})
    refs = pd.DataFrame({"frame": np.sort(rng.integers(0, 11, 60))})
    for name in SITE_GROUPS:
        refs[name] = rng.random(60) < 0.4
    rows = [(f, a, b) for f in range(12) for a, b in itertools.combinations(np.flatnonzero(refs["frame"] == f), 2)]
    pairs = pd.DataFrame(rows, columns=["frame", "a", "b"])
    pairs["separation_px"] = np.where(rng.random(len(pairs)) < 0.1, 5.0, rng.uniform(1.0, 5.0, len(pairs)))
    found = rng.permutation(60)[:45]
    ev = pd.concat([pd.DataFrame({"frame": refs["frame"].to_numpy()[found], "status": 1, "ref": found,
                                  "dist": rng.uniform(0, 2, 45)}),
                    pd.DataFrame({"frame": rng.integers(0, 12, 150), "status": 0, "ref": -1, "dist": np.nan}),
                    pd.DataFrame({"frame": rng.integers(0, 12, 20), "status": 2, "ref": -1, "dist": np.nan})],
                   ignore_index=True)
    score = rng.normal(0, 1, len(ev))
    ev["logit"] = np.round(score, 1) if tied else score
    for name in ("bright", "brightest", "bright_C"):
        ev[name] = rng.random(len(ev)) < 0.3
    return ev, refs, pairs, frames


class Brute:
    """The same quantities by explicit loops over every complete score block."""

    def __init__(self, tables: tuple[pd.DataFrame, ...], weight: np.ndarray, angle: int | None = None) -> None:
        ev, refs, pairs, frames = tables
        use = np.ones(len(frames), bool) if angle is None else (frames["alpha_mrad"] == angle).to_numpy()
        w = np.asarray(weight, float)[frames["family"].to_numpy()] * use
        self.frames = w.sum()
        counted = ev[ev["status"] != 2]
        self.cuts = [math.inf, *sorted(set(counted["logit"][use[counted["frame"]]]), reverse=True)]
        rw, pw = w[refs["frame"].to_numpy()], w[pairs["frame"].to_numpy()]
        self.rows = []
        for cut in self.cuts:
            on = counted[counted["logit"] >= cut]
            tp, fp = on[on["status"] == 1], on[on["status"] == 0]
            distance = np.full(len(refs), np.inf)
            distance[tp["ref"].to_numpy()] = tp["dist"].to_numpy()
            hit = np.isfinite(distance)
            row: dict[str, float] = {"fp": w[fp["frame"].to_numpy()].sum(), "all": rw[hit].sum()}
            for name in SITE_GROUPS:
                row[name] = rw[hit & refs[name].to_numpy()].sum()
            for name in FP_GROUPS:
                row[name] = w[fp["frame"].to_numpy()][fp[name.removesuffix("_fp")].to_numpy()].sum()
            limit = np.minimum(2.0, pairs["separation_px"].to_numpy() / 2)
            both = (distance[pairs["a"]] <= limit) & (distance[pairs["b"]] <= limit)
            for name, (low, high) in pair_groups(E["pair_edges_px"], E["pair_primary_px"]).items():
                d = pairs["separation_px"].to_numpy()
                row[name] = pw[both & (d >= low) & (d < high)].sum()
            self.rows.append(row)
        d = pairs["separation_px"].to_numpy()
        self.total = {"all": rw.sum(), **{n: rw[refs[n].to_numpy()].sum() for n in SITE_GROUPS},
                      **dict.fromkeys(("fp", *FP_GROUPS), self.frames),
                      **{n: pw[(d >= a) & (d < b)].sum()
                         for n, (a, b) in pair_groups(E["pair_edges_px"], E["pair_primary_px"]).items()}}

    def at_budget(self, budget: float, name: str) -> float:
        best: dict[float, float] = {}
        for row in self.rows:
            best[row["fp"]] = max(best.get(row["fp"], -1.0), row[name])
        xs = sorted(best)
        want = budget * self.frames
        if not self.frames or xs[-1] < want or not self.total[name]:
            return math.nan
        return float(np.interp(want, xs, [best[x] for x in xs])) / self.total[name]

    def at_recall(self, target: float, name: str) -> float:
        first: dict[float, float] = {}
        for row in self.rows:
            first.setdefault(row["all"], row[name])
        ys = sorted(first)
        want = target * self.total["all"]
        if not self.total["all"] or ys[-1] < want - 1e-9 or not self.total[name]:
            return math.nan
        return float(np.interp(want, ys, [first[y] for y in ys])) / self.total[name]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("angle", [None, 4])
def test_curves_equal_brute_force_for_family_draws(seed: int, angle: int | None) -> None:
    tables = world(seed, tied=seed % 2 == 0)
    curves = Curves.build(*tables, FAMILIES, E, angle)
    m = np.vstack([np.ones((1, FAMILIES)), bootstrap_multiplicity(FAMILIES, 6, seed), np.zeros((1, FAMILIES))])
    names = [n for n in curves.names() if n != "fp"]
    budgets, recalls = (0.0, 1.0, 3.3, 8.0, 40.0), (0.05, 0.3, 0.61, 0.99)
    ranked = {b: curves.at_budget(m, b) for b in budgets}
    matched = {r: curves.at_recall(m, r) for r in recalls}
    for d in range(len(m)):
        brute = Brute(tables, m[d], angle)
        for name in names:
            for b in budgets:
                np.testing.assert_allclose(ranked[b][name][d], brute.at_budget(b, name), atol=1e-12, err_msg=name)
            if name != "all":
                for r in recalls:
                    np.testing.assert_allclose(matched[r][name][d], brute.at_recall(r, name), atol=1e-9, err_msg=name)
        for r in recalls:
            np.testing.assert_allclose(matched[r]["fp"][d], brute.at_recall(r, "fp"), atol=1e-9)


def test_curves_agree_with_the_round4_ranking_and_thresholds() -> None:
    ev, refs, pairs, frames = world(1)
    curves = Curves.build(ev, refs, pairs, frames, FAMILIES, E)
    family = frames["family"].to_numpy()
    weak = (ev["status"] == 1) & refs["weak"].to_numpy()[ev["ref"].clip(lower=0)]
    per = [np.bincount(family, minlength=FAMILIES), *(np.bincount(family[refs["frame"][k]], minlength=FAMILIES)
                                                       for k in (refs["weak"], refs["weak"] | True))]
    old = Ranking.from_events(ev["logit"], ev["status"], weak, family[ev["frame"]], *per)
    m = bootstrap_multiplicity(FAMILIES, 9, 0)
    np.testing.assert_array_equal(curves.at_budget(m, 3.0)["weak"], old.froc(m, 3.0)["y"])
    np.testing.assert_array_equal(curves.ap(m), old.ap(m))
    cut = curves.thresholds([3])["3"]
    at = curves.at_threshold(np.ones((1, FAMILIES)), cut["threshold"])
    assert at["fp"][0] == pytest.approx(cut["fp_per_frame"]) and cut["fp_per_frame"] <= 3
    recall = curves.recall_cutoff(0.4)
    assert curves.at_threshold(np.ones((1, FAMILIES)), recall)["all"][0] >= 0.4
    above = curves.scores[curves.scores > recall]
    assert curves.at_threshold(np.ones((1, FAMILIES)), above[-1])["all"][0] < 0.4
    assert curves.recall_cutoff(0.999) == -np.inf
    counts = curves.family_counts(3.0)
    point = curves.at_budget(np.ones((1, FAMILIES)), 3.0)
    assert counts["weak"].sum() / counts["weak_total"].sum() == pytest.approx(point["weak"][0])
    assert counts["fp"].sum() / counts["frames"].sum() == pytest.approx(3.0)


def test_empty_rankings_are_unsupported_not_zero() -> None:
    ev, refs, pairs, frames = world(0)
    curves = Curves.build(ev.iloc[:0], refs, pairs, frames, FAMILIES, E)
    one = np.ones((1, FAMILIES))
    assert np.isnan(curves.at_budget(one, 5.0)["weak"][0]) and np.isnan(curves.at_recall(one, 0.2)["fp"][0])
    none = Curves.build(ev[ev["status"] != 1], refs.iloc[:0], pairs.iloc[:0], frames, FAMILIES, E)
    assert np.isnan(none.at_budget(one, 5.0)["weak"][0]) and none.at_budget(one, 5.0)["bright_fp"][0] > 0


def test_a_pair_counts_from_its_later_member_and_within_its_own_tolerance() -> None:
    frames = pd.DataFrame({"family": [0], "alpha_mrad": [1]})
    refs = pd.DataFrame({"frame": [0, 0], **{n: [True, True] for n in SITE_GROUPS}})
    pairs = pd.DataFrame({"frame": [0], "a": [0], "b": [1], "separation_px": [3.0]})

    def recovered(distance: float) -> list[float]:
        ev = pd.DataFrame({"frame": 0, "logit": [5.0, 4.0, 3.0, 2.0], "status": [1, 0, 1, 0], "ref": [0, -1, 1, -1],
                           "dist": [0.1, np.nan, distance, np.nan], "bright": False, "brightest": False,
                           "bright_C": False})
        c = Curves.build(ev, refs, pairs, frames, 1, E)
        return [c.at_threshold(np.ones((1, 1)), t)["pair_primary"][0] for t in (4.0, 3.0)]

    assert recovered(1.5) == [0.0, 1.0]            # exactly d / 2 still counts
    assert recovered(1.51) == [0.0, 0.0]


def test_effects_average_seeds_inside_each_draw() -> None:
    a = [np.array([0.5, 0.4, np.nan]), np.array([0.7, 0.6, 0.6])]
    b = [np.array([0.4, 0.5, 0.4]), np.array([0.5, 0.5, 0.5])]
    out = effect(a, b)
    assert out["delta"] == pytest.approx(0.15) and out["seeds"] == pytest.approx([0.1, 0.2])
    assert out["valid"] == 1 and out["draws"] == 2
    relative = effect([np.array([0.5, 0.5])] * 2, [np.array([1.0, 0.0])] * 2, relative=True)
    assert relative["delta"] == 0.5 and relative["valid"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# Audits
# ---------------------------------------------------------------------------------------------------------------------


def best_assignment(refs: np.ndarray, found: np.ndarray, radius: float) -> int:
    """Exhaustive largest one-to-one assignment."""
    near = [[j for j, c in enumerate(found) if math.dist(r, c) <= radius] for r in refs]

    def go(k: int, used: frozenset[int]) -> int:
        if k == len(refs):
            return 0
        return max([go(k + 1, used), *(1 + go(k + 1, used | {j}) for j in near[k] if j not in used)])
    return go(0, frozenset())


def test_assignment_bound_is_the_exact_maximum() -> None:
    rng = np.random.default_rng(0)
    for _ in range(60):
        refs, found = rng.uniform(0, 6, (rng.integers(0, 7), 2)), rng.uniform(0, 6, (rng.integers(0, 7), 2))
        assert A.assignment_bound(refs, found, 2.0) == best_assignment(refs, found, 2.0)


def test_sites_of_all_frames_share_one_array() -> None:
    """A copy of the table per frame ran the first production job out of memory."""
    frame = np.repeat(np.arange(300), 5)
    table = pd.DataFrame({"frame": frame, "row": np.arange(1500.0), "col": -np.arange(1500.0)})
    parts = A.sites_by_frame(table, 301)
    assert len({id(p.base) for p in parts}) == 1 and len(parts[300]) == 0
    assert np.array_equal(np.concatenate(parts), table[["row", "col"]].to_numpy())


def test_gate_passes_at_every_limit_and_fails_below() -> None:
    limits = {"eligible_bright_fp_per_frame": 1.0, "eligible_bright_fraction": 0.25, "families": 30,
              "mixed_frames": 100}
    assert A.gate_decision(S.r5["gate"], limits)["passed"]
    for name, below in (("eligible_bright_fp_per_frame", 0.999), ("eligible_bright_fraction", 0.2499),
                        ("families", 29), ("mixed_frames", 99)):
        out = A.gate_decision(S.r5["gate"], limits | {name: below})
        assert not out["passed"] and not out["conditions"][name]["passed"]


def test_waterfall_reasons_are_exclusive_and_ordered() -> None:
    n = len(A.WATERFALL) + 1
    fp = pd.DataFrame({"valid_I": True, "valid_C": True, "duplicate": False, "near_duplicate": False},
                      index=range(n))
    fp.loc[0, "valid_C"] = False
    fp.loc[1, "duplicate"] = True
    fp.loc[2, "near_duplicate"] = True
    far = np.full(n, 50.0)
    original = {"target": np.zeros(n), "accepted": far.copy(), "unresolved": far.copy()}
    protected = {"accepted": far.copy(), "unresolved": far.copy()}
    original["target"][3] = 0.01
    original["accepted"][4], protected["accepted"][[4, 5]] = 3.03, 3.03
    original["unresolved"][6], protected["unresolved"][[6, 7]] = 2.0, 2.0
    out = A.eligibility(S, fp, original, protected)
    assert out["reason"].tolist() == [*A.WATERFALL, "eligible"]
    assert out["near_accepted_two_map"].sum() == 2           # overlapping flags keep every reason
    assert A.eligibility(S, fp.iloc[-1:], {k: v[-1:] for k, v in original.items()} | {"accepted": np.array([3.04])},
                         {k: np.array([2.01 if k == "unresolved" else 3.04]) for k in protected}
                         )["reason"].tolist() == ["eligible"]


def test_a_narrower_width_deepens_the_valley_but_keeps_the_ideal_maxima() -> None:
    pair = np.array([[60.0, 60.0], [60.0, 62.0]])
    maps = {n: A.ideal_table(pair, 1.0, S.r5["detectors"][n], 1.0, 2**0.5) for n in ("B0", "A1", "A2")}
    for name, width in (("B0", 1.0), ("A1", 0.75), ("A2", 0.6)):
        table, heat = maps[name]
        assert sorted(zip(table["row"].tolist(), table["col"].tolist(), strict=True)) == [(60, 60), (60, 62)]
        assert heat[60, 61] == pytest.approx(math.exp(-4 / (8 * width**2)), abs=1e-6)


def test_controls_stay_valid_and_away_from_sites() -> None:
    rng = np.random.default_rng(0)
    points = rng.uniform(40, 216, (200, 2))
    out = A.jittered(points, 4.0, 4.0, 8.0, 3, points, 3.0)
    ok = np.isfinite(out[:, 0])
    distance = np.hypot(*(out[ok] - points[ok]).T)
    assert ok.mean() > 0.8 and (distance >= 4).all() and (distance <= 8).all()
    assert min(np.hypot(*(points - p).T).min() for p in out[ok]) >= 3.0


# ---------------------------------------------------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------------------------------------------------

BASE = {"ap": 0.50, "weak": 0.20, "pair": 0.30}


def test_width_rule_safeguards_ties_and_no_eligible_width() -> None:
    def choose(a1: dict[str, float], a2: dict[str, float]) -> Any:
        return D.width_rule(BASE, {"A1": BASE | a1, "A2": BASE | a2}, RULES)["selected"]

    assert choose({"pair": 0.35}, {"pair": 0.34}) == "A1"
    assert choose({"pair": 0.35, "ap": 0.489}, {"pair": 0.34, "ap": 0.49}) == "A2"          # exactly 0.010 passes
    assert choose({"pair": 0.35, "weak": 0.1899}, {"pair": 0.34, "weak": 0.1899}) is None
    assert choose({"pair": 0.342, "weak": 0.21}, {"pair": 0.344}) == "A1"                   # tie: weak recall
    assert choose({"pair": 0.342, "ap": 0.51}, {"pair": 0.344}) == "A1"                     # tie: then count AP
    assert choose({"pair": 0.344}, {"pair": 0.342}) == "A2"                                 # tie: then A2
    assert choose({"pair": 0.3421}, {"pair": 0.3400}) == "A1"
    assert choose({"pair": math.nan}, {"pair": 0.1}) == "A2"
    assert choose({"pair": math.nan}, {"ap": math.nan}) is None


def values(**kwargs: list[float]) -> dict[str, list[float]]:
    return {"ap": [0.5, 0.5], "weak": [0.2, 0.2], "pair": [0.3, 0.3], "strong": [0.8, 0.8], "bright_rate": [2.0, 2.0],
            "bright_recall": [0.7, 0.7]} | kwargs


def test_component_qualification() -> None:
    base = values()
    good = D.qualifies("width", values(pair=[0.31, 0.33]), {"B0": base}, RULES)
    assert good["passed"]
    assert not D.qualifies("width", values(pair=[0.299, 0.36]), {"B0": base}, RULES)["passed"]        # one seed worse
    assert not D.qualifies("width", values(pair=[0.32, 0.33], ap=[0.5, 0.4899]), {"B0": base}, RULES)["passed"]
    context = {"R0": base, "R1": values(weak=[0.205, 0.205])}
    assert D.qualifies("context", values(weak=[0.22, 0.22]), context, RULES)["passed"]
    assert not D.qualifies("context", values(weak=[0.2125, 0.2125]), context, RULES)["passed"]
    assert not D.qualifies("context", values(weak=[0.23, 0.23], strong=[0.78, 0.8]), context, RULES)["passed"]
    control = values(bright_rate=[1.7, 1.7])
    assert D.qualifies("penalty", values(bright_rate=[1.6, 1.6]), {"B0": base, "Bperm": control}, RULES)["passed"]
    assert not D.qualifies("penalty", values(bright_rate=[1.6, 1.6]), {"B0": base, "Bperm": values(
        bright_rate=[1.6, 1.5])}, RULES)["passed"]
    # A zero baseline or an unreachable target never wins.
    for bad in (0.0, math.nan):
        assert not D.qualifies("penalty", values(bright_rate=[0.0, 0.0]), {"B0": values(bright_rate=[bad, 2.0]),
                                                                          "Bperm": control}, RULES)["passed"]


def test_at_most_one_combination() -> None:
    assert D.combination_rule(True, "A2", True)["systems"] == ["A2.R1", "A2.R3"]
    assert D.combination_rule(True, None, True)["systems"] == ["B1.R1", "B1.R3"]
    assert D.combination_rule(False, "A1", True)["systems"] == ["A1+B1"]
    for case in ((True, None, False), (False, "A1", False), (False, None, True), (False, None, False)):
        out = D.combination_rule(*case)
        assert out["kind"] is None and not out["systems"] and "not qualified" in out["reason"]


def interval(delta: float, low: float, high: float, seeds: tuple[float, float] | None = None, valid: int = 2000
             ) -> dict[str, Any]:
    return {"delta": delta, "low": low, "high": high, "seeds": list(seeds or (delta, delta)), "valid": valid,
            "draws": 2000}


def test_verdicts() -> None:
    safe = {"ap": interval(0.0, -0.01, 0.01)}

    def verdict(effect_: dict[str, Any], guards: dict[str, Any] = safe, margin: float = 0.02) -> str:
        return D.support(effect_, margin, guards, RULES, 0.99)["verdict"]

    assert verdict(interval(0.02, 0.001, 0.04)) == "supported"
    assert verdict(interval(0.0199, 0.001, 0.04)) == "inconclusive"
    assert verdict(interval(0.03, 0.0, 0.06)) == "inconclusive"
    assert verdict(interval(0.03, 0.01, 0.06, (0.07, -0.01))) == "sign conflict between seeds"
    assert verdict(interval(0.01, 0.001, 0.019)) == "useful gain excluded"
    assert verdict(interval(0.03, 0.01, 0.06), {"ap": interval(0, -0.0101, 0.1)}) == "gain without its safeguards"
    assert verdict(interval(0.03, 0.01, 0.06), {"ap": interval(math.nan, math.nan, math.nan)}
                   ) == "gain without its safeguards"
    assert verdict(interval(0.03, 0.01, 0.06, valid=1979)) == "unsupported endpoint"
    assert verdict(interval(math.nan, 0.01, 0.06)) == "unsupported endpoint"
    assert verdict(interval(0.03, 0.01, 0.06), {}, 0.0) == "supported"
    assert verdict(interval(-0.03, -0.05, -0.01), {}, 0.0) == "no gain"
