"""Matching, unresolved sites, prefixes, budgets, close pairs, AP, bootstrap, selection and verdict (synthetic)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.a8.scoring import FP, IGNORED, TP
from bragg_spotiflow.round3 import evaluation as E
from bragg_spotiflow.round3 import scoring as SC


def frames_of(n: int, families: int = 3) -> pd.DataFrame:
    """Minimal frame table."""
    return pd.DataFrame({"frame_id": [f"f{i:03d}" for i in range(n)], "frame": np.arange(n), "family":
                         np.arange(n) % families, "alpha_mrad": [(1, 2, 4)[i % 3] for i in range(n)],
                         "thickness_A": 20 * (1 + np.arange(n) % 4), "system": "cubic", "n_elements": 2})


def world(seed: int = 0, n: int = 12, families: int = 3) -> dict[str, Any]:
    """Random peaks, unresolved sites and candidates near and far from them; frame 5 has no peaks."""
    rng = np.random.default_rng(seed)
    frames = frames_of(n, families)
    refs, sites, cand = [], [], []
    for f in range(n):
        k = 0 if f == 5 else 30
        rc = rng.uniform(20, 236, (k, 2))
        rc[k // 2:] = rc[: k - k // 2] + rng.uniform(-3, 3, (k - k // 2, 2))          # many close pairs
        un = rng.uniform(20, 236, (12, 2))
        near = np.vstack([rc + rng.normal(0, 0.9, rc.shape), un + rng.normal(0, 0.9, un.shape),
                          rng.uniform(20, 236, (15, 2))])
        refs.append(pd.DataFrame({"frame": f, "ordinal": range(k), "row": rc[:, 0], "col": rc[:, 1], "z": 9.0,
                                  "I_G": np.sort(rng.lognormal(size=k))[::-1]}))
        sites.append(pd.DataFrame({"frame": f, "row": un[:, 0], "col": un[:, 1], "reason": rng.integers(1, 3, 12)}))
        cand.append(pd.DataFrame({"frame": f, "site": range(len(near)), "row": near[:, 0], "col": near[:, 1],
                                  "anchor_row": near[:, 0].round(), "anchor_col": near[:, 1].round(),
                                  "score": np.round(rng.normal(size=len(near)), 1)}))             # many ties
    ids = pd.CategoricalDtype(frames["frame_id"])
    refs = pd.concat(refs, ignore_index=True).astype({"frame": np.int32})
    refs.insert(0, "frame_id", pd.Categorical.from_codes(refs["frame"], dtype=ids))
    table = SC.reference_attributes(refs, frames, 0.75, 0.10)
    un = pd.concat(sites, ignore_index=True)
    ranked = SC.ranked(pd.concat(cand, ignore_index=True), "score")
    ev = SC.match_split(ranked, table, un, n, 2.0, 2.0)
    pairs = SC.close_pairs(table, n, 5.0, [0, 2, 2.5, 3, 4, 5])
    return {"frames": frames, "refs": table, "unresolved": un, "cand": ranked, "ev": ev, "pairs": pairs,
            "families": families, "n": n}


@pytest.fixture(scope="module")
def w() -> dict[str, Any]:
    return world()


def one_frame(pred: list[list[float]], peaks: list[list[float]], unresolved: list[list[float]], match: float = 2.0
              ) -> pd.DataFrame:
    """Outcome of one frame whose predictions are listed in rank order."""
    p = np.asarray(pred, float).reshape(-1, 2)
    cand = pd.DataFrame({"frame": 0, "rank": range(len(p)), "site": range(len(p)),
                         "logit": -np.arange(len(p), dtype=float), "row": p[:, 0], "col": p[:, 1]})
    a, b = (np.asarray(x, float).reshape(-1, 2) for x in (peaks, unresolved))
    refs, un = (pd.DataFrame({"frame": 0, "row": x[:, 0], "col": x[:, 1]}) for x in (a, b))
    return SC.match_split(cand, refs, un, 1, match, 2.0)


def test_peaks_are_matched_before_unresolved_sites_and_each_site_absorbs_one() -> None:
    # Rank 0 sits on an unresolved site but reaches the peak; the next two compete for the free site.
    ev = one_frame([[50, 51.5], [50, 51.4], [50, 51.6], [80, 80]], [[50, 50]], [[50, 52]])
    assert ev["status"].tolist() == [TP, IGNORED, FP, FP]
    assert ev["duplicate"].tolist() == [False, False, True, False]
    assert ev["ref"].tolist() == [0, -1, -1, -1] and ev["unresolved"].tolist() == [-1, 0, -1, -1]
    # Radii are inclusive; the 1 px repetition leaves the ignore radius at 2 px.
    assert one_frame([[50, 52]], [[50, 50]], []).loc[0, "status"] == TP
    assert one_frame([[50, 52]], [[50, 50]], [], 1.0).loc[0, "status"] == FP
    assert one_frame([[50, 52]], [], [[50, 50]], 1.0).loc[0, "status"] == IGNORED


def test_empty_sides_are_valid() -> None:
    assert one_frame([], [[50, 50]], [[60, 60]]).empty
    assert one_frame([[50, 50]], [], []).loc[0, "status"] == FP


def test_equal_scores_are_ordered_by_anchor() -> None:
    t = pd.DataFrame({"frame": [0, 0, 0], "anchor_row": [9, 3, 3], "anchor_col": [1, 8, 2], "score": [1.0, 1.0, 1.0]})
    assert SC.ranked(t, "score")[["anchor_row", "anchor_col"]].to_numpy().tolist() == [[3, 2], [3, 8], [9, 1]]
    with pytest.raises(ValueError, match="non-finite"):
        SC.ranked(t.assign(score=np.nan), "score")


@pytest.mark.parametrize("cutoff", [-0.5, 0.0, 0.7, 1.5])
def test_every_prefix_has_its_own_outcome(w: dict[str, Any], cutoff: float) -> None:
    short = w["cand"][w["cand"]["logit"] >= cutoff].reset_index(drop=True)
    again = SC.match_split(short, w["refs"], w["unresolved"], w["n"], 2.0, 2.0)
    prefix = w["ev"][w["ev"]["logit"] >= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(again.drop(columns="duplicate"), prefix.drop(columns="duplicate"))


def test_cutoff_table_equals_counting_at_every_threshold(w: dict[str, Any]) -> None:
    family = w["frames"]["family"].to_numpy()
    table = SC.cutoff_table(w["ev"], w["refs"], family, w["families"])
    weak = w["refs"]["weak"].to_numpy()
    for row in table.iloc[1:].itertuples():
        keep = w["ev"][w["ev"]["logit"] >= row.threshold]
        tp = keep[keep["status"] == TP]
        assert (row.tp, row.fp) == (len(tp), (keep["status"] == FP).sum())
        assert row.fp_per_frame == pytest.approx(row.fp / w["n"])             # the empty frame counts
        assert row.weak_recall == pytest.approx(weak[tp["ref"]].sum() / weak.sum())
    assert table.iloc[0][["tp", "fp"]].tolist() == [0, 0]


@pytest.mark.parametrize("cap", [0.0, 1.0, 3.0, 8.0, 1e9])
def test_budget_takes_weak_recall_then_fewer_fp_then_higher_cutoff(w: dict[str, Any], cap: float) -> None:
    table = SC.cutoff_table(w["ev"], w["refs"], w["frames"]["family"].to_numpy(), w["families"])
    allowed = table[table["fp_per_frame"] <= cap]
    best = sorted(allowed.itertuples(), key=lambda r: (-r.weak_recall, r.fp, -r.threshold))[0]
    got = SC.budget_cutoff(table, cap)
    assert got["threshold"] == best.threshold and got["fp_per_frame"] <= cap


def test_ap_equals_the_sum_over_prefixes(w: dict[str, Any]) -> None:
    table = SC.cutoff_table(w["ev"], w["refs"], w["frames"]["family"].to_numpy(), w["families"])
    ap = float((np.diff(table["tp"]) * table["precision"].to_numpy()[1:]).sum() / len(w["refs"]))
    assert SC.summarize(w["ev"], w["refs"], w["frames"], [5])["ap"] == pytest.approx(ap, abs=1e-12)


def test_frame_table_adds_up_and_reports_reasons(w: dict[str, Any]) -> None:
    t = SC.frame_table(w["ev"], w["refs"], w["unresolved"], w["frames"], 0.2, w["pairs"], 2.0)
    keep = w["ev"][w["ev"]["logit"] >= 0.2]
    assert len(t) == w["n"] and t.loc[5, "n_ref"] == 0
    assert (t["tp"] + t["fp"] + t["ignored"] == t["detections"]).all() and t["detections"].sum() == len(keep)
    assert (t["ignored_score_3_to_5"] + t["ignored_shoulder"] == t["ignored"]).all()
    assert t["pair_n"].sum() == len(w["pairs"]) and (t["pair_both"] <= t["pair_n"]).all()


def test_close_pairs_and_the_half_distance_rule() -> None:
    refs = pd.DataFrame({"frame": 0, "row": [10.0, 10.0, 10.0, 40.0, 40.0], "col": [10.0, 12.0, 17.0, 40.0, 41.9]})
    pairs = SC.close_pairs(refs, 1, 5.0, [0, 2, 2.5, 3, 4, 5])
    assert pairs[["a", "b", "bin"]].to_numpy().tolist() == [[0, 1, 1], [1, 2, 4], [3, 4, 0]]
    # Separation 2: each member needs its own match within 1 px, although the match radius is 2 px.
    distance = np.array([1.0, 0.4, 1.9, 0.96, 0.2])
    out = SC.pair_outcomes(pairs, distance, 2.0)
    assert out["both_matched"].all() and out["both"].tolist() == [True, True, False]
    assert not SC.pair_outcomes(pairs, np.where(np.arange(5) == 0, np.nan, distance), 2.0)["both"].iloc[0]


def test_binned_bootstrap_equals_the_exact_metrics() -> None:
    w = world(3, n=24, families=8)
    family, eligible = w["frames"]["family"].to_numpy(), MT.family_eligible(w["refs"], 8).astype(float)
    counted, m = SC.counted(w["ev"], family), E.multiplicities(8, 40, 0)
    rc, totals = MT.ranked_inputs(counted, w["refs"], 8)
    exact, binned = rc.evaluate(m, totals), E.ranked_draws(counted, w["refs"], 8, m)
    for k in ("ap", "irap"):                                  # fewer score levels than bins: no approximation left
        assert np.allclose(binned[k], exact[k], atol=1e-12)
        coarse = E.ranked_draws(counted, w["refs"], 8, m, bins=60)[k]
        assert np.abs(coarse - exact[k]).max() < 0.02
    assert m[0].tolist() == [1.0] * 8 and (m[1:].sum(axis=1) == 8).all()
    # A resample with a family twice equals the tables with that family's frames twice.
    t = SC.frame_table(w["ev"], w["refs"], w["unresolved"], w["frames"], 0.2, w["pairs"], 2.0)
    twice = pd.concat([t, t[t["family"] == 2]])
    two = np.ones((1, 8))
    two[0, 2] = 2
    a, b = E.operating_draws(t, 8, two, eligible), E.operating_draws(twice, 8, np.ones((1, 8)), eligible)
    assert all(np.allclose(a[k], b[k], equal_nan=True) for k in ("weak_recall", "fp_per_frame", "pair_recall"))


def test_multiplicities_can_leave_families_out() -> None:
    m = E.multiplicities(6, 50, 1, np.array([0, 2, 3, 5]))
    assert (m[:, [1, 4]] == 0).all() and (m.sum(axis=1) == 4).all()


def test_paired_differences_share_draws_and_seeds() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=101)
    one = E.paired([{"x": base}], [{"x": base}], "x")
    assert (one["difference"], one["low"], one["high"]) == (0, 0, 0)
    two = E.paired([{"x": base + 1}, {"x": base + 3}], [{"x": base}], "x")
    assert two["difference"] == pytest.approx(2) and two["low"] == pytest.approx(2) and two["high"] == pytest.approx(2)
    assert (two["difference_seed0"], two["difference_seed1"]) == (pytest.approx(1), pytest.approx(3))


def test_choice_keeps_the_ap_margin_and_the_tie_order() -> None:
    t = pd.DataFrame({"name": list("abcde"), "ap": [0.700, 0.695, 0.689, 0.695, 0.695],
                      "weak_recall": [0.30, 0.40, 0.99, 0.40, 0.40], "irap": [0.5, 0.6, 0.9, 0.6, 0.7]})
    assert E.choose(t, 0.01)["name"].tolist() == ["e", "b", "d", "a", "c"]    # c lies outside the margin


def verdict_of(**change: Any) -> dict[str, Any]:
    rows = {"weak_recall": {"difference": 0.05, "low": 0.01}, "ap": {"difference": -0.005},
            "fp_per_frame": {"high": 1.0}}
    fp_a, fp_b = change.pop("fp_a", [48.0, 52.0]), change.pop("fp_b", 50.0)
    for k, v in change.items():
        name, field = k.split("__")
        rows[name] = rows[name] | {field: v}
    return E.verdict(rows, {"weak_recall_points": 3.0, "ap_loss": 0.01, "fp_relative": 0.10}, fp_a, fp_b)


def test_win_needs_every_criterion() -> None:
    assert verdict_of()["win"]
    for change, failed in (({"weak_recall__difference": 0.029}, "weak_recall_gain"),
                           ({"weak_recall__low": 0.0}, "interval_above_zero"),
                           ({"ap__difference": -0.011}, "ap_not_lower"),
                           ({"fp_a": [56.0, 55.0]}, "fp_rates_comparable"),
                           ({"fp_b": 0.0}, "fp_rates_comparable")):
        v = verdict_of(**change)
        assert not v["win"] and [k for k, ok in v["checks"].items() if not ok] == [failed]
        assert "equivalence" in v["note"]
    assert verdict_of(fp_a=[0.0, 0.0], fp_b=0.0)["win"]                    # both zero is comparable
    better = verdict_of(fp_a=[30.0, 30.0], fp_per_frame__high=-5.0)
    assert not better["win"] and better["better_recall_and_fewer_fp"]      # reported separately
