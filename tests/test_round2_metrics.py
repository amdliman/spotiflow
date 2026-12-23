"""Round 2 scores: FCU-Net-style accuracy, S_int, operating policies, frame tables, paired intervals and the filter."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.matching import ranked_match, set_agreement
from bragg_spotiflow.round2 import scoring as SC
from bragg_spotiflow.round2 import verifier as VF
from bragg_spotiflow.round2.agreement import best_assignment, strength_agreement
from bragg_spotiflow.round2.munshi import distance_order_match, munshi_frame, munshi_from_sums

OPTIONS = {"scale": 0.5, "power": 0.25, "scale_px": 2.0, "munshi_px": 2.5, "munshi_2px": 2.0}
FAR = np.array([[50.0, 50.0], [90.0, 90.0], [130.0, 130.0], [170.0, 170.0]])


def scored_split(seed: int, families: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frames, reference table and matched events of random detections with coarse scores (many exact ties)."""
    rng = np.random.default_rng(seed)
    frames, refs, cand = [], [], []
    for f in range(9):
        fid = f"u{f}|0"
        frames.append({"frame": f, "frame_id": fid, "family_id": f"F{f % families}", "family": f % families,
                       "alpha_mrad": (1, 2, 4)[f % 3], "thickness_A": 20 * (f + 1)})
        n = 0 if f == 4 else int(rng.integers(3, 25))          # one frame without references
        rc = rng.uniform(5, 250, (n, 2))
        refs.append(pd.DataFrame({"frame_id": fid, "ordinal": np.arange(n), "row": rc[:, 0], "col": rc[:, 1], "z": 9.0,
                                  "I_G": 10 ** rng.uniform(-2, 1, n)}))
        near = rc[rng.random(n) < 0.7]
        p = np.concatenate([near + rng.normal(0, 0.9, near.shape), rng.uniform(5, 250, (rng.integers(0, 12), 2))])
        if f == 7:
            p = p[:0]                                          # one frame without predictions
        score = rng.integers(-6, 6, len(p)) / 2.0
        order = np.argsort(-score, kind="stable")
        cand.append(pd.DataFrame({"frame": f, "rank": np.arange(len(p)), "logit": score[order],
                                  "refined_row": p[order, 0], "refined_col": p[order, 1],
                                  "u_hat": rng.uniform(0, 2, len(p))}))
    frames, cand = pd.DataFrame(frames), pd.concat(cand, ignore_index=True)
    table = MT.reference_table(pd.concat(refs, ignore_index=True), frames, 0.75, 0.10, {1: 2.5, 2: 5.1, 4: 10.2})
    cand["family"] = cand["frame"] % families
    return frames, table, SC.match_events(cand, table, 2.0)


# ---------------------------------------------------------------------------------------------------------------------
# FCU-Net-style accuracy (Munshi et al. 2022, adapted)
# ---------------------------------------------------------------------------------------------------------------------


def test_munshi_worked_example() -> None:
    # Two pairs carry 160 of 200 predicted units; one missed reference carries 50 of 250.
    m = munshi_frame(np.r_[FAR[:2], FAR[3:]], [100.0, 60.0, 40.0], FAR[:3], [120.0, 80.0, 50.0], 2.5)
    assert (m["P"], m["G"], m["T"], m["F"], m["M"]) == (200.0, 250.0, 160.0, 40.0, 50.0)
    assert (m["tp_int"], m["fp_int"], m["fn_int"]) == pytest.approx((0.8, 0.2, 0.2))
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert munshi_from_sums(P=200, G=250, T=160, F=40, M=50)["accuracy"] == pytest.approx(2 / 3)


def test_munshi_edge_cases() -> None:
    none = np.empty((0, 2))
    assert munshi_frame(FAR, np.ones(4), FAR, np.ones(4), 2.5)["accuracy"] == 1.0
    extra = munshi_frame(FAR[:1], [3.0], FAR[1:2], [5.0], 2.5)                  # nothing matches
    assert (extra["tp_int"], extra["fp_int"], extra["fn_int"], extra["accuracy"]) == (0.0, 1.0, 1.0, 0.0)
    missed = munshi_frame(none, [], FAR, np.ones(4), 2.5)                       # no prediction at all
    assert np.isnan(missed["accuracy"]) and missed["cause"] == "no_predicted_strength" and missed["fn_int"] == 1.0
    assert missed["accuracy_missing_zero"] == 0.0
    silent = munshi_frame(FAR, np.zeros(4), FAR, np.ones(4), 2.5)               # predictions without strength
    assert np.isnan(silent["accuracy"]) and np.isnan(silent["accuracy_missing_zero"]) and silent["fn_int"] == 0.0
    no_ref = munshi_frame(FAR, np.ones(4), none, [], 2.5)
    assert no_ref["cause"] == "no_reference_strength" and no_ref["fp_int"] == 1.0 and np.isnan(no_ref["accuracy"])
    empty = munshi_frame(none, [], none, [], 2.5)
    assert empty["cause"] == "no_strength_on_either_side" and np.isnan(empty["accuracy"])
    with pytest.raises(ValueError, match="nonnegative"):
        munshi_frame(FAR, -np.ones(4), FAR, np.ones(4), 2.5)


def test_paper_radius_accepts_pair_that_project_radius_rejects() -> None:
    ref, pred = np.array([[100.0, 100.0]]), np.array([[100.0, 102.25]])         # 2.25 px = 0.045 1/Å
    assert len(distance_order_match(pred, ref, 2.5)[0]) == 1
    assert len(distance_order_match(pred, ref, 2.0)[0]) == 0
    assert (np.asarray(ranked_match(pred, ref, 2.0)[0]) < 0).all()
    # The boundary is inclusive and the paper's 0.05 1/Å converts to exactly 2.5 px.
    assert len(distance_order_match(np.array([[100.0, 102.5]]), ref, 2.5)[0]) == 1
    assert len(distance_order_match(np.array([[100.0, 102.5001]]), ref, 2.5)[0]) == 0


def test_distance_order_is_deterministic_and_one_to_one() -> None:
    ref = np.array([[10.0, 10.0], [10.0, 12.0]])
    i, j, d = distance_order_match(np.array([[10.0, 11.0], [10.0, 11.0]]), ref, 2.5)     # duplicates, equal distances
    assert i.tolist() == [0, 1] and j.tolist() == [0, 1] and d.tolist() == [1.0, 1.0]
    # The closest pair goes first, whatever the prediction order.
    i, j, _ = distance_order_match(np.array([[10.0, 8.5], [10.0, 9.9]]), ref[:1], 2.5)
    assert (i.tolist(), j.tolist()) == ([1], [0])


def test_munshi_equals_local_precedent(ref_v3) -> None:
    rng = np.random.default_rng(3)
    for _ in range(60):
        n, k = rng.integers(0, 30, 2)
        pred, ref = rng.integers(0, 40, (n, 2)) / 2.0, rng.integers(0, 40, (k, 2)) / 2.0
        p, g = rng.uniform(0, 5, n), rng.uniform(0, 5, k)
        i, j, _ = distance_order_match(pred, ref, 2.5)
        a, b, _ = ref_v3.distance_ordered_matches(pred, ref, 2.5)
        assert dict(zip(i.tolist(), j.tolist(), strict=True)) == dict(zip(a.tolist(), b.tolist(), strict=True))
        hit_p, hit_g = np.isin(np.arange(n), a), np.isin(np.arange(k), b)
        theirs = ref_v3.intensity_accuracy(p, hit_p, g, hit_g)["a_int"]
        assert munshi_frame(pred, p, ref, g, 2.5)["accuracy"] == pytest.approx(theirs, nan_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# Strength-aware agreement
# ---------------------------------------------------------------------------------------------------------------------


def test_strength_agreement_known_values() -> None:
    a = strength_agreement(FAR[:2], np.ones(2), FAR[:3], np.ones(3), 2.0)
    assert a["S_int"] == pytest.approx(0.8) and a["extra_cost"] == pytest.approx(0.5) and a["pairs"] == 2
    shifted = strength_agreement(FAR[:1], [1.0], FAR[:1] + np.array([0.0, 1.0]), [1.0], 2.0)
    assert shifted["S_int"] == pytest.approx(0.5)
    assert strength_agreement(FAR, np.arange(1, 5), FAR, np.arange(1, 5), 2.0)["S_int"] == pytest.approx(1.0)
    missing = strength_agreement(FAR[:2], [1.0, 1.0], FAR[:1], [1.0], 2.0)
    assert missing["missing_cost"] == pytest.approx(0.5) and missing["S_int"] == pytest.approx(1 - 0.5 / 1.5)
    duplicate = strength_agreement(FAR[:1], [1.0], np.r_[FAR[:1], FAR[:1]], [1.0, 1.0], 2.0)
    assert duplicate["pairs"] == 1 and duplicate["S_int"] == pytest.approx(1 - 0.5 / 1.5)
    edge = strength_agreement(FAR[:1], [1.0], FAR[:1] + np.array([0.0, 2.0]), [1.0], 2.0)      # r = 1 earns nothing
    assert edge["pairs"] == 0 and edge["S_int"] == pytest.approx(0.0)


def test_strength_agreement_without_mass() -> None:
    none = np.empty((0, 2))
    assert np.isnan(strength_agreement(none, [], none, [], 2.0)["S_int"])
    assert np.isnan(strength_agreement(FAR[:1], [0.0], FAR[:1], [0.0], 2.0)["S_int"])
    assert strength_agreement(FAR, np.ones(4), none, [], 2.0)["S_int"] == 0.0
    assert strength_agreement(none, [], FAR, np.ones(4), 2.0)["S_int"] == 0.0
    assert strength_agreement(FAR, np.ones(4), FAR, np.zeros(4), 2.0)["S_int"] == 0.0


def test_unit_strengths_reproduce_count_agreement() -> None:
    rng = np.random.default_rng(5)
    for _ in range(80):
        n, k = rng.integers(1, 20, 2)
        ref, pred = rng.integers(0, 24, (n, 2)) / 2.0, rng.integers(0, 24, (k, 2)) / 2.0      # many exact 2 px pairs
        a = strength_agreement(ref, np.ones(n), pred, np.ones(k), 2.0)
        assert a["S_int"] == pytest.approx(set_agreement(ref, pred, 2.0)[0], abs=1e-12)
        assert a["cost"] == pytest.approx(a["pair_cost"] + a["extra_cost"] + a["missing_cost"])


def test_strength_agreement_equals_brute_force() -> None:
    rng = np.random.default_rng(6)
    for _ in range(60):
        n, k = rng.integers(1, 5, 2)
        ref, pred = rng.uniform(0, 4, (n, 2)), rng.uniform(0, 4, (k, 2))
        g, p = rng.uniform(0, 2, n), rng.uniform(0, 2, k)
        r = np.hypot(*(ref[:, None] - pred[None]).transpose(2, 0, 1)) / 2.0
        best = np.inf
        # Every partial one-to-one assignment: each reference takes one free prediction or none (-1).
        for choice in itertools.product(range(-1, k), repeat=n):
            used = [c for c in choice if c >= 0]
            if len(set(used)) < len(used) or any(c >= 0 and r[i, c] >= 1 for i, c in enumerate(choice)):
                continue
            pairs = [(i, c) for i, c in enumerate(choice) if c >= 0]
            cost = sum(abs(p[c] - g[i]) * (1 - r[i, c]) + g[i] * r[i, c] for i, c in pairs)
            cost += 0.5 * sum(g[i] for i, c in enumerate(choice) if c < 0) + 0.5 * (p.sum() - p[used].sum())
            best = min(best, cost)
        c0 = 0.5 * (p.sum() + g.sum())
        assert strength_agreement(ref, g, pred, p, 2.0)["S_int"] == pytest.approx(1 - best / c0)
    assert best_assignment(np.array([0, 0]), np.array([0, 1]), np.array([-0.1, 0.0]), 1, 2).size == 0


def test_faint_false_alarms_hide_from_strength_scores() -> None:
    # Four exact spots plus 40 extras of 1e-4 the strength: counts notice, strength-weighted scores hardly do.
    extra = np.column_stack([np.linspace(5, 45, 40), np.full(40, 240.0)])
    pred, linear = np.r_[FAR, extra], np.r_[np.ones(4), np.full(40, 1e-4)]
    assert set_agreement(FAR, pred, 2.0)[0] == pytest.approx(8 / 48)
    assert munshi_frame(pred, linear, FAR, np.ones(4), 2.5)["accuracy"] > 0.99
    assert strength_agreement(FAR, np.ones(4), pred, linear**0.25, 2.0)["S_int"] > 3 * (8 / 48)


# ---------------------------------------------------------------------------------------------------------------------
# Operating policies, frame tables, paired intervals
# ---------------------------------------------------------------------------------------------------------------------


def test_weak_policy_and_its_ties() -> None:
    t = pd.DataFrame({"threshold": [np.inf, 3.0, 2.0, 1.0, 0.0], "fp": [0, 10, 10, 40, 400],
                      "fp_per_frame": [0.0, 1.0, 1.0, 4.0, 40.0], "weak_recall": [0.0, 0.2, 0.2, 0.2, 0.9]})
    assert SC.weak_cap_cutoff(t, 5.0)["threshold"] == 3.0          # same recall: fewer FP, then the higher cutoff
    assert SC.weak_cap_cutoff(t, 40.0)["threshold"] == 0.0         # the cap is inclusive
    assert SC.weak_cap_cutoff(t, 0.5)["threshold"] == np.inf       # only the empty prediction fits
    with pytest.raises(ValueError, match="weak"):
        SC.weak_cap_cutoff(t.assign(weak_recall=np.nan), 5.0)


@pytest.mark.parametrize("seed", range(4))
def test_cutoffs_and_frame_totals_equal_v2(seed: int) -> None:
    frames, refs, ev = scored_split(seed)
    cuts = SC.operating_cutoffs(ev, refs, len(frames), 4, cap=2.0)
    v2 = MT.select_thresholds(MT.threshold_table(ev, refs, len(frames), 4), 2.0)
    assert (cuts["f1"]["cutoff"], cuts["strength_cap"]["cutoff"]) == (v2["f1_threshold"], v2["cap_threshold"])
    # Brute force over all distinct cutoffs, for the new policy.
    best = max(((refs["weak"].to_numpy()[ev["ref"][(ev["logit"] >= t) & ev["tp"]]].sum(), -fp, t)
                for t in [np.inf, *ev["logit"].unique()]
                if (fp := int(((ev["logit"] >= t) & ~ev["tp"]).sum())) <= 2.0 * len(frames)))
    assert cuts["weak_cap"]["cutoff"] == best[2]

    table = SC.frame_scores(ev, refs, frames, {k: c["cutoff"] for k, c in cuts.items()}, OPTIONS)
    assert len(table) == 3 * len(frames)                           # empty frames keep their row
    eligible = MT.family_eligible(refs, 4)
    draws = np.vstack([np.ones(4), MT.bootstrap_multiplicity(4, 20, 1)])
    for policy, c in cuts.items():
        sub = table[table["policy"] == policy]
        ours = SC.metrics_for_multiplicity(sub, 4, draws, eligible)
        v2_sums = MT.frame_family_sums(ev, refs, frames, c["cutoff"])
        theirs = MT.operating_metrics(v2_sums, draws)
        for k in ("tp", "fp", "fn", "precision", "recall", "f1", "weak_recall", "strong_recall", "strength_recall",
                  "fp_per_frame", "mae_px", "rmse_px"):
            np.testing.assert_allclose(ours[k], theirs[k], atol=1e-12, err_msg=f"{policy} {k}")
        assert ((sub["tp"] + sub["fn"]) == sub["n_ref"]).all()
        np.testing.assert_allclose(sub["munshi_T"] + sub["munshi_F"], sub["munshi_P"], atol=1e-12)


def test_paired_intervals_use_the_same_family_draws() -> None:
    frames, refs, ev = scored_split(1)
    table = SC.frame_scores(ev, refs, frames, {"f1": 0.0}, OPTIONS)
    draws = np.vstack([np.ones(4), MT.bootstrap_multiplicity(4, 200, 7)])
    a = SC.metrics_for_multiplicity(table, 4, draws)
    # The same model twice differs by exactly zero in every draw; one extra FP per frame by exactly one.
    r = SC.paired_effects({"0": a}, {"0": a}, ["recall", "fp_per_frame"])
    assert all(x["point"] == x["low"] == x["high"] == 0 for x in r)
    b = SC.metrics_for_multiplicity(table.assign(fp=table["fp"] + 1), 4, draws)
    r = SC.paired_effects({"0": b}, {"0": a}, ["fp_per_frame"])[0]
    assert (r["point"], r["low"], r["high"]) == pytest.approx((1, 1, 1))
    # A family drawn twice counts exactly twice.
    double = SC.metrics_for_multiplicity(table, 4, np.array([[2.0, 0, 0, 0]]))
    one = SC.metrics_for_multiplicity(table[table["family"] == 0], 4, np.ones((1, 4)))
    assert double["recall"] == pytest.approx(one["recall"]) and double["tp"] == pytest.approx(2 * one["tp"])


# ---------------------------------------------------------------------------------------------------------------------
# Learned filter
# ---------------------------------------------------------------------------------------------------------------------


def test_filter_learns_from_its_own_half_only() -> None:
    frames, _, ev = scored_split(2, families=9)
    part = VF.family_half(frames, "salt", 0.5)
    assert set(part) == {"fit", "cutoff"} and (part == VF.family_half(frames, "salt", 0.5)).all()
    assert (VF.family_half(frames[::-1], "salt", 0.5)[::-1] == part).all()       # a property of the family alone
    model = VF.fit_verifier(ev, part, 1.0)
    other = part[ev["frame"].to_numpy()] == "cutoff"
    changed = ev.copy()
    changed.loc[other, "tp"] = ~changed.loc[other, "tp"]                         # corrupt the cutoff half entirely
    changed.loc[other, ["logit", "u_hat"]] = 99.0
    assert VF.fit_verifier(changed, part, 1.0) == model
    with pytest.raises(ValueError, match="both"):
        VF.fit_verifier(ev.assign(tp=True), part, 1.0)


def test_filter_reranks_the_same_candidates() -> None:
    _, refs, ev = scored_split(3)
    cand = ev.drop(columns=["ref", "dist", "tp"])
    model = {"features": ["logit", "u_hat"], "mean": [0, 0], "std": [1, 1], "coef": [2.0, 0.0], "intercept": 1.0}
    same = SC.match_events(cand.assign(verifier=VF.verifier_score(model, cand)), refs, 2.0, "verifier")
    # A monotone function of confidence keeps the ranking statistics (ties of the coarse scores excepted).
    np.testing.assert_allclose(np.sort(same["logit"]), np.sort(2 * ev["logit"] + 1))
    assert len(same) == len(ev)
    distinct = ev.assign(logit=ev["logit"] - 1e-6 * np.arange(len(ev))).drop(columns=["ref", "dist", "tp"])
    a = SC.match_events(distinct, refs, 2.0)
    b = SC.match_events(distinct.assign(verifier=VF.verifier_score(model, distinct)), refs, 2.0, "verifier")
    assert (a["ref"].to_numpy() == b["ref"].to_numpy()).all()
    assert MT.ranked_point(a, refs, 4) == pytest.approx(MT.ranked_point(b, refs, 4))
