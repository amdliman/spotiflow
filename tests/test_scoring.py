"""Matcher, set agreement S, AP / IR-AP (point and bootstrap) and thresholds against independent references."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.matching import greedy_agreement, ranked_match, set_agreement

RADII = {1: 2.54, 2: 5.08, 4: 10.16}


# ---------------------------------------------------------------------------------------------------------------------
# Matching and S
# ---------------------------------------------------------------------------------------------------------------------


def test_ranked_match_equals_reference_matcher(ref_detection) -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, k = rng.integers(0, 25, 2)
        # Integer predictions against half-integer references give many exact distance ties.
        pred = rng.integers(0, 20, (k, 2)).astype(np.float64)
        ref = rng.integers(0, 40, (n, 2)) / 2.0
        a = ranked_match(pred, ref, 2.0)
        b = ref_detection.ranked_matches(pred, ref, 2.0)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_set_agreement_known_values() -> None:
    s, pairs = set_agreement(np.array([[0.0, 0.0], [5.0, 5.0]]), np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 9.0]]), 2.0)
    assert s == pytest.approx(0.8) and len(pairs) == 2
    s, _ = set_agreement(np.array([[0.0, 0.0], [10.0, 10.0]]), np.array([[0.0, 1.0], [10.0, 11.0]]), 2.0)
    assert s == pytest.approx(0.5)
    assert np.isnan(set_agreement(np.empty((0, 2)), np.empty((0, 2)), 2.0)[0])
    assert set_agreement(np.empty((0, 2)), np.ones((3, 2)), 2.0)[0] == 0.0


def test_greedy_is_suboptimal_where_exact_is_not() -> None:
    ref = np.array([[0.0, 0.0], [0.0, 1.1]])
    pred = np.array([[0.0, 1.0], [0.0, 2.1]])
    exact, _ = set_agreement(ref, pred, 2.0)
    assert exact == pytest.approx(0.5)                # (0 - 1.0) and (1.1 - 2.1): two half-credit pairs
    # Greedy takes the 0.1 px pair (credit 0.95) and strands both others: 2 * 0.95 / 4.
    assert greedy_agreement(ref, pred, 2.0) == pytest.approx(0.475)


def test_set_agreement_equals_dense_assignment() -> None:
    rng = np.random.default_rng(1)
    for _ in range(100):
        n, k = rng.integers(1, 15, 2)
        ref, pred = rng.uniform(0, 12, (n, 2)), rng.uniform(0, 12, (k, 2))
        d = np.hypot(*(ref[:, None, :] - pred[None, :, :]).transpose(2, 0, 1))
        w = np.clip(1.0 - d / 2.0, 0.0, None)
        r, c = linear_sum_assignment(w, maximize=True)
        assert set_agreement(ref, pred, 2.0)[0] == pytest.approx(2.0 * w[r, c].sum() / (n + k), abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# Ranked metrics against the earlier project's scorer
# ---------------------------------------------------------------------------------------------------------------------


def synthetic_split(seed: int, n_families: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frames, references and ranked candidates with empty frames, zero-mass frames and tied scores."""
    rng = np.random.default_rng(seed)
    frames, refs, cand = [], [], []
    f = 0
    for fam in range(n_families):
        for _ in range(rng.integers(1, 4)):
            fid = f"fr{f}"
            frames.append({"frame": f, "frame_id": fid, "family": fam, "family_id": f"fam{fam}",
                           "alpha_mrad": int(rng.choice([1, 2, 4])), "thickness_A": 20 * int(rng.integers(1, 26))})
            n = int(rng.integers(0, 12))
            pts = rng.uniform(10, 60, (n, 2))
            strength = rng.gamma(1.0, 1.0, n) * (rng.random() > 0.15)      # some zero-mass frames
            for o in range(n):
                refs.append({"frame_id": fid, "ordinal": o, "row": pts[o, 0], "col": pts[o, 1], "I_G": strength[o]})
            k = int(rng.integers(0, 15))
            near = pts[rng.integers(0, max(1, n), k)] + rng.normal(0, 1.2, (k, 2)) if n else rng.uniform(10, 60, (k, 2))
            logit = np.round(rng.normal(0, 1, k) * 3) / 3                    # ties inside and across frames
            order = np.lexsort((near[:, 1], near[:, 0], -logit))
            for rank, j in enumerate(order):
                cand.append({"frame": f, "family": fam, "rank": rank, "logit": np.float32(logit[j]),
                             "refined_row": near[j, 0], "refined_col": near[j, 1]})
            f += 1
    cols = ["frame", "family", "rank", "logit", "refined_row", "refined_col"]
    return pd.DataFrame(frames), pd.DataFrame(refs), pd.DataFrame(cand, columns=cols)


def _events(frames: pd.DataFrame, references: pd.DataFrame, cand: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    refs = MT.reference_table(references, frames, 0.75, 0.10, RADII)
    ri, d = MT.match_split(cand, refs, 2.0)
    return cand.assign(ref=ri, dist=d, tp=ri >= 0), refs


@pytest.mark.parametrize("seed", range(6))
def test_irap_and_ap_equal_reference(seed: int, ref_detection, ref_v3) -> None:
    frames, references, cand = synthetic_split(seed)
    ev, refs = _events(frames, references, cand)
    F = int(frames["family"].max()) + 1
    w = ref_v3.reference_weights(refs["I_G"].to_numpy(), refs["frame"].to_numpy(), frames["family"].to_numpy(), F,
                                 "frame_balanced__linear")
    np.testing.assert_allclose(refs["weight"].to_numpy(), w.weight, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(MT.family_eligible(refs, F).astype(float), w.family_total)
    tp, ri = ev["tp"].to_numpy(), ev["ref"].to_numpy()
    gain = np.where(tp, w.weight[np.where(tp, ri, 0)], 0.0)
    levels = ref_v3.RankedLevels(ev["logit"].to_numpy(), tp, ev["family"].to_numpy(), F, {"fb": gain},
                                 {"fb": w.family_total})
    point = MT.ranked_point(ev, refs, F)
    assert point["irap"] == pytest.approx(levels.evaluate(np.ones((1, F)))["irap__fb"][0], abs=1e-12)
    ap_ref, _, _ = ref_detection.ranked_ap(ev["logit"].to_numpy(), tp, len(refs))
    assert point["ap"] == pytest.approx(ap_ref, abs=1e-12)
    # Whole-family bootstrap draws.
    m = MT.bootstrap_multiplicity(F, 64, seed)
    rc, totals = MT.ranked_inputs(ev, refs, F)
    mine = rc.evaluate(m, totals, chunk=16)["irap"]
    np.testing.assert_allclose(mine, levels.evaluate(m)["irap__fb"], rtol=0, atol=1e-12, equal_nan=True)


def test_reference_weights_sum_to_one_per_family() -> None:
    frames, references, _ = synthetic_split(11)
    refs = MT.reference_table(references, frames, 0.75, 0.10, RADII)
    sums = refs.groupby("family")["weight"].sum()
    elig = MT.family_eligible(refs, int(frames["family"].max()) + 1)
    np.testing.assert_allclose(sums[elig[sums.index]], 1.0, atol=1e-12)


def test_threshold_selection_ties_prefer_higher_threshold() -> None:
    table = pd.DataFrame({"threshold": [np.inf, 3.0, 2.0, 1.0], "tp": [0, 5, 6, 7], "fp": [0, 1, 1, 60],
                          "fn": [7, 2, 1, 0], "f1": [0.0, 0.8, 0.8, 0.2], "fp_per_frame": [0, 1, 1, 60],
                          "strength_recall": [0.0, 0.7, 0.9, 1.0]})
    sel = MT.select_thresholds(table, 50.0)
    assert sel["f1_threshold"] == 3.0
    assert sel["cap_threshold"] == 2.0


def test_merged_peaks_one_candidate_one_miss() -> None:
    ref = np.array([[50.0, 50.0], [50.0, 51.0]])
    ri, d = ranked_match(np.array([[50.0, 50.4]]), ref, 2.0)
    assert ri.tolist() == [0] and d[0] == pytest.approx(0.4)
