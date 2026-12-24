"""Three-class matching, label associations, radial bands and the archived six-frame ledger (no test plane is read)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from bragg_spotiflow.a8 import scoring as SC
from bragg_spotiflow.a8.archived import archived_case, radial_transitions, read_spots, rescore, transition_counts
from bragg_spotiflow.a8.settings import load_settings
from bragg_spotiflow.config import read_json
from bragg_spotiflow.matching import ranked_match

TP, FP, IG = SC.TP, SC.FP, SC.IGNORED
SITE = [[80.0, 40.0]]


@pytest.mark.parametrize(("pred", "peaks", "unresolved", "status", "duplicates"), [
    ([[80, 41]], [], SITE, [IG], 0),
    ([[80, 41]], [[80, 42.5]], SITE, [TP], 0),                      # a peak has first claim
    ([[80, 40.5]], [[80, 42.4]], SITE, [TP], 0),                    # even when the unresolved site is nearer
    ([[80, 41], [80, 42]], [[80, 42.5]], SITE, [TP, IG], 0),
    ([[80, 41], [80, 42], [80, 41.5]], [[80, 42.5]], SITE, [TP, IG, FP], 1),
    ([[80, 41], [80, 43]], [[80, 43]], SITE, [TP, FP], 1),          # rank order, not distance, decides
    ([[20, 20.4], [20, 19.6]], [[20, 20]], [], [TP, FP], 1),
    ([[80, 40.4], [80, 39.6]], [], SITE, [IG, FP], 1),              # one unresolved site absorbs one detection
    ([[10, 10]], [[20, 20]], SITE, [FP], 0),
    ([], [[20, 20]], SITE, [], 0),
    ([[20, 22.0]], [[20, 20]], [], [TP], 0),                        # inclusive radius
    ([[20, 22.01], [80, 42.01]], [[20, 20]], SITE, [FP, FP], 0),
    ([[80, 42.0]], [], SITE, [IG], 0),
    ([[20, 21.0]], [[20, 20], [20, 22.2]], [], [TP], 0),
    ([[20, 21.0]], [[20, 22], [20, 20]], [], [TP], 0),
])
def test_constructed_frames(pred: list[Any], peaks: list[Any], unresolved: list[Any], status: list[int],
                            duplicates: int) -> None:
    out = SC.match_three_classes(np.array(pred), np.array(peaks), np.array(unresolved), 2.0, 2.0)
    assert out["status"].tolist() == status and int(out["duplicate"].sum()) == duplicates


def test_equal_distances_take_the_earlier_label() -> None:
    out = SC.match_three_classes(np.array([[20, 21.0]]), np.array([[20, 22], [20, 20]]), np.empty((0, 2)), 2.0, 2.0)
    assert out["peak"].tolist() == [0]


def exhaustive(pred: np.ndarray, peaks: np.ndarray, unresolved: np.ndarray) -> list[tuple[int, int]]:
    """The rule in plain loops: (status, index of the site used)."""
    out = [(FP, -1)] * len(pred)
    for sites, status in ((peaks, TP), (unresolved, IG)):
        free = list(range(len(sites)))
        for k, p in enumerate(pred):
            if out[k][0] != FP:
                continue
            reach = [(float(np.hypot(*(sites[j] - p))), j) for j in free]
            reach = [x for x in reach if x[0] <= 2.0]
            if reach:
                j = min(reach)[1]
                out[k] = (status, j)
                free.remove(j)
    return out


def test_random_frames_equal_plain_loops_and_prefixes() -> None:
    rng = np.random.default_rng(11)
    for _ in range(150):
        pred, peaks, unresolved = (rng.uniform(0, 40, (rng.integers(low, 50), 2)) for low in (1, 0, 0))
        out = SC.match_three_classes(pred, peaks, unresolved, 2.0, 2.0)
        used = np.where(out["status"] == TP, out["peak"], out["site"])
        assert list(zip(out["status"].tolist(), used.tolist(), strict=True)) == exhaustive(pred, peaks, unresolved)
        for column in ("peak", "site"):
            claimed = out[column][out[column] >= 0]
            assert len(claimed) == len(set(claimed.tolist()))
        k = int(rng.integers(1, len(pred) + 1))
        part = SC.match_three_classes(pred[:k], peaks, unresolved, 2.0, 2.0)
        assert np.array_equal(part["status"], out["status"][:k])
        plain = SC.match_three_classes(pred, peaks, np.empty((0, 2)), 2.0, 2.0)
        assert np.array_equal(plain["peak"], ranked_match(pred, peaks, 2.0)[0])


def test_association_is_one_to_one_and_inclusive() -> None:
    left = np.array([[10, 10], [10, 10.6], [30, 30], [50, 50], [70, 70]], float)
    right = np.array([[10, 10.5], [30, 30.75], [50, 50.7501], [70, 70.2], [70, 69.7]], float)
    partner, displacement, ambiguous = SC.associate(left, right, 0.75)
    assert partner.tolist() == [-1, 0, 1, -1, 3]                    # the shortest pair wins the contested site
    assert ambiguous.tolist() == [True, True, False, False, True]
    assert displacement[2] == 0.75 and np.isnan(displacement[3])
    for a, b in ((left[:0], right), (left, right[:0])):
        assert (SC.associate(a, b, 0.75)[0] == -1).all()


def test_radial_bands_keep_the_corners() -> None:
    edges = [0, 32, 64, 96, 128]
    radius = np.array([0, 31.999, 32, 64, 95.999, 96, 128, 181.02])
    assert SC.band_index(radius, edges).tolist() == [0, 0, 1, 2, 2, 3, 4, 4]
    assert SC.band_counts(radius, edges).tolist() == [2, 1, 2, 1, 2] and SC.band_counts(radius[:0], edges).sum() == 0


def test_archived_ledger_and_its_known_totals() -> None:
    s = load_settings()
    spots, archived = read_spots(s.review_dir / "spots.csv"), read_json(s.review_dir / "checks.json")["cases"]
    anchor = s.a8["review"]["anchor"]
    for case in ("01", "02", "03", "04", "05", "06"):
        pred, refs = archived_case(spots, case)                     # raises if a match is not reproduced
        counts = {"TP": int((pred["classification"] == "TP").sum()), "FP": int((pred["classification"] == "FP").sum()),
                  "FN": int((refs["classification"] == "FN").sum())}
        assert counts == {k: archived[case]["counts"][k] for k in counts}
        if case == anchor["case"]:
            assert counts == {"TP": 440, "FP": 377, "FN": 124} == {k: anchor[k] for k in counts}
            assert len(refs) == 564 == anchor["a7"]
    broken = spots.copy()
    row = broken.index[(broken["case"] == "04") & (broken["classification"] == "TP")][0]
    broken.loc[row, "pred_row"] += 5
    with pytest.raises(ValueError, match="not reproduced"):
        archived_case(broken, "04")


def test_rescoring_against_the_old_labels_changes_nothing() -> None:
    s = load_settings()
    pred, refs = archived_case(read_spots(s.review_dir / "spots.csv"), "04")
    sites = pd.DataFrame({"site_id": [f"s{k:04d}" for k in range(len(refs))], "row": refs["ref_row"],
                          "col": refs["ref_col"], "z": refs["z"], "I_G": refs["I_G"], "label": 2, "reason": 3})
    edges = s.a8["radial_edges_px"]
    table, missed = rescore(pred, refs, sites, 1, s.a8["scoring"], edges)
    counts = transition_counts(table, missed)
    assert (counts["TP_to_TP"], counts["FP_to_FP"], counts["new_FN"]) == (440, 377, 124)
    assert np.array_equal(table["new_distance_px"].to_numpy(), pred["distance_px"].to_numpy(), equal_nan=True)
    # The same sites as unresolved: every former hit is ignored, without credit, and every false positive remains.
    table, missed = rescore(pred, refs, sites.assign(label=1, reason=1), 1, s.a8["scoring"], edges)
    counts = transition_counts(table, missed)
    assert (counts["TP_to_ignored"], counts["FP_to_FP"], counts["new_TP"], counts["new_FN"]) == (440, 377, 0, 0)
    assert set(table.loc[table["new_status"] == "ignored", "ignored_reason"]) == {"score_3_to_5"}
    regions = {r["region"]: r["old_FP"] for r in radial_transitions(table, edges, 96)}
    assert sum(regions[f"band_{k}"] for k in range(5)) == regions["all"] == 377
    assert regions["outer_subtotal"] == regions["band_3"] + regions["band_4"]
