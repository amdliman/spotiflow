"""A8 rule: thresholds, brighter neighbors, dips, rounding, beam boundaries, ignore masks, and A7 left untouched."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
from a8_helpers import RULE, spots

from bragg_spotiflow import a7
from bragg_spotiflow.a8 import rule as R
from bragg_spotiflow.labels import geometric_mask

ROWS, COLS = np.indices(a7.SHAPE)


def nearest(sites: Any, row: float, col: float) -> Any:
    """The candidate closest to a position (at most 1 px away)."""
    d = np.hypot(sites["row"] - row, sites["col"] - col)
    assert d.min() <= 1
    return sites.loc[d.idxmin()]


@pytest.mark.parametrize(("z", "separation", "dip", "label", "reason"), [
    (5.0, np.inf, np.nan, R.PEAK, 3),
    (np.nextafter(5.0, 0), np.inf, np.nan, R.UNRESOLVED, 1),
    (3.0, np.inf, np.nan, R.UNRESOLVED, 1),
    (np.nextafter(3.0, 0), np.inf, np.nan, R.BACKGROUND, 0),
    (5.0, 5.0, 2.0, R.UNRESOLVED, 2),                               # a dip of exactly 2 fails; 5 px is still near
    (5.0, 5.0, np.nextafter(2.0, 3), R.PEAK, 4),
    (5.0, np.nextafter(5.0, 6), np.nan, R.PEAK, 3),
    (99.0, 1.0, 0.0, R.UNRESOLVED, 2),
    (99.0, 3.0, np.inf, R.PEAK, 4),
    (4.0, 2.0, 50.0, R.UNRESOLVED, 1),                              # the dip never rescues a low score
    (1.0, 2.0, 50.0, R.BACKGROUND, 0),
])
def test_class_boundaries(z: float, separation: float, dip: float, label: int, reason: int) -> None:
    got = R.classify(np.array([z]), np.array([separation]), np.array([dip]), RULE)
    assert (int(got[0][0]), int(got[1][0])) == (label, reason)


def test_neighbor_is_nearest_strictly_brighter_and_qualified() -> None:
    points = np.array([[50, 50], [50, 53], [50, 51], [50, 47], [90, 90]], float)
    height = np.array([1.0, 2.0, 9.0, 2.0, 1.0])
    qualifies = np.array([True, True, False, True, True])           # the brightest site has a low score: no neighbor
    neighbor, separation = R.brighter_neighbor(points, height, qualifies)
    assert neighbor[0] == 1 and separation[0] == 3                  # equal distances: the earlier site
    assert neighbor[1] == -1 and np.isinf(separation[1])            # equal heights do not demote each other
    assert neighbor[3] == -1
    assert neighbor[4] == 1                                         # far neighbors are reported, the limit comes later
    none, far = R.brighter_neighbor(np.empty((0, 2)), np.empty(0), np.empty(0, bool))
    assert len(none) == len(far) == 0


def test_path_and_dip() -> None:
    blur = np.full((10, 10), 5.0)
    blur[2, 4], blur[2, 5] = 3.0, 1.0
    rows, cols = R.interior_path((2, 2), (2, 6))
    assert rows.tolist() == [2, 2, 2] and cols.tolist() == [3, 4, 5]
    assert R.path_dip(blur, (2, 2), (2, 6), 2.0) == 2.0
    assert R.path_dip(blur, (2, 2), (3, 3), 2.0) == 0.0             # touching pixels have no interior
    assert R.path_dip(blur, (2, 2), (2, 6), 0.0) == math.inf
    rows, cols = R.interior_path((0, 0), (2, 5))                    # one pixel per step of the longer axis
    assert cols.tolist() == [1, 2, 3, 4] and rows.tolist() == [0, 1, 1, 2]
    rows, cols = R.interior_path((0, 0), (1, 2))                    # a half rounds to the even pixel
    assert (rows.tolist(), cols.tolist()) == ([0], [1])


def test_half_pixels_round_to_even() -> None:
    r, c = R.nearest_pixels(np.array([10.5, 11.5]), np.array([20.49999, 20.50001]))
    assert r.tolist() == [10, 12] and c.tolist() == [20, 21]


def test_beam_and_border_limits() -> None:
    center = a7.CENTER[0]
    for a in R.ANGLES:
        beam = a7.direct_beam_radius_px(float(a))
        rows = np.array([center + beam, np.nextafter(center + beam, 999), 2.0, np.nextafter(2.0, 0), 253.0])
        assert R.eligible_sites(rows, np.full(5, float(center)), a).tolist() == [False, True, True, False, True]


def test_pixel_geometry_against_the_wider_study_geometry() -> None:
    extra = {}
    for a in R.ANGLES:
        strict, wide = geometric_mask(a), R.study_geometry(a)
        assert not (strict & ~wide).any()
        extra[a] = int((wide & ~strict).sum())
    assert extra == {1: 12, 2: 24, 4: 36}


def test_mean_uses_float64_and_all_three_planes() -> None:
    planes = [np.full(a7.SHAPE, v, np.float32) for v in (16777216.0, 1.0, 1.0)]     # float32 sums would lose the ones
    assert R.mean_plane(planes)[0, 0] == np.float32(16777218.0 / 3) and R.mean_plane(planes).dtype == np.float32
    with pytest.raises(ValueError, match="one plane per angle"):
        R.mean_plane(planes[:2])
    with pytest.raises(ValueError, match="float32"):
        R.label_mean(np.ones(a7.SHAPE), RULE)


def test_frames_without_sites() -> None:
    sites = R.label_mean(np.ones(a7.SHAPE, np.float32), RULE)
    assert list(sites.columns) == R.SITE_COLUMNS and not (sites["label"] > 0).any()
    assert not R.frame_masks(sites, 1, 2.0)[0].any()
    empty = R.label_mean(np.zeros(a7.SHAPE, np.float32), RULE)
    assert not (empty["label"] > 0).any()


def test_separated_pair_survives_and_shoulder_does_not() -> None:
    sites = R.label_mean(spots((60, 60, 5), (60, 64.4, 3), (180, 180, 5), (180, 182.6, 1.6), (60, 200, 0.6)), RULE)
    assert nearest(sites, 60, 60)["label"] == R.PEAK
    weak = nearest(sites, 60, 64.4)
    assert (weak["label"], weak["reason"]) == (R.PEAK, 4) and weak["dip"] > 2 and weak["separation_px"] < 5
    assert sites.loc[int(weak["neighbor"]), "height"] > weak["height"]
    lone = nearest(sites, 60, 200)
    assert (lone["label"], lone["reason"]) == (R.PEAK, 3) and lone["I_G"] > 0
    around = sites[np.hypot(sites["row"] - 180, sites["col"] - 182.6) < 1.5]
    assert not (around["label"] == R.PEAK).any()                    # merged with the main spot: never a second peak


def test_demoted_sites_are_shoulders_of_a_brighter_peak() -> None:
    rng = np.random.default_rng(3)
    items = [(*rng.uniform(20, 236, 2), h) for h in rng.uniform(0.05, 3, 900)]
    sites = R.label_mean(spots(*items), RULE)
    blur = R.smooth(spots(*items))
    demoted = sites[sites["reason"] == 2]
    assert len(demoted) and (demoted["z"] >= 5).all() and (demoted["dip"] <= 2).all()
    assert (demoted["separation_px"] <= 5).all()
    strong = sites[sites["z"] >= 5]
    for i, row in strong.iterrows():                                # slow, independent definition of the neighbor
        brighter = strong[strong["height"] > row["height"]]
        d = np.hypot(brighter["row"] - row["row"], brighter["col"] - row["col"])
        if not len(d):
            assert row["neighbor"] == -1
            continue
        assert row["separation_px"] == d.min() and row["neighbor"] == d.idxmin()
        if d.min() <= 5:
            j = sites.loc[d.idxmin()]
            path = R.interior_path((row["pixel_row"], row["pixel_col"]), (j["pixel_row"], j["pixel_col"]))
            fall = blur[int(row["pixel_row"]), int(row["pixel_col"])].astype(float) - blur[path].min(initial=np.inf)
            assert (row["dip"] == fall / row["ring_spread"]) if len(path[0]) else (row["dip"] == 0), i


def test_mask_limits_and_ties() -> None:
    everywhere = np.ones(a7.SHAPE, bool)
    site = np.array([[50.0, 50.0]])
    alone = R.ignore_mask(np.empty((0, 2)), site, everywhere, 2.0)
    assert alone.sum() == 13 and alone[50, 52] and not alone[51, 52]      # 2 px inclusive, sqrt(5) px is outside
    tied = R.ignore_mask(np.array([[50.0, 52.0]]), site, everywhere, 2.0)
    assert not tied[:, 51:].any() and tied[50, 50] and tied[48, 50]       # column 51 is equally far from both
    assert not R.ignore_mask(site, site, everywhere, 2.0).any()
    assert not R.ignore_mask(site, np.empty((0, 2)), everywhere, 2.0).any()
    assert not R.ignore_mask(np.empty((0, 2)), site, ~everywhere, 2.0).any()
    corner = R.ignore_mask(np.empty((0, 2)), np.array([[0.0, 0.0]]), everywhere, 2.0)
    assert corner.sum() == 6


def test_mask_equals_exhaustive_distances() -> None:
    rng = np.random.default_rng(5)
    peaks, unresolved = rng.uniform(2, 253, (300, 2)), rng.uniform(2, 253, (400, 2))
    pixels = np.stack([ROWS, COLS], axis=-1).reshape(-1, 1, 2)
    to_peak, to_unresolved = (np.sqrt(((pixels - p) ** 2).sum(-1)).min(1).reshape(a7.SHAPE)
                              for p in (peaks, unresolved))
    expected = geometric_mask(4) & (to_unresolved <= 2) & (to_unresolved < to_peak)
    assert np.array_equal(R.ignore_mask(peaks, unresolved, geometric_mask(4), 2.0), expected)


def test_a7_options_and_results_are_unchanged() -> None:
    plane = spots((60, 60, 5), (60, 64.4, 3), (200, 90, 1), noise=0.05)
    call = {"qx": a7.EXPECTED_Q, "qy": a7.EXPECTED_Q, "alpha_mrad": 2.0, "energy_kV": a7.ENERGY_KV}
    options, before, saved = copy.deepcopy(a7.MAXIMA_OPTIONS), a7.detect_a7(plane, **call).peaks, plane.copy()
    R.label_mean(plane, RULE)
    assert options == a7.MAXIMA_OPTIONS and options["minSpacing"] == 3
    assert np.array_equal(plane, saved)
    assert before.equals(a7.detect_a7(plane, **call).peaks)
