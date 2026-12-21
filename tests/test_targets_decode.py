"""Targets (upstream parity, conventions, masks) and decode (oracle, ordering, NMS, geometry, reference parity)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bragg_spotiflow.decode import decode_frame, flow_offsets, local_maxima_sites, nms
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.targets import build_targets, valid_masks

EMPTY = np.empty((0, 2), np.int64)


def spaced_points(n: int, alpha: float, seed: int, min_sep: float = 8.0) -> np.ndarray:
    """``n`` subpixel points inside the geometry, pairwise farther than ``min_sep`` (asymmetric fractions)."""
    rng = np.random.default_rng(seed)
    sites = np.argwhere(geometric_mask(alpha))
    out: list[np.ndarray] = []
    while len(out) < n:
        p = sites[rng.integers(len(sites))] + rng.uniform(-0.45, 0.45, 2)
        if all(np.hypot(*(p - q)) > min_sep for q in out):
            out.append(p)
    return np.array(out)


def oracle_logit(prob: np.ndarray) -> np.ndarray:
    p = np.clip(prob.astype(np.float64), 1e-12, 1 - 1e-7)
    return (np.log(p) - np.log1p(-p)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------------------------------------------------


def test_targets_match_upstream_dataset() -> None:
    from spotiflow.data import SpotsDataset

    pts = spaced_points(25, 2.0, 0).astype(np.float32)
    img = np.random.default_rng(1).random((256, 256), dtype=np.float32)
    ds = SpotsDataset([img], [pts], downsample_factors=(1, 2, 4, 8), sigma=1.0, mode="max", compute_flow=True,
                      normalizer=None)
    up = ds[0]
    mine = build_targets(pts, 2.0, EMPTY, 4, 1.0)
    for lv in range(4):
        np.testing.assert_array_equal(np.asarray(up[f"heatmap_lv{lv}"]), mine[f"heatmap_lv{lv}"])
    np.testing.assert_array_equal(np.asarray(up["flow"]), mine["flow"])


def test_row_col_convention_and_flow_inverse() -> None:
    # Asymmetric fractions: a transposition would move the peak to (61, 100).
    pt = np.array([[100.2, 60.7]])
    t = build_targets(pt, 2.0, EMPTY, 4, 1.0)
    hm = t["heatmap_lv0"][0]
    assert np.unravel_index(np.argmax(hm), hm.shape) == (100, 61)
    off, status = flow_offsets(t["flow"], np.array([100]), np.array([61]), 1.0, math.sqrt(2))
    np.testing.assert_allclose(off[0], [0.2, -0.3], atol=1e-5)
    assert status[0] == 0


def test_valid_masks_preserve_centers_and_exclude_geometry() -> None:
    pt = np.array([[60.4, 200.6]])
    anchor = (60, 201)
    # Ignore pixels cover the anchor and its neighbourhood, as a merged-peak ignore region would.
    ignore = np.array([(r, c) for r in range(56, 66) for c in range(196, 206)])
    masks = valid_masks(2.0, ignore, pt, 4)
    assert masks[0][anchor] and not masks[0][57, 197]
    for lv in range(1, 4):
        f = 2**lv
        assert masks[lv][anchor[0] // f, anchor[1] // f], lv
    centre = (128, 128)
    for lv in range(4):
        f = 2**lv
        assert not masks[lv][centre[0] // f, centre[1] // f]
        assert not masks[lv][0, 0]
    # A coarse block is valid only if all its children are (or it holds an anchor).
    v0 = masks[0]
    b = v0.reshape(128, 2, 128, 2).all(axis=(1, 3))
    b[anchor[0] // 2, anchor[1] // 2] = True
    np.testing.assert_array_equal(masks[1], b)


def test_empty_frame_targets() -> None:
    t = build_targets(np.empty((0, 2)), 4.0, EMPTY, 4, 1.0)
    assert all(t[f"heatmap_lv{lv}"].max() == 0 for lv in range(4))
    assert np.isfinite(t["flow"]).all()
    assert t["valid_lv0"].any()


# ---------------------------------------------------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0])
def test_oracle_decode_recovers_subpixel_centers(alpha: float) -> None:
    pts = spaced_points(30, alpha, int(alpha))
    t = build_targets(pts, alpha, EMPTY, 4, 1.0)
    cand = decode_frame(oracle_logit(t["heatmap_lv0"][0]), t["flow"], geometric_mask(alpha), 3.0, 1.0)
    top = np.stack([cand["refined_row"], cand["refined_col"]], axis=1)[: len(pts)].astype(np.float64)
    d = np.hypot(*(top[:, None, :] - pts[None, :, :]).transpose(2, 0, 1)).min(axis=1)
    assert d.max() < 1e-3
    assert (cand["status"][: len(pts)] == 0).all()
    anchors = np.stack([cand["anchor_row"], cand["anchor_col"]], axis=1)[: len(pts)]
    assert set(map(tuple, anchors)) == set(map(tuple, np.rint(pts).astype(int)))


def test_ties_plateau_and_order() -> None:
    geom = geometric_mask(1.0)
    z = np.full((256, 256), -5.0, np.float32)
    z[60, 80] = z[60, 70] = z[70, 10] = 2.0           # equal scores: row, then column
    z[100:102, 100:102] = 3.0                         # 2x2 plateau -> its first pixel only
    rows, cols, s = local_maxima_sites(z, geom)
    assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(100, 100), (60, 70), (60, 80), (70, 10)]
    assert s.dtype == np.float32


def test_nms_is_strict_at_radius() -> None:
    rows, cols = np.array([50, 50, 52]), np.array([50, 53, 52])
    # (50,53) is exactly 3 px away (kept); (52,52) is 2.83 px from (50,50) (suppressed).
    assert nms(rows, cols, (256, 256), 3.0).tolist() == [0, 1]


def test_geometry_blocks_candidates_and_suppression() -> None:
    geom = geometric_mask(2.0)
    z = np.full((256, 256), -5.0, np.float32)
    z[128, 128] = 9.0                                 # inside the beam disk: never a candidate
    z[128, 135] = 1.0                                 # just outside: must survive although near a stronger site
    z[1, 50] = 9.0                                    # border: never a candidate
    cand = decode_frame(z, np.zeros((3, 256, 256), np.float32), geom, 3.0, 1.0)
    sites = set(zip(cand["anchor_row"].tolist(), cand["anchor_col"].tolist(), strict=True))
    assert (128, 135) in sites and (128, 128) not in sites and (1, 50) not in sites


def test_flow_status_and_duplicates() -> None:
    flow = np.zeros((3, 4, 4), np.float32)
    flow[:, 0, 0] = [0.0, 0.99, 0.0]                  # offset ~ 0.99 / 1 -> kept
    flow[:, 1, 1] = [-0.9, 0.5, 0.0]                  # offset 5 px -> zeroed, status 1
    flow[:, 2, 2] = [np.nan, 0.0, 0.0]                # non-finite -> zeroed, status 2
    off, status = flow_offsets(flow, np.array([0, 1, 2]), np.array([0, 1, 2]), 1.0, math.sqrt(2))
    assert status.tolist() == [0, 1, 2]
    np.testing.assert_allclose(off[1:], 0.0)
    z = np.full((256, 256), -5.0, np.float32)
    z[60, 60], z[60, 63] = 3.0, 2.0                    # exactly 3 px apart: both survive NMS
    fl = np.zeros((3, 256, 256), np.float32)
    # Refined points 61.2 and 61.8 lie within 1 px: the lower-ranked one is flagged, both are kept.
    fl[:, 60, 60] = [0.0, 0.0, 1.2]
    fl[:, 60, 63] = [0.0, 0.0, -1.2]
    cand = decode_frame(z, fl, geometric_mask(1.0), 3.0, 1.0)
    i = {(r, c): k for k, (r, c) in enumerate(zip(cand["anchor_row"], cand["anchor_col"], strict=True))}
    assert not cand["near_duplicate"][i[(60, 60)]] and cand["near_duplicate"][i[(60, 63)]]


def test_anchor_decode_matches_reference_project(ref_detection) -> None:
    rng = np.random.default_rng(3)
    settings = ref_detection.DetectionSettings(score_threshold=0.0, nms_radius_px=3.0)
    for alpha in (1.0, 2.0, 4.0):
        geom = geometric_mask(alpha)
        # Quantized logits create plateaus and exact ties; |z| <= 6 keeps sigmoid strictly monotone in float64.
        z = (np.round(rng.normal(0, 2, (256, 256)) * 4) / 4).clip(-6, 6).astype(np.float32)
        rows, cols, _ = local_maxima_sites(z, geom)
        keep = nms(rows, cols, z.shape, 3.0)
        mine = np.stack([rows[keep], cols[keep]], axis=1)
        prob = 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
        ref = ref_detection.decode_centers(prob, geom, settings)
        np.testing.assert_array_equal(mine, ref[:, :2].astype(np.int64))
