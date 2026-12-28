"""The sixteen grids: routing, coefficients, resampling, smoothing, targets, masks, alignment."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from spotiflow.utils import multiscale_decimate

from bragg_spotiflow.round6.grids import (
    FINE,
    Grids,
    anchor_bitmap,
    coefficients,
    footprint,
    group_of,
    project,
    resize_matrix,
    routes,
    smoothing_matrix,
    smoothing_sigma,
    unproject,
)
from bragg_spotiflow.round6.settings import load_settings
from bragg_spotiflow.targets import build_targets, valid_masks

S = load_settings()
CFG = S.r6["grids"]
EXTRA = [223, 194, 169, 147, 111, 97, 84, 74, 56, 49, 42, 37]
NONE = np.empty((0, 2))


def tensors(points: np.ndarray, alpha: float = 1.0, ignore: np.ndarray = NONE) -> tuple[torch.Tensor, ...]:
    t = build_targets(points, alpha, ignore, 4, 1.0)
    return tuple(torch.from_numpy(np.asarray(x))[None] for x in (
        t["heatmap_lv0"], t["valid_lv0"], anchor_bitmap(np.asarray(points, np.float32))[None]))


def test_routing_follows_the_table_of_the_brief() -> None:
    listed = routes(CFG)
    assert [r.side for r in listed] == [256, 223, 194, 169, 147, 128, 111, 97, 84, 74, 64, 56, 49, 42, 37, 32]
    assert {r.side: r.level for r in listed if r.native} == {256: 0, 128: 1, 64: 2, 32: 3}
    assert [r.level for r in listed if not r.native] == [0] * 4 + [1] * 4 + [2] * 4
    assert [group_of(k) for k in EXTRA] == [128] * 4 + [64] * 4 + [32] * 4


@pytest.mark.parametrize("change", [{"native": {256: 0, 100: 1}}, {"extra": {256: [128]}}, {"extra": {256: [300]}},
                                    {"extra": {200: [190]}}, {"extra": {256: [223, 223]}}])
def test_invalid_routing_is_rejected(change: dict) -> None:
    with pytest.raises(ValueError):
        routes(CFG | change)


def test_coefficients_add_up_and_are_applied_by_source() -> None:
    four, sixteen = (coefficients(S.r6, k) for k in ("MS4", "MS16"))
    assert four == {256: 1.0, 128: 0.25, 64: 0.0625, 32: 0.015625} and len(sixteen) == 16
    for weights in (four, sixteen):
        assert math.fsum(v for k, v in weights.items() if k != FINE) == pytest.approx(0.328125, abs=1e-15)
        groups = {n: math.fsum(v for k, v in weights.items() if group_of(k) == n) for n in (128, 64, 32)}
        assert groups == pytest.approx({128: 0.25, 64: 0.0625, 32: 0.015625}, abs=1e-15)
    level = {r.side: r.level for r in routes(CFG)}
    by_source = [math.fsum(v for k, v in sixteen.items() if level[k] == lv) for lv in range(4)]
    assert by_source == pytest.approx([1.20, 0.10, 0.025, 0.003125], abs=1e-15)


@pytest.mark.parametrize("change", [{128: 0.5}, {256: 2.0}, {100: 0.1}, {32: float("nan")}, {32: 0.0}])
def test_wrong_coefficients_are_rejected(change: dict) -> None:
    r6 = copy.deepcopy(S.r6)
    r6["systems"]["MS4"] |= change
    with pytest.raises(ValueError):
        coefficients(r6, "MS4")


@pytest.mark.parametrize("side", EXTRA)
def test_resize_equals_torch_bilinear_with_gradients(side: int) -> None:
    source = 256 if side > 128 else 128 if side > 64 else 64
    grids = Grids.build(CFG, "cpu")
    x = torch.randn(2, 3, source, source, dtype=torch.float64, requires_grad=True)
    grids.interpolation[side] = torch.from_numpy(resize_matrix(source, side))
    ours = grids.resize(x, side)
    theirs = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False)
    assert torch.allclose(ours, theirs, atol=1e-12)
    weight = torch.randn_like(ours)
    a, = torch.autograd.grad((ours * weight).sum(), x)
    b, = torch.autograd.grad((theirs * weight).sum(), x)
    assert torch.allclose(a, b, atol=1e-12)
    # A linear ramp in fine coordinates stays a ramp, so centers are registered.
    ramp = torch.arange(source, dtype=torch.float64)
    inner = slice(2, -2)
    expected = (np.arange(side) + 0.5) * source / side - 0.5
    assert np.allclose((torch.from_numpy(resize_matrix(source, side)) @ ramp).numpy()[inner], expected[inner])


@pytest.mark.parametrize("side", [*EXTRA, 128, 64, 32])
def test_bins_are_those_of_adaptive_pooling(side: int) -> None:
    fine = torch.arange(FINE, dtype=torch.float32)[None, None]
    bins = footprint(side)
    assert np.array_equal(F.adaptive_max_pool1d(fine, side)[0, 0].numpy(), bins[:, 1] - 1)
    assert np.array_equal(-F.adaptive_max_pool1d(-fine, side)[0, 0].numpy(), bins[:, 0])
    assert bins[0, 0] == 0 and bins[-1, 1] == FINE and (bins[1:, 0] <= bins[:-1, 1]).all()
    assert np.allclose(unproject(project(np.array([0.3, 200.7]), side), side), [0.3, 200.7])


def test_smoothing_extends_the_native_operation() -> None:
    assert [round(smoothing_sigma(k), 2) for k in (223, 194, 169, 147)] == [0.20, 0.40, 0.60, 0.80]
    assert all(smoothing_sigma(k) == 1.0 for k in EXTRA if k < 128)
    assert np.array_equal(smoothing_matrix(256), np.eye(256))
    rng = np.random.default_rng(0)
    points = rng.uniform(5, 250, (150, 2))
    hm0 = build_targets(points, 1.0, NONE, 1, 1.0)["heatmap_lv0"]
    for factor in (2, 4, 8):                   # the same operation at a native factor gives the native target
        side = FINE // factor
        g = torch.from_numpy(smoothing_matrix(side)).float()
        pooled = F.adaptive_max_pool2d(torch.from_numpy(hm0)[None], side)
        ours = (g @ pooled @ g.T).clamp(0, 1)[0].numpy()
        assert np.abs(ours - multiscale_decimate(hm0, (factor, factor))).max() < 1e-5
    for side in EXTRA:                         # a single unit pixel keeps height 1, also at the border
        g = smoothing_matrix(side)
        assert g[side // 2, side // 2] ** 2 == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("side", EXTRA)
def test_targets_and_masks_against_direct_loops(side: int) -> None:
    rng = np.random.default_rng(side)
    points = np.concatenate([rng.uniform(1, 254, (60, 2)), [[0.2, 0.4], [255.0, 254.6], [30.0, 30.0], [32.6, 31.2]]])
    ignore = np.argwhere(rng.random((256, 256)) < 0.01)
    y, v, a = tensors(points, 2.0, ignore)
    target, mask = Grids.build(CFG, "cpu").targets(y, v, a, [side])[side]
    assert target.shape == mask.shape == (1, 1, side, side) and mask.dtype == torch.bool
    assert float(target.min()) >= 0.0 and float(target.max()) <= 1.0
    bins = footprint(side)
    v0, anchors = v[0, 0].numpy().astype(bool), a[0, 0].numpy()
    pooled, expected = np.zeros((side, side)), np.zeros((side, side), bool)
    for i, (r0, r1) in enumerate(bins):
        for j, (c0, c1) in enumerate(bins):
            pooled[i, j] = y[0, 0, r0:r1, c0:c1].max()
            expected[i, j] = v0[r0:r1, c0:c1].all() or anchors[r0:r1, c0:c1].any()
    g = smoothing_matrix(side)
    assert np.array_equal(mask[0, 0].numpy(), expected)
    assert np.abs(target[0, 0].numpy() - np.clip(g @ pooled @ g.T, 0, 1)).max() < 1e-5


def test_anchor_rounding_and_masks_follow_the_native_code() -> None:
    points = np.array([[100.5, 101.5], [60.49, 60.51], [255.4, -0.4], [128.0, 128.0]], np.float32)
    ignore = np.argwhere(np.hypot(*(np.mgrid[:256, :256] - 100)) <= 4)
    bitmap = anchor_bitmap(points)
    assert sorted(map(tuple, np.argwhere(bitmap))) == [(60, 61), (100, 102), (128, 128), (255, 0)]
    masks = valid_masks(1.0, ignore, points, 4)
    assert masks[0][100, 102] and not masks[0][100, 100]          # accepted centers inside an ignored disk stay valid
    for level in (1, 2, 3):                                       # the native rule is the same rule at integer factors
        side = FINE >> level
        whole = F.adaptive_max_pool2d(torch.from_numpy(~masks[0]).float()[None, None], side) == 0
        hit = F.adaptive_max_pool2d(torch.from_numpy(bitmap).float()[None, None], side) > 0
        assert np.array_equal((whole | hit)[0, 0].numpy(), masks[level])


def test_one_anchor_may_open_two_bins_but_is_one_site() -> None:
    from bragg_spotiflow.round6.diagnostics import target_sites

    side, shared = 223, None
    for i, (a, b) in enumerate(footprint(side)[:-1]):
        if footprint(side)[i + 1][0] < b and i > 20:
            shared = b - 1                                        # the fine pixel that two bins share
            break
        del a
    points = np.array([[float(shared), 128.0 + 40]])
    y, v, a = tensors(points)
    target, _ = Grids.build(CFG, "cpu").targets(y, torch.zeros_like(v), a, [side])[side]
    opened = Grids.build(CFG, "cpu").targets(y, torch.zeros_like(v), a, [side])[side][1]
    assert int(opened.sum()) >= 2
    found = target_sites(target[0, 0].numpy(), points, side, 0.5, 1.0)
    assert found["maxima"] == 1 and found["matched"].tolist() == [True]


def test_all_masks_can_be_empty() -> None:
    y, v, a = tensors(NONE)
    for target, mask in Grids.build(CFG, "cpu").targets(y, torch.zeros_like(v), a).values():
        assert not mask.any() and not target.any()
