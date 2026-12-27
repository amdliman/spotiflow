"""Eight-view averaging and the label-free lattice of Round 5."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.maxima import spotiflow_maxima
from bragg_spotiflow.round5.lattice import fit_lattice, node_distance
from bragg_spotiflow.round5.settings import load_settings
from bragg_spotiflow.round5.tta import Views, averaged, matrices, source_index
from bragg_spotiflow.targets import build_targets

CFG = load_settings().r5["lattice"]


class Oracle(torch.nn.Module):
    """A perfectly equivariant detector: it reads the sites from the image itself (row, col, value = 1)."""

    def __init__(self, points: np.ndarray, rotate: bool = True) -> None:
        super().__init__()
        self.points, self.rotate = points, rotate
        self.calls: list[np.ndarray] = []

    def forward(self, x, angle, probe=None, supervised=1):
        k = len(self.calls)
        matrix = matrices()[k]
        points = (self.points - 128) @ matrix.T + 128 if self.rotate else self.points
        self.calls.append(points)
        inside = ((points >= 0) & (points <= 255)).all(axis=1)
        t = build_targets(points[inside], 2.0, np.empty((0, 2)), 1, 1.0)
        logits = torch.from_numpy(t["heatmap_lv0"])[None] * 10 - 5
        return {"heatmaps": [logits], "flow": torch.from_numpy(t["flow"])[None]}, torch.zeros(1, 2, 256, 256)


def test_index_maps_are_exact_about_the_beam_origin() -> None:
    maps = matrices()
    assert len({m.tobytes() for m in maps}) == 8 and all(abs(round(np.linalg.det(m))) == 1 for m in maps)
    for m in maps:
        index = source_index(m)
        assert index[128, 128] == 128 * 256 + 128                  # the origin stays
        for q in ((0, 0), (0, 255), (17, 201), (128, 0), (255, 255)):
            p = np.linalg.inv(m) @ (np.array(q) - 128) + 128
            inside = ((p >= 0) & (p <= 255)).all()
            assert index[q] == (round(p[0]) * 256 + round(p[1]) if inside else -1)


def test_views_never_wrap_and_restore_exactly() -> None:
    views, x = Views("cpu"), torch.arange(65536.0).reshape(1, 256, 256) + 1
    for k in range(8):
        turned = views.apply(x, k)
        back, valid = views.restore(turned, k)
        assert torch.equal(back[0][valid], x[0][valid]) and (back[0][~valid] == 0).all()
        # Only the first row or column can leave the even grid.
        assert valid[1:, 1:].all()


@pytest.mark.parametrize("points", [
    np.array([[60.3, 200.7], [130.25, 90.5]]), np.array([[100.0, 100.0], [100.4, 102.6]]),
    np.array([[1.4, 80.2], [240.5, 3.3]])])
def test_average_of_an_equivariant_detector_returns_the_same_centers(points: np.ndarray) -> None:
    """Vector signs, axis order and origin are right if every view decodes to the original subpixel positions."""
    x, angle = torch.zeros(1, 1, 256, 256), torch.tensor([2.0])
    out = averaged(Oracle(points), x, angle, Views("cpu"), 1e-3)
    table = spotiflow_maxima(out["logits"][0].numpy(), out["flow"][0].numpy(), np.zeros((256, 256)),
                             geometric_mask(1.0) & (out["logits"][0].numpy() > -4.9), (2.0,), 1.0, 2**0.5)
    found = np.column_stack([table["row"], table["col"]])
    for p in points:
        if geometric_mask(1.0)[tuple(np.rint(p).astype(int))]:
            assert np.hypot(*(found - p).T).min() < 0.02
    plain = averaged(Oracle(points), x, angle, Views("cpu"), 1e-3, count=1)
    assert torch.equal(plain["logits"], out["identity_logits"]) and torch.equal(plain["flow"], out["identity_flow"])


def test_missing_pixels_do_not_dilute_the_average_and_short_flow_falls_back() -> None:
    class Constant(torch.nn.Module):
        def forward(self, x, angle, probe=None, supervised=1):
            flow = torch.zeros(1, 3, 256, 256)
            flow[:, 1] = 1.0                               # turned back, the eight planar vectors cancel
            return {"heatmaps": [torch.full((1, 1, 256, 256), 3.0)], "flow": flow}, None

    out = averaged(Constant(), torch.zeros(1, 1, 256, 256), torch.tensor([1.0]), Views("cpu"), 1e-3)
    assert torch.allclose(out["logits"], torch.full((1, 256, 256), 3.0))
    assert out["short_flow"] > 60000 and torch.equal(out["flow"][0, :, 50, 60], torch.tensor([0.0, 1.0, 0.0]))


# ---------------------------------------------------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------------------------------------------------


def lattice(a: tuple[float, float], b: tuple[float, float], origin: tuple[float, float] = (128.0, 128.0),
            radius: float = 90.0) -> np.ndarray:
    index = np.array([(i, j) for i in range(-30, 31) for j in range(-30, 31)], float)
    points = index @ np.array([a, b]) + origin
    return points[np.hypot(*(points - 128).T) < radius]


@pytest.mark.parametrize("seed", range(6))
def test_known_lattice_is_recovered(seed: int) -> None:
    rng = np.random.default_rng(seed)
    turn, length = rng.uniform(0, np.pi), rng.uniform(14, 24, 2)
    a = np.array([math.sin(turn), math.cos(turn)]) * length[0]
    b = np.array([math.sin(turn + 1.4), math.cos(turn + 1.4)]) * length[1]
    points = lattice(tuple(a), tuple(b), tuple(128 + rng.uniform(-3, 3, 2)))
    points = points[rng.permutation(len(points))] + rng.normal(0, 0.2, points.shape)
    fake = rng.uniform(40, 216, (8, 2))                       # one anchor in five lies on no lattice
    points = np.concatenate([points[:30], fake, points[30:]])
    fit = fit_lattice(points, np.linspace(5, 1, len(points)), CFG)
    assert fit["reason"] == "ok"
    # The same lattice: its cell area and the residual of points it never saw.
    assert abs(np.linalg.det(fit["basis"])) == pytest.approx(abs(np.linalg.det(np.stack([a, b]))), rel=0.05)
    d = node_distance(fit, points)
    assert (d[38:] < 1.0).all() and d.shape == (len(points),)
    assert (node_distance(fit, points[::-1])[:3] >= 0).all()


def test_random_points_dense_grids_and_few_anchors_give_no_fit() -> None:
    rng = np.random.default_rng(0)
    reasons = [fit_lattice(rng.uniform(30, 226, (60, 2)), np.ones(60), CFG)["reason"] for _ in range(40)]
    assert sum(r == "ok" for r in reasons) <= 1
    dense = lattice((0.0, 4.0), (4.0, 0.0), radius=30)
    assert fit_lattice(dense, np.ones(len(dense)), CFG)["reason"] != "ok"
    assert fit_lattice(dense[:5], np.ones(5), CFG)["reason"] == "too_few_anchors"
    assert fit_lattice(np.empty((0, 2)), np.empty(0), CFG)["reason"] == "too_few_anchors"
    line = np.column_stack([np.full(12, 128.0), np.arange(12) * 12.0 + 50])
    assert fit_lattice(line, np.ones(12), CFG)["reason"] != "ok"
    assert np.isnan(node_distance({"reason": "no_admissible_basis"}, line)).all()
    # Low scores are never anchors.
    assert fit_lattice(rng.uniform(30, 226, (60, 2)), np.full(60, -1.0), CFG)["n_anchors"] == 0


def test_two_domains_are_not_forced_onto_one_lattice() -> None:
    one, two = lattice((0.0, 17.0), (15.0, 2.0)), lattice((11.0, 12.5), (-13.0, 9.0), (124.0, 133.0))
    rng = np.random.default_rng(1)
    points = np.concatenate([one[rng.permutation(len(one))[:20]], two[rng.permutation(len(two))[:20]]])
    points = points[rng.permutation(40)]
    assert fit_lattice(points, np.linspace(3, 1, 40), CFG)["reason"] != "ok"


def test_the_fit_depends_on_positions_only_and_is_deterministic() -> None:
    points = lattice((0.0, 17.0), (15.0, 2.0))[:50]
    first, second = (fit_lattice(points.copy(), np.linspace(4, 1, 50), CFG) for _ in range(2))
    assert np.array_equal(first["basis"], second["basis"]) and first["reason"] == second["reason"] == "ok"


@pytest.mark.parametrize("angle", [1.0, 2.0, 4.0])
def test_every_scored_pixel_has_all_eight_views(angle: float) -> None:
    from bragg_spotiflow.labels import geometric_mask

    covered = sum((source_index(m.T) >= 0).astype(int) for m in matrices())
    assert (covered[geometric_mask(angle)] == 8).all()
    assert covered.min() < 8 and set(zip(*np.nonzero(covered < 8), strict=True)) <= {
        (r, c) for r in range(256) for c in range(256) if r == 0 or c == 0}
