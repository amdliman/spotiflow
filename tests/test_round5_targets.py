"""Targets, loss, measured statistics and the bright-error penalty of Round 5."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from round5_helpers import RADII, batch_of, disk, tiny_kernels, tiny_round5

from bragg_spotiflow.decode import local_maxima_sites
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.loss import denominators, spotiflow_loss
from bragg_spotiflow.round3.maxima import near_duplicates, spotiflow_maxima
from bragg_spotiflow.round5.data import inner_split
from bragg_spotiflow.round5.loss import detector_loss
from bragg_spotiflow.round5.measure import classes, invert_window, template, weighted_quantile
from bragg_spotiflow.round5.mining import Miner, accepted_margin, extra_weight, permuted
from bragg_spotiflow.round5.settings import detector_spec, load_settings
from bragg_spotiflow.round5.targets import fine_target, site_widths
from bragg_spotiflow.targets import build_targets


def oracle(points: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Every site evaluated on every pixel, then the maximum."""
    rows, cols = np.mgrid[:256, :256]
    out = np.zeros((256, 256))
    for (r, c), w in zip(points, sigma, strict=True):
        out = np.maximum(out, np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * w**2)))
    return out


def test_inner_split_is_the_prescribed_hash_order() -> None:
    families = [f"fam-{k}" for k in range(40)]
    table = inner_split(families[::-1], "round5-head-v1", 7)
    expected = sorted(families, key=lambda f: (hashlib.sha256(f"round5-head-v1|{f}".encode()).hexdigest(), f))
    assert table["family_id"].tolist() == expected
    assert set(table.loc[table["group"] == "head", "family_id"]) == set(expected[:7])


@pytest.mark.parametrize("name", ["B0", "A1", "A2"])
def test_fine_target_equals_the_oracle(name: str) -> None:
    s = load_settings()
    rng = np.random.default_rng(3)
    cases = [np.empty((0, 2)), np.array([[60.5, 70.5]]), np.array([[0.2, 0.4], [255.0, 254.6], [0.2, 2.2]]),
             rng.uniform(20, 60, (120, 2)),                                    # crowded
             np.array([[100.0, 100.0], [100.3, 102.1], [109.0, 100.4]])]       # a wide site beside narrow ones
    for points in cases:
        sigma = site_widths(points, detector_spec(s, name))
        assert np.abs(fine_target(points, sigma) - oracle(points, sigma)).max() < 5e-7


def test_adaptive_widths_and_the_wider_site_wins_far_away() -> None:
    spec = detector_spec(load_settings(), "A2")
    assert site_widths(np.empty((0, 2)), spec).size == 0
    assert site_widths(np.array([[5.0, 5.0]]), spec).tolist() == [1.0]
    points = np.array([[100.0, 100.0], [100.0, 102.0], [100.0, 105.0], [100.0, 120.0]])
    np.testing.assert_allclose(site_widths(points, spec), [0.6, 0.6, 0.75, 1.0])
    pair = np.array([[100.0, 100.0], [100.0, 103.0]])
    sigma = np.array([1.0, 0.6])
    # Pixel 101.7 lies nearer the narrow site, yet the wide one gives the larger value there.
    heat = fine_target(pair, sigma)
    assert heat[102, 102] == pytest.approx(max(math.exp(-(4 + 4) / 2), math.exp(-(4 + 1) / 0.72)), abs=1e-7)


def test_sigma_one_matches_the_pinned_builder() -> None:
    points = np.random.default_rng(0).uniform(15, 240, (300, 2))
    pinned = build_targets(points, 2.0, np.empty((0, 2)), 1, 1.0)["heatmap_lv0"][0]
    # The pinned builder leaves out values below about 1e-5; the oracle above bounds this one at 5e-7.
    assert np.abs(fine_target(points, np.ones(300)) - pinned).max() < 1e-5


@pytest.mark.parametrize("name", ["B0", "A1", "A2"])
def test_only_the_fine_target_differs_and_the_reference_loss_is_shared(tmp_path: Path, name: str) -> None:
    s = tiny_round5(tmp_path)
    base, _ = batch_of(s, "B0")
    batch, _ = batch_of(s, name)
    for key in base:
        assert torch.equal(base[key], batch[key])
    assert ("fine" in batch) == (name != "B0")
    torch.manual_seed(1)
    out = {"heatmaps": tuple(torch.randn(2, 1, 256 >> k, 256 >> k, requires_grad=True) for k in range(4)),
           "flow": torch.randn(2, 3, 256, 256, requires_grad=True)}
    den = denominators(batch, 4)
    pinned = spotiflow_loss(out, base, 10.0, 0.01, 0.0, 1e-6, den)
    parts = detector_loss(out, batch, den, 10.0, 0.01)
    leaves = [*out["heatmaps"], out["flow"]]
    expected = torch.autograd.grad(pinned["loss"], leaves, retain_graph=True)
    actual = torch.autograd.grad(parts["loss"], leaves)
    assert parts["reference"].item() == pytest.approx(pinned["loss"].item(), rel=1e-6)
    for lv in range(4):
        assert actual[lv].abs().sum() > 0
        if name == "B0" or lv > 0:
            assert torch.equal(actual[lv], expected[lv])
    assert torch.equal(actual[4], expected[4])
    if name == "B0":
        assert parts["loss"].item() == pinned["loss"].item()
    else:
        assert not torch.equal(actual[0], expected[0])


def test_microbatches_add_up_to_the_whole_batch(tmp_path: Path) -> None:
    from bragg_spotiflow.loss import merge_denominators

    s = tiny_round5(tmp_path)
    batch, _ = batch_of(s, "A1", n=4)
    torch.manual_seed(0)
    maps = [torch.randn(4, 1, 256 >> k, 256 >> k) for k in range(4)]
    flow = torch.randn(4, 3, 256, 256)
    whole = detector_loss({"heatmaps": maps, "flow": flow}, batch, denominators(batch, 4), 10.0, 0.01)["loss"]
    halves = [{k: v[i:i + 2] for k, v in batch.items()} for i in (0, 2)]
    den = merge_denominators([denominators(h, 4) for h in halves])
    total = sum(detector_loss({"heatmaps": [m[i:i + 2] for m in maps], "flow": flow[i:i + 2]}, h, den, 10.0, 0.01)
                ["loss"] for i, h in zip((0, 2), halves, strict=True))
    assert total.item() == pytest.approx(whole.item(), rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# Measured statistics
# ---------------------------------------------------------------------------------------------------------------------


def test_template_registration() -> None:
    footprint, rim = template(disk(5.0), 0.5, 2.0)
    assert np.abs(footprint.mean(axis=0)).max() < 1e-12 and (np.hypot(*footprint.T) <= 5.6).all()
    assert (np.hypot(*rim.T) > np.hypot(*footprint.T).max() - 1).all()
    assert not {tuple(p) for p in footprint.tolist()} & {tuple(p) for p in rim.tolist()}
    with pytest.raises(ValueError, match="origin"):
        template(disk(5.0, (100.0, 100.0)), 0.5, 2.0)
    with pytest.raises(ValueError, match="centered"):
        template(disk(5.0, (130.0, 128.0)), 0.5, 2.0)


def test_intensity_and_contrast_from_first_principles() -> None:
    kernels = tiny_kernels()
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 0.5, (256, 256)).astype(np.float32)
    window = log_window(raw, kernels.offset, kernels.ceiling)
    np.testing.assert_allclose(invert_window(window, kernels.offset, kernels.ceiling), raw, atol=2e-6)
    for angle in RADII:
        geometry = geometric_mask(float(angle))
        rows, cols = rng.integers(0, 256, (2, 400))
        value = kernels.at(window, angle, rows, cols)
        for k in range(0, 400, 7):
            near = [(rows[k] + a, cols[k] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
            inside = [p for p in near if 0 <= p[0] < 256 and 0 <= p[1] < 256 and geometry[p]]
            assert value["valid_I"][k] == (len(inside) == 9)
            if len(inside) == 9:
                assert value["I"][k] == pytest.approx(np.mean([raw[p] for p in near]), abs=2e-6)
            else:
                assert np.isnan(value["I"][k])
            parts = []
            for offsets in (kernels.disks[angle], kernels.rims[angle]):
                spots = [(rows[k] + a, cols[k] + b) for a, b in offsets]
                spots = [p for p in spots if 0 <= p[0] < 256 and 0 <= p[1] < 256 and geometry[p]]
                parts.append((len(spots) / len(offsets), np.mean([raw[p] for p in spots]) if spots else np.nan))
            good = min(parts[0][0], parts[1][0]) >= 0.8 and geometry[rows[k], cols[k]]
            assert value["valid_C"][k] == good
            if good:
                assert value["C"][k] == pytest.approx(parts[0][1] - parts[1][1], abs=2e-6)


def test_ranks_classes_and_saving(tmp_path: Path) -> None:
    kernels = tiny_kernels()
    assert kernels.rank("I", 1, np.array([0.0, 0.5, 2.0, np.nan])).tolist()[:3] == [0.0, 0.5, 1.0]
    assert kernels.rank("I", 1, np.array([kernels.threshold("I", 1, 0.9)]))[0] >= 0.9
    value = {"I": np.array([0.9001, 0.8999, 0.9901, np.nan]), "C": np.array([0.06, 0.05, np.nan, 0.95]),
             "valid_I": np.array([True, True, True, False]), "valid_C": np.array([True, True, False, True])}
    out = classes(kernels, np.array([1, 2, 4, 1]), value)
    assert out["bright"].tolist() == [True, False, True, False]
    assert out["brightest"].tolist() == [False, False, True, False]
    assert out["bright_C"].tolist() == [False, False, False, True]
    assert out["visible"].tolist() == [True, False, False, True]
    kernels.save(tmp_path / "k.npz")
    back = type(kernels).load(tmp_path / "k.npz")
    assert back.visible == kernels.visible and all(np.array_equal(back.rims[a], kernels.rims[a]) for a in RADII)
    assert weighted_quantile(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 8.0]), 0.5) == 2.0


# ---------------------------------------------------------------------------------------------------------------------
# Bright-error penalty
# ---------------------------------------------------------------------------------------------------------------------


def test_extra_weight_steps() -> None:
    steps = load_settings().r5["penalty"]["steps"]
    rank = np.array([0.0, 0.7499, 0.75, 0.8999, 0.90, 0.9899, 0.99, 1.0])
    assert extra_weight(rank, np.ones(8), steps).tolist() == [0, 0, 1, 1, 2, 2, 4, 4]
    assert extra_weight(rank, np.zeros(8), steps).tolist() == [0, 0, 0.5, 0.5, 1, 1, 2, 2]
    assert accepted_margin(0.01) == pytest.approx(3.0349, abs=1e-4)


def slow_eligible(s, kernels, logit, flow, window, target, accepted, unresolved, angle):
    """Eligible anchors from the full decoder and explicit loops over every site."""
    table = spotiflow_maxima(logit, flow, np.zeros_like(logit), geometric_mask(float(angle)), (2.0,), 1.0, 2**0.5)
    near = near_duplicates(table["row"], table["col"], 1.0)
    out = {}
    value = kernels.at(window, angle, table["anchor_row"], table["anchor_col"])
    for k in range(len(table["score"])):
        r, c = int(table["anchor_row"][k]), int(table["anchor_col"][k])
        if table["score"][k] < 0.01 or near[k] or target[r, c] >= 0.01:
            continue
        if not (value["valid_I"][k] and value["valid_C"][k]):
            continue
        spots = [(r, c), (float(table["row"][k]), float(table["col"][k]))]
        if any(math.dist(p, q) <= accepted_margin(0.01) for p in spots for q in accepted):
            continue
        if any(math.dist(p, q) <= 2.0 for p in spots for q in unresolved):
            continue
        ranks = [kernels.rank(n, angle, value[n][k:k + 1]) for n in ("I", "C")]
        out[r, c] = float(extra_weight(*ranks, s.r5["penalty"]["steps"])[0])
    return out


@pytest.mark.parametrize("quantized", [False, True])
def test_mining_equals_full_extraction(tmp_path: Path, quantized: bool) -> None:
    s, kernels = tiny_round5(tmp_path), tiny_kernels()
    batch, labels = batch_of(s, "B1", n=3, extra=np.array([[90.0, 90.0]]))
    torch.manual_seed(5)
    logit = torch.nn.functional.avg_pool2d(torch.randn(3, 1, 256, 256), 3, 1, 1)[:, 0] * 3
    if quantized:
        logit = torch.round(logit * 2) / 2                         # equal neighbors form plateaus
    flow = torch.nn.functional.normalize(torch.randn(3, 3, 256, 256), dim=1)
    # Bright backgrounds, so that ranks span the steps.
    batch["img"] = torch.from_numpy(log_window(np.random.default_rng(1).uniform(0, 2, (3, 1, 256, 256))
                                               .astype(np.float32), kernels.offset, kernels.ceiling))
    miner = Miner(s, kernels, "cpu")
    found = miner.eligible(logit, flow, batch)
    assert any(f["fallback"] for f in found) == quantized
    for i in range(3):
        a, b = batch["accepted_offsets"][i:i + 2]
        c, d = batch["unresolved_offsets"][i:i + 2]
        expected = slow_eligible(s, kernels, logit[i].numpy(), flow[i].numpy(), batch["img"][i, 0].numpy(),
                                 batch["heatmap_lv0"][i, 0].numpy(), batch["accepted"][a:b].numpy(),
                                 batch["unresolved"][c:d].numpy(), int(batch["angle"][i]))
        got = dict(zip(zip(found[i]["row"].tolist(), found[i]["col"].tolist(), strict=True), found[i]["extra"],
                       strict=True))
        assert got.keys() == expected.keys() and len(got) > 20
        assert all(got[k] == pytest.approx(expected[k], abs=2e-3) for k in got)
    assert labels.cache is not None


def test_penalty_weights_loss_and_gradients(tmp_path: Path) -> None:
    s, kernels = tiny_round5(tmp_path), tiny_kernels()
    batch, _ = batch_of(s, "B1", n=2)
    batch["img"] = torch.from_numpy(log_window(np.random.default_rng(1).uniform(0, 2, (2, 1, 256, 256))
                                               .astype(np.float32), kernels.offset, kernels.ceiling))
    torch.manual_seed(2)
    maps = [torch.randn(2, 1, 256 >> k, 256 >> k, requires_grad=True) for k in range(4)]
    flow = torch.randn(2, 3, 256, 256, requires_grad=True)
    miner = Miner(s, kernels, "cpu")
    keys = {"seed": 0, "epoch": 2, "update": 9}
    extra, stats = miner.weights(maps[0][:, 0], flow, batch, permute=False, **keys)
    control, stats_c = miner.weights(maps[0][:, 0], flow, batch, permute=True, **keys)
    again, _ = miner.weights(maps[0][:, 0], flow, batch, permute=True, **keys)
    assert torch.equal(control, again) and not torch.equal(control, extra)
    assert stats["nonzero"] > 0 and stats == pytest.approx(stats_c)
    for i in range(2):
        assert torch.equal(extra[i][extra[i] > 0].sort().values, control[i][control[i] > 0].sort().values)
    assert 0 < extra.max() <= 4
    den = denominators(batch, 4)
    plain = detector_loss({"heatmaps": maps, "flow": flow}, batch, den, 10.0, 0.01)
    parts = detector_loss({"heatmaps": maps, "flow": flow}, batch, den, 10.0, 0.01, extra)
    assert parts["base"].item() == plain["loss"].item()
    grad = torch.autograd.grad(parts["increment"], [*maps, flow], allow_unused=True)
    assert all(g is None for g in grad[1:])
    assert torch.equal(grad[0] != 0, extra != 0) and torch.isfinite(grad[0]).all()
    # The same logits give both arms the same added weight: every selected pixel already has weight 11.
    z = maps[0].detach()
    assert (z[extra > 0] >= 0.01).all()
    disabled = detector_loss({"heatmaps": maps, "flow": flow}, batch, den, 10.0, 0.01, torch.zeros_like(extra))
    assert disabled["loss"].item() == plain["loss"].item()


def test_bright_true_positive_and_protected_sites_get_nothing(tmp_path: Path) -> None:
    s, kernels = tiny_round5(tmp_path), tiny_kernels()
    free = np.array([200.0, 60.0])
    batch, _ = batch_of(s, "B1", n=1, extra=free[None])
    batch["img"] = torch.ones(1, 1, 256, 256)
    site = batch["accepted"][0].round().long()
    unresolved = batch["unresolved"][0].round().long()
    logit = torch.full((1, 256, 256), -5.0)
    for r, c in (site, unresolved, torch.tensor([200, 63])):       # exactly 3 px from a two-map site
        logit[0, r, c] = 8.0
    flow = torch.zeros(1, 3, 256, 256)
    flow[:, 0] = 1.0
    found = Miner(s, kernels, "cpu").eligible(logit, flow, batch)[0]
    assert len(found["row"]) == 0
    assert permuted(np.array([3.0]), 0, 1, 2, 3, "x").tolist() == [3.0]
    assert permuted(np.empty(0), 0, 1, 2, 3, "x").size == 0
    rows, _, _ = local_maxima_sites(logit[0].numpy(), geometric_mask(float(batch["angle"][0])))
    assert len(rows) >= 3
