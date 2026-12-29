"""Round B networks, diffusion process, assignment loss and refiners on small known cases (CPU, no real data)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from bragg_spotiflow.decode import flow_offsets
from bragg_spotiflow.round3.maxima import suppressors
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.roundb import arms as A
from bragg_spotiflow.roundb import context as C
from bragg_spotiflow.roundb import diffusion as D
from bragg_spotiflow.roundb import refine as R
from bragg_spotiflow.roundb import setloss as L
from bragg_spotiflow.roundb import setmodel as M
from bragg_spotiflow.roundb.settings import RoundB, load_roundb


@pytest.fixture(scope="module")
def b() -> RoundB:
    torch.set_num_threads(4)
    return load_roundb()


def count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ------------------------------------------------------------------------------------------------------------- context


def test_both_context_arms_start_as_the_reference_and_match_in_size(b: RoundB) -> None:
    x, angle = torch.rand(1, 1, 256, 256), torch.tensor([2.0])
    reference = detector_model(b.a, 0).eval()
    shared, expected = reference.state_dict(), reference(x, angle, None, supervised=4)[0]
    sizes, new = {}, {}
    for kind in ("conv", "attention"):
        model = C.context_model(b, 0, kind).eval()
        out = model(x, angle, None, supervised=4)[0]
        assert torch.equal(out["flow"], expected["flow"])
        assert all(torch.equal(p, q) for p, q in zip(out["heatmaps"], expected["heatmaps"], strict=True))
        state = model.state_dict()
        assert all(torch.equal(state[k], v) for k, v in shared.items())
        sizes[kind] = count(model) - count(reference)
        new[kind] = {k.rpartition(".enter.")[2]: v for k, v in state.items() if ".enter." in k and k not in shared}
    assert abs(sizes["conv"] / sizes["attention"] - 1) < 0.002
    # The feed-forward part is the same in both blocks, so it must not start from two different draws.
    assert new["conv"].keys() == new["attention"].keys() and "weight" in new["conv"]
    assert all(torch.equal(v, new["attention"][k]) for k, v in new["conv"].items())
    again = C.context_model(b, 1, "conv").state_dict()
    assert not any(torch.equal(v, new["conv"]["weight"]) for k, v in again.items() if k.endswith(".enter.weight"))


def test_attention_reaches_every_token_and_the_control_does_not() -> None:
    reach = {}
    for kind in ("conv", "attention"):
        torch.manual_seed(0)
        block = C.ContextBlock(kind, 32, 16, 4, 2, 32.0)
        torch.nn.init.normal_(block.mix.output.weight, std=0.1)
        x = torch.randn(1, 32, 16, 16, requires_grad=True)
        block(x)[0, :, 2, 2].sum().backward()
        reach[kind] = (x.grad[0].abs().sum(dim=0) > 0).nonzero()
    assert len(reach["attention"]) == 256
    assert reach["conv"].max().item() == 4                         # 5 x 5 neighborhood of token (2, 2)


def test_the_position_code_is_the_generic_one_of_token_positions() -> None:
    """It follows from row and column alone: known values, distinct tokens, and no input from any pattern."""
    code = C.sine_position(8, 32, 16.0).double().view(8, 8, 32)
    phase = 2 * np.pi * (3 - 3.5) / 2.0                                          # row 3, shortest period: two tokens
    assert code[3, 6, 0] == pytest.approx(np.sin(phase)) and code[3, 6, 8] == pytest.approx(np.cos(phase))
    assert len(torch.unique(code.flatten(0, 1), dim=0)) == 64


# ----------------------------------------------------------------------------------------------------------- diffusion


@pytest.mark.parametrize("schedule", ["pixel", "cosine"])
def test_perfect_predictions_bring_every_center_home(schedule: str) -> None:
    p = D.Process.build({"schedule": schedule, "sigma_px": [1.0, 64.0], "signal_scale": 2.0})
    clean = torch.rand(2, 50, 2, dtype=torch.float64) * 100 + 78
    noise = torch.randn(clean.shape, dtype=torch.float64) * 0.2                  # no reflection for small noise
    x = p.noisy(clean, torch.ones(2, dtype=torch.float64), noise)
    for now, then in ((1.0, 2 / 3), (2 / 3, 1 / 3)):
        x = p.step(x, clean, now, then)
        assert torch.allclose(x, p.noisy(clean, torch.full((2,), then, dtype=torch.float64), noise))
    a, sigma = p.level(torch.tensor([0.0, 1.0], dtype=torch.float64))
    assert a[0] == 1 and (sigma.tolist() == pytest.approx([1.0, 64.0]) if schedule == "pixel"
                          else a[1] == 0 and sigma.tolist() == pytest.approx([0.0, 63.75]))


def test_centers_stay_inside_and_reflection_keeps_the_middle() -> None:
    p = D.Process("pixel", (1.0, 64.0), 2.0)
    x = p.noisy(torch.zeros(1, 1000, 2), torch.ones(1), torch.randn(1, 1000, 2) * 10)
    assert x.min() >= 0 and x.max() <= D.LAST
    assert D.reflect(torch.tensor([-3.0, 100.0, 256.0, 520.0])).tolist() == [3.0, 100.0, 254.0, 10.0]


def test_padding_keeps_all_sites_and_times_cover_the_three_steps() -> None:
    g = torch.Generator().manual_seed(0)
    sites = [torch.rand(5, 2) * 255, torch.zeros(0, 2), torch.rand(12, 2) * 255]
    slots = D.padded_slots(sites, 8, g)
    assert slots.shape == (3, 8, 2)
    assert (torch.cdist(sites[0], slots[0]).min(dim=1).values == 0).all()        # nothing lost, order shuffled
    assert not torch.equal(slots[0, :5], sites[0])
    assert (torch.cdist(slots[2], sites[2]).min(dim=1).values == 0).all()        # overflow: a subset of the sites
    times = D.training_times(100, 3, g)
    for k in range(3):
        assert ((times[k] >= k / 3) & (times[k] <= (k + 1) / 3)).all()


@pytest.mark.parametrize(("times", "levels"), [([1, 2 / 3, 1 / 3], [64, 16, 4]), ([1, 0.5, 0], [64, 8, 1])])
def test_the_noise_of_the_inference_inputs_follows_from_the_times(b: RoundB, times: list[float], levels: list[float]
                                                                  ) -> None:
    p = D.Process.build(b.cfg["set"]["diffusion"])
    keep, sigma = p.level(torch.tensor(times, dtype=torch.float64))
    assert torch.allclose(sigma, torch.tensor(levels, dtype=torch.float64)) and torch.all(keep == 1)
    # The clean center keeps its full weight at the highest noise, so the start is an assumption, not the exact end.
    noise = torch.randn(20000, 1, 2, generator=torch.Generator().manual_seed(0))
    near = p.noisy(torch.full((20000, 1, 2), 32.0), torch.ones(20000), noise)[..., 0]
    assert float((near < 64).float().mean()) == pytest.approx(0.625, abs=0.015)          # uniform centers: 0.25


def test_start_noise_belongs_to_the_frame_and_not_to_the_batch() -> None:
    p = D.Process("pixel", (1.0, 64.0), 2.0)
    pair, one = D.start_centers(p, 10, [3, 7], "x", 0), D.start_centers(p, 10, [7], "x", 0)
    assert torch.equal(pair[1], one[0]) and not torch.equal(pair[0], pair[1])
    assert not torch.equal(one, D.start_centers(p, 10, [7], "x", 0, draw=1))
    even = D.even_centers(1500)
    cells = torch.histogramdd(even.double(), bins=[10, 10], range=[0.0, 255.0, 0.0, 255.0]).hist
    assert cells.std() < 0.4 * math.sqrt(15)                       # random points scatter by the root of 15 per cell


# ----------------------------------------------------------------------------------------------------------- set model


def test_sampling_equals_grid_sample_and_reads_the_pixel_centers() -> None:
    f, p = torch.rand(2, 5, 32, 32, dtype=torch.float64), torch.rand(2, 7, 2, dtype=torch.float64) * 300 - 20
    grid = (2 * ((p - 3.5) / 8) / 31 - 1).flip(-1)[:, :, None]
    expected = torch.nn.functional.grid_sample(f, grid, align_corners=True, padding_mode="border")[..., 0]
    assert torch.allclose(M.sample(f, p, 8), expected.transpose(1, 2))
    assert torch.allclose(M.sample(f, torch.tensor([[[11.5, 19.5]]] * 2, dtype=torch.float64), 8)[:, 0], f[:, :, 1, 2])


def test_set_arms_share_all_but_the_mixing_and_only_attention_communicates(b: RoundB) -> None:
    start = detector_model(b.a, 5).state_dict()
    models = {k: M.SetDetector(b, k, 0, start).eval() for k in ("D0", "D1", "D2", "D3")}
    state = {k: m.state_dict() for k, m in models.items()}
    for one, other in (("D0", "D2"), ("D1", "D3")):                              # denoising changes no weight
        assert all(torch.equal(v, state[other][k]) for k, v in state[one].items())
    assert all(torch.equal(v, state["D1"][k]) for k, v in state["D0"].items() if ".mix." not in k)
    assert abs(count(models["D0"]) / count(models["D1"]) - 1) < 0.001
    assert not any(k.startswith(("image.net._post", "image.net._flow")) for k in state["D1"])

    x, centers = torch.rand(1, 1, 256, 256), D.even_centers(40)[None]
    for name, talks in (("D0", False), ("D1", True)):
        m = models[name]
        torch.nn.init.normal_(m.confidence.weight, std=0.1)
        with torch.no_grad():
            f = m.features(x, torch.tensor([1.0]))
            logit, _ = m.decode(f, centers, torch.ones(1))
            moved = centers.clone()
            moved[0, 0] += 30.0
            changed = (m.decode(f, moved, torch.ones(1))[0] != logit)[0]
            order = torch.randperm(40)
            assert torch.allclose(m.decode(f, centers[:, order], torch.ones(1))[0], logit[:, order], atol=1e-5)
        assert changed[0] and bool(changed[1:].any()) == talks


def test_a_fresh_decoder_leaves_the_centers_where_they_are(b: RoundB) -> None:
    m, centers = M.SetDetector(b, "D3", 1, detector_model(b.a, 1).state_dict()).eval(), D.even_centers(20)[None]
    logit, out = m.decode(m.features(torch.rand(1, 1, 256, 256), torch.tensor([4.0])), centers, torch.ones(1))
    assert torch.equal(out, centers) and not logit.any()


# ------------------------------------------------------------------------------------------------------------- set loss


def pairs_of(b: RoundB, logit: torch.Tensor, center: torch.Tensor, sites: list[torch.Tensor]) -> L.Pairs:
    return L.finish_assignment(L.start_assignment(logit, center, sites, b.cfg["set"]), "cpu")


def test_the_assignment_is_the_cheapest_and_the_loss_the_written_formula(b: RoundB) -> None:
    logit = torch.tensor([[0.3, -1.0, 2.0, 0.5]])
    center = torch.tensor([[[50.0, 50.0], [51.0, 50.0], [90.0, 90.0], [150.0, 150.0]]])
    site = torch.tensor([[50.9, 50.0], [91.0, 90.0]])
    pairs = pairs_of(b, logit, center, [site])
    p = logit[0].sigmoid().numpy()
    cost = np.linalg.norm(center[0, :, None].numpy() - site[None].numpy(), axis=2) / 2.0 - p[:, None]
    best = min(itertools.permutations(range(4), 2), key=lambda q: cost[q[0], 0] + cost[q[1], 1])
    assert dict(zip(pairs[0][1].tolist(), pairs[0][0].tolist(), strict=True)) == dict(enumerate(best))
    valid = torch.ones(1, 1, 256, 256, dtype=torch.bool)
    valid[0, 0, 150, 150] = False                                                # query 3 is not supervised
    out = L.set_loss(logit, center, [site], valid, pairs, b.cfg["set"])
    y = np.zeros(4)
    y[list(best)] = 1
    bce = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert float(out["confidence"]) == pytest.approx(bce[:3].mean(), abs=1e-6)
    d = np.abs(center[0, list(best)].numpy() - site.numpy()) / 2.0
    smooth = np.where(d < 0.5, d**2 / (2 * 0.5), d - 0.25).sum() / 2
    assert float(out["center"]) == pytest.approx(smooth, abs=1e-6)
    assert (float(out["valid"]), float(out["matched"]), float(out["overflow"])) == (3, 2, 0)


def test_empty_frames_ignored_pixels_and_overflow(b: RoundB) -> None:
    logit, center = torch.zeros(2, 2, requires_grad=True), torch.full((2, 2, 2), 60.0, requires_grad=True)
    valid = torch.zeros(2, 1, 256, 256, dtype=torch.bool)
    none = [torch.zeros(0, 2), torch.zeros(0, 2)]
    out = L.set_loss(logit, center, none, valid, pairs_of(b, logit, center, none), b.cfg["set"])
    out["loss"].backward()
    assert float(out["loss"]) == 0 and not logit.grad.any() and not center.grad.any()
    crowded = [torch.rand(5, 2) * 20 + 50, torch.zeros(0, 2)]
    out = L.set_loss(logit, center, crowded, valid, pairs_of(b, logit, center, crowded), b.cfg["set"])
    # A matched query counts although its pixel is ignored: an accepted site has precedence.
    assert (float(out["matched"]), float(out["overflow"]), float(out["valid"])) == (2, 3, 2)
    far = torch.tensor([[[-5.0, 10.0], [10.0, 256.0]]])
    assert not L.valid_queries(far, torch.ones(1, 1, 256, 256, dtype=torch.bool)).any()
    with pytest.raises(FloatingPointError):
        L.start_assignment(torch.full((1, 2), math.nan), torch.zeros(1, 2, 2), [torch.zeros(1, 2)], b.cfg["set"])


def test_duplicates_are_pushed_down(b: RoundB) -> None:
    logit = torch.zeros(1, 2, requires_grad=True)
    center, site = torch.tensor([[[60.0, 60.0], [60.2, 60.0]]]), [torch.tensor([[60.0, 60.0]])]
    valid = torch.ones(1, 1, 256, 256, dtype=torch.bool)
    L.set_loss(logit, center, site, valid, pairs_of(b, logit, center, site), b.cfg["set"])["loss"].backward()
    assert logit.grad[0, 0] < 0 < logit.grad[0, 1]


def test_real_valued_suppression_equals_the_decoder_on_pixels() -> None:
    rng = np.random.default_rng(0)
    sites = np.unique(rng.integers(20, 60, (300, 2)), axis=0)
    r, c = rng.permutation(sites).T
    assert np.array_equal(A.suppress_points(r.astype(float), c.astype(float), 3.0), suppressors(r, c, 3.0))
    table = A.center_table(np.array([1.0, 3.0, 2.0, 9.0, 9.0, 9.0]), np.array(
        [[60.0, 60.0], [60.4, 61.0], [80.0, 80.0], [128.0, 128.0], [-0.6, 40.0], [np.nan, 1.0]]), 1.0)
    assert table["score"].tolist() == [3.0, 2.0, 1.0]                            # beam, outside and NaN are gone
    assert table["suppressor_2"].tolist() == [-1, -1, 0] and table["anchor_row"].tolist() == [60, 80, 60]


# -------------------------------------------------------------------------------------------------------------- refiner


def test_the_sphere_round_trip_agrees_with_the_decoder() -> None:
    d = (torch.rand(200, 2, dtype=torch.float64) - 0.5) * 2
    v = R.to_sphere(d, 1.0)
    assert torch.allclose(v.norm(dim=1), torch.ones(200, dtype=torch.float64))
    assert torch.allclose(R.from_sphere(v, 1.0), d)
    flow = v.T.numpy().reshape(3, 200, 1).astype(np.float32)
    offset, status = flow_offsets(flow, np.arange(200), np.zeros(200, int), 1.0, math.sqrt(2))
    assert not status.any() and np.allclose(offset, d.numpy(), atol=1e-5)         # same axis order as Spotiflow


def test_chord_and_angle_are_the_stated_functions_of_the_pixel_error() -> None:
    pole = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    d = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.6, 0.8], [0.0, 2.0]], dtype=torch.float64)
    v, r = R.to_sphere(d, 1.0), d.norm(dim=1)
    angle, chord = R.angle_between(v, pole.expand(4, -1)), R.length(v - pole)
    assert torch.allclose(angle, 2 * torch.atan(r), atol=1e-5)
    assert torch.allclose(chord, 2 * torch.sin(angle / 2), atol=1e-5)
    # One pixel is worth 2 / (1 + r^2) radians: at 2 px only a fifth of its value at the center.
    step = R.angle_between(R.to_sphere(torch.tensor([[0.0, 2.001]], dtype=torch.float64), 1.0), v[3:]) / 0.001
    assert float(step) == pytest.approx(2 / 5, rel=1e-2)


@pytest.mark.parametrize("kind", ["offset", "flow_l1", "flow_chord", "flow_geodesic"])
def test_refiners_start_neutral_learn_a_shift_and_keep_finite_gradients(b: RoundB, kind: str) -> None:
    cfg = b.cfg["refine"]
    torch.manual_seed(0)
    refiner = R.Refiner(kind, 4, cfg, "test", 0)
    patches, center = torch.randn(32, 4, 9, 9), torch.full((32, 2), 100.0)
    moved, status = R.corrected(kind, refiner(patches), center, cfg)
    assert torch.equal(moved, center) and not status.any()
    # The target of a perfect detection sits exactly on the prediction, where naive norms have no gradient.
    R.refine_loss(kind, refiner(patches), torch.zeros(32, 2), cfg).backward()
    assert all(torch.isfinite(p.grad).all() for p in refiner.parameters() if p.grad is not None)
    target = torch.tensor([[0.4, -0.7]]).expand(32, 2)
    optimizer = torch.optim.Adam(refiner.parameters(), lr=3e-3)
    for _ in range(300):
        optimizer.zero_grad()
        R.refine_loss(kind, refiner(patches), target, cfg).backward()
        optimizer.step()
    moved, _ = R.corrected(kind, refiner(patches), center, cfg)
    assert torch.allclose(moved - center, target, atol=0.05)


@pytest.mark.parametrize("kind", ["flow_l1", "flow_chord", "flow_geodesic"])
def test_flow_refiners_survive_the_far_pole_and_vectors_without_a_direction(b: RoundB, kind: str) -> None:
    cfg = b.cfg["refine"]
    # Zero, tiny, on the far pole, next to it, exact, and a correction beyond the limit, normalized as in the network.
    raw = torch.tensor([[0.0, 0, 0], [1e-20, 0, 0], [-1, 0, 0], [-1, 1e-6, 0], [1, 0, 0], [-0.6, -0.8, 0]],
                       requires_grad=True)
    target = torch.tensor([[0.3, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.5, 0.0]])
    loss = R.refine_loss(kind, R.unit(raw), target, cfg)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
    moved, status = R.corrected(kind, R.unit(raw).detach(), torch.full((6, 2), 100.0), cfg)
    assert torch.isfinite(moved).all() and (moved - 100).norm(dim=1).max() <= 2.0 + 1e-4
    assert (status[2:4] != R.REFINED).all() and torch.equal(moved[2:4], torch.full((2, 2), 100.0))


def test_unusable_corrections_fall_back(b: RoundB) -> None:
    cfg, center = b.cfg["refine"], torch.tensor([[100.0, 100.0], [100.0, 100.0], [0.5, 9.0], [50.0, 50.0]])
    out = torch.tensor([[-1.0, 0.0, 0.0], [math.nan, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    moved, status = R.corrected("flow_l1", out, center, cfg)
    assert torch.equal(moved, center) and status.tolist() == [R.NOT_FINITE, R.NOT_FINITE, R.OUTSIDE, R.REFINED]
    assert R.corrected("offset", torch.tensor([[2.5, 0.0]]), center[:1], cfg)[1].tolist() == [R.TOO_LONG]
    assert float(R.refine_loss("offset", torch.zeros(0, 2), torch.zeros(0, 2), cfg)) == 0


def test_patches_are_centered_on_the_prediction() -> None:
    row, col = torch.meshgrid(torch.arange(256.0), torch.arange(256.0), indexing="ij")
    maps = torch.stack([torch.stack([row, col]), torch.stack([row + 1000, col])])
    owner, center = torch.tensor([0, 1, 1]), torch.tensor([[20.25, 30.5], [40.0, 50.0], [60.75, 70.0]])
    p = R.cut_patches(maps, owner, center, 9)
    assert torch.allclose(p[:, :, 4, 4], center + torch.tensor([[0.0, 0], [1000, 0], [1000, 0]]), atol=1e-3)
    assert torch.allclose(p[0, 0, 5, 4] - p[0, 0, 4, 4], torch.tensor(1.0)) and p[0, 1, 4, 5] - p[0, 1, 4, 4] == 1.0
