"""Routing, conditioning, initialization and buffers of the three detectors; the full Small networks on small images."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from hr_small_helpers import copied, small_batch, tiny_study
from torch import nn

from bragg_spotiflow.hr_small import layers as L
from bragg_spotiflow.hr_small import models as M
from bragg_spotiflow.hr_small.hrformer import TransformerBlock
from bragg_spotiflow.hr_small.hrvmamba import DeformableConv, StateSpaceBlock
from bragg_spotiflow.hr_small.settings import BASE, CHALLENGERS, SYSTEMS, HRStudy, load_study
from bragg_spotiflow.loss import denominators
from bragg_spotiflow.rotated.positions import map_table
from bragg_spotiflow.round4.models import FiLM

ANGLES = torch.tensor([1.0, 2.0, 4.0])


@pytest.fixture(scope="module")
def full() -> dict[str, nn.Module]:
    """The three detectors of the study at their real size."""
    s = load_study()
    return {k: M.build_model(s, k) for k in SYSTEMS}


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    return tiny_study(tmp_path_factory.mktemp("models"))


@pytest.fixture
def kept(full: dict[str, nn.Module]) -> Iterator[dict[str, nn.Module]]:
    """The full detectors; weights, buffers and gradients are put back after the test."""
    before = {k: copied(m.state_dict()) for k, m in full.items()}
    yield full
    for k, m in full.items():
        m.load_state_dict(before[k])
        m.zero_grad(set_to_none=True)
        m.train()


# ------------------------------------------------------------------------------------------------------------- routing


@pytest.mark.parametrize("system", CHALLENGERS)
def test_the_whole_small_network_runs_on_all_four_grids(full: dict[str, nn.Module], system: str) -> None:
    model = full[system].eval()
    found = M.trace(model, torch.rand(1, 1, 64, 64), torch.tensor([2.0]))
    assert found["blocks"] == {"64x64": 14, "32x32": 14, "16x16": 12, "8x8": 4} and sum(found["blocks"].values()) == 44
    assert found["fusions"] == 7 and found["outputs"] == [[64, 64], [32, 32], [16, 16], [8, 8]]
    assert found["dcnv4"] == (44 if system == "hrvmamba_s" else 0)
    kinds = [type(m) for m in model.modules() if isinstance(m, TransformerBlock | StateSpaceBlock)]
    assert len(kinds) == 44 and set(kinds) == {TransformerBlock if system == "hrformer_s" else StateSpaceBlock}
    # No encoder or decoder of the U-Net is left, and the stem keeps the resolution.
    assert not any("_backbone" in k or "unet" in type(m).__name__.lower() for k, m in model.named_modules())
    assert [m.stride for m in model.backbone.stem if isinstance(m, nn.Conv2d)] == [(1, 1), (1, 1)]
    model.train()


def test_sizes_of_the_three_detectors(full: dict[str, nn.Module]) -> None:
    rows = {k: M.parameter_rows(m) for k, m in full.items()}
    assert {k: (sum(x["parameters"] for x in r), sum(x["parameters"] for x in r if x["deployed"])) for k, r in
            rows.items()} == {"spotiflow": (10072835, 9491331), "hrformer_s": (8580365, 7998861),
                              "hrvmamba_s": (13119251, 12537747)}
    assert all(len(m.net._post.heads) == len(m.net._post.last_convs) == 4 for m in full.values())


@pytest.mark.parametrize("system", SYSTEMS)
def test_both_finest_heads_read_the_same_tensor_and_the_backbone_runs_once(kept: dict[str, nn.Module], system: str
                                                                           ) -> None:
    model, seen, runs = kept[system], {}, []
    handles = [model.net._post.heads[0].register_forward_pre_hook(lambda m, x: seen.update(heat=x[0])),
               model.net._flow.register_forward_pre_hook(lambda m, x: seen.update(flow=x[0])),
               (model.net._backbone if system == BASE else model.backbone).register_forward_hook(
                   lambda *_: runs.append(1))]
    try:
        with torch.no_grad():
            out = model(torch.rand(2, 1, 64, 64), ANGLES[:2])
    finally:
        for h in handles:
            h.remove()
    assert seen["heat"] is seen["flow"] and seen["heat"].shape == (2, 32, 64, 64)
    assert len(runs) == (0 if system == BASE else 1)                 # the U-Net is walked block by block
    assert torch.allclose(out["flow"].norm(dim=1), torch.ones(2, 64, 64), atol=1e-5) and out["flow"].shape[1] == 3
    assert [tuple(z.shape) for z in out["heatmaps"]] == [(2, 1, n, n) for n in (64, 32, 16, 8)]


@pytest.mark.parametrize("system", SYSTEMS)
def test_every_head_trains_the_shared_features(s: HRStudy, system: str) -> None:
    """The finest heatmap, the flow and each auxiliary heatmap send a gradient of their own to the first layer."""
    model = M.build_model(s, system)
    shared = [p for k, p in model.named_parameters() if ("_backbone" if system == BASE else "backbone.") in k]
    out = model(torch.rand(2, 1, 64, 64), ANGLES[:2])
    for term in (*out["heatmaps"], out["flow"][:, 0]):
        first = torch.autograd.grad(term.square().mean(), shared[0], retain_graph=True)[0]
        assert first.isfinite().all() and first.abs().sum() > 0


def test_auxiliary_heatmaps_do_not_move_the_decoded_peaks(s: HRStudy) -> None:
    model = M.build_model(s, "hrvmamba_s").eval()
    x, angle = torch.rand(1, 1, 256, 256), ANGLES[:1]
    with torch.no_grad():
        plain = model(x, angle)
        for k in (1, 2, 3):
            for p in (*model.net._post.heads[k].parameters(), *model.net._post.last_convs[k].parameters()):
                p.add_(torch.randn_like(p))
        changed, deployed = model(x, angle), model(x, angle, supervised=1)
    assert not torch.equal(plain["heatmaps"][1], changed["heatmaps"][1])
    tables = [map_table(torch.cat([o["heatmaps"][0], o["flow"]], 1)[0].numpy(), 1.0, 1.0, 2**0.5) for o in (
        plain, changed, deployed)]
    for t in tables[1:]:
        assert all(np.array_equal(tables[0][k], t[k], equal_nan=True) for k in tables[0])
    assert len(deployed["heatmaps"]) == 1 and torch.equal(deployed["flow"], plain["flow"])


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_first_convolution_sees_the_prepared_image(kept: dict[str, nn.Module], system: str) -> None:
    """All systems get the same tensor; the background remover of the U-Net does nothing."""
    model, seen = kept[system], []
    first = next(m for m in model.modules() if isinstance(m, nn.Conv2d)) if system == BASE else model.backbone.stem[0]
    handle = first.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
    x = torch.rand(1, 1, 64, 64) * 40 - 5
    try:
        with torch.no_grad():
            model(x, ANGLES[:1])
    finally:
        handle.remove()
    assert len(seen) == 1 and torch.equal(seen[0], x)
    if system == BASE:
        assert isinstance(model.net._bg_remover, nn.Identity)


# -------------------------------------------------------------------------------------------------------- initial state


def test_heads_and_angle_input_start_equal_but_apart(full: dict[str, nn.Module]) -> None:
    hashes = [M.matched_hashes(m) for m in full.values()]
    assert hashes[0] == hashes[1] == hashes[2] and set(hashes[0]) == set(M.MATCHED)
    places = [{p.data_ptr() for p in m.parameters()} for m in full.values()]
    assert not places[0] & places[1] and not places[0] & places[2] and not places[1] & places[2]
    again = M.build_model(load_study(), "hrvmamba_s")
    assert M.identity(again) == M.identity(full["hrvmamba_s"])                    # a stream of its own, not the moment
    assert len({m.init_seed for k, m in full.items() if k != BASE}) == 2


@pytest.mark.parametrize("system", CHALLENGERS)
def test_the_published_initialization(full: dict[str, nn.Module], system: str) -> None:
    b = full[system].backbone
    weights = torch.cat([m.weight.detach().flatten() for m in b.modules() if isinstance(m, nn.Conv2d)])
    assert abs(float(weights.std()) - 1e-3) < 1e-5 and abs(float(weights.mean())) < 1e-5
    assert all((m.weight == 1).all() and (m.bias == 0).all() for m in b.modules() if isinstance(m, nn.BatchNorm2d))
    offsets = [m.offsets for m in b.modules() if isinstance(m, DeformableConv)]
    assert all(not m.weight.any() and not m.bias.any() for m in offsets) and len(offsets) == 44 * (
        system == "hrvmamba_s")
    rates = [m.rate for stage in b.stages for x in stage for block in x.branches[0] for m in block.modules()
             if isinstance(m, L.DropPath)]
    assert rates == pytest.approx([0.1 * k / 13 for k in range(14)])


# ---------------------------------------------------------------------------------------------------------------- angle


def test_the_angle_enters_as_its_logarithm(full: dict[str, nn.Module]) -> None:
    for m in full.values():
        assert m.condition.scalar(ANGLES)[:, 0].tolist() == [-1.0, 0.0, 1.0] and m.condition.probe is None
        assert len(m.films) == len(M.SITES) == 3 and all(not f.project.weight.any() for f in m.films.values())


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_three_angle_layers_do_nothing_at_first_and_act_per_image_later(s: HRStudy, system: str) -> None:
    model = M.build_model(s, system).eval()
    x = torch.rand(1, 1, 64, 64).expand(3, 1, 64, 64)
    calls: list[str] = []
    handles = [f.register_forward_hook(lambda *_, k=k: calls.append(k)) for k, f in model.films.items()]
    with torch.no_grad():
        same = model(x, ANGLES)["heatmaps"][0]
        assert torch.allclose(same[0], same[1], atol=1e-5) and torch.allclose(same[0], same[2], atol=1e-5)
        assert sorted(calls) == sorted(M.SITES)                                       # each site exactly once
        for name, film in model.films.items():
            nn.init.normal_(film.project.weight, std=0.5)
            z = model(x, ANGLES)["heatmaps"][0]
            assert float((z[0] - z[1]).norm() / z[1].norm()) > 1e-3, name             # this site alone has an effect
            # An image keeps its own angle, whatever stands beside it.
            alone = torch.cat([model(x[:1], a[None])["heatmaps"][0] for a in ANGLES])
            assert float((z - alone).norm() / z.norm()) < 1e-4
            nn.init.zeros_(film.project.weight)
    for h in handles:
        h.remove()


@pytest.mark.parametrize("system", SYSTEMS)
def test_gradients_of_the_angle_input(s: HRStudy, system: str) -> None:
    """The projections learn from the first update on, the encoder behind them once they are not zero."""
    model = M.build_model(s, system)
    x = torch.rand(2, 1, 64, 64)

    def gradients() -> tuple[float, float]:
        model.zero_grad()
        model(x, ANGLES[1:])["heatmaps"][0].square().mean().backward()
        return tuple(sum(float(p.grad.abs().sum()) for p in part.parameters()) for part in (
            model.films, model.condition))

    films, encoder = gradients()
    assert films > 0 and encoder == 0
    with torch.no_grad():
        for f in model.films.values():
            f.project.weight.add_(0.01)
    assert gradients()[1] > 0


def test_film_is_a_scale_and_a_shift_per_channel() -> None:
    film = FiLM(2, 3)
    x, c = torch.rand(2, 3, 4, 5), torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert torch.equal(film(x, c), x)
    with torch.no_grad():
        film.project.weight[0, 0], film.project.weight[4, 1] = 0.5, 2.0              # gamma of channel 0, beta of 1
    out = film(x, c)
    assert torch.allclose(out[0, 0], 1.5 * x[0, 0]) and torch.equal(out[0, 1:], x[0, 1:])
    assert torch.allclose(out[1, 1], x[1, 1] + 2.0) and torch.equal(out[1, [0, 2]], x[1, [0, 2]])


# -------------------------------------------------------------------------------------------------------------- buffers


@pytest.mark.parametrize("system", CHALLENGERS)
def test_recomputed_blocks_change_neither_gradients_nor_running_statistics(s: HRStudy, system: str) -> None:
    batch, found = small_batch(3), []
    assert denominators(batch, 4)["lv0"] > 0
    for on in (False, True):
        model = M.build_model(s, system)
        M.save_memory(model, on)
        torch.manual_seed(5)                                              # drop path and dropout draw the same numbers
        out = model(batch["img"], batch["angle"])
        (sum(z.square().mean() for z in out["heatmaps"]) + out["flow"][:, 1].mean()).backward()
        found.append((model, torch.random.get_rng_state()))
    (a, x), (b, y) = found
    assert torch.equal(x, y) and any(v.any() for k, v in a.named_buffers() if k.endswith("running_mean"))
    for (k, v), (_, w) in zip(a.named_buffers(), b.named_buffers(), strict=True):
        assert torch.equal(v, w), k
    assert {int(v) for k, v in b.named_buffers() if k.endswith("num_batches_tracked")} == {1}
    for (k, v), (_, w) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert torch.equal(v.grad, w.grad), k


@pytest.mark.parametrize("system", SYSTEMS)
def test_batch_statistics_follow_the_mode(kept: dict[str, nn.Module], system: str, tmp_path: Path) -> None:
    model = kept[system]
    names = [k for k, _ in model.named_buffers() if k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    assert names and all(m.momentum == 0.1 and m.track_running_stats for m in model.modules() if isinstance(
        m, nn.BatchNorm2d))
    x = torch.rand(2, 1, 64, 64)
    before = copied({k: model.get_buffer(k) for k in names})
    with torch.no_grad():
        model.eval()(x, ANGLES[:2])
        assert all(torch.equal(before[k], model.get_buffer(k)) for k in names)
        model.train()(x, ANGLES[:2])
    counts = [int(model.get_buffer(k) - before[k]) for k in names if k.endswith("tracked")]
    assert set(counts) == {1} and any(not torch.equal(before[k], model.get_buffer(k)) for k in names)
    torch.save(model.state_dict(), tmp_path / "state.pt")
    fresh = M.build_model(load_study(), system)
    fresh.load_state_dict(torch.load(tmp_path / "state.pt", weights_only=True))
    assert all(torch.equal(fresh.get_buffer(k), model.get_buffer(k)) for k in names)
    with torch.no_grad():
        a, b = (m.eval()(x, ANGLES[:2])["heatmaps"][0] for m in (model, fresh))
    assert torch.equal(a, b)
