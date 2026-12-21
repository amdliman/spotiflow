"""Loss parity and masking, trainable layers, pairing of initializations and example order, tiny overfit, resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from bragg_spotiflow.config import Layout
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.loss import denominators, merge_denominators, spotiflow_loss
from bragg_spotiflow.model import build_model, random_model, state_sha256, stream_seed
from bragg_spotiflow.targets import build_targets, collate
from bragg_spotiflow.train import epoch_order, lr_at

UNUSED_PREFIXES = ("_post.heads.4.", "_post.last_convs.4.")


def make_batch(n: int, seed: int, ignore: bool = True, empty_last: bool = True, image: str = "random",
               points: list[np.ndarray] | None = None) -> dict[str, torch.Tensor]:
    """A collated batch with A7-like centers, ignore pixels and (optionally) an empty last frame.

    ``points``, when given, receives each frame's centers.
    """
    rng = np.random.default_rng(seed)
    sites = np.argwhere(geometric_mask(2.0))
    items = []
    for i in range(n):
        k = 0 if (empty_last and i == n - 1) else 15
        pts = sites[rng.choice(len(sites), k, replace=False)] + rng.uniform(-0.45, 0.45, (k, 2))
        if points is not None:
            points.append(pts)
        ign = sites[rng.choice(len(sites), 300, replace=False)] if ignore else np.empty((0, 2), np.int64)
        t = build_targets(pts, 2.0, ign, 4, 1.0)
        if image == "random":
            img = rng.random((1, 256, 256), dtype=np.float32)
        else:                                          # learnable: spots drawn where the centers are
            img = (0.05 * rng.random((1, 256, 256)) + t["heatmap_lv0"]).astype(np.float32)
        t["img"] = img
        items.append({key: torch.from_numpy(v) for key, v in t.items()})
    return collate(items)


@pytest.fixture(scope="module")
def model(cfg: dict[str, Any], weights_available: bool) -> torch.nn.Module:
    return random_model(cfg, 123).eval()


def test_parity_with_upstream_on_all_valid_batch(cfg: dict[str, Any], model: torch.nn.Module) -> None:
    from spotiflow.model.trainer import SpotiflowTrainingConfig as TC
    from spotiflow.model.trainer import SpotiflowTrainingWrapper

    batch = make_batch(3, 0, ignore=False, empty_last=False)
    for lv in range(4):
        batch[f"valid_lv{lv}"] = torch.ones_like(batch[f"valid_lv{lv}"])
    wrapper = SpotiflowTrainingWrapper(model, TC(pos_weight=cfg["loss"]["pos_weight"]))
    up = wrapper._common_step(batch)
    mine = spotiflow_loss(model(batch["img"]), batch, cfg["loss"]["pos_weight"], cfg["loss"]["positive_threshold"],
                          0.0, cfg["loss"]["dice_eps"])
    for a, b in ((mine["base"], up["loss"]), (mine["flow"], up["loss_flow"]), (mine["heatmap"], up["loss_heatmap"])):
        assert float(a) == pytest.approx(float(b), rel=1e-6)
    g_up = torch.autograd.grad(up["loss"], list(model.parameters()), allow_unused=True)
    g_me = torch.autograd.grad(mine["loss"], list(model.parameters()), allow_unused=True)
    for a, b in zip(g_me, g_up, strict=True):
        assert (a is None) == (b is None)
        if a is not None:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-8)


def test_dice_zero_equals_base_gradients(cfg: dict[str, Any], model: torch.nn.Module) -> None:
    batch = make_batch(2, 1)
    lc = cfg["loss"]
    out = model(batch["img"])
    parts = spotiflow_loss(out, batch, lc["pos_weight"], lc["positive_threshold"], 0.0, lc["dice_eps"])
    params = list(model.parameters())
    g0 = torch.autograd.grad(parts["loss"], params, retain_graph=True, allow_unused=True)
    g1 = torch.autograd.grad(parts["base"], params, allow_unused=True)
    for a, b in zip(g0, g1, strict=True):
        if a is not None:
            assert torch.equal(a, b)


@pytest.mark.parametrize("dice", [0.0, 0.5])
def test_invalid_outputs_receive_no_gradient(cfg: dict[str, Any], model: torch.nn.Module, dice: float) -> None:
    batch = make_batch(2, 2)
    lc = cfg["loss"]
    out = model(batch["img"])
    for t in [*out["heatmaps"][:4], out["flow"]]:
        t.retain_grad()
    spotiflow_loss(out, batch, lc["pos_weight"], lc["positive_threshold"], dice, lc["dice_eps"])["loss"].backward()
    for lv in range(4):
        g, v = out["heatmaps"][lv].grad, batch[f"valid_lv{lv}"].bool()
        assert torch.all(g[~v] == 0) and torch.any(g[v] != 0)
    g, v = out["flow"].grad, batch["valid_lv0"].bool().expand_as(out["flow"])
    assert torch.all(g[~v] == 0) and torch.any(g[v] != 0)


def test_all_intended_layers_train(cfg: dict[str, Any], weights_available: bool) -> None:
    m = random_model(cfg, 5).train()
    assert all(p.requires_grad for p in m.parameters())
    batch = make_batch(2, 3)
    lc = cfg["loss"]
    spotiflow_loss(m(batch["img"]), batch, lc["pos_weight"], lc["positive_threshold"], 0.5, lc["dice_eps"])[
        "loss"].backward()
    unused = sorted(n for n, p in m.named_parameters() if p.grad is None)
    assert unused and all(n.startswith(UNUSED_PREFIXES) for n in unused)   # the unsupervised coarsest head only
    for name, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    flow_grads = [p.grad.abs().sum() for n, p in m.named_parameters() if "flow" in n and p.grad is not None]
    assert flow_grads and all(g > 0 for g in flow_grads)


def test_accumulation_equals_full_batch(cfg: dict[str, Any], model: torch.nn.Module) -> None:
    batch = make_batch(4, 4)
    lc = cfg["loss"]
    full = spotiflow_loss(model(batch["img"]), batch, lc["pos_weight"], lc["positive_threshold"], 0.5,
                          lc["dice_eps"])["loss"]
    halves = [{k: v[i:i + 2] for k, v in batch.items()} for i in (0, 2)]
    den = merge_denominators([denominators(h, 4) for h in halves])
    acc = sum(spotiflow_loss(model(h["img"]), h, lc["pos_weight"], lc["positive_threshold"], 0.5, lc["dice_eps"],
                             den)["loss"] for h in halves)
    assert float(acc) == pytest.approx(float(full), rel=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# Pairing and schedule
# ---------------------------------------------------------------------------------------------------------------------


def test_paired_initializations(cfg: dict[str, Any], weights_available: bool) -> None:
    hashes = {}
    for cid in ("A1", "A2", "B1", "B2", "C1", "C2"):
        for seed in (0, 1):
            m, info = build_model(cfg, cfg["configurations"][cid]["init"], seed)
            hashes[cid, seed] = info["state_sha256"]
            assert info["state_sha256"] == state_sha256(m)
    for seed in (0, 1):
        for a, b in (("A1", "A2"), ("B1", "B2"), ("C1", "C2")):
            assert hashes[a, seed] == hashes[b, seed]
    assert hashes["A1", 0] == hashes["A1", 1] and hashes["B1", 0] == hashes["B1", 1]
    assert hashes["C1", 0] != hashes["C1", 1]
    assert len({hashes["A1", 0], hashes["B1", 0], hashes["C1", 0]}) == 3


def test_example_order_is_paired_and_independent_of_init_stream(cfg: dict[str, Any]) -> None:
    a = epoch_order(cfg, 0, 3, 1000)
    assert np.array_equal(a, epoch_order(cfg, 0, 3, 1000))
    assert not np.array_equal(a, epoch_order(cfg, 1, 3, 1000))
    assert not np.array_equal(a, epoch_order(cfg, 0, 4, 1000))
    assert len(a) == (1000 // cfg["train"]["effective_batch"]) * cfg["train"]["effective_batch"]
    assert stream_seed(cfg["experiment_id"], 0, "order", 0) != stream_seed(cfg["experiment_id"], 0, "init", "random")


def test_cosine_schedule_endpoints(cfg: dict[str, Any]) -> None:
    assert lr_at(cfg, 0, 100) == pytest.approx(cfg["train"]["lr"])
    assert lr_at(cfg, 99, 100) == pytest.approx(cfg["train"]["min_lr"])
    assert lr_at(cfg, 50, 101) == pytest.approx(0.5 * (cfg["train"]["lr"] + cfg["train"]["min_lr"]))


def test_tiny_overfit(cfg: dict[str, Any], weights_available: bool) -> None:
    """From random weights, a few updates on one frame fit both heads and rank the true centers first.

    The total loss cannot reach 0: BCE on soft (sigma 1) targets has an entropy floor and Soft Dice on soft targets
    stays positive even at ``p = y``. The criteria are therefore relative.
    """
    from bragg_spotiflow.decode import decode_frame
    from bragg_spotiflow.matching import ranked_match

    pts: list[np.ndarray] = []
    batch = make_batch(1, 7, ignore=False, empty_last=False, image="spots", points=pts)
    m, _ = build_model(cfg, "random", 0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    lc = cfg["loss"]
    first = last = None
    # 60 updates: at 30 the recovered fraction varied 0.6-1.0 with the CPU thread count; from 45 on it was 1.0 for
    # 1-16 threads.
    for _ in range(60):
        opt.zero_grad()
        parts = spotiflow_loss(m(batch["img"]), batch, lc["pos_weight"], lc["positive_threshold"], 0.5,
                               lc["dice_eps"])
        parts["loss"].backward()
        opt.step()
        first = first or {k: float(v) for k, v in parts.items()}
        last = {k: float(v) for k, v in parts.items()}
    assert last["heatmap"] < 0.1 * first["heatmap"] and last["flow"] < 0.1 * first["flow"]
    m.eval()
    with torch.no_grad():
        out = m(batch["img"])
    cand = decode_frame(out["heatmaps"][0][0, 0].numpy(), out["flow"][0].numpy(), geometric_mask(2.0), 3.0, 1.0)
    top = np.stack([cand["refined_row"], cand["refined_col"]], axis=1)[: len(pts[0])].astype(np.float64)
    ri, d = ranked_match(top, pts[0], 1.0)
    assert (ri >= 0).mean() >= 0.8, (ri, d)


# ---------------------------------------------------------------------------------------------------------------------
# Interruption (real frames from the smoke root)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.data
def test_interrupted_equals_uninterrupted(cfg: dict[str, Any], tmp_path: Path, weights_available: bool) -> None:
    from bragg_spotiflow.benchmark import smoke_config
    from bragg_spotiflow.train import FitSpec, run_fit

    scfg = smoke_config(cfg)
    scfg["train"] |= {"num_workers": 0, "checkpoint_every_updates": 1}
    layout = Layout.from_config(scfg)
    if not layout.manifest_path.is_file():
        pytest.skip("run `python -m bragg_spotiflow smoke` first (builds the smoke root)")
    spec = FitSpec.from_config(scfg, "C2", 0)
    # 8 frames at batch 4 = 2 updates per epoch: pauses fall mid-epoch (1) and after an epoch boundary (5).
    kw = {"train_subset": 8, "decode_workers": 1}
    u = int(scfg["train"]["updates"])
    full = run_fit(scfg, layout, spec, "cpu", u, out_dir=tmp_path / "full", **kw)
    for stop in (1, 5):
        paused = run_fit(scfg, layout, spec, "cpu", u, out_dir=tmp_path / "split", max_updates=stop, **kw)
        assert paused == {"status": "paused", "update": stop}
    resumed = run_fit(scfg, layout, spec, "cpu", u, out_dir=tmp_path / "split", **kw)
    assert resumed["final_state_sha256"] == full["final_state_sha256"]
    assert resumed["final_val_subset"] == full["final_val_subset"]
    timing = [c for c in pd.read_csv(tmp_path / "full" / "history.csv").columns if "seconds" in c]
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "full" / "history.csv").drop(columns=timing),
                                  pd.read_csv(tmp_path / "split" / "history.csv").drop(columns=timing))
    assert json.loads((tmp_path / "split" / "fit.json").read_text())["signature"] == full["signature"]
    assert not (tmp_path / "split" / "resume.pt").exists()


# ---------------------------------------------------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------------------------------------------------


def test_budget_arithmetic_known_answer() -> None:
    from bragg_spotiflow.benchmark import updates_for_budget

    # 9000 s for 12 fits: 750 - 60 overhead - 4 x 15 x 1.15 validation = 621 s at 0.15 x 1.15 s per update.
    assert updates_for_budget(9000, 12, 4, 0.15, 15, 60, 1.15) == 3600
    assert updates_for_budget(100, 12, 4, 0.15, 15, 60, 1.15) == 0
    # The chosen count is the largest whose predicted cost fits the available time.
    u = updates_for_budget(10_000, 12, 4, 0.0937, 11.3, 60, 1.15)
    cost = lambda n: 12 * (60 + 1.15 * (4 * 11.3 + n * 0.0937))  # noqa: E731
    assert cost(u) <= 10_000 < cost(u + 1)


def test_learning_curve_points_and_validation_subset(cfg: dict[str, Any]) -> None:
    from bragg_spotiflow.train import validation_points, validation_subset

    assert validation_points(4000, 3) == [1333, 2667, 4000]
    assert validation_points(2, 3) == [1, 2]
    frames = pd.DataFrame({"frame_id": [f"f{i}" for i in range(900)], "alpha_mrad": np.repeat([1, 2, 4], 300)})
    k = int(cfg["train"]["validation_subset_per_angle"])
    pos = validation_subset(cfg, frames)
    assert len(pos) == 3 * k and np.all(np.diff(pos) > 0)
    assert all((frames["alpha_mrad"].to_numpy()[pos] == a).sum() == k for a in (1, 2, 4))
    # Chosen by frame identity, not by position in the table.
    shuffled = frames.sample(frac=1.0, random_state=0).reset_index(drop=True)
    assert set(shuffled["frame_id"].to_numpy()[validation_subset(cfg, shuffled)]) == set(frames["frame_id"][pos])
