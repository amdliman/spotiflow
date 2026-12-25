"""Round 3 weighting, loss parity, detached readout, fixed schedule and exact restart."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from round3_helpers import tiny_settings, write_split

from bragg_spotiflow.loss import denominators, spotiflow_loss
from bragg_spotiflow.model import build_model, state_sha256
from bragg_spotiflow.round2.batches import weak_flags
from bragg_spotiflow.round2.network import forward_shared
from bragg_spotiflow.round3 import objective as O
from bragg_spotiflow.round3.batches import NO_WEIGHT, collate_round3, nearest_center, strength_percentile
from bragg_spotiflow.round3.plan import (
    InfeasibleBudget,
    calibrate,
    check_pairing,
    final_checkpoint,
    make_plan,
    plan_identity,
)
from bragg_spotiflow.round3.training import Arm, assemble, run_arm

ARMS = ("E4", "E5", "E6")


@pytest.fixture(scope="module")
def setup(cfg: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any]:
    s = tiny_settings(cfg, tmp_path_factory.mktemp("round3"))
    train, x = write_split(s, "train", 9, 0)
    val, xv = write_split(s, "validation", 3, 1)
    return s, assemble(s, train, x, val, xv, 0.5)


def _grads(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def test_strength_percentile_matches_the_reported_weak_quarter() -> None:
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4, 5, 17, 400):
        strength = rng.integers(0, 6, n).astype(float)                      # many ties
        p = strength_percentile(strength)
        assert np.array_equal(np.sort(p), (np.arange(n) + 0.5) / n)
        assert np.array_equal(p > 0.75, weak_flags(strength, np.zeros(n, int), np.arange(n), 0.75))
        same = np.flatnonzero(strength == strength[0])
        assert np.all(np.diff(p[same]) > 0)                                 # equal strengths keep ordinal order
    assert not (strength_percentile(np.array([1.0, 2.0])) > 0.75).any()     # no weak quarter below three centers


def test_nearest_center_matches_brute_force_and_breaks_ties_by_ordinal() -> None:
    rng = np.random.default_rng(1)
    points = rng.uniform(20, 60, (60, 2)).astype(np.float32)
    points = np.vstack([points, [[100, 100], [100, 104], [150, 150], [150, 150]]]).astype(np.float32)
    grid = np.stack(np.mgrid[:256, :256], axis=-1).astype(np.float64)
    d2 = ((grid[:, :, None] - points[None, None].astype(np.float64)) ** 2).sum(axis=-1)
    positive = d2.min(axis=2) <= 3.03**2
    owner = nearest_center(points, positive)
    assert np.array_equal(owner[positive], d2.argmin(axis=2)[positive])     # argmin returns the first minimum
    assert (owner[~positive] == -1).all()
    assert owner[100, 102] == 60 and owner[150, 151] == 62
    assert (nearest_center(np.empty((0, 2)), positive) == -1).all()


def test_rank_map_covers_exactly_the_positive_region(setup: tuple[Any, Any]) -> None:
    s, data = setup
    for i in range(3):
        item = data.train_set[i]
        positive = item["heatmap_lv0"] >= s.v2["loss"]["positive_threshold"]
        assert torch.equal(item["percentile_map"] >= 0, positive)
        points, strength, _ = data.train_set.cache.frame(i)
        r, c = np.rint(points[0]).astype(int)
        assert item["percentile_map"][0, r, c] == np.float32(strength_percentile(strength)[0])


def test_sparse_frames_keep_unit_multipliers(cfg: dict[str, Any], tmp_path: Path) -> None:
    s = tiny_settings(cfg, tmp_path)
    labels, x = write_split(s, "train", 3, 5, peaks=2)
    from bragg_spotiflow.round3.batches import Round3Dataset

    item = Round3Dataset(x, labels, s.r3, s.v2, 0.5)[0]
    assert len(item["center_u"]) == 2 and (item["percentile_map"] == NO_WEIGHT).all()
    for name in ("E5", "E6"):
        assert (O.multiplier(item["percentile_map"], s.r3["arms"][name], 0.75) == 1).all()


def test_multipliers_follow_the_plan(cfg: dict[str, Any], tmp_path: Path) -> None:
    arms = tiny_settings(cfg, tmp_path).r3["arms"]
    p = torch.tensor([NO_WEIGHT, 0.0, 0.25, 0.75, 0.7500001, 1.0], dtype=torch.float64)
    assert O.multiplier(p, arms["E4"], 0.75) is None
    assert torch.allclose(O.multiplier(p, arms["E5"], 0.75), torch.tensor([1, 1.25, 1.125, 0.875, 0.875, 0.75],
                                                                          dtype=torch.float64), atol=1e-6)
    assert O.multiplier(p, arms["E6"], 0.75).tolist() == [1, 1, 1, 1, 1.5, 1.5]


def test_normalization_preserves_each_frame_and_skips_ignored_pixels() -> None:
    torch.manual_seed(0)
    w = torch.rand(3, 1, 8, 8, dtype=torch.float64)
    w[0, 0, :4] = 0                      # ignored pixels
    w[2] = 0                             # no valid pixel at all
    b = 1 + torch.rand_like(w)
    new = O.normalized_weight(w, b)
    assert torch.allclose(new.sum((1, 2, 3)), w.sum((1, 2, 3)), rtol=1e-12)
    assert (new[0, 0, :4] == 0).all() and (new[2] == 0).all() and torch.isfinite(new).all()
    changed = b.clone()
    changed[0, 0, :4] = 99               # a multiplier on ignored pixels has no effect
    assert torch.equal(O.normalized_weight(w, changed), new)


def test_e4_is_the_existing_loss_without_dice(setup: tuple[Any, Any]) -> None:
    s, data = setup
    batch, lc = collate_round3([data.train_set[i] for i in range(2)]), s.v2["loss"]
    grads, values = [], []
    for ours in (True, False):
        model, _ = build_model(s.v2, "random", 0)
        model.train()
        out, _ = forward_shared(model, batch["img"])
        if ours:
            parts = O.round3_loss(out, batch, s.r3["arms"]["E4"], 0.75, lc)
            assert "dice" not in parts
        else:
            parts = spotiflow_loss(out, batch, lc["pos_weight"], lc["positive_threshold"], 0.0, lc["dice_eps"],
                                   denominators(batch, 4))
        parts["loss"].backward()
        grads.append(_grads(model))
        values.append(float(parts["loss"].detach()))
    assert values[0] == values[1] and torch.equal(*grads)


def test_weighted_arms_change_only_the_finest_heatmap_term(setup: tuple[Any, Any]) -> None:
    s, data = setup
    batch, lc = collate_round3([data.train_set[i] for i in range(2)]), s.v2["loss"]
    model, _ = build_model(s.v2, "random", 0)
    with torch.no_grad():
        out, _ = forward_shared(model, batch["img"])
    z0 = out["heatmaps"][0]
    base = O.round3_loss(out, batch, s.r3["arms"]["E4"], 0.75, lc)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z0, batch["heatmap_lv0"], reduction="none")
    w = (1 + 10 * ((batch["heatmap_lv0"] >= 0.01) | (z0 >= 0.01)).float()) * batch["valid_lv0"]
    p = batch["percentile_map"]
    for name, b in (("E5", torch.where(p >= 0, 0.75 + 0.5 * (1 - p), 1.0)), ("E6", torch.where(p > 0.75, 1.5, 1.0))):
        parts = O.round3_loss(out, batch, s.r3["arms"][name], 0.75, lc)
        expected = 0.0
        for f in range(2):               # the formula written out per frame
            new = w[f] * b[f] * w[f].sum() / (w[f] * b[f]).sum()
            expected += float((new * bce[f]).sum())
        assert float(parts["heatmap_new"]) == pytest.approx(expected / float(batch["valid_lv0"].sum()), rel=1e-5)
        for k in ("heatmap_lv0", "heatmap_lv1", "heatmap_lv2", "heatmap_lv3", "flow", "base"):
            assert torch.equal(parts[k], base[k])
        assert float(parts["loss"]) != float(base["loss"])


def test_accumulated_microbatches_equal_the_full_batch(setup: tuple[Any, Any]) -> None:
    s, data = setup
    # Double precision: single precision leaves rounding errors on near-zero elements that depend on the thread count.
    items = [{k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v
              for k, v in data.train_set[i].items()} for i in range(4)]
    grads = []
    for split in ([items], [items[:2], items[2:]]):
        arm = Arm(s, "E6", 0, 10, "cpu")
        arm.model.double().eval()                 # frozen batch statistics: only the loss reduction is under test
        arm.head.double()
        for o in arm.optimizers:
            o.step = lambda: None        # keep the gradients of the step
        arm.step([collate_round3(m) for m in split], 0)
        grads.append(_grads(arm.model))
    assert torch.allclose(*grads, rtol=1e-10, atol=1e-10)


def test_readout_never_reaches_the_detector(setup: tuple[Any, Any]) -> None:
    s, data = setup
    batch = collate_round3([data.train_set[i] for i in range(2)])
    states = []
    for scale in (1.0, 100.0):
        torch.manual_seed(0)
        arm = Arm(s, "E5", 0, 10, "cpu")
        head = state_sha256(arm.head)
        for u in range(2):
            arm.step([batch | {"center_u": batch["center_u"] * scale}], u)
        states.append(state_sha256(arm.model))
        assert state_sha256(arm.head) != head
    assert states[0] == states[1]


def test_empty_frames_train_as_background(setup: tuple[Any, Any]) -> None:
    s, data = setup
    batch = collate_round3([data.train_set[0]])
    empty = {k: v.clone() for k, v in batch.items()}
    for lv in range(4):
        empty[f"heatmap_lv{lv}"].zero_()
    empty |= {"flow": torch.zeros_like(batch["flow"]), "percentile_map": torch.full_like(batch["percentile_map"], -1.0),
              "center_rc": batch["center_rc"][:0], "center_u": batch["center_u"][:0],
              "center_batch": batch["center_batch"][:0]}
    logs = Arm(s, "E6", 0, 10, "cpu").step([empty], 0)
    assert logs["strength"] == 0 and logs["heatmap_lv0"] > 0 and np.isfinite(list(logs.values())).all()
    assert logs["heatmap_new"] == pytest.approx(logs["heatmap_lv0"], rel=1e-6)


def test_fits_are_paired_and_restart_exactly(cfg: dict[str, Any], tmp_path: Path) -> None:
    results = {}
    for name, limits in (("whole", [None]), ("split", [1, 3, None])):
        s = tiny_settings(cfg, tmp_path / name)
        train, x = write_split(s, "train", 9, 0)
        val, xv = write_split(s, "validation", 3, 1)
        data = assemble(s, train, x, val, xv, 0.5)
        for limit in limits:
            rec = run_arm(s, data, "E6", 0, epochs=2, device="cpu", max_updates=limit)
        assert rec["status"] == "complete" and rec["update"] == 4
        d = s.layout.fits / "E6-s0"
        assert not (d / "status.json").exists()
        ck = torch.load(d / "epochs" / "e002.pt", weights_only=False)
        history = pd.read_csv(d / "history.csv").drop(columns=["val_seconds", "train_seconds_cumulative"])
        results[name] = (ck, history, rec["orders"])
        if name == "whole":
            for other in ("E4", "E5"):
                run_arm(s, data, other, 0, epochs=2, device="cpu")
            assert all(check_pairing(s, 0, 2).values())
            starts = [pd.read_csv(s.layout.fits / f"{a}-s0" / "history.csv").iloc[0] for a in ARMS]
            assert starts[0]["val_base"] == starts[1]["val_base"] == starts[2]["val_base"]
            plan = {"epochs": 2, "updates": 4, "identity": plan_identity(s, 0.5)}
            from bragg_spotiflow.config import write_json

            write_json(s.layout.plan_path, plan)
            path, _ = final_checkpoint(s, "E6", 0)
            path.write_bytes(path.read_bytes()[:-1])
            with pytest.raises(RuntimeError, match="not the verified final checkpoint"):
                final_checkpoint(s, "E6", 0)
    a, b = results["whole"], results["split"]
    assert all(torch.equal(a[0]["model"][k], b[0]["model"][k]) for k in a[0]["model"])
    assert all(torch.equal(a[0]["head"][k], b[0]["head"][k]) for k in a[0]["head"])
    pd.testing.assert_frame_equal(a[1], b[1])
    assert a[2] == b[2]


def test_calibration_checks_gradients(setup: tuple[Any, Any]) -> None:
    s, data = setup
    c = calibrate(s, data, "cpu", None)
    assert all(c["gradient_checks"].values())
    g = pd.read_parquet(s.layout.root / "calibration" / "gradients.parquet").set_index("arm")
    assert (g.loc["E4", "grad_change"] == 0).all() and (g.loc[["E5", "E6"], "change_over_heatmap"] > 0).all()


def test_plan_gives_equal_epochs_or_refuses() -> None:
    c = {"updates_per_epoch": 3271, "seconds_per_update": {"E4": 0.115, "E6": 0.116}, "seconds_per_panel": 25.0,
         "seconds_per_checkpoint": 0.5}
    b = {"safety": 1.1, "fit_overhead_s": 90, "jobs": 2, "reserve_minutes": 10}
    t = {"checkpoint_every_updates": 500, "max_epochs": 12, "min_epochs": 5}
    plan = make_plan(c, b, t, 600.0, 7.0, 6)
    assert plan["epochs"] == 8 and plan["predicted_gpu_hours"] <= 7.0 and plan["updates"] == 8 * 3271
    assert make_plan(c, b, t, 600.0, 40.0, 6)["epochs"] == 12
    with pytest.raises(InfeasibleBudget, match="GPU-hours"):
        make_plan(c, b, t, 600.0, 4.0, 6)
