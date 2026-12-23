"""Round 2 training: E1 parity with plain C2, E2 gradients and masks, accumulation, pairing, resume, budget plan."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from round2_helpers import synthetic_split, tiny_settings

from bragg_spotiflow.loss import denominators, merge_denominators, spotiflow_loss
from bragg_spotiflow.model import build_model, state_sha256
from bragg_spotiflow.round2 import training as TR
from bragg_spotiflow.round2.batches import collate_round2, near_mask, weak_flags
from bragg_spotiflow.round2.ledger import used_seconds
from bragg_spotiflow.round2.network import (
    forward_shared,
    pixel_to_q,
    q_to_pixel,
    sample_bilinear,
    strength_from_u,
    strength_head,
    u_from_strength,
)
from bragg_spotiflow.round2.objective import ObjectiveSpec, mine_negatives, round2_denominators, round2_loss
from bragg_spotiflow.round2.plan import InfeasibleBudget, make_plan, training_summary
from bragg_spotiflow.train import configure_determinism, lr_at


@pytest.fixture(autouse=True)
def _threads() -> Iterator[None]:
    # Restored afterwards: the v2 tests run in the same process and one of them depends on the thread count.
    before = torch.get_num_threads()
    torch.set_num_threads(8)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def tiny(cfg: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, TR.TrainingData]:
    s = tiny_settings(cfg, tmp_path_factory.mktemp("tiny"))
    return s, TR.assemble(s, synthetic_split(12, 0), synthetic_split(6, 1, prefix="v"), 0.5)


def batches(data: TR.TrainingData, k: int = 0) -> list[dict[str, torch.Tensor]]:
    return [collate_round2([data.train_set[i] for i in idx]) for idx in ((k, k + 1), (k + 2, k + 3))]


def test_e1_detector_is_bitwise_plain_c2(tiny: tuple[Any, TR.TrainingData]) -> None:
    s, data = tiny
    configure_determinism(s.v2)
    arm = TR.Arm(s, "E1", 0, 10, "cpu")
    plain, _ = build_model(s.v2, "random", 0)
    plain.train()
    t, lc = s.v2["train"], s.v2["loss"]
    opt = torch.optim.AdamW(plain.parameters(), lr=t["lr"], betas=tuple(t["betas"]), weight_decay=t["weight_decay"])
    head_before = state_sha256(arm.head)
    assert state_sha256(plain) == state_sha256(arm.model)
    for u in range(3):
        mbs = batches(data, u)
        arm.step(mbs, u, mining=False)
        den = merge_denominators([denominators(b, 4) for b in mbs])
        for g in opt.param_groups:
            g["lr"] = lr_at(s.v2, u, 10)
        opt.zero_grad(set_to_none=True)
        for b in mbs:
            spotiflow_loss(plain(b["img"]), b, lc["pos_weight"], lc["positive_threshold"], 0.5, lc["dice_eps"], den)[
                "loss"].backward()
        opt.step()
        assert state_sha256(plain) == state_sha256(arm.model), u          # parameters and batch-norm buffers
    a, b = arm.opt.state_dict()["state"], opt.state_dict()["state"]
    assert a.keys() == b.keys() and all(torch.equal(a[k]["exp_avg_sq"], b[k]["exp_avg_sq"]) for k in a)
    assert state_sha256(arm.head) != head_before                          # the readout itself does learn


def test_arms_share_initialization_and_head_rng(tiny: tuple[Any, TR.TrainingData]) -> None:
    s, _ = tiny
    before = torch.get_rng_state()
    strength_head(32, 32, 5)
    assert torch.equal(before, torch.get_rng_state())
    a, b, c = (TR.Arm(s, n, k, 10, "cpu").init for n, k in (("E1", 0), ("E2", 0), ("E1", 1)))
    assert a["detector_sha256"] == b["detector_sha256"] != c["detector_sha256"]
    assert a["head_sha256"] == b["head_sha256"] != c["head_sha256"]


def test_strength_loss_reaches_shared_features_only_in_e2(tiny: tuple[Any, TR.TrainingData]) -> None:
    s, data = tiny
    mb = batches(data)[0]
    for name in ("E1", "E2"):
        arm = TR.Arm(s, name, 0, 10, "cpu")
        parts, readout, features = arm.losses(mb, round2_denominators(mb, 4), mining=True)
        term = parts["strength"] if arm.joint else readout
        g, = torch.autograd.grad(term, features, retain_graph=True, allow_unused=True)
        assert (g is not None and float(g.abs().sum()) > 0) == arm.joint
        head_grads = torch.autograd.grad(term, list(arm.head.parameters()))
        assert all(float(x.abs().sum()) > 0 for x in head_grads)


def test_objective_equals_c2_with_switches_off_and_differs_only_where_declared(tiny: tuple[Any, TR.TrainingData]
                                                                              ) -> None:
    s, data = tiny
    lc, mb = s.v2["loss"], batches(data)[0]
    model, _ = build_model(s.v2, "random", 0)
    out, _ = forward_shared(model, mb["img"])
    c2 = spotiflow_loss(out, mb, lc["pos_weight"], lc["positive_threshold"], 0.5, lc["dice_eps"])
    off = round2_loss(out, None, mb, ObjectiveSpec(dice=0.5), lc)
    assert torch.equal(c2["loss"], off["loss"])
    z = out["heatmaps"][0]
    z.retain_grad()
    on = round2_loss(out, None, mb, ObjectiveSpec(0.0, 1.5), lc)
    off = round2_loss(out, None, mb, ObjectiveSpec(0.0), lc)
    ga, gb = (torch.autograd.grad(x["loss"], z, retain_graph=True)[0] for x in (on, off))
    # Weak positives gain relative to every other valid pixel of their frame by exactly 1.5; masked pixels stay at 0.
    zone = mb["weak_zone"].bool() & (mb["heatmap_lv0"] >= lc["positive_threshold"]) & mb["valid_lv0"].bool()
    ratio = torch.where(gb != 0, ga / gb, torch.nan)
    for k in range(len(z)):
        inside = torch.nanmedian(ratio[k][zone[k]])
        outside = torch.nanmedian(ratio[k][~zone[k] & mb["valid_lv0"][k].bool()])
        assert float(inside / outside) == pytest.approx(1.5, rel=1e-4) and float(outside) < 1
    assert torch.all(ga[~mb["valid_lv0"].bool()] == 0)


def test_mined_negatives_respect_every_exclusion(tiny: tuple[Any, TR.TrainingData]) -> None:
    s, data = tiny
    mb = batches(data)[0]
    logits = torch.randn(2, 1, 256, 256, generator=torch.Generator().manual_seed(0)) * 3
    selected, count = mine_negatives(logits, mb["negative_ok"], 16, -2.0)
    assert (selected.flatten(1).sum(1) == 16).all() and (count > 16).all()
    for k in range(2):
        rc = torch.nonzero(selected[k, 0]).numpy().astype(float)
        dist = [np.linalg.norm(rc[:, None] - p[None], axis=2).min() for p in (data.train_set.base.points[k],
                                                                            data.train_set.base.ignore[k])]
        assert dist[0] > 3.0 and dist[1] > 2.0
        assert mb["valid_lv0"][k][selected[k]].all() and (mb["heatmap_lv0"][k][selected[k]] < 0.01).all()
    none, _ = mine_negatives(logits, torch.zeros_like(mb["negative_ok"]), 16, -2.0)
    assert not none.any()
    out = {"heatmaps": [logits.clone().requires_grad_()] + [torch.zeros(2, 1, 256 >> k, 256 >> k) for k in (1, 2, 3)],
           "flow": torch.zeros(2, 3, 256, 256)}
    spec, lc = ObjectiveSpec(0.0, 1.0, 1.0, 16, -2.0), s.v2["loss"]
    a, b = round2_loss(out, None, mb, spec, lc, mining=True), round2_loss(out, None, mb, spec, lc, mining=False)
    ga, gb = (torch.autograd.grad(x["loss"], out["heatmaps"][0], retain_graph=True)[0] for x in (a, b))
    torch.testing.assert_close(ga[selected], 2 * gb[selected])            # exactly one extra copy
    assert torch.equal(ga[~selected], gb[~selected])
    # No eligible pixel anywhere: the term is zero and finite.
    empty = round2_loss(out, None, mb | {"negative_ok": torch.zeros_like(mb["negative_ok"])}, spec, lc, mining=True)
    assert float(empty["mined"].detach()) == 0 and torch.equal(empty["loss"], b["loss"])


def test_accumulated_equals_full_batch_with_all_terms(tiny: tuple[Any, TR.TrainingData]) -> None:
    s, data = tiny
    model, _ = build_model(s.v2, "random", 0)
    model.eval()                                                          # batch norm would differ between splits
    head = strength_head(int(model._backbone.out_channels_list[0]), 32, 1)
    spec, lc = TR.arm_spec(s, "E2"), s.v2["loss"]
    full = collate_round2([data.train_set[i] for i in range(4)])
    params = [*model.parameters(), *head.parameters()]

    def grads(parts: list[dict[str, torch.Tensor]]) -> list[torch.Tensor]:
        den = merge_denominators([round2_denominators(b, 4) for b in parts])
        total = 0.0
        for b in parts:
            out, f = forward_shared(model, b["img"])
            total = total + round2_loss(out, head(f), b, spec, lc, den, mining=True)["loss"]
        return [g for g in torch.autograd.grad(total, params, allow_unused=True) if g is not None]

    for a, b in zip(grads([full]), grads(batches(data)), strict=True):
        # Single precision: rounding differs with the batch size, so compare against each tensor's largest gradient.
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4 * float(a.abs().max()) + 1e-12)


def test_strength_transform_sampling_and_coordinates() -> None:
    x = np.array([0.0, 1e-9, 0.3, 7.0])
    np.testing.assert_allclose(strength_from_u(u_from_strength(x, 0.5, 0.25), 0.5, 0.25), x, atol=1e-15)
    rc = np.array([[128.0, 128.0], [130.25, 100.5]])
    np.testing.assert_allclose(pixel_to_q(rc), [[0, 0], [0.045, -0.55]])
    np.testing.assert_allclose(q_to_pixel(pixel_to_q(rc)), rc)
    ramp = (torch.arange(256.0)[:, None] + 100 * torch.arange(256.0)[None])[None, None].requires_grad_()
    v = sample_bilinear(ramp, torch.tensor([0, 0]), torch.tensor([[3.25, 7.5], [254.9, 0.0]]))
    assert v.tolist() == pytest.approx([753.25, 254.9], rel=1e-6)
    v.sum().backward()
    assert int((ramp.grad != 0).sum()) == 6                               # four corners + two on the left border


def test_weak_rule_equals_v2_table(tiny: tuple[Any, TR.TrainingData]) -> None:
    _, data = tiny
    r = data.panel_refs
    mine = weak_flags(r["I_G"].to_numpy(), r["frame"].to_numpy(), r["ordinal"].to_numpy(), 0.75)
    assert np.array_equal(mine, r["weak"].to_numpy())
    ties = weak_flags(np.ones(8), np.zeros(8, int), np.arange(8), 0.75)
    assert ties.tolist() == [False] * 6 + [True] * 2
    assert near_mask(np.array([[10.0, 10.0], [10.0, 11.0]]), 1.0).sum() == 8       # overlap counted once


@pytest.mark.parametrize("arm", ["E1", "E2"])
def test_interrupted_fit_equals_uninterrupted(cfg: dict[str, Any], tmp_path: Path, arm: str) -> None:
    s = tiny_settings(cfg, tmp_path)
    data = TR.assemble(s, synthetic_split(12, 0), synthetic_split(6, 1, prefix="v"), 0.5)
    kw = {"epochs": 2, "horizon_epochs": 3, "device": "cpu"}
    whole = TR.run_arm(s, data, arm, 0, out_dir=tmp_path / "whole", **kw)
    assert whole["status"] == "complete" and whole["epochs_completed"] == 2
    for stop in (2, 4, 5):                                                # inside epochs, incl. the historical point
        part = TR.run_arm(s, data, arm, 0, out_dir=tmp_path / "part", max_updates=stop, **kw)
        assert part["status"] == "paused" and part["update"] == stop
    part = TR.run_arm(s, data, arm, 0, out_dir=tmp_path / "part", **kw)
    assert part["status"] == "complete" and part["orders"] == whole["orders"]
    for tag in ("e001", "u000004", "e002"):
        a, b = (torch.load(tmp_path / d / "epochs" / f"{tag}.pt", weights_only=False) for d in ("whole", "part"))
        for k in ("model", "head"):
            assert all(torch.equal(a[k][n], b[k][n]) for n in a[k]), tag
    ra, rb = (torch.load(tmp_path / d / "resume.pt", weights_only=False) for d in ("whole", "part"))
    for oa, ob in zip(ra["optimizers"], rb["optimizers"], strict=True):
        assert all(torch.equal(oa["state"][k]["exp_avg"], ob["state"][k]["exp_avg"]) for k in oa["state"])
    drop = ("val_seconds", "train_seconds_cumulative")
    ha, hb = ([{k: v for k, v in r.items() if k not in drop} for r in x["state"]["history"]] for x in (ra, rb))
    assert json.dumps(ha) == json.dumps(hb)
    # A finished fit is never retrained; a changed configuration cannot resume it.
    assert TR.run_arm(s, data, arm, 0, out_dir=tmp_path / "part", **kw) == part
    (tmp_path / "part" / "done.json").unlink()
    s.r2["strength"]["coefficient"] = 0.2
    with pytest.raises(RuntimeError, match="different configuration"):
        TR.run_arm(s, data, arm, 0, out_dir=tmp_path / "part", **kw)


def test_early_stopping_rule() -> None:
    state: dict[str, Any] = {}
    seen = [TR.early_stop_update(state, e, v, 2, 0.001, 3) for e, v in enumerate((0.1, 0.1005, 0.1009, 0.2, 0.2, 0.2),
                                                                                1)]
    assert seen == [False, False, True, False, False, True]
    assert state["best_epoch"] == 4
    assert not TR.early_stop_update({"reference_irap": 1.0, "stale_epochs": 9}, 2, 0.0, 5, 0.001, 5)


def test_budget_plan_rules(cfg: dict[str, Any], tmp_path: Path) -> None:
    b = tiny_settings(cfg, tmp_path).r2["budget"] | {"min_common_updates": 4974}
    c = {a: {"seconds_per_update": u, "seconds_per_panel": 31.0, "seconds_per_checkpoint": 1.0}
         for a, u in (("E1", 0.11), ("E2", 0.125))}
    plan = make_plan(c, b, 9500.0, 3271, 30, [0, 1], 500)
    assert plan["seeds"] == [0] and plan["epochs"]["E2"] >= plan["epochs"]["E1"] >= 5
    assert plan["common_updates_planned"] > 4973 and plan["predicted_gpu_seconds"] <= 9500
    assert plan["limitation"] and plan["horizon_epochs"] == plan["epochs"]["E2"]
    big = make_plan(c, b, 60000.0, 3271, 30, [0, 1], 500)
    assert big["seeds"] == [0, 1] and big["predicted_gpu_seconds"] <= 60000 and max(big["epochs"].values()) <= 30
    with pytest.raises(InfeasibleBudget, match="GPU-hours"):
        make_plan(c, b, 1200.0, 3271, 30, [0, 1], 500)


def test_training_summary_selects_common_and_refuses_unpaired(cfg: dict[str, Any], tmp_path: Path) -> None:
    from bragg_spotiflow.config import write_json

    s = tiny_settings(cfg, tmp_path)
    irap = {"E1": [0.1, 0.3, 0.2], "E2": [0.2, 0.25, 0.24, 0.5]}
    for a, v in irap.items():
        d = s.layout.fits / f"{a}-s0"
        for e, x in enumerate(v, 1):
            write_json(d / "epochs" / f"e{e:03d}.json", {"sha256": f"{a}{e}", "val_irap": x})
        write_json(d / "done.json", {"status": "complete", "reason": "planned_epochs", "epochs_completed": len(v),
                                     "init": {"detector_sha256": "d", "head_sha256": "h"},
                                     "orders": {str(k): f"o{k}" for k in range(len(v))}})
    plan = {"seeds": [0], "updates_per_epoch": 3}
    row = training_summary(s, plan)["seeds"]["0"]
    tags = {a: {k: v["tag"] for k, v in row["checkpoints"][a].items()} for a in irap}
    assert row["common_epoch"] == 3 and tags["E1"] == {"common": "e003", "best": "e002"}
    assert tags["E2"] == {"common": "e003", "best": "e002", "extended": "e004"}
    write_json(s.layout.fits / "E2-s0" / "done.json", {
        "status": "complete", "reason": "", "epochs_completed": 4, "orders": {str(k): "other" for k in range(4)},
        "init": {"detector_sha256": "d", "head_sha256": "h"}})
    with pytest.raises(RuntimeError, match="not paired"):
        training_summary(s, plan)
    (s.layout.root / "gpu_ledger.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"run": "1", "event": "start", "time": 0}, {"run": "1", "event": "heartbeat", "time": 60},
        {"run": "2", "event": "start", "time": 100}, {"run": "2", "event": "end", "time": 130})))
    assert used_seconds(s) == 90
