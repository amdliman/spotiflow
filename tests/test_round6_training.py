"""MS4 is the Round 5 B0 step bit by bit; MS16 differs only by its extra outputs; both resizing outcomes; resume."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from round6_helpers import tiny_batch, tiny_data, tiny_panel, tiny_round6
from torch import nn

from bragg_spotiflow.loss import denominators
from bragg_spotiflow.round5.training import Arm
from bragg_spotiflow.round6.grids import Grids, coefficients
from bragg_spotiflow.round6.loss import grid_loss
from bragg_spotiflow.round6.network import compare_paths, describe_head, head_diagnostic, predict_grids
from bragg_spotiflow.round6.training import GridArm, run_fit, weighted_history


def same_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def gradients(model: nn.Module) -> dict[str, torch.Tensor]:
    """Gradients of the used parameters; the pinned network also holds a fifth, unused head."""
    out = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    assert {k for k, _ in model.named_parameters()} - set(out) == {
        k for k, _ in model.named_parameters() if "_post.heads.4" in k or "_post.last_convs.4" in k}
    return out


def test_ms4_is_the_round5_baseline_bit_by_bit(tmp_path: Path) -> None:
    s = tiny_round6(tmp_path)
    batch, _ = tiny_batch(s)
    old, new = Arm(s, "B0", 0, 100, "cpu"), GridArm(s, "MS4", 0, 100, "cpu")
    assert old.init == new.init and same_state(old.model.state_dict(), new.model.state_dict())
    for update in range(2):
        a = old.step([batch], update, 0)
        b = new.step([batch], update)
        assert a["loss"] == b["loss"] and a["flow"] == b["flow"]
        assert a["heatmap_lv0"] == b["raw_256"] and a["heatmap_lv2"] == b["raw_64"] / 16
        assert same_state(gradients(old.model), gradients(new.model))
        assert same_state(old.model.state_dict(), new.model.state_dict())        # also the running statistics


def test_ms16_adds_outputs_but_no_parameters_buffers_or_native_changes(tmp_path: Path) -> None:
    s = tiny_round6(tmp_path)
    batch, _ = tiny_batch(s)
    four, sixteen = GridArm(s, "MS4", 0, 100, "cpu"), GridArm(s, "MS16", 0, 100, "cpu")
    assert same_state(four.model.state_dict(), sixteen.model.state_dict())
    a, b = four.forward(batch), sixteen.forward(batch)
    assert len(b["extra"]) == 12 and not a["extra"]
    assert all(b["extra"][k].shape == (2, 1, k, k) for k in b["extra"])
    for x, y in zip([*a["heatmaps"], a["flow"]], [*b["heatmaps"], b["flow"]], strict=True):
        assert torch.equal(x, y)
    # One forward pass each moved the running statistics in the same way.
    assert same_state(dict(four.model.named_buffers()), dict(sixteen.model.named_buffers()))
    logs = sixteen.step([batch], 0)
    w = coefficients(s.r6, "MS16")
    assert logs["heatmap"] == pytest.approx(sum(logs[f"raw_{k}"] * v for k, v in w.items()), rel=1e-6)
    assert logs["loss"] == pytest.approx(logs["heatmap"] + logs["flow"], rel=1e-6)
    assert logs["auxiliary"] == pytest.approx(logs["heatmap"] - logs["raw_256"], rel=1e-5)


@pytest.mark.parametrize("system", ["MS4", "MS16"])
def test_accumulation_divides_by_the_whole_effective_batch(tmp_path: Path, system: str) -> None:
    """Two microbatches with very different valid areas give the loss and gradients of one large batch."""
    s = tiny_round6(tmp_path)
    batch, _ = tiny_batch(s, n=2)
    for level in range(4):
        batch[f"valid_lv{level}"][1, :, : (256 >> level) // 2] = False
    batch["anchors"][1] = False
    arm = GridArm(s, system, 0, 100, "cpu")
    arm.model.eval()                       # batch statistics would differ between one and two forward passes
    whole = arm.step([batch], 0)
    grads = gradients(arm.model)
    split = GridArm(s, system, 0, 100, "cpu")
    split.model.eval()
    parts = split.step([{k: v[i:i + 1] for k, v in batch.items()} for i in range(2)], 0)
    assert parts == pytest.approx(whole, rel=1e-5)
    for k, g in gradients(split.model).items():
        assert torch.allclose(g, grads[k], rtol=2e-3, atol=1e-6), k


def test_empty_masks_give_a_differentiable_zero(tmp_path: Path) -> None:
    s = tiny_round6(tmp_path)
    batch, _ = tiny_batch(s)
    batch |= {k: torch.zeros_like(v) for k, v in batch.items() if k.startswith("valid") or k == "anchors"}
    arm = GridArm(s, "MS16", 0, 100, "cpu")
    out = arm.forward(batch)
    terms = arm.losses(out, batch, denominators(batch, 4))
    terms["loss"].backward()
    assert float(terms["loss"].detach()) == 0.0
    assert not any(g.any() for g in gradients(arm.model).values())


def test_the_fine_weight_uses_target_or_detached_raw_logit() -> None:
    z = torch.full((1, 1, 256, 256), -5.0)
    z[..., 0, 0], z[..., 0, 1] = 0.02, 0.005            # logits, not probabilities
    y = torch.zeros_like(z)
    y[..., 5, 5] = 0.5
    flow = torch.zeros(1, 3, 256, 256)
    out = {"heatmaps": [z.requires_grad_(True)], "flow": flow, "extra": {}}
    batch = {"heatmap_lv0": y, "valid_lv0": torch.ones_like(y, dtype=torch.bool), "flow": flow + 1.0}
    n = 256 * 256
    parts = grid_loss(out, batch, {"lv0": n, "flow": 3 * n}, {}, {256: 1.0}, 10.0, 0.01)
    weight = torch.ones_like(z)
    weight[..., 0, 0] = weight[..., 5, 5] = 11.0
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    assert float(parts["raw_256"]) == pytest.approx(float((bce * weight).sum() / n), rel=1e-6)
    assert float(parts["flow"]) == pytest.approx((n + 20) / n, rel=1e-6)


def test_both_outcomes_of_the_resizing_diagnostic(tmp_path: Path) -> None:
    """A pointwise affine head commutes with resizing; one with spatial or nonlinear layers does not."""
    s = tiny_round6(tmp_path)
    grids = Grids.build(s.r6["grids"], "cpu")
    x = torch.randn(1, 6, 256, 256, generator=torch.Generator().manual_seed(0))
    table, equal = compare_paths(nn.Sequential(nn.Conv2d(6, 1, 1)), x, grids, [223, 147], 1e-4)
    assert equal and (table["logit_difference"] < 1e-5).all()
    for head in (nn.Sequential(nn.Conv2d(6, 6, 3, padding=1), nn.Conv2d(6, 1, 1)),
                 nn.Sequential(nn.Conv2d(6, 6, 1), nn.LeakyReLU(0.01), nn.Conv2d(6, 1, 1)),
                 nn.Sequential(nn.BatchNorm2d(6), nn.Conv2d(6, 1, 1))):
        table, equal = compare_paths(head, x, grids, [223], 1e-4)
        assert not equal and not describe_head(head)["pointwise_affine"]
    # Numerical agreement alone is not enough: the structure must allow it.
    nearly = nn.Sequential(nn.Conv2d(6, 6, 1), nn.LeakyReLU(1.0), nn.Conv2d(6, 1, 1))
    assert not compare_paths(nearly, x, grids, [223], 1e-4)[1]
    batch, _ = tiny_batch(s)
    arm = GridArm(s, "MS16", 0, 10, "cpu")
    before = copy.deepcopy(arm.model.state_dict())
    result = head_diagnostic(arm.model, batch["img"], batch["angle"], grids, 1e-4)
    assert result["path"] == "feature" and not result["equivalent"]
    assert result["table"]["side"].tolist() == [223, 194, 169, 147, 111, 97, 84, 74, 56, 49, 42, 37]
    assert result["table"]["logit_difference"].max() > 0.01
    assert same_state(before, arm.model.state_dict()) and arm.model.training
    logit = predict_grids(arm.model, batch["img"], batch["angle"], grids, [223], "logit")
    assert torch.equal(logit["extra"][223], grids.resize(logit["heatmaps"][0], 223))


def test_every_extra_grid_reaches_its_head_and_the_encoder(tmp_path: Path) -> None:
    s = tiny_round6(tmp_path)
    batch, _ = tiny_batch(s)
    arm = GridArm(s, "MS16", 0, 10, "cpu")
    for route in arm.grids.extra:
        arm.model.zero_grad(set_to_none=True)
        out = predict_grids(arm.model, batch["img"], batch["angle"], arm.grids, [route.side])
        y, valid = arm.grids.targets(batch["heatmap_lv0"], batch["valid_lv0"], batch["anchors"], [route.side])[
            route.side]
        (F.binary_cross_entropy_with_logits(out["extra"][route.side], y, reduction="none") * valid).mean().backward()
        touched = {n for n, p in arm.model.named_parameters() if p.grad is not None and p.grad.any()}
        assert any(f"_post.last_convs.{route.level}." in n for n in touched)
        assert not any(f"_post.last_convs.{k}." in n for n in touched for k in range(4) if k != route.level)
        assert any("down_blocks" in n for n in touched)


@pytest.mark.parametrize("system", ["MS4", "MS16"])
def test_an_interrupted_fit_resumes_bit_identically(tmp_path: Path, system: str) -> None:
    whole, parts = tiny_round6(tmp_path / "a"), tiny_round6(tmp_path / "b")
    data_a, data_b = tiny_data(whole), tiny_data(parts)
    a = run_fit(whole, system, 0, 2, data_a, "cpu", panel=tiny_panel(whole, data_a))
    assert a["status"] == "complete" and a["update"] == 4
    for stop in (1, 2, 3):
        r = run_fit(parts, system, 0, 2, data_b, "cpu", panel=tiny_panel(parts, data_b), max_updates=stop)
        assert r["status"] == "paused" and r["update"] == stop
    b = run_fit(parts, system, 0, 2, data_b, "cpu", panel=tiny_panel(parts, data_b))
    assert b["status"] == "complete" and a["orders"] == b["orders"] and a["init"] == b["init"]
    fits = [x.layout.fits / f"{system}-s0" for x in (whole, parts)]
    states = [torch.load(f / "epochs" / "e002.pt", map_location="cpu", weights_only=False)["model"] for f in fits]
    assert same_state(*states)
    ha, hb = (pd.read_csv(f / "history.csv") for f in fits)
    keep = [c for c in ha if "seconds" not in c]
    assert keep == [c for c in hb if "seconds" not in c]
    assert np.allclose(ha[keep].to_numpy(float), hb[keep].to_numpy(float), rtol=1e-6, equal_nan=True)
    assert len((fits[1] / "starts.jsonl").read_text().splitlines()) == 4 and not (fits[1] / "resume.pt").exists()
    assert (fits[1] / "captures" / "e001.npz").is_file() and (fits[1] / "captures" / "e002.npz").is_file()
    w = coefficients(whole.r6, system)
    curves = weighted_history(ha, w)
    assert len(curves) == 4 and set(curves["part"]) == {"train", "val"}
    total = curves["fine"] + curves["auxiliary"] + curves["flow"]
    assert np.allclose(total, curves["objective"], rtol=1e-5)
    assert np.allclose(curves[["group_256", "group_128", "group_64", "group_32"]].sum(axis=1) + curves["flow"],
                       curves["objective"], rtol=1e-5)
    if system == "MS4":
        assert np.allclose(curves["reference"], curves["objective"], rtol=1e-5)


def test_changed_configuration_or_tampered_resume_is_refused(tmp_path: Path) -> None:
    s = tiny_round6(tmp_path)
    data = tiny_data(s)
    run_fit(s, "MS16", 0, 1, data, "cpu", panel=tiny_panel(s, data), max_updates=1)
    with pytest.raises(RuntimeError, match="another configuration"):
        run_fit(s, "MS16", 0, 2, data, "cpu", panel=tiny_panel(s, data))
    resume = s.layout.fits / "MS16-s0" / "resume.pt"
    record = json.loads(resume.with_suffix(".json").read_text())
    resume.with_suffix(".json").write_text(json.dumps(record | {"sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="differs from its record"):
        run_fit(s, "MS16", 0, 1, data, "cpu", panel=tiny_panel(s, data))


def test_a_guard_pauses_with_a_saved_state(tmp_path: Path) -> None:
    s = tiny_round6(tmp_path)
    s.r6["resources"]["pace_check_updates"] = 1
    data, seen = tiny_data(s), []

    def guard(left: int, pace: float) -> str | None:
        seen.append((left, pace > 0))
        return "deadline"

    r = run_fit(s, "MS4", 0, 1, data, "cpu", panel=tiny_panel(s, data), guard=guard)
    assert r["status"] == "paused" and r["reason"] == "deadline" and seen == [(1, True)]
    assert (s.layout.fits / "MS4-s0" / "resume.pt").is_file()
