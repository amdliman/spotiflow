"""The B0 step against the pinned E4 objective, conditioning, exact resume, branches and label-free inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from round4_helpers import probe_disk
from round5_helpers import batch_of, tiny_fit, tiny_round5

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round4.models import build_detector
from bragg_spotiflow.round4.training import Arm as Round4Arm
from bragg_spotiflow.round5.predict import checkpoint, detect, detector_model, load_detector, propose
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round5.training import Arm, gradient_diagnostics, run_fit

E4 = {"encoder": "unet", "condition": "none", "fusion": "equal", "levels": 4, "coverage": False, "consistency": False}


def same_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def saved(s, name: str, seed: int, epoch: int) -> dict[str, torch.Tensor]:
    return torch.load(checkpoint(s, name, seed, epoch), map_location="cpu", weights_only=False)["model"]


def test_b0_step_equals_the_round4_step_of_the_e4_objective(tmp_path: Path) -> None:
    """Same initial weights, outputs, loss and updated weights; Round 4's strength readout has its own optimizer."""
    s = tiny_round5(tmp_path)
    batch, _ = batch_of(s)
    old_batch = batch | {"center_u": torch.zeros(1), "center_frame": torch.zeros(1, dtype=torch.long),
                         "probe_id": torch.zeros(2, dtype=torch.long)}
    new = Arm(s, "B0", 0, 100, "cpu")
    old = Round4Arm(s, E4 | {"condition": "angle"}, 0, 100, "cpu", torch.from_numpy(probe_disk(3.0))[None, None])
    assert same_state(new.model.state_dict(), old.model.state_dict())
    from bragg_spotiflow.loss import spotiflow_loss
    from bragg_spotiflow.train import denominators, lr_at

    lc = s.v2["loss"]
    # One forward pass each: another one would move the running statistics of the batch normalization.
    reference = old.model(batch["img"], batch["angle"], None, supervised=4)[0]
    plain = build_detector(s, E4, 0).train()(batch["img"], batch["angle"], None, supervised=4)[0]
    assert len(reference["heatmaps"]) == 4
    for a, b in zip([*reference["heatmaps"], reference["flow"]], [*plain["heatmaps"], plain["flow"]], strict=True):
        assert torch.equal(a, b)                                             # FiLM starts as the identity
    base = spotiflow_loss(reference, old_batch, lc["pos_weight"], lc["positive_threshold"], 0.0, lc["dice_eps"],
                          denominators(batch, 4))["base"]
    for g in old.optimizers[0].param_groups:
        g["lr"] = lr_at(s.v2, 0, 100)
    base.backward()
    old.optimizers[0].step()
    logs = new.step([batch], 0, 0)
    assert logs["loss"] == logs["base"] == base.item()
    assert not {k for k in logs if "strength" in k or "munshi" in k or ("increment" in k and logs[k])}
    grads = {k: p.grad for k, p in new.model.named_parameters() if p.grad is not None}
    assert grads and same_state(grads, {k: p.grad for k, p in old.model.named_parameters() if p.grad is not None})
    assert same_state(new.model.state_dict(), old.model.state_dict())


def test_conditioning_acts_once_it_is_trained(tmp_path: Path) -> None:
    s = tiny_round5(tmp_path)
    model = detector_model(s, 0).eval()
    x = torch.rand(1, 1, 256, 256)
    one, four = (model(x, torch.tensor([a]), None, supervised=1)[0]["heatmaps"][0] for a in (1.0, 4.0))
    assert torch.equal(one, four)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not name.startswith("net."):                                  # the FiLM layers
                p.add_(0.05)
    one, four = (model(x, torch.tensor([a]), None, supervised=1)[0]["heatmaps"][0] for a in (1.0, 4.0))
    assert not torch.equal(one, four)


def test_an_interrupted_fit_resumes_bit_identically(tmp_path: Path) -> None:
    whole, parts = tiny_round5(tmp_path / "a"), tiny_round5(tmp_path / "b")
    done = run_fit(whole, "A2", 0, tiny_fit(whole, "A2"), "cpu")
    assert done["status"] == "complete" and done["update"] == 6
    data = tiny_fit(parts, "A2")
    for limit in (1, 3, 5):                                     # inside each of the three epochs
        paused = run_fit(parts, "A2", 0, data, "cpu", max_updates=limit)
        assert paused["status"] == "paused" and paused["update"] == limit
    again = run_fit(parts, "A2", 0, data, "cpu")
    assert again["orders"] == done["orders"] and same_state(saved(whole, "A2", 0, 3), saved(parts, "A2", 0, 3))
    a, b = (pd.read_csv(s.layout.fits / "A2-s0" / "history.csv").drop(columns="train_seconds_cumulative")
            for s in (whole, parts))
    pd.testing.assert_frame_equal(a, b)
    assert run_fit(parts, "A2", 0, data, "cpu")["update"] == 6                  # a finished fit is only read
    parts.r5["schedule"]["capture_epochs"] = [3]
    with pytest.raises(RuntimeError, match="another configuration"):
        run_fit(parts, "A2", 0, data, "cpu")


def test_penalty_arms_branch_from_the_same_b0_state(tmp_path: Path) -> None:
    """B0 stopped at the branch and continued equals an uninterrupted B0; B1 and Bperm start from its saved state."""
    s, whole = tiny_round5(tmp_path / "a"), tiny_round5(tmp_path / "b")
    data = tiny_fit(s, "B0")
    assert run_fit(s, "B0", 0, data, "cpu", stop_epoch=2)["update"] == 4
    penalized = {name: tiny_fit(s, name) for name in ("B1", "Bperm")}
    for name, d in penalized.items():
        assert run_fit(s, name, 0, d, "cpu")["update"] == 6
    run_fit(s, "B0", 0, data, "cpu")
    run_fit(whole, "B0", 0, tiny_fit(whole, "B0"), "cpu")
    assert same_state(saved(s, "B0", 0, 3), saved(whole, "B0", 0, 3))
    from bragg_spotiflow.model import state_sha256

    start = detector_model(s, 0)
    start.load_state_dict(saved(s, "B0", 0, 2))
    records = {n: read_json(s.layout.fits / f"{n}-s0" / "fit.json") for n in ("B0", "B1", "Bperm")}
    for name in penalized:
        assert records[name]["first_update"] == 4 and records[name]["started_from_sha256"] == state_sha256(start)
        history = pd.read_csv(s.layout.fits / f"{name}-s0" / "history.csv")
        assert history["epoch"].tolist() == [3] and history["train_mined_nonzero"].iloc[0] > 0
        assert history["train_increment"].iloc[0] > 0 and history["train_loss"].iloc[0] > history["train_base"].iloc[0]
        assert not same_state(saved(s, name, 0, 3), saved(s, "B0", 0, 3))
    assert not same_state(saved(s, "B1", 0, 3), saved(s, "Bperm", 0, 3))
    # Both arms see the frames of the third epoch in the order B0 sees them.
    done = {n: read_json(s.layout.fits / f"{n}-s0" / "done.json") for n in ("B0", "B1", "Bperm")}
    assert done["B1"]["orders"]["2"] == done["Bperm"]["orders"]["2"] == done["B0"]["orders"]["2"]
    rows = pd.DataFrame(gradient_diagnostics(s, "B1", 0, 2, penalized["B1"], "cpu"))
    mined, control = (rows[rows["penalty"] == k].iloc[0] for k in ("mined", "permuted"))
    assert mined["added_weight"] == pytest.approx(control["added_weight"], rel=1e-12) and mined["added_weight"] > 0
    assert np.isfinite(rows[["cosine", "base_gradient", "increment_gradient"]].to_numpy(float)).all()


def test_a_changed_parent_state_is_refused(tmp_path: Path) -> None:
    s = tiny_round5(tmp_path)
    run_fit(s, "B0", 0, tiny_fit(s, "B0"), "cpu", stop_epoch=2)
    state = s.layout.fits / "B0-s0" / "epochs" / "state_e002.pt"
    state.write_bytes(state.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="differs from its record"):
        run_fit(s, "B1", 0, tiny_fit(s, "B1"), "cpu")


def test_inference_uses_the_frame_and_its_angle_only(tmp_path: Path) -> None:
    """Proposals of a frame are the same alone, in any company and from its raw measurement; labels are never read."""
    s = tiny_round5(tmp_path)
    data = tiny_fit(s, "B0")
    run_fit(s, "B0", 0, data, "cpu", stop_epoch=1)
    model = load_detector(s, "B0", 0, 1, "cpu")
    x, alphas = np.asarray(data.train.inputs, np.float32), np.array([1.0, 2.0, 4.0, 1.0])
    whole = propose(s, model, x, alphas, "cpu", None, features=True, measure=False)
    for k in range(4):
        alone = propose(s, model, x, alphas, "cpu", None, np.array([k]), features=True, measure=False)
        part = (whole["table"]["frame"] == k).to_numpy()
        # Batches change the last digits of the logits, and with them the order of almost equal ones.
        first, second = whole["table"][part].reset_index(drop=True), alone["table"]
        i, j = (v.sort_values(["anchor_row", "anchor_col"]).index for v in (first, second))
        for column in ("anchor_row", "anchor_col", "row", "col", "score"):
            assert np.allclose(first[column].to_numpy()[i], second[column].to_numpy()[j], atol=1e-4), column
        assert np.allclose(whole["features"][part][i], alone["features"][j], atol=1e-3)
    inp = s.v2["inputs"]
    raw = inp["log_offset"] * np.expm1(x[0].astype(np.float64) * np.log1p(inp["log_ceiling"] / inp["log_offset"]))
    order = ["anchor_row", "anchor_col"]
    found, same = (v.sort_values(order) for v in (detect_without_measures(s, model, raw, 1.0),
                                                  whole["table"].query("frame == 0")))
    assert np.allclose(found[["row", "col"]], same[["row", "col"]], atol=1e-3)
    assert not {"weak", "ref", "thickness_A", "family"} & set(whole["table"].columns)


def detect_without_measures(s, model, raw: np.ndarray, alpha: float) -> pd.DataFrame:
    """`detect` needs the frozen kernels for I and C; the test provides synthetic ones."""
    from round5_helpers import tiny_kernels

    tiny_kernels().save(s.layout.measure / "kernels.npz")
    return detect(s, model, raw, alpha)


def test_specs_differ_by_one_intended_change(tmp_path: Path) -> None:
    s = tiny_round5(tmp_path)
    base = detector_spec(s, "B0")
    assert base["width"] == 1.0 and base["penalty"] is None and base["parent"] is None
    changed = {n: {k for k, v in detector_spec(s, n).items() if v != base.get(k)} - {"name"} for n in
               ("A1", "A2", "B1", "Bperm")}
    assert changed["A1"] == {"width"} and "width" in changed["A2"] and "penalty" not in changed["A2"]
    assert changed["B1"] == changed["Bperm"] == {"penalty", "parent"}
    assert json.dumps(detector_spec(s, "A2+B1"))
