"""The final statistics of batch normalization: the estimate by hand, its independence of everything else, the saved
files and their use, and the training frames that they come from. Synthetic windows, CPU only."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hr_small_helpers import copied, tiny_data, tiny_study
from round7_helpers import tiny_part
from torch import nn

from bragg_spotiflow.config import json_sha256, read_json, sha256_file
from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.models import build_model
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, receipt, write_receipt
from bragg_spotiflow.model import state_sha256

POLICY = T.Policy("fp32", 2, 2)
SIDE = slice(32, 64)                                                      # a window far from the direct beam
PANEL = np.array([7, 2, 5, 0, 3, 8, 1, 6])                                # an order that is not sorted


class Plain(nn.Module):
    """One normalization of the image, then a dropout that must stay off.

    .. code-block:: python

        Plain()(x, angle)
    """

    def __init__(self) -> None:
        super().__init__()
        self.norm, self.drop = nn.BatchNorm2d(1, momentum=0.1), nn.Dropout(0.5)
        self.seen: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        self.seen.append(self.drop(x))
        return self.norm(x)


class Panel:
    """Stands in for the learning panel: keeps the statistics at each evaluation and gives known recalls.

    .. code-block:: python

        Panel([0.5, 0.75]).finish()
    """

    def __init__(self, values: list[float]) -> None:
        self.values, self.rows, self.states = values, [], []

    def start(self, arm: T.Arm, row: dict[str, Any], angles: bool = False) -> None:
        assert angles
        arm.model.eval()
        self.states.append(copied(arm.model.state_dict()))
        arm.model.train()                                                 # what the real panel does
        value = self.values[len(self.rows)]
        self.rows.append(row | {"val_all50": value, "val_all50_Z_1": float("nan"), "val_loss_Z": 1.0})

    def finish(self) -> list[dict[str, Any]]:
        return self.rows


def windows_of(s: HRStudy) -> SimpleNamespace:
    part = tiny_part(s)
    return SimpleNamespace(windows=np.asarray(part.windows)[:, SIDE, SIDE], frames=part.frames)


def sign_panel(s: HRStudy, frames: np.ndarray, part: str = "train") -> None:
    """The frozen panel as the preparation writes it."""
    s.layout.manifest.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"frame": frames, "frame_id": [f"f{i}" for i in frames], "part": part})
    path = s.layout.manifest / "normalization.parquet"
    table.to_parquet(path)
    write_receipt(s, "normalization", "hr-prepare", [path], {
        "sha256": json_sha256(table["frame_id"].tolist()), "frames": len(frames)})


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    """All three systems after one short pass, with their receipts and a panel of eight frames."""
    s = tiny_study(tmp_path_factory.mktemp("calibration"))
    s.cfg["training"]["prediction_batches"] = [8, 4, 2, 1]
    data = tiny_data(s, 32)
    for k in SYSTEMS:
        T.run_fit(s, k, 1, POLICY, data, "cpu")
        write_receipt(s, f"fit-{k}-s0", "hr-training", [s.layout.fit_dir(k, 0) / "done.json"], {})
    sign_panel(s, PANEL)
    return s


# ------------------------------------------------------------------------------------------------------- the estimate


def test_the_statistics_are_the_means_over_equal_batches() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(2.0, 3.0, (9, 16, 16)).astype(np.float32) * np.arange(1, 10, dtype=np.float32)[:, None, None]
    model, chosen = Plain().train(), np.array([4, 0, 8, 2, 6, 1])                           # 3, 5 and 7 are not used
    model.norm.running_mean.fill_(77.0)
    found = N.reestimate(model, x, np.ones(9), chosen, 2, "cpu")
    batches = x[chosen].reshape(3, -1).astype(np.float64)
    assert float(found["norm.running_mean"]) == pytest.approx(batches.mean(axis=1).mean(), rel=1e-5)
    assert float(found["norm.running_var"]) == pytest.approx(batches.var(axis=1, ddof=1).mean(), rel=1e-5)
    assert int(found["norm.num_batches_tracked"]) == 3
    # The dropout was off, the frames came in their order, and the model is as it was except for the statistics.
    assert np.array_equal(torch.cat(model.seen)[:, 0].numpy(), x[chosen])
    assert not model.training and not model.norm.training and model.norm.momentum == 0.1


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_estimate_depends_on_weights_and_frames_only(trained: HRStudy, system: str) -> None:
    """Neither earlier statistics nor random layers, random states or the mode of the model change it."""
    part, alphas = windows_of(trained), tiny_part(trained).frames["alpha_mrad"].to_numpy(np.float64)
    state, found = T.load_state(trained, system)["model"], []
    for k in range(2):
        model = build_model(trained, system)
        model.load_state_dict(state)
        if k:
            for m in N.tracked(model).values():
                m.running_mean.add_(5.0), m.running_var.mul_(9.0)
        model.train(bool(k))
        torch.manual_seed(k), np.random.seed(k)
        before, weights = torch.get_rng_state(), copied(dict(model.named_parameters()))
        found.append(N.reestimate(model, part.windows, alphas, PANEL, 2, "cpu"))
        assert torch.equal(torch.get_rng_state(), before)
        assert all(torch.equal(p, weights[n]) and p.grad is None for n, p in model.named_parameters())
        assert not any(m.training for m in model.modules())
    a, b = found
    assert a.keys() == b.keys() and len(a) == 3 * len(N.tracked(model)) and all(torch.equal(a[n], b[n]) for n in a)
    assert {int(v) for n, v in a.items() if n.endswith("num_batches_tracked")} == {4}
    assert any(not torch.equal(v, state[n]) for n, v in a.items())
    # In training mode the same call would depend on the random layers of the new backbones.
    if system != "spotiflow":
        x = torch.from_numpy(part.windows[PANEL[:4]].astype(np.float32))[:, None]
        outs = []
        for seed in (0, 1):
            model.train()
            torch.manual_seed(seed)
            outs.append(model(x, torch.ones(4))["heatmaps"][0].detach())
        assert not torch.equal(*outs)


def test_an_incomplete_estimate_is_refused() -> None:
    x = np.ones((4, 8, 8), np.float32)
    for frames, batch in ((np.arange(3), 2), (np.arange(0), 2)):
        with pytest.raises(RuntimeError, match="in batches of"):
            N.reestimate(Plain(), x, np.ones(4), frames, batch, "cpu")
    with pytest.raises(RuntimeError, match="0 normalizations"):
        N.reestimate(nn.Identity(), x, np.ones(4), np.arange(4), 2, "cpu")
    with pytest.raises(RuntimeError, match="are not valid"):
        N.reestimate(Plain(), x * np.nan, np.ones(4), np.arange(4), 2, "cpu")

    class Twice(Plain):
        def forward(self, x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
            return self.norm(super().forward(x, angle))

    with pytest.raises(RuntimeError, match="are not valid"):
        N.reestimate(Twice(), x + np.arange(64, dtype=np.float32).reshape(8, 8), np.ones(4), np.arange(4), 2, "cpu")


def test_only_the_frozen_training_frames_are_used(tmp_path: Path) -> None:
    s = tiny_study(tmp_path)
    sign_panel(s, PANEL)
    assert N.panel_frames(s).tolist() == PANEL.tolist()
    sign_panel(s, PANEL, part="primary")                                                    # signed, but validation
    with pytest.raises(RuntimeError, match="differs from its record"):
        N.panel_frames(s)
    sign_panel(s, PANEL)
    path = s.layout.manifest / "normalization.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path)                                       # another order
    with pytest.raises((RuntimeError, ValueError)):
        N.panel_frames(s)


def test_the_batch_divides_the_panel_and_was_safe_for_all_systems(trained: HRStudy) -> None:
    offered = trained.cfg["training"]["prediction_batches"]
    for safe in offered:
        b = N.panel_batch(trained, safe, 480)
        assert b <= safe and 480 % b == 0 and not [n for n in offered if b < n <= safe and 480 % n == 0]


# ------------------------------------------------------------------------------------------------- the saved statistics


@pytest.fixture(scope="module")
def calibrated(trained: HRStudy) -> tuple[HRStudy, dict[str, tuple[dict[str, Any], Panel]]]:
    out, part = {}, windows_of(trained)
    for k in SYSTEMS:
        panel = Panel([0.5, 0.75])
        out[k] = N.calibrate(trained, k, part, POLICY, "cpu", panel), panel
    return trained, out


@pytest.mark.parametrize("system", SYSTEMS)
def test_final_results_use_the_saved_statistics_with_the_trained_weights(calibrated: tuple, system: str) -> None:
    s, done = calibrated
    record, panel = done[system]
    state, saved = T.load_state(s, system)["model"], torch.load(N.paths(s, system)[0], weights_only=True)
    model = N.final_model(s, system, "cpu")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    for n, v in model.state_dict().items():
        assert torch.equal(v, saved[n] if n in saved else state[n]), n
    # The first evaluation saw the statistics of the training, the second one the new ones, with the same weights.
    assert all(torch.equal(v, state[n]) for n, v in panel.states[0].items())
    assert all(torch.equal(v, saved.get(n, state[n])) for n, v in panel.states[1].items())
    assert [r["statistics"] for r in record["panel"]] == ["of the training", "recalibrated"]
    assert record["change"] == {"val_all50": 0.25, "val_all50_Z_1": None}
    assert (record["frames"], record["batch"], record["batches"]) == (8, 2, 4)
    assert record["statistics_sha256"] == state_sha256(saved) != record["training_statistics_sha256"]
    assert receipt(s, N.unit(s, system), hashes=True)["after"].keys() == {f"fit-{system}-s0", "normalization"}
    x = torch.from_numpy(windows_of(s).windows[:2].astype(np.float32))[:, None]
    old = build_model(s, system)
    old.load_state_dict(state)
    with torch.no_grad():
        assert not torch.equal(old.eval()(x, torch.ones(2))["flow"], model(x, torch.ones(2))["flow"])


def test_the_checkpoint_stays_and_a_repeat_gives_the_same_file(calibrated: tuple) -> None:
    s, done = calibrated
    folder, path = s.layout.fit_dir("hrvmamba_s", 0), N.paths(s, "hrvmamba_s")[0]
    before = sha256_file(folder / "pass-1.pt"), sha256_file(path)
    again = N.calibrate(s, "hrvmamba_s", windows_of(s), POLICY, "cpu", Panel([0.5, 0.75]))
    assert (sha256_file(folder / "pass-1.pt"), sha256_file(path)) == before and again == done["hrvmamba_s"][0]
    assert before[0] == read_json(folder / "done.json")["checkpoint"]["sha256"]
    # The precision of the training does not matter: the statistics are always estimated in 32-bit floats.
    N.calibrate(s, "hrvmamba_s", windows_of(s), replace(POLICY, precision="bf16"), "cpu", Panel([0.5, 0.75]))
    assert sha256_file(path) == before[1]


def test_changed_missing_or_foreign_statistics_are_never_used(tmp_path: Path) -> None:
    s = tiny_study(tmp_path)
    T.run_fit(s, "spotiflow", 1, POLICY, tiny_data(s, 32), "cpu")
    done = s.layout.fit_dir("spotiflow", 0) / "done.json"
    write_receipt(s, "fit-spotiflow-s0", "hr-training", [done], {})
    sign_panel(s, PANEL)
    with pytest.raises(RuntimeError, match="no other statistics take its place"):
        N.final_model(s, "spotiflow", "cpu")
    N.calibrate(s, "spotiflow", windows_of(s), POLICY, "cpu", Panel([0.5, 0.5]))
    path, name = N.paths(s, "spotiflow")[0], N.unit(s, "spotiflow")
    raw, values = path.read_bytes(), torch.load(path, weights_only=True)
    N.final_model(s, "spotiflow", "cpu")
    path.write_bytes(raw[:-1] + b"x")
    with pytest.raises(RuntimeError, match="its files changed"):
        N.final_model(s, "spotiflow", "cpu")
    path.unlink()
    with pytest.raises(RuntimeError, match="its files changed"):
        N.final_model(s, "spotiflow", "cpu")
    record = read_json(s.layout.stages / f"{name}.json")["record"]
    first = next(iter(values))
    for wrong in ({k: v for k, v in values.items() if k != first}, values | {first: values[first] + 1}):
        torch.save(wrong, path)                                           # with a valid receipt for the wrong file
        write_receipt(s, name, "hr-inference", [path], record)
        with pytest.raises(RuntimeError, match="does not hold the statistics"):
            N.final_model(s, "spotiflow", "cpu")
    path.write_bytes(raw)
    write_receipt(s, name, "hr-inference", [path], record | {"checkpoint_sha256": "x"})
    with pytest.raises(RuntimeError, match="another checkpoint, panel or estimator"):
        N.final_model(s, "spotiflow", "cpu")
    write_receipt(s, name, "hr-inference", [path], record)
    N.final_model(s, "spotiflow", "cpu")
    sign_panel(s, PANEL[::-1])                                            # another panel closes it as well
    with pytest.raises(RuntimeError, match="another checkpoint, panel or estimator"):
        N.final_model(s, "spotiflow", "cpu")


def test_the_largest_shift_is_measured_in_the_old_units() -> None:
    old = {"a.running_mean": torch.tensor([1.0, 2.0]), "a.running_var": torch.tensor([4.0, 1.0]),
           "b.running_mean": torch.tensor([0.0]), "b.running_var": torch.tensor([1.0])}
    new = {"a.running_mean": torch.tensor([7.0, 2.0]), "a.running_var": torch.tensor([4.0, 1.0]),
           "b.running_mean": torch.tensor([1.0]), "b.running_var": torch.tensor([0.1])}
    found = N.largest_shift(old, new)
    assert found["mean_in_sd"] == pytest.approx(3.0) and found["mean_layer"] == "a"
    assert found["variance_factor"] == pytest.approx(10.0) and found["variance_layer"] == "b"
    json.dumps(found)


# ------------------------------------------------------------------------------- reduced precision, simulated on a CPU


def test_a_simulated_bf16_fit_resumes_exactly_and_predicts_in_32_bits(tmp_path: Path) -> None:
    """The autocast of the CPU stands in for that of a GPU: this shows the control flow, not the numbers of an A100."""
    policy, tables = T.Policy("bf16", 2, 2), []
    for name, stops in (("whole", ()), ("parts", (1, 4))):
        s = tiny_study(tmp_path / name)
        data = tiny_data(s, 32)
        for u in stops:
            assert T.run_fit(s, "hrformer_s", 2, policy, data, "cpu", max_updates=u)["update"] == u
        T.run_fit(s, "hrformer_s", 2, policy, data, "cpu")
        write_receipt(s, "fit-hrformer_s-s0", "hr-training", [s.layout.fit_dir("hrformer_s", 0) / "done.json"], {})
        sign_panel(s, PANEL)
        part = windows_of(s)
        N.calibrate(s, "hrformer_s", part, policy, "cpu", Panel([0.5, 0.5]))
        model, seen = N.final_model(s, "hrformer_s", "cpu"), []
        assert {p.dtype for p in model.parameters()} == {torch.float32}
        hook = model.register_forward_hook(lambda m, a, o, seen=seen: seen.append(o["heatmaps"][0].dtype))
        alphas = part.frames["alpha_mrad"].to_numpy(np.float64)
        padded = np.zeros((len(alphas), 256, 256), np.float32)
        padded[:, SIDE, SIDE] = part.windows
        tables.append(I.predict_tables(s, model, padded, alphas, 4, "cpu", None, [0, 1, 2]))
        hook.remove()
        assert seen and set(seen) == {torch.float32}
        state = T.load_state(s, "hrformer_s")["model"]
        assert {v.dtype for v in state.values() if v.is_floating_point()} == {torch.float32}
    pd.testing.assert_frame_equal(*tables)
