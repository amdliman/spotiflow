"""Whole fits on small synthetic windows: resuming, replay after a crash, stale states and the matched design."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from hr_small_helpers import sliced, small_batch, tiny_data, tiny_study

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.hr_small import timing as M
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.models import build_model, identity
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy

POLICY = T.Policy("fp32", 2, 2)
PASSES = 2                                                              # of three updates each


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> tuple[HRStudy, T.FitData, dict[str, dict[str, Any]]]:
    """All three systems trained without interruption."""
    s = tiny_study(tmp_path_factory.mktemp("fits"))
    data = tiny_data(s, 32)
    return s, data, {k: T.run_fit(s, k, PASSES, POLICY, data, "cpu") for k in SYSTEMS}


def weights(s: HRStudy, system: str) -> dict[str, torch.Tensor]:
    return torch.load(s.layout.fit_dir(system, 0) / f"pass-{PASSES}.pt", weights_only=False)["model"]


def test_the_three_fits_share_everything_but_the_backbone(fitted: tuple) -> None:
    s, _, done = fitted
    assert T.check_fits(done) == []
    assert all(r["update"] == r["horizon"] == 6 and r["status"] == "complete" for r in done.values())
    trace = {k: pd.read_parquet(s.layout.fit_dir(k, 0) / "trace.parquet") for k in SYSTEMS}
    assert all(t["update"].tolist() == list(range(6)) for t in trace.values())
    assert trace["spotiflow"]["lr"].equals(trace["hrvmamba_s"]["lr"])
    assert trace["spotiflow"]["lr"].iloc[0] == s.v2["train"]["lr"]
    assert {"loss", "flow", "heatmap", "raw_256", "raw_32", "scaled_128", "gradient_backbone", "gradient_film",
            "gradient_flow_head", "gradient_heatmap_heads", "gradient_angle_encoder"} <= set(trace["hrformer_s"])
    history = pd.read_csv(s.layout.fit_dir("hrformer_s", 0) / "history.csv")
    assert history["pass"].tolist() == [0, 1, 2] and history["train_loss"].notna().tolist() == [False, True, True]
    assert history["train_loss"].iloc[2] == pytest.approx(trace["hrformer_s"]["loss"].iloc[3:].mean())
    # Another frame order, another start or a second copy of the same fit is found.
    streams = done["spotiflow"] | {"streams": {"0": "x"}}
    assert any("frames" in x for x in T.check_fits(done | {"hrformer_s": streams}))
    assert T.check_fits(done | {"hrformer_s": done["hrvmamba_s"]})
    assert "expected the fits" in T.check_fits({"spotiflow": done["spotiflow"]})[0]


@pytest.mark.parametrize("system", SYSTEMS)
def test_an_interrupted_fit_ends_with_the_same_weights(fitted: tuple, tmp_path: Path, system: str) -> None:
    """Stopped in the middle of both passes, once with a lost piece of work after the last saved state."""
    s, _, done = fitted
    own = tiny_study(tmp_path)
    data = tiny_data(own, 32)
    first = T.run_fit(own, system, PASSES, POLICY, data, "cpu", max_updates=1)
    assert first["status"] == "paused" and first["update"] == 1
    # A crash: two more updates are computed but never saved, and their log rows are lost with them.
    arm = T.Arm(own, system, 6, "cpu", POLICY)
    arm.step(sliced(small_batch(2, 32), 2), 1)
    second = T.run_fit(own, system, PASSES, POLICY, data, "cpu", max_updates=4)
    assert second["update"] == 4
    last = T.run_fit(own, system, PASSES, POLICY, data, "cpu")
    a, b = weights(s, system), weights(own, system)
    assert last["update"] == 6 and all(torch.equal(a[k], b[k]) for k in a)                 # buffers included
    assert last["final"] == done[system]["final"] and last["streams"] == done[system]["streams"]
    trace = pd.read_parquet(own.layout.fit_dir(system, 0) / "trace.parquet")
    pd.testing.assert_frame_equal(trace, pd.read_parquet(s.layout.fit_dir(system, 0) / "trace.parquet"))
    assert not list(own.layout.fit_dir(system, 0).glob("resume*"))
    assert len((own.layout.fit_dir(system, 0) / "starts.jsonl").read_text().splitlines()) == 3


def test_a_finished_fit_is_not_trained_again(fitted: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    s, data, done = fitted
    monkeypatch.setattr(T, "Arm", lambda *a, **k: pytest.fail("a finished fit was started again"))
    assert T.run_fit(s, "spotiflow", PASSES, POLICY, data, "cpu") == done["spotiflow"]
    with pytest.raises(RuntimeError, match="another configuration, schedule, data or code"):
        T.run_fit(s, "spotiflow", PASSES + 1, POLICY, data, "cpu")
    with pytest.raises(RuntimeError, match="another configuration, schedule, data or code"):
        T.run_fit(s, "spotiflow", PASSES, T.Policy("fp32", 1, 2), data, "cpu")


def test_stale_and_damaged_states_are_refused(tmp_path: Path) -> None:
    s = tiny_study(tmp_path)
    data = tiny_data(s, 32)
    T.run_fit(s, "spotiflow", PASSES, POLICY, data, "cpu", max_updates=1)
    folder = s.layout.fit_dir("spotiflow", 0)
    with pytest.raises(RuntimeError, match="no complete fit"):
        T.load_state(s, "spotiflow")
    with pytest.raises(RuntimeError, match="from another configuration"):
        T.run_fit(s, "spotiflow", PASSES + 1, POLICY, data, "cpu")
    data.signature["frames"] = "others"
    with pytest.raises(RuntimeError, match="from another configuration"):
        T.run_fit(s, "spotiflow", PASSES, POLICY, data, "cpu")
    data.signature["frames"] = "synthetic"
    state = folder / read_json(folder / "resume.json")["file"]
    raw = state.read_bytes()
    (folder / "resume-0000000000000000.pt").write_bytes(raw)             # an unnamed state never replaces the named one
    state.write_bytes(raw[:-1] + b"x")
    with pytest.raises(RuntimeError, match="missing or differs from its record"):
        T.run_fit(s, "spotiflow", PASSES, POLICY, data, "cpu")
    state.unlink()
    with pytest.raises(RuntimeError, match="missing or differs from its record"):
        T.run_fit(s, "spotiflow", PASSES, POLICY, data, "cpu")
    state.write_bytes(raw)
    assert T.run_fit(s, "spotiflow", PASSES, POLICY, data, "cpu")["status"] == "complete"
    path = folder / f"pass-{PASSES}.pt"
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(RuntimeError, match="differs from its record"):
        T.load_state(s, "spotiflow")


class Killed(BaseException):
    """The end of a process at a chosen point; nothing in the code catches it."""


@contextmanager
def killed(point: str) -> Iterator[None]:
    """End the next save of a fit at one point of :func:`bragg_spotiflow.hr_small.training.commit_state`."""
    save, replace = torch.save, os.replace

    def half(state: Any, path: Path) -> None:
        save(state, path)
        path.write_bytes(path.read_bytes()[:1000])
        raise Killed

    def rename(a: Any, b: Any) -> None:
        name = Path(b).name
        if point == "after the pointer" and name == "resume.json":
            replace(a, b)
        last = "resume-" if point == "before the state has its name" else "resume.json"
        if name.startswith(last) and not name.endswith(".new"):
            raise Killed
        replace(a, b)

    with pytest.MonkeyPatch.context() as patch:
        if point == "while the state is written":
            patch.setattr(torch, "save", half)
        else:
            patch.setattr(os, "replace", rename)
        yield


@pytest.mark.parametrize("before", [1, 0])
@pytest.mark.parametrize("point", ["while the state is written", "before the state has its name",
                                   "between state and pointer", "after the pointer"])
def test_a_save_that_ends_halfway_leaves_the_last_verified_state(fitted: tuple, tmp_path: Path, point: str,
                                                                 before: int) -> None:
    """The case of the review: the new state is on the disk, its hash is not yet. Also at the very first save."""
    done, own, system = fitted[2], tiny_study(tmp_path), "spotiflow"
    data, folder = tiny_data(own, 32), own.layout.fit_dir(system, 0)
    if before:
        assert T.run_fit(own, system, PASSES, POLICY, data, "cpu", max_updates=before)["update"] == before
    with killed(point), pytest.raises(Killed):
        T.run_fit(own, system, PASSES, POLICY, data, "cpu")
    kept, state = before + (point == "after the pointer"), T.committed_state(folder)
    if kept:
        assert read_json(folder / "resume.json")["update"] == kept
        assert torch.load(state, weights_only=False)["state"]["update"] == kept
    else:
        assert state is None
    assert T.run_fit(own, system, PASSES, POLICY, data, "cpu", max_updates=kept + 1)["update"] == kept + 1
    assert [p.name for p in folder.glob("resume*.pt")] == [read_json(folder / "resume.json")["file"]]
    last = T.run_fit(own, system, PASSES, POLICY, data, "cpu")
    # Every update counts once, on its own frames, and the weights are those of a fit without the interruption.
    assert pd.read_parquet(folder / "trace.parquet")["update"].tolist() == list(range(6))
    assert last["streams"] == done[system]["streams"] and last["final"] == done[system]["final"]
    assert not list(folder.glob("resume*"))


def test_only_the_frozen_start_is_trained(tmp_path: Path) -> None:
    s = tiny_study(tmp_path)
    data, start = tiny_data(s, 32), identity(build_model(s, "hrformer_s"))
    with pytest.raises(RuntimeError, match="frozen weights"):
        T.run_fit(s, "hrformer_s", PASSES, POLICY, data, "cpu", initial=start | {"state_sha256": "x"})
    assert T.run_fit(s, "hrformer_s", PASSES, POLICY, data, "cpu", initial=start, max_updates=1)["update"] == 1


def test_a_reason_of_the_pace_check_saves_and_pauses(tmp_path: Path) -> None:
    s, asked = tiny_study(tmp_path), []

    def guard(left: int, pace: float) -> str | None:
        asked.append((left, pace))
        return "deadline" if left == 4 else None

    r = T.run_fit(s, "spotiflow", PASSES, POLICY, tiny_data(s, 32), "cpu", guard=guard)
    assert (r["status"], r["reason"], r["update"]) == ("paused", "deadline", 2) and asked[-1][1] > 0
    assert read_json(s.layout.fit_dir("spotiflow", 0) / "resume.json")["update"] == 2


def test_a_wrong_delivery_stops_the_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s, real = tiny_study(tmp_path), T.loader

    def doubled(own: HRStudy, examples: Any, order: list[int], device: str) -> Any:
        return real(own, examples, [order[0], *order[:1], *order[2:]], device)              # one frame twice, one never

    monkeypatch.setattr(T, "loader", doubled)
    with pytest.raises(RuntimeError, match="did not deliver the scheduled frames"):
        T.run_fit(s, "spotiflow", PASSES, POLICY, tiny_data(s, 32), "cpu")


def test_a_not_finite_loss_stops_before_the_update(tmp_path: Path) -> None:
    s = tiny_study(tmp_path)
    arm, batch = T.Arm(s, "spotiflow", 6, "cpu", POLICY), small_batch(2, 32)
    before = {k: v.clone() for k, v in arm.model.named_parameters()}
    batch["img"][0, 0, 0, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="update 0"):
        arm.step([batch], 0)
    assert all(torch.equal(v, before[k]) for k, v in arm.model.named_parameters()) and not arm.optimizer.state


def test_random_layers_depend_on_system_and_update_only(tmp_path: Path) -> None:
    s, batch, seen = tiny_study(tmp_path), small_batch(2, 32), []
    for update in (0, 0, 1):
        arm = T.Arm(s, "hrvmamba_s", 6, "cpu", POLICY)
        torch.rand(7)                                                             # whatever happened before
        seen.append(arm.step([batch], update)["loss"])
    assert seen[0] == seen[1] != seen[2]


def test_the_timing_leaves_the_start_untouched(tmp_path: Path) -> None:
    """Throwaway updates change neither a later fit nor the global random state that it would see."""
    s = tiny_study(tmp_path)
    data = tiny_data(s, 32)
    start = identity(build_model(s, "hrformer_s"))
    found = M.time_updates(s, "hrformer_s", data, POLICY, "cpu")
    assert found and identity(build_model(s, "hrformer_s")) == start
    assert not s.layout.fits.exists() or not any(s.layout.fits.rglob("*.pt"))


def test_the_records_of_a_fit_name_everything(fitted: tuple) -> None:
    s, _, done = fitted
    fit = read_json(s.layout.fit_dir("hrvmamba_s", 0) / "fit.json")
    assert fit["parameters"] == sum(p.numel() for p in build_model(s, "hrvmamba_s").parameters())
    assert fit["effective_batch"] == 2 and fit["policy"]["precision"] == "fp32"
    assert fit["begin"]["optimizer_states"] == 0 and fit["begin"]["optimizer"]["weight_decay"] == 0.01
    write_json(s.layout.root / "copy.json", done)                                          # serializable as a whole
