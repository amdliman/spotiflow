"""Scorers and refiners on a frozen detector, inference of set detectors, and the units of the GPU job."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from roundb_helpers import TinyWorld, same_state, tiny_world

from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.predict import write_proposals
from bragg_spotiflow.roundb import frozen as F
from bragg_spotiflow.roundb import headpart as H
from bragg_spotiflow.roundb import training as T
from bragg_spotiflow.roundb import work as W
from bragg_spotiflow.roundb.arms import center_table
from bragg_spotiflow.roundb.infer import write_centers
from bragg_spotiflow.roundb.settings import RoundB


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> TinyWorld:
    return tiny_world(tmp_path_factory.mktemp("frozen"))


@pytest.fixture(scope="module")
def model(world: TinyWorld) -> torch.nn.Module:
    return F.frozen_detector(world.b, world.plan, 0, "cpu")


@pytest.fixture(scope="module")
def table(world: TinyWorld, model: torch.nn.Module, tmp_path_factory: pytest.TempPathFactory) -> pd.DataFrame:
    """Real proposals of the tiny detector, thinned to 40 per frame; frame 5 has none."""
    path = tmp_path_factory.mktemp("proposals") / "p.parquet"
    write_proposals(world.b.a, model, world.part.windows, H.alphas_of(world.part), "cpu", None, path)
    t = pd.read_parquet(path)
    t = t[(t["site"] < 40) & (t["frame"] != 5)].reset_index(drop=True)
    assert len(t) > 100
    return t


def test_decoder_vectors_are_the_features_at_the_saved_anchors(world: TinyWorld, model: torch.nn.Module,
                                                               table: pd.DataFrame) -> None:
    alphas = H.alphas_of(world.part)
    found = F.decoder_vectors(model, world.part.windows, alphas, table, "cpu")
    for i in (0, len(table) // 2, len(table) - 1):
        r = table.iloc[i]
        f = int(r["frame"])
        with torch.no_grad():
            x = torch.from_numpy(np.array(world.part.windows[f:f + 1], np.float32))[:, None]
            out, features = model(x, torch.tensor([alphas[f]], dtype=torch.float32), None, supervised=1)
        at = features[0, :, int(r["anchor_row"]), int(r["anchor_col"])].numpy()
        np.testing.assert_allclose(found[i], at, atol=1e-5)
        assert float(out["heatmaps"][0][0, 0, int(r["anchor_row"]), int(r["anchor_col"])]) == pytest.approx(
            r["score"], abs=1e-4)


def test_scorers_change_the_score_and_nothing_else(world: TinyWorld, model: torch.nn.Module, table: pd.DataFrame,
                                                   tmp_path: Path) -> None:
    b, alphas = world.b, H.alphas_of(world.part)
    kernels = Kernels.load(b.a.layout.measure / "kernels.npz")
    world.part.__dict__["_clipped"] = {}                               # no synthetic frame exceeds the upper limit
    vectors = F.decoder_vectors(model, world.part.windows, alphas, table, "cpu")
    measured = F.measure_table(world.part, table, kernels)
    with pytest.raises(ValueError, match="must not see lattice"):
        F.tokens_of(b, measured.assign(lattice_px=1.0), vectors, alphas)
    tokens = F.tokens_of(b, measured, vectors, alphas)
    target = np.random.default_rng(0).choice([1, 0, -1], len(table), p=[0.4, 0.5, 0.1]).astype(np.int8)
    scorers = F.fit_scorers(b, 0, tokens, target, "cpu", tmp_path)
    assert list(scorers) == ["R1", "R3"]
    for kind, scorer in scorers.items():
        # Logit, intensity, contrast, 32 features, two availability bits and the angle code: no room for a lattice.
        assert scorer[0].enter.in_features == 3 + 32 + 2 + int(b.a.r5["heads"]["angle_embedding"])
        new = F.rescored(b, table, scorer, tokens, "cpu")
        assert np.isfinite(new["score"]).all() and not np.array_equal(new["score"], table["score"]), kind
        pd.testing.assert_frame_equal(new.drop(columns="score"), table.drop(columns="score"))
    history = pd.read_csv(tmp_path / "history-s0.csv")
    assert history["parameters"].max() / history["parameters"].min() - 1 < 0.10


def test_refiners_learn_a_shift_and_leave_the_detector_and_suppressed_maxima_alone(
        world: TinyWorld, model: torch.nn.Module, table: pd.DataFrame, tmp_path: Path) -> None:
    def settings(epochs: int) -> RoundB:
        refine = world.b.cfg["refine"] | {"epochs": epochs, "lr": 3e-3}
        return RoundB(world.b.a, world.b.s, world.b.cfg | {"refine": refine}, world.b.path)

    before = {k: v.clone() for k, v in model.state_dict().items()}
    some = table[table["frame"] < 2].reset_index(drop=True)            # one batch of two frames per epoch
    shift = np.full((len(some), 2), np.nan, np.float32)
    shift[::2] = 0.4, -0.3                                             # half of the candidates are matched
    first, again = (F.fit_refiners(settings(2), 0, model, world.part, some, shift, "cpu", tmp_path / k) for k in "ab")
    assert all(same_state(first[k].state_dict(), again[k].state_dict()) for k in first)
    refiners = F.fit_refiners(settings(40), 0, model, world.part, some, shift, "cpu", tmp_path / "c")
    assert same_state(before, model.state_dict()) and not model.training
    some = some.assign(suppressor_2=np.where(np.arange(len(some)) % 5 == 4, 0, -1))
    windows, alphas = world.part.windows[:2], H.alphas_of(world.part)[:2]
    out = F.refined_tables(settings(2), model, refiners, windows, alphas, some, "cpu")
    kept = some["suppressor_2"].to_numpy() < 0
    for kind, t in out.items():
        moved = t[["row", "col"]].to_numpy() - some[["row", "col"]].to_numpy()
        assert (moved[~kept] == 0).all(), kind
        rest = np.hypot(*(moved[kept & (t["status"] == 0)] - [0.4, -0.3]).T).mean()
        assert rest < 0.5 * np.hypot(0.4, 0.3), (kind, rest)           # forty updates remove more than half of it
        same = ["frame", "site", "anchor_row", "anchor_col", "score", "suppressor_2"]
        pd.testing.assert_frame_equal(t[same], some[same])


def test_a_head_family_of_the_detector_or_the_evaluation_is_refused(world: TinyWorld) -> None:
    folder = world.b.a.layout.manifest
    folder.mkdir(parents=True, exist_ok=True)
    for name, family in (("train", "a"), ("primary", "b"), ("additional", "c")):
        pd.DataFrame({"family_id": [family]}).to_parquet(folder / f"{name}.parquet")
    H.check_families(world.b, {"x", "y"})
    for family in "abc":
        with pytest.raises(Blocked, match="1 head families"):
            H.check_families(world.b, {"x", family})


def test_the_head_settings_open_the_head_role_only_and_write_elsewhere(world: TinyWorld) -> None:
    b = world.b
    assert b.head.r7["census"]["open_roles"] == ["head"]
    assert b.a.r7["census"]["open_roles"] == ["detector", "validation"]
    assert b.head.layout.root == b.root / "head-part" and b.a.layout.root not in b.head.layout.root.parents


@pytest.mark.parametrize("arm", ["D1", "D3"])
def test_set_proposals_are_the_queries_of_the_arm(world: TinyWorld, arm: str, tmp_path: Path) -> None:
    b, part = world.b, world.part
    folder = b.s.layout.fit_dir(arm, 0)
    if not (folder / "done.json").exists():
        T.run_arm(b, world.plan, "diffusion" if arm == "D3" else "set", arm, 0, world.data, "cpu")
    model = T.load_arm(b, world.plan, "diffusion" if arm == "D3" else "set", arm, 0, "cpu")
    record = write_centers(model, part, "cpu", None, tmp_path / "t.parquet")
    table, alphas = pd.read_parquet(tmp_path / "t.parquet"), H.alphas_of(part)
    x = torch.from_numpy(np.array(part.windows[7:8], np.float32))[:, None]
    logit, center = model.predict(x, torch.tensor([alphas[7]], dtype=torch.float32), [7])
    own = concat_frames([center_table(logit[0].numpy(), center[0].numpy(), alphas[7])], range(1))
    seen = table[table["frame"] == 7].reset_index(drop=True)
    assert len(seen) == len(own) <= model.queries and record["total"] == len(table)
    np.testing.assert_allclose(seen[["row", "col", "score"]], own[["row", "col", "score"]], atol=2e-3)


def test_the_learning_panel_of_a_set_arm_ranks_and_leaves_the_fit_alone(world: TinyWorld) -> None:
    b = world.b
    part = replace(world.part, labels=replace(world.part.labels, frames=world.part.frames))
    part.__dict__["windows"] = world.part.windows
    progress = T.SetProgress(b, "cpu", None, part, np.arange(12))
    arm = T.build_arm(b, world.plan, "diffusion", "D3", 0, 8, "cpu")
    before, state = {k: v.clone() for k, v in arm.model.state_dict().items()}, torch.get_rng_state()
    for draw in (0, 0, 1):
        progress.start(arm, {"draw": draw}, draw)
    first, same, other = progress.finish()
    assert same_state(before, arm.model.state_dict()) and torch.equal(state, torch.get_rng_state())
    assert arm.model.training and first == pytest.approx(same, nan_ok=True)
    assert first["val_loss"] != other["val_loss"] and np.isfinite(first["val_loss"])
    assert first["val_loss"] == pytest.approx(np.mean([first[f"val_confidence_{k}"] + first[f"val_center_{k}"]
                                                       for k in range(3)]), rel=1e-5)


def test_threads_are_bounded() -> None:
    os.environ.pop("SLURM_CPUS_PER_TASK", None)
    assert W.cpu_workers() == 4
