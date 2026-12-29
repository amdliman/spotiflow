"""Round B training steps, starting points, controls and exact resumption on a tiny synthetic run (CPU)."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from roundb_helpers import TinyWorld, same_state, tiny_world, weights

from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.roundb import arms as A
from bragg_spotiflow.roundb import training as T
from bragg_spotiflow.roundb.settings import RoundB


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> TinyWorld:
    torch.set_num_threads(4)                                      # resumed CPU fits agree only with equal thread counts
    return tiny_world(tmp_path_factory.mktemp("roundb"))


def batch_of(w: TinyWorld, positions: list[int]) -> dict[str, torch.Tensor]:
    return collate([w.data.examples[i] for i in positions])


def penalty(w: TinyWorld, kind: str) -> A.PenaltyArm:
    return A.PenaltyArm(w.b, Kernels.load(w.b.a.layout.measure / "kernels.npz"), kind, 0, 8, 2, "cpu")


def test_without_mined_pixels_a_penalty_step_is_the_round_7_step(world: TinyWorld) -> None:
    batch, plain, arm = batch_of(world, [0, 3]), GridArm(world.b.a, "MS4", 0, 8, "cpu"), penalty(world, "targeted")
    arm.miner.cfg = arm.miner.cfg | {"steps": [[2.0, 1.0]]}                  # no rank reaches 2: every weight is zero
    logs = plain.step([batch], 4), arm.step([batch], 4)
    assert logs[0]["loss"] == pytest.approx(logs[1]["loss"], abs=0) and logs[1]["increment"] == 0
    assert same_state(plain.model.state_dict(), arm.model.state_dict())


def test_the_extra_weight_never_touches_protected_pixels_and_shuffling_keeps_its_mass(world: TinyWorld) -> None:
    batch, extra = batch_of(world, [0, 3]), {}
    # Bright pixels of different height and a grid of candidates: many eligible errors with unequal weights.
    batch["img"] = 0.65 + 0.3 * torch.rand(2, 1, 256, 256, generator=torch.Generator().manual_seed(0))
    logits = torch.full((2, 256, 256), -5.0)
    logits[:, 8:248:6, 8:248:6] = 3.0
    flow = torch.zeros(2, 3, 256, 256)
    flow[:, 0] = 1.0
    for kind in ("targeted", "shuffled"):
        arm = penalty(world, kind)
        ranks = np.concatenate([f["rank_I"] for f in arm.miner.eligible(logits, flow, batch)])
        assert len(ranks) > 100 and len(np.unique(ranks)) > 5
        arm.miner.cfg = arm.miner.cfg | {"steps": [[float(np.quantile(ranks, q)), w] for q, w in ((0.5, 1), (0.9, 4))]}
        extra[kind], stats = arm.miner.weights(logits, flow, batch, seed=0, epoch=2, update=4,
                                               permute=kind == "shuffled")
        assert stats["nonzero"] > 0
        for i in range(2):
            for name, margin in (("accepted", arm.miner.margin), ("unresolved", 2.0)):
                a, z = batch[f"{name}_offsets"][i:i + 2].tolist()
                at = extra[kind][i, 0].nonzero().double()
                if z > a and len(at):
                    assert torch.cdist(at, batch[name][a:z]).min() > margin
            assert not (extra[kind][i, 0] > 0)[batch["heatmap_lv0"][i, 0] >= 0.01].any()
    one, two = extra["targeted"], extra["shuffled"]
    assert not torch.equal(one, two)
    for i in range(2):
        assert np.array_equal(np.sort(one[i][one[i] > 0]), np.sort(two[i][two[i] > 0]))


def test_context_arms_take_the_slots_and_start_of_the_reference(world: TinyWorld) -> None:
    b, plan, data = world.b, world.plan, world.data
    r = T.run_arm(b, plan, "context", "attention", 0, data, "cpu", max_updates=1)
    assert (r["status"], r["update"], r["horizon"]) == ("paused", 1, 8)
    by_hand = A.ContextArm(b, "attention", 0, 8, "cpu")
    by_hand.step([batch_of(world, data.schedule.positions("Original", 0, 0)[:2].tolist())], 0)
    assert same_state(by_hand.model.state_dict(), weights(b.s.layout.fit_dir("attention", 0) / "resume.pt"))


def test_a_penalty_fit_continues_the_reference_after_two_passes(world: TinyWorld) -> None:
    b, plan = world.b, world.plan
    folder = b.a.layout.fit_dir("Original", 0)
    arm = T.build_arm(b, plan, "bright", "targeted", 0, 8, "cpu")
    arm.model.load_state_dict(weights(folder / "pass-2.pt"))
    r = T.run_arm(b, plan, "bright", "targeted", 0, world.data, "cpu", max_updates=5)
    assert (r["first_update"], r["update"]) == (4, 5)
    with pytest.raises(RuntimeError, match="differs from the resolved plan"):
        other = plan | {"identity": {"checkpoints": {"Original-s0": plan["identity"]["checkpoints"]["Original-s0"]
                                                     | {"pass-2.pt": "0"}}}}
        T.parent_state(b, other, 0)


def test_an_unweighted_continuation_reproduces_the_rest_of_the_reference(
        world: TinyWorld, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The unchanged comparator of the penalty is the finished Round A fit; this shows that it is the right one."""
    b, plan = world.b, world.plan
    build = T.build_arm

    def without_weights(*args: object) -> A.PenaltyArm:
        arm = build(*args)
        arm.miner.cfg = arm.miner.cfg | {"steps": [[2.0, 1.0]]}
        return arm

    monkeypatch.setattr(T, "build_arm", without_weights)
    r = T.run_arm(b, plan, "bright", "shuffled", 0, world.data, "cpu")
    assert r["status"] == "complete" and r["update"] == 8
    assert same_state(weights(b.s.layout.fit_dir("shuffled", 0) / "pass-4.pt"),
                      weights(b.a.layout.fit_dir("Original", 0) / "pass-4.pt"))
    shutil.rmtree(b.s.layout.fit_dir("shuffled", 0))


@pytest.mark.parametrize("arm", ["D1", "D3"])
def test_an_interrupted_set_fit_continues_bit_by_bit(world: TinyWorld, arm: str) -> None:
    b, plan = world.b, world.plan
    stage, folder = "diffusion" if arm == "D3" else "set", b.s.layout.fit_dir(arm, 0)
    whole = T.run_arm(b, plan, stage, arm, 0, world.data, "cpu")
    expected, trace = weights(folder / "pass-4.pt"), pd.read_parquet(folder / "trace.parquet")
    shutil.rmtree(folder)
    for stop in (1, 5):
        assert T.run_arm(b, plan, stage, arm, 0, world.data, "cpu", max_updates=stop)["status"] == "paused"
    again = T.run_arm(b, plan, stage, arm, 0, world.data, "cpu")
    assert again["checkpoint"] is not None and again["streams"] == whole["streams"]
    assert same_state(expected, weights(folder / "pass-4.pt"))
    pd.testing.assert_frame_equal(trace, pd.read_parquet(folder / "trace.parquet"))
    assert {"confidence_0", "center_2", "matched", "overflow"} <= set(trace.columns)
    with pytest.raises(RuntimeError, match="another configuration"):
        T.run_arm(b, plan | {"identity_sha256": "other"}, stage, arm, 0, world.data, "cpu")


def test_set_arms_start_from_the_reference_encoder_and_see_equal_noise(world: TinyWorld) -> None:
    b, plan = world.b, world.plan
    arms = {k: T.build_arm(b, plan, "diffusion" if k in ("D2", "D3") else "set", k, 0, 8, "cpu")
            for k in ("D0", "D1", "D2", "D3")}
    final = weights(b.a.layout.fit_dir("Original", 0) / "pass-4.pt")
    for arm in arms.values():
        image = {k.removeprefix("image."): v for k, v in arm.model.state_dict().items() if k.startswith("image.")}
        assert image and all(torch.equal(v, final[k]) for k, v in image.items())
        assert arm.queries == 60
    sites = arms["D2"].sites(batch_of(world, [0, 3]))
    one, two = (arms[k].inputs(sites, 5) for k in ("D2", "D3"))
    assert torch.equal(one[0], two[0]) and torch.equal(one[1], two[1])
    assert not torch.equal(one[0], arms["D2"].inputs(sites, 6)[0])


def test_set_arms_differ_only_in_mixing_and_denoising_and_train_the_encoder(world: TinyWorld) -> None:
    b, plan = world.b, world.plan
    arms = {k: T.build_arm(b, plan, "diffusion" if k in ("D2", "D3") else "set", k, 0, 8, "cpu")
            for k in ("D0", "D1", "D2", "D3")}
    reference = weights(b.a.layout.fit_dir("Original", 0) / "pass-4.pt")
    batch, common = batch_of(world, [0, 3]), []
    for arm in arms.values():
        group, = arm.optimizer.param_groups                            # one learning rate for encoder and new parts
        assert {id(p) for p in group["params"]} == {id(p) for p in arm.model.parameters()}
        assert all(p.requires_grad for p in arm.model.parameters())
        common.append(({k: v for k, v in group.items() if k != "params"}, arm.times, arm.queries, arm.horizon, arm.cfg))
        terms = arm.step([batch], 0)
        assert {f"center_{i}" for i in range(3)} <= set(terms) and "center_3" not in terms      # three evaluations
        moved = [k for k, p in arm.model.image.named_parameters() if not torch.equal(p, reference[k])]
        assert any("encoder" in k.lower() or "down" in k.lower() for k in moved), moved[:5]
        new = [k for k in arm.model.state_dict() if not k.startswith("image.")]
        assert new and not set(new) & set(reference)                   # nothing new is copied from the reference
    assert all(c == common[0] for c in common[1:])


def test_prediction_does_not_depend_on_the_batch(world: TinyWorld) -> None:
    arm = T.build_arm(world.b, world.plan, "diffusion", "D3", 0, 8, "cpu")
    torch.nn.init.normal_(arm.model.move.weight, std=0.2)
    arm.model.eval()
    batch = batch_of(world, [0, 3])
    kept: list = []
    logit, center = arm.predict(batch["img"], batch["angle"], [0, 3], keep=kept)
    alone = arm.predict(batch["img"][1:], batch["angle"][1:], [3])
    assert len(kept) == 3 and torch.allclose(center[1:], alone[1], atol=1e-2) and torch.allclose(logit[1:], alone[0],
                                                                                                 atol=1e-3)
    assert not torch.allclose(arm.predict(batch["img"], batch["angle"], [0, 3], draw=1)[1], center)


def test_a_guard_pauses_and_wrong_frames_stop_the_fit(world: TinyWorld) -> None:
    b, plan = world.b, world.plan
    r = T.run_arm(b, plan, "context", "conv", 0, world.data, "cpu", guard=lambda left, pace: "no time left")
    assert (r["status"], r["reason"], r["update"]) == ("paused", "no time left", 1)
    positions = world.data.schedule.positions

    class Wrong:
        slots, digest = world.data.schedule.slots, world.data.schedule.digest
        positions = staticmethod(lambda arm, seed, j: np.roll(positions(arm, seed, j), 1))

    with pytest.raises(RuntimeError, match="did not deliver"):
        T.run_arm(b, plan, "context", "conv", 0, replace(world.data, schedule=Wrong()), "cpu")


def test_label_sites_are_the_cached_centers(world: TinyWorld) -> None:
    refs = world.part.labels.references
    accepted, _ = A.LabelSites(world.part).sites(4, 2.0)
    assert np.allclose(accepted, refs.loc[refs["frame"] == 4, ["row", "col"]])
    assert isinstance(world.b, RoundB)
