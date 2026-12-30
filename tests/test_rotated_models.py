"""The center detectors, the auxiliary task, the frame stream and the fork on synthetic frames, all on the CPU."""

from __future__ import annotations

import copy
import inspect
import itertools
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from rotated_helpers import precision_gaps, tiny_data, tiny_study

from bragg_spotiflow.config import read_json, sha256_file
from bragg_spotiflow.rotated import arms as A
from bragg_spotiflow.rotated import contrastive as C
from bragg_spotiflow.rotated import predict as I
from bragg_spotiflow.rotated import training as T
from bragg_spotiflow.rotated.sampler import SiblingSchedule, schedule_record
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, KINDS, SCHEDULES, SHARED, Study
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.roundb import setmodel as M

PLAN = (1, 1)


@pytest.fixture
def s(tmp_path: Path) -> Study:
    return tiny_study(tmp_path)


def start_of(s: Study, seed: int = 0) -> dict[str, torch.Tensor]:
    return A.make_arm(s, SHARED, seed, 6, "cpu").model.state_dict()


def arm_of(s: Study, system: str, data: T.FitData, start: dict[str, torch.Tensor]) -> A.CenterArm:
    return A.make_arm(s, system, 0, 6, "cpu", 60, start, data.part.frames["frame_id"].to_numpy(object))


def batch_of(s: Study, data: T.FitData, system: str = "ordinary", rows: tuple[int, int] = (3, 7)) -> dict:
    return next(iter(loader(s, data.examples(system), list(rows), "cpu")))


# ------------------------------------------------------------------------------------------------------ frame stream


def frames_with(views: dict[tuple[str, str], int], depths: int = 1) -> pd.DataFrame:
    rows = [{"parent_uuid": p, "kind": k, "child_uuid": f"{p}-{k}{i}", "depth_index": d, "alpha_mrad": a}
            for (p, k), n in views.items() for i in range(n) for d in range(depths) for a in (1, 2, 4)]
    return pd.DataFrame(rows).assign(frame=range(len(rows)))


def test_passes_alternate_the_views_and_cycle_the_siblings_across_the_fork() -> None:
    frames = frames_with({("p", "Z"): 3, ("p", "F"): 2, ("q", "Z"): 1, ("q", "F"): 1}, depths=2)
    triplets = pd.DataFrame({"parent_uuid": ["p", "q", "p", "q"], "depth_index": [0, 0, 1, 1]})
    schedule = SiblingSchedule(triplets, frames, "order", "test")
    child, kind = frames["child_uuid"].to_numpy(), frames["kind"].to_numpy()
    seen = [child[schedule.shown(j)[:, 0]] for j in range(8)]
    views = [kind[schedule.shown(j)[:, 0]] for j in range(8)]
    assert all((np.sort(v) == ["F", "F", "Z", "Z"]).all() and (v != w).all() for v, w in itertools.pairwise(views))
    own = [seen[j][0] for j in range(8) if views[j][0] == "Z"]
    assert len(set(own[:3])) == 3 and own[3] == own[0]                 # three siblings in turn, then the first again
    record = schedule_record(schedule, frames, triplets.iloc[:0], 4, 0, [(2, 2), (4, 4)])
    # A pass has one number in the whole study, so a fork continues the cycle where the shared fit stopped.
    assert T.passes_of(SHARED, (2, 4)) == (0, 2) and T.passes_of("diffusion", (2, 4)) == (2, 4)
    assert list(record["streams"]) == [f"s0-p{j}" for j in range(8)] and len(set(record["streams"].values())) == 8
    assert record["updates_per_pass"] == 3


def test_the_longest_plan_cycles_all_siblings_and_counts_distinct_frames_and_repeats() -> None:
    """Every pass of 4 + 20 is checked and hashed; a view repeats only after all its siblings, also after the fork."""
    views = {("p", "Z"): 1, ("p", "F"): 5, ("q", "Z"): 12, ("q", "F"): 15}
    frames = frames_with(views, depths=2)
    triplets = pd.DataFrame({"parent_uuid": ["p", "q", "p", "q"], "depth_index": [0, 0, 1, 1]})
    schedule = SiblingSchedule(triplets, frames, "order", "test")
    record = schedule_record(schedule, frames, triplets.iloc[:0], 4, 0, SCHEDULES)
    assert T.passes_of(SHARED, SCHEDULES[0]) == (0, 4) and T.passes_of("advanced", SCHEDULES[0]) == (4, 20)
    assert list(record["streams"]) == [f"s0-p{j}" for j in range(24)]
    assert record["streams"]["s0-p23"] == schedule.digest(0, 23) and len(set(record["streams"].values())) == 24
    child, kind = frames["child_uuid"].to_numpy(), frames["kind"].to_numpy()
    first = np.stack([schedule.shown(j)[:, 0] for j in range(24)])                    # (passes, triplets)
    for i, parent in enumerate(triplets["parent_uuid"]):
        for k in KINDS:
            n, own = views[parent, k], [c for c in child[first[:, i]] if c.startswith(f"{parent}-{k}")]
            assert len(own) == 12 and all(own[j] == own[j % n] for j in range(12)) and len(set(own)) == min(n, 12)
    assert all(sorted(kind[p]) == ["F", "F", "Z", "Z"] for p in first)
    plan = record["plans"]["4+20"]
    # Two depths and three angles of 1, 5, 12 and 12 different views in twelve showings each. The two depths take the
    # fifteen F views of the second parent in different orders and together show all of them.
    assert plan["distinct_frames"] == 6 * (1 + 5 + 12 + 12) and plan["frames_shown"] == 24 * schedule.slots == 288
    assert plan["repeats"] == 288 - 180 and plan["distinct_views"] == len(set(child[first.ravel()])) == 33
    assert sum(int(k) * n for k, n in plan["times_shown"].items()) == 288
    assert plan["further_updates_per_system"] == 60 and plan["updates"] == 3 * (4 + 4 * 20)
    short = record["plans"]["4+4"]
    assert short["distinct_frames"] == 6 * (1 + 4 + 4 + 4) and short["repeats"] == 96 - 78


def test_the_stream_needs_both_views_and_every_scheduled_frame() -> None:
    triplets = pd.DataFrame({"parent_uuid": ["p"], "depth_index": [0]})
    with pytest.raises(Blocked, match="no F view"):
        SiblingSchedule(triplets, frames_with({("p", "Z"): 1}), "order", "test")
    frames = frames_with({("p", "Z"): 1, ("p", "F"): 1})
    with pytest.raises(Blocked, match="not in the training part"):
        SiblingSchedule(triplets, frames.iloc[1:], "order", "test")
    with pytest.raises(Blocked, match="occurs twice"):
        SiblingSchedule(triplets, pd.concat([frames, frames.iloc[:1]]), "order", "test")


# ----------------------------------------------------------------------------------------------------------- decoder


def test_the_fast_reading_equals_the_plain_one_with_its_gradients() -> None:
    torch.manual_seed(0)
    maps = [torch.rand(2, 8, 256 // k, 256 // k, dtype=torch.float64) for k in M.STRIDES]
    memory = torch.cat([m.flatten(2).transpose(1, 2) for m in maps], dim=1).requires_grad_()
    points = (torch.rand(2, 5, 4, 4, 3, 2, dtype=torch.float64) * 300 - 20).requires_grad_()
    weights = torch.rand(2, 5, 4, 4, 3, dtype=torch.float64).requires_grad_()
    fast = M.read(memory, points, weights)
    slow = torch.zeros_like(fast)
    back = memory.transpose(1, 2).split([(256 // k) ** 2 for k in M.STRIDES], dim=2)
    for j, k in enumerate(M.STRIDES):
        level = back[j].reshape(2, 8, 256 // k, 256 // k)
        for g in range(4):
            v = M.sample(level[:, 2 * g:2 * g + 2], points[:, :, g, j].flatten(1, 2), k).view(2, 5, 3, 2)
            slow = slow + torch.nn.functional.one_hot(torch.tensor(g), 4)[:, None] * (
                v * weights[:, :, g, j, :, None]).sum(dim=2)[:, :, None]
    assert torch.allclose(fast, slow, rtol=0, atol=1e-12)
    pull = torch.rand_like(fast)
    a, b = (torch.autograd.grad((x * pull).sum(), (memory, points, weights), retain_graph=True) for x in (fast, slow))
    assert all(torch.allclose(x, y, rtol=0, atol=1e-10) for x, y in zip(a, b, strict=True))


@pytest.fixture
def strict(s: Study) -> Iterator[None]:
    """The numerical settings of a GPU job; the settings of the other tests come back afterwards."""
    T.configure(s)
    yield
    torch.use_deterministic_algorithms(False)
    torch.utils.deterministic.fill_uninitialized_memory = True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compares GPU kernels")
def test_a_gpu_step_repeats_exactly(s: Study, strict: None) -> None:
    data = tiny_data(s)
    names = data.part.frames["frame_id"].to_numpy(object)
    start, batch = start_of(s), next(iter(loader(s, data.examples("advanced"), [3, 7], "cuda")))
    ends = []
    for _ in range(2):
        arm = A.make_arm(s, "advanced", 0, 50, "cuda", 60, start, names)
        for u in range(8):
            arm.step([batch], u)
        ends.append(copy.deepcopy(arm.model.state_dict()))
    assert all(torch.equal(v, ends[1][k]) for k, v in ends[0].items())

    arm.optimizer.zero_grad(set_to_none=True)
    terms, _ = arm.terms(batch, 9)
    (terms["loss"] + terms["auxiliary"]).backward()
    assert {n for n, p in arm.model.named_parameters() if p.grad is None} == set()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compares GPU kernels")
@pytest.mark.parametrize("system", ["spotiflow", "ordinary", "diffusion", "advanced"])
def test_the_number_formats_of_a_gpu_job_agree_with_32_bit_floats(s: Study, strict: None, system: str) -> None:
    data = tiny_data(s)
    names = data.part.frames["frame_id"].to_numpy(object)
    batch = next(iter(loader(s, data.examples(system), [3, 7], "cpu")))
    gaps = precision_gaps(s, system, start_of(s), batch, names, 60, 40)
    print(system, {k: f"{v:.1e}" for k, v in gaps.items()})
    assert gaps["logit (max)"] < 0.05 and gaps["raw (max)"] < 0.05 and gaps["flow (max)"] < 0.1
    assert gaps["refined px (p99)"] < 0.05 and gaps["other flow status"] < 0.01
    assert all(v < 1e-3 for k, v in gaps.items() if k.endswith(" loss"))
    assert gaps["flow head gradient"] < 0.05 and gaps["cosine"] > 0.999 and gaps["changed weights"] < 0.2


def test_all_center_detectors_start_with_the_same_weights_and_clock(s: Study) -> None:
    data, start = tiny_data(s), start_of(s)
    arms = {k: arm_of(s, k, data, start) for k in CENTERS}
    states = [a.model.state_dict() for a in arms.values()]
    assert all(torch.equal(v, x[k]) for x in states[1:] for k, v in states[0].items())
    assert all(a.times == [1.0, 0.5, 0.0] for a in arms.values())
    assert arms["diffusion"].input_noise_px == pytest.approx([64.0, 8.0, 1.0]) == arms["advanced"].input_noise_px
    assert arms["ordinary"].input_noise_px is None
    # Everything of the shared fit is there under its own name, but not the heatmap head.
    kept = {k.removeprefix("image."): v for k, v in states[0].items() if k.startswith("image.")}
    assert kept.keys() == {k for k in start if not k.startswith("net._post")}
    assert all(torch.equal(v, start[k]) for k, v in kept.items()) and any(k.startswith("net._flow") for k in kept)


def test_noise_and_starts_belong_to_the_frame_and_not_to_the_batch(s: Study) -> None:
    data, start = tiny_data(s), start_of(s)
    a, b = arm_of(s, "diffusion", data, start), arm_of(s, "advanced", data, start)
    sites = [torch.rand(5, 2) * 200, torch.rand(9, 2) * 200]
    x, t = a.noise(sites, ["f1", "f2"], 3)
    y, u = b.noise(sites[::-1], ["f2", "f1"], 3)
    assert torch.equal(x, y.flip(1)) and torch.equal(t, u.flip(1))
    assert not torch.equal(x, a.noise(sites, ["f1", "f2"], 4)[0])
    assert torch.equal(A.start_centers(60, ["f1", "f2"], "x", 0)[1], A.start_centers(60, ["f2"], "x", 0)[0])
    assert not torch.equal(A.start_centers(60, ["f1"], "x", 0), A.start_centers(60, ["f1"], "x", 0, draw=1))


def test_inference_takes_no_label_and_repeats_exactly(s: Study) -> None:
    for f in (A.CenterArm.predict, I.write_predictions, I.network_of):
        source = inspect.getsource(f)
        assert not any(w in source for w in ("accepted", "unresolved", "sites(", "labels"))
    data = tiny_data(s)
    arm = arm_of(s, "diffusion", data, start_of(s))
    x, angle = torch.rand(2, 1, 256, 256), torch.tensor([1.0, 4.0])
    both, alone = arm.predict(x, angle, ["f1", "f2"]), arm.predict(x[1:], angle[1:], ["f2"])
    assert torch.allclose(both[1][1], alone[1][0], atol=1e-4) and torch.allclose(both[0][1], alone[0][0], atol=1e-5)
    kept: dict = {}
    again = arm.predict(x, angle, ["f1", "f2"], keep=kept)
    assert torch.equal(both[0], again[0]) and len(kept["steps"]) == 3 and kept["flow"].shape == (2, 3, 256, 256)


@pytest.mark.parametrize("system", ["spotiflow", "ordinary"])
def test_a_part_cut_to_its_first_frames_gives_their_predictions(s: Study, tmp_path: Path, system: str) -> None:
    """The timing predicts only a few frames of the large training part, whose input file holds all of them."""
    data = tiny_data(s)
    arm, tables = arm_of(s, system, data, start_of(s)), []
    np.save(data.part.directory / "inputs.npy", data.part.windows)
    for n in (5, len(data.part.frames)):
        part = replace(data.part, frames=data.part.frames.iloc[:n])
        assert I.write_predictions(s, arm, part, "cpu", None, tmp_path / f"{n}.parquet")["frames"] == n
        tables.append(pd.read_parquet(tmp_path / f"{n}.parquet"))
    few, full = tables[0], tables[1][tables[1]["frame"] < 5]
    assert few["frame"].tolist() == full["frame"].tolist() and np.allclose(few["score"], full["score"], atol=1e-4)


# ------------------------------------------------------------------------------------------------------ auxiliary task


def test_pairs_keep_their_distances() -> None:
    cfg = {"sources": 32, "positive_px": 1.0, "negative_px": [2.0, 5.0], "clear_px": 2.0, "attempts": 8}
    rng = np.random.default_rng(0)
    accepted, unresolved = rng.uniform(5, 250, (60, 2)), rng.uniform(5, 250, (15, 2))
    valid = np.ones((256, 256), bool)
    valid[:, 128:] = False
    p = C.frame_pairs(accepted, unresolved, valid, cfg, np.random.default_rng(1))
    n = np.arange(len(p["points"]))
    near, far = p["points"][n, p["positive"]], p["points"][n, 1 - p["positive"]]
    every = np.concatenate([accepted, unresolved])
    distance = np.linalg.norm(near - p["source"], axis=1)
    assert len(n) > 5 and (distance <= 1).all() and set(p["positive"]) == {0, 1}
    others = np.linalg.norm(near[:, None] - every[None], axis=-1)
    assert (np.sort(others, axis=1)[:, 1] > 2).all() and np.allclose(others.min(axis=1), distance)
    assert (np.linalg.norm(far[:, None] - every[None], axis=-1).min(axis=1) > 2).all()
    span = np.linalg.norm(far - p["source"], axis=1)
    assert ((span > 2) & (span <= 5)).all()
    assert (np.rint(np.concatenate([near, far])[:, 1]) < 128).all()                       # supervised pixels only
    assert C.frame_pairs(np.empty((0, 2)), unresolved, valid, cfg, rng)["asked"] == 0


def step_of(s: Study, system: str, data: T.FitData, start: dict, weight: float | None = None
            ) -> tuple[dict[str, float], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Losses, gradients and new weights of the first update."""
    if weight is not None:
        cfg = copy.deepcopy(s.cfg)
        cfg["set"]["contrastive"]["weight"] = weight
        s = replace(s, cfg=cfg)
    arm = arm_of(s, system, data, start)
    logs = arm.step([batch_of(s, data, system)], 0)
    return logs, {k: p.grad.clone() for k, p in arm.model.named_parameters() if p.grad is not None}, {
        k: v.clone() for k, v in arm.model.state_dict().items()}


def test_with_weight_zero_the_advanced_detector_is_the_diffusion_detector(s: Study) -> None:
    data, start = tiny_data(s), start_of(s)
    logs, grads, state = step_of(s, "diffusion", data, start)
    logs0, grads0, state0 = step_of(s, "advanced", data, start, weight=0.0)
    assert logs0["loss"] == logs["loss"] and logs0["auxiliary"] == 0.0
    assert all(torch.equal(v, state0[k]) for k, v in state.items())
    assert all(torch.allclose(v, grads0[k], rtol=0, atol=0) for k, v in grads.items())
    logs1, _, state1 = step_of(s, "advanced", data, start)
    assert logs1["loss"] == logs["loss"] and logs1["auxiliary"] > 0               # same main loss, another update
    assert any(not torch.equal(v, state1[k]) for k, v in state.items())


def test_the_auxiliary_points_leave_the_main_outputs_unchanged(s: Study) -> None:
    data = tiny_data(s)
    arm = arm_of(s, "advanced", data, start_of(s))
    arm.step([batch_of(s, data)], 0)
    model = arm.model.eval()
    x, angle = torch.rand(1, 1, 256, 256), torch.tensor([2.0])
    features = model.features(x, angle)
    before = model.decode(features, arm.even[None], torch.ones(1))
    points = torch.rand(1, 6, 2, 2) * 250
    logit, center = C.decode_pairs(model, features, points)
    after = model.decode(features, arm.even[None], torch.ones(1))
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    # A pair sees the image and its partner only: the same as a decoder call with these two queries.
    for k in range(6):
        z, c = model.decode(features, points[:, k], torch.zeros(1))
        assert torch.allclose(z[0], logit[0, k], atol=1e-5) and torch.allclose(c[0], center[0, k], atol=1e-4)


def test_the_auxiliary_loss_reaches_the_shared_weights_after_the_first_update(s: Study) -> None:
    data = tiny_data(s)
    arm = arm_of(s, "advanced", data, start_of(s))
    logs = [arm.step([batch_of(s, data)], k) for k in range(3)]
    assert all(x["gradient_set"] > 0 and x["gradient_flow"] > 0 and x["gradient_auxiliary"] > 0 for x in logs)
    terms, _ = arm.terms(batch_of(s, data), 3)
    encoder = [p for n, p in arm.model.named_parameters() if n.startswith("image") and p.requires_grad]
    found = torch.autograd.grad(terms["auxiliary"], encoder, allow_unused=True)
    assert any(g is not None and g.abs().sum() > 0 for g in found)


# ------------------------------------------------------------------------------------------------------------ training


@pytest.mark.parametrize("system", CENTERS)
def test_every_system_learns_two_frames(s: Study, system: str) -> None:
    data = tiny_data(s)
    s.v2["train"]["lr"] = 3e-3
    arm = A.make_arm(s, system, 0, 10**6, "cpu", 60, start_of(s), data.part.frames["frame_id"].to_numpy(object))
    batch = batch_of(s, data)
    # The noise belongs to the update, so the first update is asked again after the training.
    before = {k: float(v) for k, v in arm.terms(batch, 0)[0].items()}
    for k in range(15):
        arm.step([batch], k)
    after = {k: float(v) for k, v in arm.terms(batch, 0)[0].items()}
    assert after["loss"] < 0.8 * before["loss"] and after["center"] < before["center"]


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Study, T.FitData, dict]:
    """The shared fit and its four copies."""
    s = tiny_study(tmp_path_factory.mktemp("fits"))
    data = tiny_data(s)
    return s, data, {k: T.run_fit(s, k, 0, PLAN, data, "cpu") for k in (SHARED, *FITTED)}


def test_the_four_copies_share_start_frames_and_updates(fitted: tuple) -> None:
    s, data, _ = fitted
    records = {k: read_json(s.layout.fit_dir(k, 0) / "done.json") for k in (SHARED, *FITTED)}
    assert T.check_forks(records) == []
    assert all(r["fork"]["flow_trained"] for r in records.values())
    parts = {k: set(records[k]["fork"]["start"]) for k in records}
    assert parts[SHARED] == parts["spotiflow"] == {"encoder", "heatmap", "flow"}
    assert all(parts[k] == {"encoder", "flow", "decoder"} for k in CENTERS)
    assert records["ordinary"]["streams"] == {"1": data.schedule.digest(0, 1)}
    assert records[SHARED]["streams"] == {"0": data.schedule.digest(0, 0)}
    bad = copy.deepcopy(records)
    bad["ordinary"]["fork"]["start"]["encoder"] = "other"
    bad["diffusion"]["update"] = 2
    bad["advanced"]["final"] = bad["diffusion"]["final"]
    assert len(T.check_forks(bad)) == 3
    for system, part in (("spotiflow", "heatmap"), ("ordinary", "flow"), ("advanced", "encoder")):
        bad = copy.deepcopy(records)
        bad[system]["fork"]["start"][part] = "other"
        assert T.check_forks(bad) == [f"{system} did not start from the shared {part}"]
    bad = copy.deepcopy(records)
    bad["diffusion"]["fork"]["start"]["heatmap"] = records[SHARED]["final"]["heatmap"]
    bad["ordinary"]["fork"]["flow_trained"] = False
    assert T.check_forks(bad) == ["the flow head of ordinary was not trained",
                                  "diffusion has a heatmap head or another decoder at the start"]


@pytest.mark.parametrize("system", FITTED)
def test_a_paused_fit_ends_with_the_same_weights(fitted: tuple, tmp_path: Path, system: str) -> None:
    s, data, done = fitted
    other = replace(s, layout=replace(s.layout, root=tmp_path / "again"))
    for name in ("receipts", "fits/shared"):
        (other.layout.root / name).parent.mkdir(parents=True, exist_ok=True)
        (other.layout.root / name).symlink_to(s.layout.root / name)
    paused = T.run_fit(other, system, 0, PLAN, data, "cpu", max_updates=2)
    assert paused["status"] == "paused" and paused["update"] == 2
    assert T.run_fit(other, system, 0, PLAN, data, "cpu")["final"] == done[system]["final"]


def test_a_changed_checkpoint_or_plan_is_refused(fitted: tuple) -> None:
    s, data, _ = fitted
    with pytest.raises(RuntimeError, match="another configuration, plan"):
        T.run_fit(s, "ordinary", 0, (1, 2), data, "cpu")
    with pytest.raises(RuntimeError, match="no complete fit"):
        T.load_state(s, "ordinary", 1)
    path = s.layout.fit_dir("diffusion", 0) / "pass-2.pt"
    whole = path.read_bytes()
    path.write_bytes(whole[:-1] + b"x")
    assert sha256_file(path) != read_json(path.parent / "done.json")["checkpoint"]["sha256"]
    with pytest.raises(RuntimeError, match="differs from its record"):
        T.load_state(s, "diffusion", 0)
    path.write_bytes(whole)


def test_no_foreign_weights_can_enter(s: Study) -> None:
    """The only sources of weights are the random start of a seed and the shared fit of this study."""
    with pytest.raises(ValueError, match="random weights"):
        A.make_arm(s, "ordinary", 0, 6, "cpu", 60)
    with pytest.raises(ValueError, match="random weights"):
        A.make_arm(s, SHARED, 0, 6, "cpu", start=start_of(s))
    for module in (T, A, I):
        assert not any(w in inspect.getsource(module) for w in ("from_pretrained", "roundb.parents", "load_reference"))
