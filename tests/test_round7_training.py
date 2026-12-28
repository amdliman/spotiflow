"""Round 7: both arms use the same slots, order, learning rate and first weights; only the shown view differs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from round7_helpers import tiny_part, tiny_round7

from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.round7 import sampler as S
from bragg_spotiflow.round7 import training as T
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.settings import Settings, load_settings
from bragg_spotiflow.train import lr_at

TEXTS = {"parent_text": "r7-parent-v1", "drop_text": "r7-drop-v1", "depth_text": "r7-depth-v1"}
PATTERN = {"Original": ["U"] * 4, "Mixed": ["U", "Z", "U", "F"]}


def frames_of(parents: int, depths: int) -> pd.DataFrame:
    rows = [(f"p{p}", t, a, k) for p in range(parents) for k in "UZF" for a in (1, 2, 4) for t in range(depths)]
    t = pd.DataFrame(rows, columns=["parent_uuid", "depth_index", "alpha_mrad", "kind"])
    return t.sample(frac=1, random_state=0, ignore_index=True).assign(frame=np.arange(len(t)))


@pytest.fixture(scope="module")
def paired() -> tuple[S.Schedule, pd.DataFrame, pd.DataFrame]:
    """Five parents with five depths: 25 triplets, 16 kept."""
    frames = frames_of(5, 5)
    kept, dropped = S.make_triplets([f"p{i}" for i in range(5)], 5, 16, TEXTS)
    return S.Schedule(kept, frames, PATTERN, "sf-bragg-round7"), frames, dropped


# ------------------------------------------------------------------------------------------------------- the schedule


def test_the_tail_is_taken_once_from_different_parents() -> None:
    kept, dropped = S.make_triplets([f"p{i}" for i in range(7)], 3, 16, TEXTS)
    assert len(kept) == 16 and len(dropped) == 5 and dropped["parent_uuid"].is_unique
    assert kept["parent_uuid"].nunique() == 7
    again = S.make_triplets([f"p{i}" for i in reversed(range(7))], 3, 16, TEXTS)
    assert kept.equals(again[0]) and dropped.equals(again[1])                     # the order of the input is irrelevant
    assert np.bincount(kept["phase"]).tolist() == [4] * 4
    with pytest.raises(Blocked, match="complete batches"):
        S.make_triplets([f"p{i}" for i in range(5)], 1, 4, TEXTS)                 # one parent would disappear
    with pytest.raises(ValueError, match="twice"):
        S.make_triplets(["p", "p"], 4, 4, TEXTS)


def test_both_arms_visit_the_same_slots_in_the_same_order(paired: tuple[Any, ...]) -> None:
    schedule, frames, _ = paired
    f = frames.set_index("frame")
    for seed in (0, 1):
        for j in range(4):
            a, b = (f.loc[schedule.positions(arm, seed, j)] for arm in ("Original", "Mixed"))
            same = ["parent_uuid", "depth_index", "alpha_mrad"]
            assert a[same].reset_index(drop=True).equals(b[same].reset_index(drop=True))
            assert set(a["kind"]) == {"U"} and len(a) == schedule.slots == 48
            # Every pass holds the same number of each view at every angle.
            assert pd.crosstab(b["alpha_mrad"], b["kind"]).to_numpy().tolist() == [[4, 8, 4]] * 3
    orders = [S.slot_order(48, seed, j, "x") for seed in (0, 1) for j in range(4)]
    assert len({o.tobytes() for o in orders}) == 8                                # another order per seed and pass


def test_every_slot_shows_u_twice_and_z_and_f_once(paired: tuple[Any, ...]) -> None:
    schedule = paired[0]
    for seed in (0, 1):
        assert S.exposures(schedule, "Mixed", seed, 4).drop_duplicates().to_numpy().tolist() == [[2, 1, 1]]
        assert S.exposures(schedule, "Original", seed, 4).drop_duplicates().to_numpy().tolist() == [[4, 0, 0]]
    # All three angles of a parent and depth show the same view.
    kinds = paired[1].set_index("frame").loc[schedule.positions("Mixed", 0, 1)]
    assert (kinds.groupby(["parent_uuid", "depth_index"])["kind"].nunique() == 1).all()


def test_the_record_refuses_an_unbalanced_schedule(paired: tuple[Any, ...]) -> None:
    schedule, frames, dropped = paired
    s = load_settings()
    record = S.schedule_record(s, schedule, dropped, frames)
    assert record["updates_per_pass"] == 3 and record["updates_per_fit"] == 12 and record["phases"] == [4] * 4
    assert record["arms"]["Mixed"]["views_per_slot"] == {"U": 2, "Z": 1, "F": 1}
    assert record["arms"]["Mixed"]["exposures"] == record["arms"]["Original"]["exposures"] == 192
    broken = copy.copy(schedule)
    broken.triplets = schedule.triplets.assign(phase=0)
    with pytest.raises(Blocked, match="not balanced"):
        S.schedule_record(s, broken, dropped, frames)
    broken = copy.copy(schedule)
    broken.triplets = schedule.triplets.head(15)
    broken.position = schedule.position[:15]
    with pytest.raises(Blocked, match="full batches"):
        S.schedule_record(s, broken, dropped, frames)


def test_a_missing_view_stops_the_schedule() -> None:
    kept, _ = S.make_triplets(["p0", "p1"], 4, 8, TEXTS)
    frames = frames_of(2, 4)
    gone = frames[~((frames["parent_uuid"] == "p1") & (frames["kind"] == "F") & (frames["alpha_mrad"] == 4)
                    & (frames["depth_index"] == 2))]
    with pytest.raises(Blocked, match="1 scheduled frames are not"):
        S.Schedule(kept, gone, PATTERN, "x")


# ----------------------------------------------------------------------------------------------------------- the fits


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, T.FitData]:
    """Four parents at one depth, the 1 mrad slots only: two updates of two frames per pass."""
    torch.set_num_threads(4)                                      # resumed CPU fits agree only with equal thread counts
    s = tiny_round7(tmp_path_factory.mktemp("fits"))
    part = tiny_part(s)
    kept = pd.DataFrame({"parent_uuid": [f"p{i}" for i in range(4)], "depth_index": 0, "phase": range(4)})
    schedule = S.Schedule(kept, part.frames, PATTERN, "sf-bragg-round7", angles=(1,))
    return s, T.make_fit_data(s, part, schedule, "synthetic")


def weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def same_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_the_first_update_is_the_ms4_step_from_shared_weights(tiny: tuple[Settings, T.FitData]) -> None:
    s, data = tiny
    init = {}
    for arm in ("Original", "Mixed"):
        r = T.run_fit(s, arm, 0, data, "cpu", max_updates=1)
        assert r["status"] == "paused" and r["update"] == 1 and r["horizon"] == 8
        init[arm] = r["init"]
        # The same step, taken by hand with the examples that the schedule names.
        by_hand = GridArm(s, "MS4", 0, 8, "cpu")
        positions = data.schedule.positions(arm, 0, 0)[:2]
        by_hand.step([collate([data.examples[int(i)] for i in positions])], 0)
        assert by_hand.init == r["init"]
        assert same_state(by_hand.model.state_dict(), weights(s.layout.fit_dir(arm, 0) / "resume.pt"))
    assert init["Original"] == init["Mixed"] != GridArm(s, "MS4", 1, 8, "cpu").init
    records = [json.loads((s.layout.fit_dir(a, 0) / "fit.json").read_text()) for a in ("Original", "Mixed")]
    assert records[0]["signature"] != records[1]["signature"]
    assert all(records[0][k] == records[1][k] for k in ("optimizer", "horizon", "updates_per_pass", "effective_batch",
                                                        "data", "parameters"))


def test_an_interrupted_fit_continues_bit_by_bit(tiny: tuple[Settings, T.FitData], tmp_path: Path) -> None:
    s, data = tiny
    other = tiny_round7(tmp_path)
    whole = T.run_fit(other, "Mixed", 0, data, "cpu")
    assert whole["status"] == "complete" and whole["update"] == 8
    for stop in (3, 4, 7):                                                          # inside and at the end of a pass
        part = T.run_fit(s, "Mixed", 0, data, "cpu", max_updates=stop)
        assert part["status"] == "paused" and part["update"] == stop
    done = T.run_fit(s, "Mixed", 0, data, "cpu")
    assert done["status"] == "complete" and done["streams"] == whole["streams"] and done["init"] == whole["init"]
    assert done["streams"] == {str(j): data.schedule.digest("Mixed", 0, j) for j in range(4)}
    fits = [x.layout.fit_dir("Mixed", 0) for x in (s, other)]
    for name in ("pass-2.pt", "pass-4.pt"):
        assert same_state(weights(fits[0] / name), weights(fits[1] / name))
    trace = pd.read_parquet(s.layout.fit_dir("Mixed", 0) / "trace.parquet")
    assert trace["update"].tolist() == list(range(8))
    assert np.allclose(trace["lr"], [lr_at(s.v2, u, 8) for u in range(8)], rtol=1e-12)
    assert T.run_fit(s, "Mixed", 0, data, "cpu") == done                            # a finished fit is not run again
    assert T.load_state(s, "Mixed", 0)["seed"] == 0
    path = s.layout.fit_dir("Mixed", 0) / "pass-4.pt"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError, match="no verified final checkpoint"):
        T.load_state(s, "Mixed", 0)


def test_another_schedule_or_a_damaged_state_is_refused(tiny: tuple[Settings, T.FitData], tmp_path: Path) -> None:
    _, data = tiny
    s = tiny_round7(tmp_path)
    T.run_fit(s, "Original", 1, data, "cpu", max_updates=1)
    changed = T.FitData(data.part, data.examples, data.schedule, data.signature | {"labels": "other"})
    with pytest.raises(RuntimeError, match="another configuration, data or code"):
        T.run_fit(s, "Original", 1, changed, "cpu")
    with pytest.raises(RuntimeError, match="another configuration, data or code"):
        T.run_fit(s, "Original", 1, data, "cpu", passes=8)
    record = s.layout.fit_dir("Original", 1) / "resume.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"sha256": "0" * 64}))
    with pytest.raises(RuntimeError, match="differs from its record"):
        T.run_fit(s, "Original", 1, data, "cpu")


def test_a_guard_pauses_a_fit_and_wrong_frames_stop_it(tiny: tuple[Settings, T.FitData], tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    _, data = tiny
    s = tiny_round7(tmp_path)
    r = T.run_fit(s, "Original", 0, data, "cpu", guard=lambda left, pace: "deadline")
    assert r["status"] == "paused" and r["reason"] == "deadline" and r["update"] == 1
    # The delivered frames are hashed and compared with the frozen order at the end of the pass.
    real = data.schedule.digest
    monkeypatch.setattr(T, "stream_sha256", lambda positions: "other")
    with pytest.raises(RuntimeError, match="did not deliver the scheduled frames"):
        T.run_fit(s, "Original", 0, data, "cpu")
    assert real("Original", 0, 0) != real("Original", 0, 1)
