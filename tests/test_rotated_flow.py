"""The flow head after the fork: its loss, its gradients, and the raw and refined position of every candidate."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from rotated_helpers import tiny_data, tiny_study

from bragg_spotiflow.decode import decode_frame
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.loss import denominators
from bragg_spotiflow.rotated import arms as A
from bragg_spotiflow.rotated import positions as X
from bragg_spotiflow.rotated import predict as I
from bragg_spotiflow.rotated.detector import flow_loss
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, SHARED, Study
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round7.predict import decode_frame as round7_frame
from bragg_spotiflow.roundb.arms import center_table

LIMIT = 2**0.5


@pytest.fixture
def s(tmp_path: Path) -> Study:
    return tiny_study(tmp_path)


def vector(dy: float, dx: float) -> np.ndarray:
    """The flow (z', y', x') that Spotiflow uses for an offset at a scale of 1 px."""
    r2 = dy**2 + dx**2
    return np.array([(1 - r2) / (1 + r2), 2 * dy / (1 + r2), 2 * dx / (1 + r2)])


# -------------------------------------------------------------------------------------------------- refined positions


def one(q: tuple[float, float], v: np.ndarray, alpha: float = 1.0) -> tuple[list[float], int]:
    raw = np.array([q])
    moved, status = X.refine(raw, np.rint(raw), np.array([v]), alpha, 1.0, LIMIT)
    return moved[0].tolist(), int(status[0])


def test_the_offset_starts_at_the_pixel_and_not_at_the_query() -> None:
    moved, status = one((20.30, 40.20), vector(0.25, 0.15))
    assert moved == pytest.approx([20.25, 40.15]) and status == 0
    # Row first: an offset in y' moves the row, one in x' the column.
    assert one((50.0, 60.0), vector(0.5, 0.0))[0] == pytest.approx([50.5, 60.0])
    assert one((50.0, 60.0), vector(0.0, -0.75))[0] == pytest.approx([50.0, 59.25])


@pytest.mark.parametrize(("q", "v", "status"), [
    ((20.30, 40.20), np.array([np.nan, 0, 0]), 2), ((20.30, 40.20), np.array([-1.0, 0.5, 0.5]), 1),
    ((20.30, 40.20), vector(1.1, 1.1), 1), ((20.30, 40.20), np.array([np.inf, 0, 0]), 0)])
def test_a_useless_flow_keeps_the_continuous_query(q: tuple[float, float], v: np.ndarray, status: int) -> None:
    moved, found = one(q, v)
    if status:
        assert (moved, found) == (list(q), status)                     # the query itself and not its pixel
    else:                                                              # 1 / (1 + inf) is a finite offset of zero
        assert (moved, found) == ([20.0, 40.0], 0)


def test_a_position_outside_the_grid_or_in_the_mask_keeps_the_query(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = geometric_mask(1.0)
    row, col = np.argwhere(mask[1:-1, 1:-1] & ~mask[:-2, 1:-1])[0] + 1        # an eligible pixel below a closed one
    q = (row + 0.2, col - 0.1)
    assert one(q, vector(-0.9, 0.0)) == (list(q), 4)
    monkeypatch.setattr(X, "_mask", lambda alpha: np.ones((256, 256), bool))
    assert one((0.3, 9.0), vector(-0.5, 0.0)) == ([0.3, 9.0], 3)
    assert one((255.0, 9.0), vector(0.5, 0.0)) == ([255.0, 9.0], 3)


def test_the_longest_allowed_offset_is_used() -> None:
    assert one((50.0, 60.0), vector(0.999, 0.999))[1] == 0 and one((50.0, 60.0), vector(1.001, 1.001))[1] == 1


def maps_of(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    flow = rng.normal(size=(3, 256, 256))
    return np.concatenate([rng.normal(size=(1, 256, 256)), flow / np.linalg.norm(flow, axis=0)]).astype(np.float32)


@pytest.mark.parametrize("alpha", [1.0, 4.0])
def test_heatmap_candidates_are_those_of_round_7(alpha: float) -> None:
    maps = maps_of(0)
    own, old = X.map_table(maps, alpha, 1.0, LIMIT), round7_frame(maps, alpha, 1.0, LIMIT)
    for k in ("anchor_row", "anchor_col", "score", "suppressor_2", "flow_z", "flow_y", "flow_x"):
        assert np.array_equal(own[k], old[k]), k
    assert np.array_equal(own["raw_row"], old["anchor_row"]) and np.array_equal(own["raw_col"], old["anchor_col"])
    same = own["status"] != 4                                          # the study adds the check of the mask
    assert all(np.array_equal(own[k][same], old[k][same]) for k in ("row", "col", "status"))
    assert (own["row"][~same] == old["anchor_row"][~same]).all() and set(own["status"]) >= {0, 1}
    # The first decoder of the project, with its own suppression, moves the same maxima to the same places.
    cand = decode_frame(maps[0], maps[1:], geometric_mask(alpha), 2.0, 1.0)
    kept = own["suppressor_2"] < 0
    assert np.array_equal(own["row"][kept & same], cand["refined_row"][same[kept]])


def test_the_table_of_round_7_completes_to_the_same_positions() -> None:
    alphas, tables = np.array([1.0, 4.0]), []
    for k, a in enumerate(alphas):
        t = round7_frame(maps_of(k), a, 1.0, LIMIT)
        tables.append(pd.DataFrame({"frame": k, **t}))
    done = X.complete(pd.concat(tables, ignore_index=True), alphas, 1.0, LIMIT)
    direct = pd.concat([pd.DataFrame(X.map_table(maps_of(k), a, 1.0, LIMIT)) for k, a in enumerate(alphas)],
                       ignore_index=True)
    for k in ("raw_row", "raw_col", "row", "col", "status"):
        assert np.array_equal(done[k], direct[k]), k


def queries_of(seed: int, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    center = rng.uniform(-4, 260, (n, 2)).astype(np.float32)
    logit = rng.normal(size=n).astype(np.float32)
    center[5], logit[6] = np.nan, np.nan
    center[8] = center[7] + 0.1                                        # two queries on one pixel
    return logit, center


def test_query_candidates_are_those_of_round_b_and_keep_rank_and_number() -> None:
    logit, center = queries_of(0)
    flow = torch.from_numpy(maps_of(1)[None, 1:])
    vectors = X.at_queries(flow, torch.from_numpy(center)[None])[0].numpy()
    own, old = X.query_table(logit, center, vectors, 2.0, 1.0, LIMIT), center_table(logit, center, 2.0)
    for k in ("anchor_row", "anchor_col", "score", "suppressor_2"):
        assert np.array_equal(own[k], old[k]), k
    assert np.array_equal(own["raw_row"], old["row"]) and np.array_equal(own["raw_col"], old["col"])
    assert np.array_equal(center[own["query"], 0], own["raw_row"]) and np.array_equal(logit[own["query"]], own["score"])
    table = pd.DataFrame({"frame": 0, **own})
    raw, refined = (X.view(table, v) for v in X.VIEWS)
    for k in ("score", "suppressor_2", "anchor_row", "anchor_col"):    # rank, survivors and place of the brightness
        assert np.array_equal(raw[k], refined[k]), k
    assert not np.array_equal(raw["row"], refined["row"]) and raw["row"].equals(table["raw_row"].rename("row"))
    # An independent reading of the flow at every pixel.
    for q in range(len(own["query"])):
        a, b = own["anchor_row"][q], own["anchor_col"][q]
        assert (a, b) == tuple(np.rint(center[own["query"][q]]).astype(int))
        z, y, x = (float(flow[0, k, a, b]) for k in range(3))
        dy, dx = y / (1 + z), x / (1 + z)
        good = own["status"][q] == 0
        assert good == (math.hypot(dy, dx) <= LIMIT and geometric_mask(2.0)[round(a + dy), round(b + dx)])
        assert own["row"][q] == pytest.approx(a + dy if good else own["raw_row"][q], abs=1e-4)
        assert own["col"][q] == pytest.approx(b + dx if good else own["raw_col"][q], abs=1e-4)


def test_the_statistics_count_fallbacks_and_shared_pixels() -> None:
    table = pd.DataFrame({"frame": 0, "anchor_row": [5, 5, 9, 20], "anchor_col": [5, 5, 9, 20],
                          "row": [5.3, 5.2, 9.0, 20.0], "col": [5.4, 5.0, 9.2, 21.0], "status": [0, 0, 2, 0],
                          "suppressor_2": [-1, 0, -1, -1]})
    own = X.statistics(table)
    assert own["all"]["same_anchor"] == 1 and own["survivors"]["same_anchor"] == 0
    assert own["all"]["flow_not_finite"] == 1 and own["survivors"]["refined"] == 2
    assert own["survivors"]["median_offset_px"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="unknown view"):
        X.view(table, "moved")


# ----------------------------------------------------------------------------------------------------------- flow loss


def small_batch() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    pred = torch.tensor([[[[0.5, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]], requires_grad=True)          # (1, 3, 1, 2)
    target = torch.tensor([[[[1.0, 0.0]], [[0.0, 0.0]], [[0.25, 0.0]]]])
    return pred, {"flow": target, "heatmap_lv0": torch.tensor([[[[0.01, 0.0099]]]]),
                  "valid_lv0": torch.ones(1, 1, 1, 2)}


LOSS = {"pos_weight": 10.0, "positive_threshold": 0.01}


def test_the_flow_loss_of_a_worked_example() -> None:
    # Pixel 0 reaches the threshold: 11 * (0.5 + 0.25). Pixel 1 does not: 1 * 1. Six valid values.
    pred, batch = small_batch()
    loss = flow_loss(pred, batch, 6.0, LOSS)
    assert loss.item() == pytest.approx((11 * 0.75 + 1.0) / 6)
    grad, = torch.autograd.grad(loss, pred)
    assert grad[0, :, 0, 0].tolist() == pytest.approx([-11 / 6, 0, -11 / 6])
    masked = batch | {"valid_lv0": torch.tensor([[[[0.0, 1.0]]]])}
    assert float(flow_loss(pred, masked, 3.0, LOSS)) == pytest.approx(1 / 3)
    empty = flow_loss(pred, batch | {"valid_lv0": torch.zeros(1, 1, 1, 2)}, 0.0, LOSS)
    assert float(empty) == 0 and torch.equal(torch.autograd.grad(empty, pred)[0], torch.zeros_like(pred))


def test_changed_heatmap_logits_change_the_native_flow_term_only(s: Study) -> None:
    data = tiny_data(s)
    start = A.make_arm(s, SHARED, 0, 6, "cpu").model.state_dict()
    batch = next(iter(loader(s, data.examples("spotiflow"), [3, 7], "cpu")))
    den = denominators(batch, 4)
    native, own = A.make_arm(s, SHARED, 0, 6, "cpu"), A.make_arm(s, "spotiflow", 0, 6, "cpu", start=start)
    out = native.forward(batch)
    raised = out | {"heatmaps": [out["heatmaps"][0] + 100, *out["heatmaps"][1:]]}
    old, new = (a.losses(out, batch, den) for a in (native, own))
    old2, new2 = (a.losses(raised, batch, den) for a in (native, own))
    assert float(old2["flow"]) > float(old["flow"]) and torch.equal(new2["flow"], new["flow"])
    # The heatmap terms stay native, and the flow is counted exactly once.
    assert all(torch.equal(old[k], new[k]) for k in old if k not in ("flow", "loss", "reference"))
    for terms in (new, new2):
        assert float(terms["loss"]) == pytest.approx(float(terms["heatmap"]) + float(terms["flow"]), rel=1e-6)
    y, v = batch["heatmap_lv0"], batch["valid_lv0"]
    by_hand = (((out["flow"] - batch["flow"]).abs() * v * (1 + 10 * (y >= 0.01).float())).sum() / (3 * v.sum())).item()
    assert float(new["flow"]) == pytest.approx(by_hand, rel=1e-5)
    assert float(new["reference"] - new["flow"].detach()) == pytest.approx(
        float(old["reference"] - old["flow"].detach()), rel=1e-5)


def test_all_systems_have_the_same_flow_term_and_train_their_flow_head(s: Study) -> None:
    data = tiny_data(s)
    start = A.make_arm(s, SHARED, 0, 6, "cpu").model.state_dict()
    names, seen = data.part.frames["frame_id"].to_numpy(object), {}
    for system in FITTED:
        arm = A.make_arm(s, system, 0, 6, "cpu", 60 if system in CENTERS else None, start, names)
        before = {n: p.detach().clone() for n, p in arm.model.named_parameters() if "_flow" in n}
        optimized = {id(p) for g in arm.optimizer.param_groups for p in g["params"]}
        logs = arm.step([next(iter(loader(s, data.examples(system), [3, 7], "cpu")))], 0)
        own = [(n, p) for n, p in arm.model.named_parameters() if "_flow" in n]
        assert own and all(id(p) in optimized for _, p in own)
        assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for _, p in own)
        assert any(not torch.equal(p, before[n]) for n, p in own)
        assert logs["gradient_flow"] > 0
        found = logs["heatmap" if system == "spotiflow" else "set"]
        assert logs["loss"] == pytest.approx(found + logs["flow"], rel=1e-5)
        seen[system] = logs["flow"], logs["gradient_flow"]
    # The same weights, frames and targets: the flow term and its gradient cannot differ.
    assert all(seen[a] == pytest.approx(seen[b], rel=1e-4) for a, b in itertools.pairwise(FITTED))


def test_the_center_detectors_use_the_finest_unprojected_features(s: Study) -> None:
    data = tiny_data(s)
    shared = A.make_arm(s, SHARED, 0, 6, "cpu")
    arm = A.make_arm(s, "ordinary", 0, 6, "cpu", 60, shared.model.state_dict(), data.part.frames["frame_id"])
    x, angle = torch.rand(2, 1, 256, 256), torch.tensor([1.0, 4.0])
    with torch.no_grad():
        features, flow = arm.model.eval().encode(x, angle)
        native = shared.model.eval()(x, angle, None, supervised=1)[0]["flow"]
    assert torch.equal(flow, native) and torch.allclose(flow.norm(dim=1), torch.ones(2, 256, 256), atol=1e-5)
    assert features.shape[1] == sum((256 // k) ** 2 for k in (1, 2, 4, 8))
    kernels = [m for m in arm.model.modules() if isinstance(m, torch.nn.Conv2d)]
    assert all(m.dilation == (1, 1) for m in kernels)
    assert not any("_post" in n for n, _ in arm.model.named_parameters())


@pytest.mark.parametrize("system", FITTED)
def test_the_written_list_holds_both_positions(s: Study, tmp_path: Path, system: str) -> None:
    data = tiny_data(s)
    start = A.make_arm(s, SHARED, 0, 6, "cpu").model.state_dict()
    arm = A.make_arm(s, system, 0, 6, "cpu", 60 if system in CENTERS else None, start, data.part.frames["frame_id"])
    arm.model.eval()
    record = I.write_predictions(s, arm, data.part, "cpu", None, tmp_path / "x" / "p.parquet")
    table = pd.read_parquet(tmp_path / "x" / "p.parquet")
    assert record["survivors"]["candidates"] == (table["suppressor_2"] < 0).sum() > 0
    assert record["survivors"]["same_anchor"] == 0 and [p.name for p in (tmp_path / "x").iterdir()] == ["p.parquet"]
    assert set(table.columns) >= {"frame", "site", "raw_row", "raw_col", "row", "col", "status", *X.FLOW}
    used = table["status"] == 0
    offset = table[["row", "col"]].to_numpy() - table[["anchor_row", "anchor_col"]].to_numpy()
    assert (np.hypot(*offset[used].T) <= LIMIT + 1e-5).all()
    assert (table.loc[~used, ["row", "col"]].to_numpy() == table.loc[~used, ["raw_row", "raw_col"]].to_numpy()).all()
    output = I.network_of(arm, data.part.frames["frame_id"].tolist())(
        torch.from_numpy(np.array(data.part.windows[:2]))[:, None], torch.tensor([1.0, 2.0]))
    single = I.decode_one(s, output, 1, 2.0)
    here = table[table["frame"] == 1]
    assert np.allclose(single["row"], here["row"], atol=1e-3) and np.allclose(single["score"], here["score"], atol=1e-3)
