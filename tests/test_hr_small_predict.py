"""One prediction per frame in any batch size, the position after the flow, and the diagnostics that share the model."""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hr_small_helpers import tiny_study
from round7_helpers import tiny_part
from torch import nn

from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small.models import build_model
from bragg_spotiflow.hr_small.settings import HRStudy
from bragg_spotiflow.rotated.positions import map_table, refine, view
from bragg_spotiflow.targets import geometric_mask

LIMIT = 2**0.5


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    return tiny_study(tmp_path_factory.mktemp("predict"))


@pytest.fixture(scope="module")
def part(s: HRStudy) -> object:
    return tiny_part(s, 2)                                                            # 18 frames


@pytest.fixture(scope="module")
def pool() -> Iterator[ProcessPoolExecutor]:
    with ProcessPoolExecutor(2) as p:
        yield p


class Marked(nn.Module):
    """A network whose maps name the image and the angle that they were made from.

    .. code-block:: python

        Marked()(x, angle, supervised=1)["heatmaps"][0]        # the image itself plus its angle
    """

    def forward(self, x: torch.Tensor, angle: torch.Tensor, supervised: int = 4) -> dict[str, object]:
        flow = torch.zeros(len(x), 3, *x.shape[2:])
        flow[:, 0], flow[:, 1], flow[:, 2] = 0.6, 0.48, -0.64
        z = x + angle[:, None, None, None]
        return {"heatmaps": [z[..., ::2**k, ::2**k] for k in range(supervised)], "flow": flow, "extra": {}}


def test_the_worked_example_of_the_flow() -> None:
    moved, status = refine(np.array([[30.0, 50.0]]), np.array([[30.0, 50.0]]), np.array([[0.6, 0.48, -0.64]]), 1.0, 1.0,
                           LIMIT)
    assert moved[0] == pytest.approx([30.3, 49.6]) and status[0] == 0
    # The zero offset, a vector near the opposite pole, and vectors that are no direction at all.
    found = refine(np.full((4, 2), 30.0), np.full((4, 2), 30.0), np.array(
        [[1.0, 0, 0], [-0.999, 0.03, 0.03], [np.nan, 0, 0], [-1.0, 0, 0]]), 1.0, 1.0, LIMIT)
    assert found[0].tolist() == [[30, 30]] * 4 and found[1][0] == 0 and found[1][1] != 0 and found[1][2] != 0


@pytest.mark.parametrize("batch", [1, 4, 5, 18, 32])
def test_every_frame_once_in_any_batch(s: HRStudy, part: object, pool: ProcessPoolExecutor, batch: int) -> None:
    """The last batch is incomplete for 4 and 5, and the only one is for 32; no row of another batch is decoded."""
    alphas = part.frames["alpha_mrad"].to_numpy(np.float64)
    table = I.predict_tables(s, Marked(), part.windows, alphas, batch, "cpu", pool)
    assert table["frame"].drop_duplicates().tolist() == list(range(18))
    for i in (0, 7, 17):
        maps = np.concatenate([part.windows[i][None] + np.float32(alphas[i]), np.stack([np.full((256, 256), v)
                              for v in (0.6, 0.48, -0.64)])]).astype(np.float32)
        own, direct = table[table["frame"] == i].reset_index(drop=True), pd.DataFrame(map_table(maps, alphas[i], 1.0,
                                                                                                LIMIT))
        assert len(own) == len(direct) > 0
        for k in ("anchor_row", "anchor_col", "score", "suppressor_2", "raw_row", "raw_col", "row", "col", "status"):
            assert np.array_equal(own[k], direct[k], equal_nan=True), k


def test_chosen_frames_keep_their_numbers_and_wrong_results_are_refused(
        s: HRStudy, part: object, monkeypatch: pytest.MonkeyPatch) -> None:
    alphas = part.frames["alpha_mrad"].to_numpy(np.float64)
    table = I.predict_tables(s, Marked(), part.windows, alphas, 4, "cpu", None, [11, 3, 16, 5, 0])
    assert table["frame"].drop_duplicates().tolist() == [11, 3, 16, 5, 0]
    with pytest.raises(RuntimeError, match="predicted twice"):
        I.predict_tables(s, Marked(), part.windows, alphas, 2, "cpu", None, [3, 4, 3])
    real = I._decode
    monkeypatch.setattr(I, "_decode", lambda job: real(job)[:-1])
    with pytest.raises(ValueError, match="shorter"):
        I.predict_tables(s, Marked(), part.windows, alphas, 4, "cpu", None)


def test_the_written_list_holds_both_positions_of_the_same_candidates(s: HRStudy, part: object, tmp_path: Path) -> None:
    path = tmp_path / "list.parquet"
    found = I.write_predictions(s, Marked(), part, 5, "cpu", None, path)
    table = pd.read_parquet(path)
    assert found["frames"] == 18 and found["kept_per_frame"] == (table["suppressor_2"] < 0).sum() / 18
    raw, refined = view(table, "raw"), view(table, "refined")
    assert (raw["row"] == table["anchor_row"]).all() and (raw["col"] == table["anchor_col"]).all()
    assert all(np.array_equal(raw[k], refined[k]) for k in ("frame", "score", "suppressor_2", "anchor_row",
                                                            "anchor_col"))
    good = (table["status"] == 0).to_numpy()
    assert good.any() and np.allclose((refined["row"] - raw["row"])[good], 0.3, atol=1e-5)
    assert np.allclose((refined["col"] - raw["col"])[good], -0.4, atol=1e-5)
    assert (refined["row"] == raw["row"])[~good].all()
    # Survivors of one frame are at least 2 px apart, before the flow moves them.
    own = raw[(raw["frame"] == 4) & (raw["suppressor_2"] < 0)][["row", "col"]].to_numpy()
    d = np.linalg.norm(own[:, None] - own[None], axis=2) + 9 * np.eye(len(own))
    assert d.min() >= 2.0
    masks = {a: geometric_mask(float(a)) for a in (1, 2, 4)}
    alpha = part.frames["alpha_mrad"].to_numpy()[table["frame"]]
    assert all(masks[a][r, c] for a, r, c in zip(alpha, table["anchor_row"], table["anchor_col"], strict=True))


def test_batches_agree_with_single_frames(s: HRStudy, part: object) -> None:
    model, alphas = build_model(s, "spotiflow").eval(), part.frames["alpha_mrad"].to_numpy(np.float64)
    found = I.batch_agreement(s, model, part.windows[:5], alphas[:5], 3, "cpu")
    limits = s.cfg["checks"]
    assert found["frames"] == 5 and found["logit_rms"] < limits["batch_logit"]
    assert found["flow_rms"] < limits["batch_flow"] and found["same_maxima"] > 0.99


def test_the_angle_diagnostic_changes_the_condition_alone(s: HRStudy, part: object) -> None:
    model = build_model(s, "spotiflow").eval()
    with torch.no_grad():
        for f in model.films.values():
            nn.init.normal_(f.project.weight, std=0.3)
    positions = np.array([0, 1, 2])
    tables, changes = I.film_tables(s, model, part, positions, 2, "cpu", None)
    assert changes["alpha_mrad"].tolist() == [1, 2, 4] and changes["shown_mrad"].tolist() == [2, 4, 1]
    assert (changes["logit_rms"] > 0).all() and (changes["flow_degrees_mean"] > 0).all()
    same, other = (tables[tables["exchanged"] == k] for k in (False, True))
    assert (same["shown_mrad"] == changes["alpha_mrad"].to_numpy()[same["frame"]]).all()
    assert (other["shown_mrad"] == changes["shown_mrad"].to_numpy()[other["frame"]]).all()
    # The mask stays that of the true angle: with 1 mrad no candidate lies in its closed area.
    own = other[other["frame"] == 0]
    assert len(own) and geometric_mask(1.0)[own["anchor_row"], own["anchor_col"]].all()
    plain = I.predict_tables(s, model, part.windows, part.frames["alpha_mrad"].to_numpy(np.float64), 2, "cpu", None,
                             positions)
    assert np.array_equal(same["score"], plain["score"])


def test_the_sampling_positions_are_those_of_the_layer(s: HRStudy, part: object) -> None:
    model = build_model(s, "hrvmamba_s").eval()
    layer = model.get_submodule(I.sampled_layer(s))
    with torch.no_grad():
        layer.bias[0], layer.bias[1], layer.bias[18] = 0.5, -2.0, 3.0                 # first sample of group 0
    found = I.example_maps(s, model, part, np.array([0, 4]), "cpu")
    assert [found[f"level_{k}"].shape for k in range(4)] == [(2, n, n) for n in (256, 128, 64, 32)]
    r, c = found["pixel"][1]
    assert found["points"][1, 0, 0].tolist() == [r - 1 - 2.0, c - 1 + 0.5] and found["weights"][1, 0, 0] == 3.0
    # Untouched samples lie on the 3 x 3 grid, along the columns first.
    assert found["points"][1, 0, 1:4].tolist() == [[r, c - 1], [r + 1, c - 1], [r - 1, c]]
    assert "points" not in I.example_maps(s, build_model(s, "spotiflow").eval(), part, np.array([0]), "cpu")


def test_the_time_per_frame_is_counted_per_image(s: HRStudy, part: object) -> None:
    rows = I.latency_rows(s, Marked(), part, np.arange(6), [1, 3], "cpu", repeats=3)
    assert [r["batch"] for r in rows] == [1, 3] and all(r["repeats"] == 3 for r in rows)
    assert all(0 < r["network_median_ms"] < r["with_decoding_median_ms"] for r in rows)
    assert all(r["network_median_ms"] <= r["network_p90_ms"] for r in rows)


@pytest.mark.parametrize("batch", [1, 8, 32])
def test_the_time_with_decoding_covers_every_frame_of_the_batch(s: HRStudy, part: object, batch: int,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    decoded, pause = [], 0.002

    def decode(maps: np.ndarray, alpha: float, *_: float) -> None:
        decoded.append((maps.shape, alpha))
        time.sleep(pause)

    monkeypatch.setattr(I, "map_table", decode)
    row = I.latency_rows(s, Marked(), part, np.arange(18), [batch], "cpu", repeats=2)[0]
    assert len(decoded) == (5 + 2) * batch and {x[0] for x in decoded} == {(4, 256, 256)}       # five warm up
    first = [part.frames["alpha_mrad"].iloc[(k - 5 * batch) % 18] for k in range(batch)]
    assert [x[1] for x in decoded[:batch]] == first
    assert row["with_decoding_median_ms"] - row["network_median_ms"] >= 0.9e3 * pause            # per frame
