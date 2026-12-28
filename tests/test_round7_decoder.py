"""Round 7 decoder: every raw maximum in rank order, the flow correction with its fallback, no cap and no threshold.

The first test compares the production decoder with a direct implementation that visits every pixel.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from round7_helpers import tiny_round7

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round7 import predict as P
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.prepare import architecture_file
from bragg_spotiflow.targets import build_targets
from bragg_spotiflow.train import decode_pool

LIMIT = math.sqrt(2.0)


def vector(row: float, col: float) -> tuple[float, float, float]:
    """Unit flow vector ``(z, y, x)`` that points from a pixel to a center ``(row, col)`` away, for sigma = 1."""
    r2 = row**2 + col**2
    return (1 - r2) / (1 + r2), 2 * row / (1 + r2), 2 * col / (1 + r2)


def empty_maps(level: float = -9.0) -> np.ndarray:
    maps = np.zeros((4, 256, 256), np.float32)
    maps[0], maps[1] = level, 1.0                                         # the pole of the sphere: no correction
    return maps


def decode(maps: np.ndarray, alpha: float = 1.0) -> pd.DataFrame:
    return pd.DataFrame(P.decode_frame(maps, alpha, 1.0, LIMIT))


def brute_force(maps: np.ndarray, alpha: float) -> list[tuple[int, int, float, float, int]]:
    """Anchors, refined positions and status of all maxima, by visiting the plateau of every pixel."""
    z = np.where(geometric_mask(alpha), maps[0].astype(np.float64), -np.inf)
    seen, found = np.zeros(z.shape, bool), []
    for start in np.argwhere(np.isfinite(z)):
        if seen[tuple(start)]:
            continue
        plateau, queue, highest = [], [tuple(int(v) for v in start)], True
        seen[queue[0]] = True
        while queue:
            r, c = queue.pop()
            plateau.append((r, c))
            for i in range(max(r - 1, 0), min(r + 2, 256)):
                for j in range(max(c - 1, 0), min(c + 2, 256)):
                    if z[i, j] == z[r, c] and not seen[i, j]:
                        seen[i, j] = True
                        queue.append((i, j))
                    highest &= bool(z[i, j] <= z[r, c])
        if highest:
            found.append(min(plateau))
    found.sort(key=lambda p: (-z[p], *p))
    out = []
    for r, c in found:
        up, y, x = (float(v) for v in maps[1:, r, c])
        dy, dx, status = 0.0, 0.0, 0
        if not all(map(math.isfinite, (up, y, x))):
            status = 2
        elif math.hypot(y, x) > LIMIT * (1 + up):                         # tan of half the angle is the distance
            status = 1
        else:
            dy, dx = y / (1 + up), x / (1 + up)
            if not (0 <= r + dy <= 255 and 0 <= c + dx <= 255):
                dy, dx, status = 0.0, 0.0, 3
        out.append((r, c, r + dy, c + dx, status))
    return out


@pytest.mark.parametrize("alpha", [1.0, 4.0])
def test_the_decoder_equals_a_direct_implementation(alpha: float) -> None:
    rng = np.random.default_rng(int(alpha))
    maps = np.zeros((4, 256, 256), np.float32)
    maps[0] = np.round(rng.normal(0, 1, (256, 256)) * 2) / 2                    # many plateaus and equal scores
    maps[1:] = rng.normal(0, 0.5, (3, 256, 256))
    maps[1] = np.abs(maps[1])
    maps[2, 100:110, 60:70] = np.nan
    table, want = decode(maps, alpha), np.array(brute_force(maps, alpha))
    assert len(table) == len(want) > 1000 and set(table["status"]) >= {0, 1, 2}
    assert np.array_equal(table[["anchor_row", "anchor_col"]], want[:, :2])
    assert np.allclose(table[["row", "col"]], want[:, 2:4], rtol=0, atol=1e-5)
    assert np.array_equal(table["status"], want[:, 4])
    assert np.array_equal(table["score"], maps[0][table["anchor_row"], table["anchor_col"]])
    # Two maxima are never neighbors, so nothing lies strictly within 2 px.
    assert (table["suppressor_2"] == -1).all()


def test_known_offsets_keep_their_sign_and_axis() -> None:
    maps, offsets = empty_maps(), {(60, 80): (0.3, -0.4), (180, 40): (-0.5, 0.0), (90, 200): (0.0, 0.5),
                                   (200, 200): (0.9, 0.9), (40, 40): (-0.9, 1.0)}
    for k, (anchor, offset) in enumerate(offsets.items()):
        maps[0][anchor], maps[(slice(1, 4), *anchor)] = 5.0 - k, vector(*offset)
    table = decode(maps).head(5)
    assert list(zip(table["anchor_row"], table["anchor_col"], strict=True)) == list(offsets)
    moved = table[["row", "col"]].to_numpy() - table[["anchor_row", "anchor_col"]].to_numpy()
    assert np.allclose(moved, list(offsets.values()), atol=2e-5) and (table["status"] == 0).all()
    raw = table[["flow_z", "flow_y", "flow_x"]].to_numpy()
    assert np.allclose(raw, [vector(*o) for o in offsets.values()], atol=1e-6)         # the raw vector is kept


def test_training_targets_decode_to_their_centers() -> None:
    points = np.array([[60.3, 79.6], [180.0, 40.49], [90.51, 200.2], [200.1, 60.7]], np.float32)
    t = build_targets(points, 2.0, np.empty((0, 2), np.int64), 1, 1.0)
    heat = np.clip(t["heatmap_lv0"][0], 1e-6, 1 - 1e-6)
    table = decode(np.concatenate([np.log(heat / (1 - heat))[None], t["flow"]]).astype(np.float32), 2.0).head(4)
    d = np.hypot(*(table[["row", "col"]].to_numpy()[:, None] - points[None]).transpose(2, 0, 1))
    assert (d.min(axis=1) < 1e-3).all() and sorted(d.argmin(axis=1)) == [0, 1, 2, 3]


def test_long_and_invalid_vectors_keep_the_pixel() -> None:
    maps = empty_maps()
    cases = {(60, 60): (1, vector(3.0, 0.0)), (60, 90): (1, (-1.0, 0.1, 0.0)), (60, 120): (2, (np.nan, 0.0, 0.0)),
             (60, 150): (2, (1.0, np.inf, 0.0)), (60, 180): (0, vector(1.4, 0.0)), (90, 60): (1, vector(1.0, 1.01))}
    for k, (anchor, (_, v)) in enumerate(cases.items()):
        maps[0][anchor], maps[(slice(1, 4), *anchor)] = 9.0 - k, v
    table = decode(maps).head(len(cases))
    assert table["status"].tolist() == [status for status, _ in cases.values()]
    kept = table["status"] > 0
    assert np.array_equal(table.loc[kept, ["row", "col"]], table.loc[kept, ["anchor_row", "anchor_col"]])
    assert table.loc[~kept, "row"].item() == pytest.approx(61.4, abs=1e-5)


def test_ties_plateaus_and_a_stronger_masked_neighbor() -> None:
    maps = empty_maps()
    maps[0][100:103, 100] = maps[0][102, 101] = 3.0                              # one plateau, first pixel counts
    maps[0][60, 80] = maps[0][60, 70] = maps[0][50, 90] = 2.0                    # row before column
    maps[0][128, 128] = 50.0                                                     # the beam
    maps[0][128, 133] = 1.0                                                      # next to the beam disk at 2 mrad
    maps[0][1, 60], maps[0][2, 60] = 40.0, 0.5                                   # the border
    table = decode(maps, 2.0)
    first = list(zip(table["anchor_row"], table["anchor_col"], strict=True))
    assert geometric_mask(2.0)[128, 135] and not geometric_mask(2.0)[128, 133]
    assert first[:4] == [(100, 100), (50, 90), (60, 70), (60, 80)]
    assert (128, 128) not in first and (1, 60) not in first and (2, 60) in first
    maps[0][128, 134], maps[0][128, 135] = 30.0, 1.0
    beside = decode(maps, 2.0)
    assert ((beside["anchor_row"] == 128) & (beside["anchor_col"] == 135)).any()   # a masked neighbor hides nothing


def test_two_pixels_apart_is_kept_and_a_merged_pair_is_one_detection() -> None:
    maps = empty_maps()
    maps[0][60, 60], maps[0][60, 62] = 3.0, 2.0                                   # exactly 2 px
    maps[(slice(1, 4), 60, 60)], maps[(slice(1, 4), 60, 62)] = vector(0.0, -0.25), vector(0.0, 0.25)
    table = decode(maps).head(2)
    assert (table["suppressor_2"] == -1).all()
    sites = np.array([[60.0, 59.75], [60.0, 62.25]])                             # a pair 2.5 px apart
    status, site, distance = R.match(table[["row", "col"]].to_numpy(np.float64), sites, np.empty((0, 2)), 2.0, 2.0)
    assert status.tolist() == [1, 1] and site.tolist() == [0, 1] and distance.max() < 1e-5
    merged = empty_maps()
    merged[0][60, 60:63] = 2.0, 3.0, 2.0                                         # one maximum between the two centers
    one = decode(merged).head(1)
    status, site, distance = R.match(one[["row", "col"]].to_numpy(np.float64), sites, np.empty((0, 2)), 2.0, 2.0)
    assert one["anchor_col"].item() == 61 and status.tolist() == [1] and distance.item() == pytest.approx(1.25)


def test_nothing_is_capped_or_thresholded() -> None:
    maps = empty_maps(-80.0)
    maps[0][::2, ::2] = -70.0 - np.arange(128 * 128, dtype=np.float32).reshape(128, 128) / 1e4
    mask = geometric_mask(1.0)[::2, ::2]
    assert len(decode(maps)) == mask.sum() > 15_000


# ------------------------------------------------------------------------------------------------- the written tables


class Echo(torch.nn.Module):
    """Returns the image as logit and a flow that depends on the angle."""

    def forward(self, x: torch.Tensor, angle: torch.Tensor, *_: object, **__: object) -> tuple[dict, None]:
        assert not self.training
        z, y, _ = vector(0.5, 0.0)
        flow = torch.zeros(len(x), 3, 256, 256)
        flow[:, 0], flow[:, 1] = z, y * (angle[:, None, None] == 1)
        return {"heatmaps": [x], "flow": flow}, None


def test_written_tables_keep_frames_order_and_empty_frames(tmp_path: Path) -> None:
    s = tiny_round7(tmp_path)
    rng = np.random.default_rng(0)
    images = np.round(rng.normal(0, 1, (70, 256, 256)) * 4).astype(np.float32) / 4
    images[5] = -np.inf                                                           # a frame without any maximum
    alphas = np.tile([1.0, 2.0, 4.0], 24)[:70]
    model = Echo().train()
    with decode_pool(2) as pool:
        a = P.write_proposals(s, model, images, alphas, "cpu", pool, tmp_path / "a.parquet")
    b = P.write_proposals(s, model, images, alphas, "cpu", None, tmp_path / "b.parquet")
    table = pd.read_parquet(tmp_path / "a.parquet")
    assert a == b and table.equals(pd.read_parquet(tmp_path / "b.parquet")) and model.training
    assert a["frames"] == 70 and a["empty_frames"] == 1 and a["total"] == len(table)
    assert (np.diff(table["frame"]) >= 0).all() and 5 not in set(table["frame"])
    for i in (0, 31, 32, 69):
        maps = np.stack([images[i], *(np.full((256, 256), v, np.float32) for v in
                                      (0.6, 0.8 if alphas[i] == 1 else 0.0, 0.0))])
        own = table[table["frame"] == i].reset_index(drop=True)
        assert np.array_equal(own["site"], np.arange(len(own)))
        want = decode(maps, alphas[i])
        assert np.array_equal(own[list(want)].to_numpy(), want.to_numpy())
    some = P.write_proposals(s, model, images, alphas, "cpu", None, tmp_path / "c.parquet", positions=[3, 69])
    part = pd.read_parquet(tmp_path / "c.parquet")
    assert some["frames"] == 2 and part.equals(table[table["frame"].isin([3, 69])].reset_index(drop=True))
    assert not list(tmp_path.glob(".*.tmp"))


def test_the_deployed_list_names_column_x_and_row_y() -> None:
    table = pd.DataFrame({"frame": 0, "site": [0, 1], "row": [10.5, 20.0], "col": [30.25, 40.0], "score": [0.0, -1.0],
                          "status": [0, 1], "suppressor_2": [-1, 0]})
    out = P.deployed_list(table, 9.9)
    assert len(out) == 1 and out[["x", "y"]].to_numpy().tolist() == [[30.25, 10.5]]
    assert out["confidence"].item() == 0.5 and out["r_px"].item() == 9.9


def test_a_missing_layer_layout_stops_the_run_instead_of_downloading_a_model(tmp_path: Path) -> None:
    s = tiny_round7(tmp_path)
    assert architecture_file(s).name == "config.yaml"
    s.v2["paths"]["checkpoint_cache"] = str(tmp_path / "none")
    with pytest.raises(Blocked, match="not cached"):
        architecture_file(s)
