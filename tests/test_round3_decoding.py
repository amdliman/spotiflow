"""Raw maxima, anchor NMS, native FCU-Net refinement, ranking scores and the FCU-Net port (synthetic maps, CPU)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from py4DSTEM.preprocess.utils import get_maxima_2D

from bragg_spotiflow import a7
from bragg_spotiflow.decode import decode_frame, nms
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3 import fcunet_port, predict
from bragg_spotiflow.round3.diagnosis import ideal_maxima
from bragg_spotiflow.round3.maxima import (
    concat_frames,
    fcunet_maxima,
    fcunet_scores,
    native_refinement,
    near_duplicates,
    select,
    spotiflow_maxima,
)

RADII, CONTRAST = (2.0, 3.0), {"inner_px": 3, "outer_px": 7, "floor_fraction": 1e-3}


def spots(centers: np.ndarray, heights: np.ndarray, width: float = 1.3) -> np.ndarray:
    """A sum of Gaussian spots."""
    r, c = np.mgrid[:256, :256]
    return sum(h * np.exp(-0.5 * ((r - a) ** 2 + (c - b) ** 2) / width**2) for (a, b), h in
               zip(centers, heights, strict=True)).astype(np.float32)


@pytest.mark.parametrize("alpha", [1, 2, 4])
def test_strict_nms_below_one_and_two_px_keeps_identical_anchors(alpha: int) -> None:
    rng = np.random.default_rng(alpha)
    for step in (0.0, 0.5):                       # the second map has many equal neighbors
        logit = rng.normal(size=(256, 256)).astype(np.float32)
        logit = np.round(logit / step) * step if step else logit
        t = spotiflow_maxima(logit, np.zeros((3, 256, 256), np.float32), np.zeros((256, 256), np.float32),
                             geometric_mask(alpha), (1.0, 2.0, 3.0), 1.0, 2**0.5)
        rows, cols = t["anchor_row"].astype(int), t["anchor_col"].astype(int)
        assert np.array_equal(nms(rows, cols, a7.SHAPE, 1.0), nms(rows, cols, a7.SHAPE, 2.0))
        assert (t["suppressor_1"] < 0).all() and (t["suppressor_2"] < 0).all()
        assert (t["suppressor_3"] >= 0).any()
        # Every suppressor at 3 px is a stronger survivor strictly closer than 3 px.
        gone = np.flatnonzero(t["suppressor_3"] >= 0)
        by = t["suppressor_3"][gone]
        assert (by < gone).all() and (t["suppressor_3"][by] < 0).all()
        assert (np.hypot(rows[gone] - rows[by], cols[gone] - cols[by]) < 3).all()


def test_raw_maxima_at_3_px_equal_the_existing_decoder() -> None:
    rng = np.random.default_rng(5)
    logit, flow = rng.normal(size=(256, 256)).astype(np.float32), rng.normal(size=(3, 256, 256)).astype(np.float32)
    t = concat_frames([spotiflow_maxima(logit, flow, logit, geometric_mask(2.0), RADII, 1.0, 2**0.5)], [0])
    old = decode_frame(logit, flow, geometric_mask(2.0), nms_radius=3.0, sigma=1.0)
    kept = select(t, 3.0)
    assert len(kept) == len(old["logit"]) and np.array_equal(kept["score"], old["logit"])
    assert np.array_equal(kept["row"], old["refined_row"])
    assert np.array_equal(kept["col"], old["refined_col"])


def test_ideal_target_recovers_subpixel_centers() -> None:
    centers = np.array([[60.3, 80.4], [60.3, 86.1], [150.75, 40.25], [200.5, 200.5]])
    t = pd.DataFrame(ideal_maxima(centers, 2.0, RADII, 1.0, 2**0.5))
    d = np.hypot(centers[:, :1] - t["row"].to_numpy(), centers[:, 1:] - t["col"].to_numpy())
    assert len(t) == 4 and d.min(axis=1).max() < 0.05


def test_native_refinement_equals_py4dstem() -> None:
    rng = np.random.default_rng(1)
    centers = np.stack(np.meshgrid(np.arange(30, 230, 24), np.arange(30, 230, 24)), -1).reshape(-1, 2) + rng.uniform(
        -0.5, 0.5, (81, 2))
    image = spots(centers, 10 ** rng.uniform(-1, 1, len(centers))).astype(np.float64) + 1e-4 * rng.random((256, 256))
    known = get_maxima_2D(image, subpixel="multicorr", upsample_factor=16, minAbsoluteIntensity=0.05, edgeBoundary=10,
                            maxNumPeaks=1000)
    rows, cols = (np.asarray(np.round(known[k]), int) for k in ("x", "y"))
    # Start from the exact integer maxima, as the released helper does.
    window = [(r, c) for r, c in zip(rows, cols, strict=True)]
    anchors = np.array([max(((i, j) for i in range(r - 1, r + 2) for j in range(c - 1, c + 2)), key=lambda p: image[p])
                        for r, c in window])
    points, amplitude = native_refinement(image, anchors[:, 0], anchors[:, 1], 16)
    assert len(anchors) == 81
    assert np.allclose(points, np.column_stack([known["x"], known["y"]]), atol=1e-6)
    assert np.allclose(amplitude, known["intensity"], rtol=1e-9)


def test_hundreds_of_fcunet_peaks_survive_without_cap_border_or_cutoff() -> None:
    rng = np.random.default_rng(2)
    grid = np.stack(np.meshgrid(np.arange(4, 253, 10), np.arange(4, 253, 10)), -1).reshape(-1, 2).astype(float)
    grid = grid[geometric_mask(1.0)[grid[:, 0].astype(int), grid[:, 1].astype(int)]]
    image = spots(grid, 10 ** rng.uniform(-3, 0, len(grid)))           # strengths over three decades
    t = fcunet_maxima(image, geometric_mask(1.0), RADII, CONTRAST)
    d = np.hypot(grid[:, :1] - t["anchor_row"], grid[:, 1:] - t["anchor_col"])
    assert len(grid) > 500 and (d.min(axis=1) <= 1).all()


def test_fcunet_scores_have_safe_denominators_and_known_values() -> None:
    geometry, flat = geometric_mask(2.0), np.zeros((256, 256), np.float32)
    rows, cols = np.array([60, 90]), np.array([60, 90])
    zero = fcunet_scores(flat, rows, cols, geometry, 1e-3)
    assert all(np.array_equal(v, [0, 0]) for v in zero.values())
    flat[60, 60], flat[90, 90] = 4.0, 1.0
    s = fcunet_scores(flat, rows, cols, geometry, 1e-3)
    assert s["height"].tolist() == [4.0, 1.0] and s["relative"].tolist() == [1.0, 0.25]
    assert np.allclose(s["contrast"], [4 / 4e-3, 1 / 4e-3])            # empty ring: median and MAD are zero
    empty = fcunet_maxima(np.zeros((256, 256), np.float32) - 1, geometry, RADII, CONTRAST)
    assert set(empty) >= {"height", "relative", "contrast", "amplitude", "row", "col"}


def test_near_duplicates_flag_the_lower_ranked_detection() -> None:
    assert near_duplicates(np.array([5.0, 5.4, 9.0]), np.array([5.0, 5.0, 9.0]), 1.0).tolist() == [False, True, False]
    assert near_duplicates(np.empty(0), np.empty(0), 1.0).shape == (0,)


def test_inference_module_reads_no_reference() -> None:
    tree = ast.parse(Path(inspect.getfile(predict)).read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert not names & {"load_labels", "Labels", "LabelCache", "reference_attributes", "take_frames"}
    for f in (predict.spotiflow_table, predict.fcunet_table, predict.maxima_of_maps, fcunet_port.average_passes):
        assert not {p for p in inspect.signature(f).parameters if "label" in p or "ref" in p or "count" in p}


@pytest.fixture(scope="module")
def net() -> fcunet_port.FCUNet:
    # Few filters with random weights: float16 convolutions are slow on a CPU, the code path is the same.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fcunet_port, "FILTERS", 2)
        torch.manual_seed(0)
        return fcunet_port.FCUNet().eval()


def test_passes_depend_on_the_frame_only_and_change_no_weight(net: fcunet_port.FCUNet, monkeypatch: pytest.MonkeyPatch
                                                              ) -> None:
    monkeypatch.setattr(fcunet_port, "SIZE", 128)
    rng = np.random.default_rng(0)
    meas, probe = (torch.from_numpy(rng.random((2, 128, 128), np.float32)) for _ in range(2))
    before = {k: v.clone() for k, v in net.state_dict().items()}
    together = fcunet_port.average_passes(net, meas, probe, ["a", "b"], 2)
    alone = fcunet_port.average_passes(net, meas[1:], probe[1:], ["b"], 2)
    assert torch.allclose(together[0][1], alone[0][0], rtol=1e-2, atol=1e-3)
    assert float(together[1].max()) > 0                               # dropout is active: passes differ
    other = fcunet_port.average_passes(net, meas[1:], probe[1:], ["b"], 2, repeat=1)
    assert float((other[0] - alone[0]).abs().max()) > 10 * float((together[0][1] - alone[0][0]).abs().max())
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    assert not net.train().training and net.dropout.generators is None


def test_dropout_copies_the_float16_constants_of_the_release() -> None:
    layer = fcunet_port.Dropout()
    x = torch.ones(1, 8, 128, 128)
    assert torch.equal(layer(x), x)                                    # no generator: off
    layer.generators = [torch.Generator().manual_seed(3)]
    y = layer(x)
    assert set(np.unique(y.numpy()).tolist()) == {0.0, 1.4287109375}
    assert abs(float((y > 0).float().mean()) - 716 / 1024) < 0.005


def test_pass_seeds_are_fixed_and_distinct() -> None:
    seeds = {fcunet_port.pass_seed(f, r, k) for f in ("x", "y") for r in range(4) for k in range(5)}
    assert len(seeds) == 40 and fcunet_port.pass_seed("x", 0, 0) == fcunet_port.pass_seed("x", 0, 0)
