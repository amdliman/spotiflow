"""Round 7: labels of the new views, input windows, and scales that only the original training views decide.

The boundaries of the A8 rule itself (scores 3 and 5, a dip of exactly 2, ties, beam and border, coarse masks, frames
without sites) are covered by ``test_a8_rule.py`` and ``test_targets_decode.py``; the same functions run here.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from round7_helpers import DEPTHS, Archive, use_real_archive

from bragg_spotiflow.a8.rule import PEAK, UNRESOLVED, label_mean
from bragg_spotiflow.config import read_json
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7 import arrays as A
from bragg_spotiflow.round7 import calibration as K
from bragg_spotiflow.round7 import census as C
from bragg_spotiflow.round7 import integrity as I
from bragg_spotiflow.round7.panels import part_frames
from bragg_spotiflow.round7.settings import Settings, load_settings, receipt, write_receipt
from bragg_spotiflow.round7.smoke import identifier, synthetic_probe
from bragg_spotiflow.targets import build_targets


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Settings]:
    """A synthetic archive up to its labels and input windows."""
    home = tmp_path_factory.mktemp("labels")
    with pytest.MonkeyPatch.context() as patch:
        s = Archive.make(home / "source").copy(home, patch).settings()
        C.run_census(s, workers=2)
        I.run_integrity(s, workers=4)
        A.prepare_labels(s, workers=4)
        A.prepare_inputs(s, workers=4)
        yield s


def stack(s: Settings, child: str, angle: int, key: str) -> np.ndarray:
    stacks = pd.read_parquet(s.layout.manifest / "stacks.parquet")
    row = stacks[(stacks["child_uuid"] == child) & (stacks["alpha_mrad"] == angle)].iloc[0]
    with h5py.File(s.root(row["root_key"]) / row["rel_path"]) as f:
        return f[key][()]


# ------------------------------------------------------------------------------------------------------------- labels


@pytest.mark.parametrize("name", [("d1",), ("d1", "Z", 0), ("v1", "F", 0)])
def test_a_label_is_the_rule_on_the_mean_of_its_own_three_planes(s: Settings, name: tuple[str, ...]) -> None:
    child = identifier(*name)
    planes = [stack(s, child, a, "dataPots").astype(np.float64) for a in C.ANGLES]          # summed in double precision
    table = pd.read_parquet(A.view_paths(s, child)[0])
    for t in range(DEPTHS):
        mean = (planes[0][:, :, t] + planes[1][:, :, t] + planes[2][:, :, t]) / 3
        sites = label_mean(np.ascontiguousarray(mean.astype(np.float32)), s.rule)
        sites = sites[sites["label"] > 0]
        here = table[table["depth_index"] == t]
        assert here["label"].tolist() == sites["label"].tolist()
        assert np.array_equal(here[["row", "col"]].to_numpy(), sites[["row", "col"]].to_numpy())
        assert set(here["label"]) <= {PEAK, UNRESOLVED}
    counts = pd.concat(pd.read_parquet(s.layout.manifest / f"{p}.parquet") for p in ("train", "primary", "additional"))
    row = counts[(counts["child_uuid"] == child) & (counts["alpha_mrad"] == 4) & (counts["depth_index"] == 0)].iloc[0]
    accepted = table[(table["depth_index"] == 0) & (table["label"] == PEAK)]
    assert row["peaks"] == accepted["eligible_4mrad"].sum() > 0
    # A center counts outside the beam disk of the angle, widened by 1 px, and at least 2 px inside the border.
    row, col = (table[k].to_numpy() for k in ("row", "col"))
    inside = np.minimum.reduce([row, col, 255 - row, 255 - col]) >= 2
    for a in C.ANGLES:
        beam = 1 + a * 1e-3 / (0.0196875 * 0.02)
        assert np.array_equal(table[f"eligible_{a}mrad"], inside & (np.hypot(row - 128, col - 128) > beam))


def test_labels_of_the_original_views_equal_the_archived_run(s: Settings) -> None:
    record = receipt(s, "labels")["record"]
    assert record["archive_parity"]["train"]["views"] == 2 and record["archive_parity"]["primary"]["views"] == 3
    for part in ("train", "primary"):
        assert record["archive_parity"][part]["sites_compared"] > 100
        assert record["archive_parity"][part]["largest_target_difference"] == 0
    frames = pd.read_parquet(s.layout.manifest / "train.parquet")
    path = s.a8_root / "sites" / f"{identifier('d1')}.parquet"
    table = pd.read_parquet(path)
    table.assign(row=table["row"] + 1e-3).to_parquet(path)
    with pytest.raises(C.Blocked, match="measurements differ"):
        A.archive_parity(s, frames)
    table.assign(label=PEAK).to_parquet(path)
    with pytest.raises(C.Blocked, match="order, class or eligibility"):
        A.archive_parity(s, frames)
    table.to_parquet(path)
    A.archive_parity(s, frames)


@pytest.mark.data
def test_real_labels_of_two_training_specimens_equal_the_archived_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                                                      ) -> None:
    """Retained detector-training views of the real archive, read through the guard; output stays in ``tmp_path``."""
    use_real_archive(tmp_path / "runs", monkeypatch)
    s = load_settings()
    C.run_census(s, workers=4)
    views = pd.read_parquet(s.layout.manifest / "views.parquet")
    views = views[(views["reason"] == "") & (views["role"] == "detector") & (views["kind"] == "U")]
    views = views.sort_values("child_uuid").iloc[[0, -1]].assign(panel="train", matched=True, view_rank=0)
    allowed = pd.read_parquet(s.layout.manifest / "allowed_scan.parquet").merge(views[I.KEY], on=I.KEY)
    assert len(allowed) == 6 and set(allowed["role"]) == {"detector"}
    write_receipt(s, "integrity", "prepare",
                  [C.write_table(s.layout.manifest / "allowed_eligible.parquet", allowed)], {})
    scan = I.scan_views(s, allowed, 2)
    assert set(scan["views"]["reasons"]) == {""} and I.frozen_digests(s, scan["planes"]) == 0
    results = A.label_views(s, views, allowed, scan["planes"], 2)
    counts = pd.DataFrame([row for result in results for row in result["counts"]])
    frames = part_frames(views, allowed, scan["planes"], "train", 25)
    frames = frames.merge(counts, on=["child_uuid", "depth_index", "alpha_mrad"], validate="one_to_one")
    record = A.archive_parity(s, frames.sort_values("frame", ignore_index=True))
    assert record["views"] == 2 and record["sites_compared"] > 1000 and record["targets_compared"] == 9
    assert record["largest_shift_px"] == record["largest_target_difference"] == 0


def test_each_child_is_trained_on_its_own_labels(s: Settings) -> None:
    part = A.load_part(s, "train")
    refs = part.labels.references
    for (child, angle, t), frame in part.frames.groupby(["child_uuid", "alpha_mrad", "depth_index"])["frame"]:
        table = pd.read_parquet(A.view_paths(s, child)[0])
        own = table[(table["depth_index"] == t) & (table["label"] == PEAK) & table[f"eligible_{angle}mrad"]]
        got = refs[refs["frame"] == frame.iloc[0]]
        assert np.array_equal(got[["row", "col"]].to_numpy(), own[["row", "col"]].to_numpy(np.float32))
        window = np.asarray(part.windows[frame.iloc[0]])
        raw = stack(s, child, angle, "dataMeas")[:, :, t]
        assert np.array_equal(window, log_window(raw, part.offset, part.ceiling))


def test_a_coarse_block_with_an_accepted_center_stays_valid() -> None:
    points, near = np.array([[100.0, 60.0]], np.float32), np.argwhere(np.ones((9, 9), bool)) + np.array([96, 56])
    t = build_targets(points, 2.0, near, 4, 1.0)
    assert not t["valid_lv0"][0, 98, 58] and t["valid_lv0"][0, 100, 60]           # ignored, but not the center itself
    for level in range(1, 4):
        f = 2**level
        assert t[f"valid_lv{level}"][0, 100 // f, 60 // f]
    empty = build_targets(np.empty((0, 2), np.float32), 2.0, near, 4, 1.0)
    assert not empty["valid_lv3"][0, 100 // 8, 60 // 8] and empty["heatmap_lv0"].max() == 0


def test_closed_parts_do_not_exist(s: Settings) -> None:
    for name in ("test", "withheld", "head"):
        with pytest.raises(PermissionError, match="closed roles have none"):
            A.load_part(s, name)


# ------------------------------------------------------------------------------------------------- windows and clipping


def test_brightness_comes_from_unclipped_values(tmp_path: Path) -> None:
    offset, ceiling = 1e-4, 2.0
    raw = np.full((256, 256), 1e-3, np.float32)
    raw[60:80, 60:80] = 5.0                                                   # above the ceiling of the window
    window = log_window(raw[None], offset, ceiling)[0]
    assert window.max() == 1.0
    np.save(tmp_path / "inputs.npy", window[None])
    np.savez(tmp_path / "clipped.npz", positions=np.array([0]), planes=raw[None])
    frames = pd.DataFrame({"frame": [0]})
    part = A.Part("train", frames, None, tmp_path, offset, ceiling)
    disk = np.argwhere(synthetic_probe(1) > 0.5) - 128
    rim = np.array([[-4, 0], [4, 0], [0, -4], [0, 4]])
    k = Kernels(offset, ceiling, 0.8, {1: disk}, {1: rim}, {n: {1: np.zeros(2)} for n in ("I", "C")}, {1: 0.0})
    true, cut = (k.at(w, 1, np.array([70]), np.array([70]))["I"][0] for w in (part.window(0), np.asarray(window)))
    assert true == pytest.approx(5.0, rel=1e-6) and cut == pytest.approx(2.0, rel=1e-6)
    edge = k.at(part.window(0), 1, np.array([0, 128, 60]), np.array([0, 128, 90]))
    assert edge["valid_I"].tolist() == [False, False, True] and np.isnan(edge["I"][:2]).all()       # border and beam


# -------------------------------------------------------------------------------------------------------- calibration


def test_the_disk_radius_is_the_radius_of_an_equal_area() -> None:
    probe = synthetic_probe(4)
    area = int((probe > 0).sum())
    out = K.disk_templates({4: np.stack([probe, probe * 7])}, 0.5, 2.0)[4]
    assert out["area_px"] == area and out["radius_px"] == pytest.approx(math.sqrt(area / math.pi))
    assert out["files"] == 2 and out["distinct_probes"] == 1                       # the scale of a probe is irrelevant
    for wrong in (np.roll(probe, 1, axis=0), np.where(probe > 0, 0, 1.0)):
        with pytest.raises(C.Blocked, match="4 mrad"):
            K.disk_templates({4: wrong[None]}, 0.5, 2.0)


def sample(controls: list[int]) -> dict[str, np.ndarray]:
    """Ten pixels per frame; the first ``controls[i]`` of frame ``i`` lie far from all sites and have contrast i."""
    n = len(controls)
    frame = np.repeat(np.arange(n), 10)
    control = np.concatenate([np.arange(10) < c for c in controls])
    return {"angle": np.ones(10 * n, np.int8), "frame": frame, "I": np.linspace(0, 1, 10 * n),
            "C": np.where(control, frame, 100.0), "control": control, "per_frame": np.repeat(controls, 10)}


def test_every_frame_weighs_the_same_in_the_visibility_cutoff() -> None:
    k = Kernels(1e-4, 2.0, 0.8, {1: np.zeros((1, 2), int)}, {1: np.zeros((1, 2), int)}, {"I": {}, "C": {}}, {})
    m = {"grid": 1000, "visible_control": 0.6}
    record = K.freeze_scales(k, sample([10, 1, 0]), m, [0.4])["1"]
    # Pixels would give 0 (ten of eleven controls); frames give the second one, which has only one control pixel.
    assert record["visible_threshold_C"] == 1.0 and record["control_C"]["p40"] == 0.0
    assert record["frames_without_controls"] == 1 and record["controls"] == 11
    with pytest.raises(C.Blocked, match="no calibration samples"):
        K.freeze_scales(k, sample([0, 0]), m)


def test_validation_images_cannot_change_a_frozen_scale(s: Settings) -> None:
    first = K.calibrate(s, workers=4)
    source = pd.read_parquet(s.layout.manifest / "train.parquet").query("kind == 'U'")
    assert first["source"]["frames"] == len(source)
    opened = pd.read_parquet(s.layout.manifest / "stack_checks.parquet")["alpha_mrad"].value_counts()
    assert all(v["stacks"] == opened[int(a)] and v["other_probe_stacks"] == 0 for a, v in first["angles"].items())
    assert set(first["angles"]) == {"1", "2", "4"}
    measured = pd.read_parquet(s.layout.references / "primary_measured.parquet")
    # Another validation distribution, and other rotated training views: neither may move a constant.
    primary = np.load(s.layout.root / "cache" / "primary" / "inputs.npy", mmap_mode="r+")
    train = np.load(s.layout.root / "cache" / "train" / "inputs.npy", mmap_mode="r+")
    turned = pd.read_parquet(s.layout.manifest / "train.parquet").query("kind != 'U'")["frame"].to_numpy()
    primary[:] = np.asarray(primary)[:, ::-1, ::-1] * 0.5
    train[turned] = 0.9
    (s.layout.stages / "calibration.json").unlink()
    second = K.calibrate(s, workers=4)
    assert second["sha256"] == first["sha256"] and second["angles"] == first["angles"]
    assert second["contrast_bands"] == first["contrast_bands"]
    changed = pd.read_parquet(s.layout.references / "primary_measured.parquet")
    assert not np.allclose(changed["I"], measured["I"], equal_nan=True)                 # the images did change
    assert read_json(s.layout.measure / "calibration.json")["window_check"]["max_relative_error"] < 1e-4
