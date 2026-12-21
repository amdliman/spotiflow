"""A7 fixture parity on the original files, input window, and the access guards for test and withheld families."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bragg_spotiflow.config import Layout
from bragg_spotiflow.inputs import build_input_cache, log_window, open_inputs
from bragg_spotiflow.labels import split_labels


@pytest.mark.data
def test_a7_legacy_fixtures_and_source_parity(cfg: dict[str, Any], data_root: Path) -> None:
    from bragg_spotiflow.data import read_catalog
    from bragg_spotiflow.prepare import a7_fixture_check

    out = a7_fixture_check(cfg, read_catalog(cfg))
    assert out["P46204"]["accepted"] == 278 and out["P37236"]["accepted"] == 579
    for name in ("P46204", "P37236"):
        assert out[name]["ok"], out[name]
        assert out[name]["identical_to_source_module"]


@pytest.mark.data
def test_a7_source_copy_body_is_verbatim(cfg: dict[str, Any]) -> None:
    from bragg_spotiflow import a7

    def body(path: Path) -> str:
        # Everything after the module docstring (only the provenance header differs).
        text = Path(path).read_text()
        return text[text.index('"""', 3) + 3:]

    assert body(Path(a7.__file__)) == body(Path(cfg["paths"]["a7_reference_source"]))


def test_log_window_fixed_scale(cfg: dict[str, Any]) -> None:
    o, top = cfg["inputs"]["log_offset"], cfg["inputs"]["log_ceiling"]
    x = np.array([0.0, o, top, 10 * top], np.float32)
    w = log_window(x, o, top)
    assert w.dtype == np.float32
    np.testing.assert_allclose(w, [0.0, np.log1p(1.0) / np.log1p(top / o), 1.0, 1.0], rtol=1e-6)


def _fake_manifest() -> pd.DataFrame:
    return pd.DataFrame({"frame_id": ["a/x/t00", "b/y/t00", "c/z/t00"], "split": ["train", "test", "withheld"],
                         "rel_path": ["a/x_training.h5", "b/y_training.h5", "c/z_training.h5"],
                         "depth_index": [0, 0, 0], "alpha_mrad": [2, 2, 2]})


def test_test_and_withheld_are_refused_before_lock(cfg: dict[str, Any], tmp_path: Path) -> None:
    layout = Layout(tmp_path / "exp", tmp_path)
    manifest = _fake_manifest()
    for split in ("test", "withheld"):
        with pytest.raises(PermissionError):
            split_labels(cfg, layout, manifest, split)
        with pytest.raises(PermissionError):
            build_input_cache(cfg, layout, manifest, split)
    with pytest.raises(PermissionError):
        open_inputs(layout, "test")


def test_withheld_refused_even_after_lock(cfg: dict[str, Any], tmp_path: Path) -> None:
    layout = Layout(tmp_path / "exp", tmp_path)
    layout.lock_path.parent.mkdir(parents=True)
    layout.lock_path.write_text("{}")
    with pytest.raises(PermissionError):
        split_labels(cfg, layout, _fake_manifest(), "withheld")
    with pytest.raises(PermissionError):
        build_input_cache(cfg, layout, _fake_manifest(), "withheld")


def test_prepare_refuses_test(cfg: dict[str, Any], tmp_path: Path) -> None:
    from bragg_spotiflow.prepare import prepare_split

    with pytest.raises(ValueError):
        prepare_split(cfg, Layout(tmp_path / "exp", tmp_path), "test", workers=1)
