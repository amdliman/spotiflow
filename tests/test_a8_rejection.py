"""Damaged inputs: the affected triplets are logged and left without labels, the others are labelled as usual."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from a8_helpers import small_config

from bragg_spotiflow.a8 import cohort as CO
from bragg_spotiflow.a8.settings import load_settings
from bragg_spotiflow.a8.training_cache import LabelCache, build_training_cache
from bragg_spotiflow.config import read_json

pytestmark = pytest.mark.data


def test_rejected_triplets_are_logged_and_never_trained_on(data_root: Path, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    s = load_settings(small_config(tmp_path))
    s.root.mkdir(parents=True)
    frames, triplets, rejected = CO.load_triplets(s)
    train = triplets.loc[triplets["split"] == "train", "uuid"].unique()[:3]
    frames, triplets = (t[t["uuid"].isin(train) & (t["depth_index"] < 2)].reset_index(drop=True)
                        for t in (frames, triplets))
    plane, whole, stack = train
    triplets.loc[(triplets["uuid"] == plane) & (triplets["depth_index"] == 0), "pots_digest_2"] = "0" * 16
    triplets.loc[triplets["uuid"] == whole, "thickness_A"] += 1     # disagrees with the thickness list of the stacks
    triplets.loc[triplets["uuid"] == stack, "rel_path_4"] = "missing/file.h5"

    def damaged(_: Any) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return frames, triplets, rejected

    monkeypatch.setattr(CO, "load_triplets", damaged)
    summary = CO.label_cohort(s, 1)
    assert (summary["triplets_labelled"], summary["triplets_rejected"], summary["frames_labelled"]) == (1, 5, 3)
    log = pd.read_csv(s.root / "tables" / "rejected.csv").set_index(["uuid", "depth_index"])["reason"]
    assert "digest" in log[plane, 0] and "2 mrad" in log[plane, 0]
    assert all("thickness list" in log[whole, t] and "unreadable" in log[stack, t] for t in (0, 1))
    build_training_cache(s, frames, 1)
    cache = LabelCache(s.root / "training_cache" / "train")
    usable = cache.array("has_labels")
    mine = frames[frames["split"] == "train"].reset_index(drop=True)
    assert len(cache) == 18 and usable.sum() == 3
    assert (mine.loc[usable, "uuid"] == plane).all() and (mine.loc[usable, "depth_index"] == 1).all()
    for i in range(len(cache)):
        points, _, ignored = cache.frame(i)
        assert usable[i] == bool(len(points)) and (usable[i] or not len(ignored))
    assert read_json(s.root / "training_cache" / "train" / "cache.json")["frames_with_labels"] == 3
    # The damage is not cached as a result: with intact inputs the same specimens are labelled again.
    monkeypatch.undo()
    assert CO.finished_record(s.root, whole, "another key") is None
