"""Selection of the exported cases, over the whole manifest with made-up counts (no plane is read)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bragg_spotiflow.a8.cases import ORDINARY, development_cases, historical_cases
from bragg_spotiflow.a8.cohort import load_triplets
from bragg_spotiflow.a8.settings import load_settings

pytestmark = pytest.mark.data


def test_full_selection_is_diverse_reproducible_and_open(data_root: Path, tmp_path: Path) -> None:
    s = dataclasses.replace(load_settings(), root=tmp_path)
    frames, triplets, rejected = load_triplets(s)
    assert (len(frames), len(triplets), len(rejected)) == (58875, 19625, 0)
    (tmp_path / "tables").mkdir()
    triplets.to_parquet(tmp_path / "tables" / "triplets.parquet")
    rng = np.random.default_rng(0)
    for column in {*ORDINARY, *(t["column"] for t in s.a8["development"]["targeted"])}:
        frames[column] = rng.gamma(2, 100, len(frames)).astype(int)
    cases = development_cases(s, frames)
    dev = s.a8["development"]
    assert cases["case_id"].tolist() == [f"D{k:02d}" for k in range(1, 23)]
    assert cases["selection"].value_counts().to_dict() == {"follow_up_example": 7, "ordinary": 9, "targeted": 6}
    assert set(cases["split"]) <= {"train", "validation"}
    chosen = cases[cases["selection"] != "follow_up_example"]
    assert chosen["family_id"].is_unique
    assert not set(chosen["family_id"]) & set(cases.loc[cases["selection"] == "follow_up_example", "family_id"])
    for row in chosen[chosen["selection"] == "ordinary"].itertuples():
        low, high = dev["thickness_groups_A"][row.category.rsplit("_", 1)[1]]
        assert low <= row.thickness_A <= high and row.category.startswith(f"ordinary_{row.alpha_mrad}mrad")
    assert cases["selection_reason"].str.len().min() > 20
    again = development_cases(s, frames.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(cases, again)


def test_historical_cases_keep_their_order_and_identity(data_root: Path) -> None:
    cases = historical_cases(load_settings())
    assert cases["case_id"].tolist() == ["01", "02", "03", "04", "05", "06"] and set(cases["split"]) == {"test"}
    by_id = cases.set_index("case_id")
    assert by_id.loc["01", "uuid"] == by_id.loc["05", "uuid"]
    assert by_id.loc["04", ["alpha_mrad", "thickness_A", "depth_index"]].tolist() == [1, 320, 15]
