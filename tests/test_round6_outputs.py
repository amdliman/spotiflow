"""Heatmap statistics, guards of the GPU job, and the checks that a data package must pass."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from round6_helpers import tiny_round6

from bragg_spotiflow.config import write_json
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round6 import export as X
from bragg_spotiflow.round6 import gpu as G
from bragg_spotiflow.round6 import plan as P
from bragg_spotiflow.round6.fields import FIELDS
from bragg_spotiflow.round6.heatmaps import map_row
from bragg_spotiflow.round6.settings import write_receipt

# ---------------------------------------------------------------------------------------------------------- heatmaps


def logits(*peaks: tuple[int, int, float], side: int = 256, floor: float = -8.0) -> np.ndarray:
    z = np.full((side, side), floor)
    for r, c, v in peaks:
        z[r, c] = v
    return z


def test_a_known_map_gives_the_known_counts(tmp_path: Path) -> None:
    cfg = tiny_round6(tmp_path).r6["diagnostics"]
    points = np.array([[50.0, 50.0], [50.0, 53.0], [100.0, 100.0], [150.0, 150.0]])
    pairs = np.array([[0, 1]])
    y = np.zeros((256, 256))
    y[tuple(points.astype(int).T)] = 1.0
    valid = np.ones_like(y, bool)
    # Three sites have a maximum, one is missed; one maximum is claimed by an unresolved site and one is false.
    z = logits((50, 50, 4.0), (50, 53, 4.0), (100, 100, 6.0), (200, 200, 4.0), (220, 30, 4.0))
    row = map_row(z, y, valid, points, np.array([[200.4, 200.0]]), pairs, 256, cfg)
    assert (row["maxima"], row["sites_missed"], row["false_maxima"]) == (5, 1, 1)
    assert (row["pairs"], row["pairs_retained"], row["pairs_with_valley"]) == (1, 1, 1)
    assert row["at_least_0.5"] == 5 and row["at_least_0.99"] == 1
    p = 1 / (1 + np.exp(-np.array([4.0, 4.0, 6.0, -8.0])))
    assert row["site_probability_sum"] == pytest.approx(p.sum())
    # Without the maximum of one member the pair is lost, although the other is still there.
    z[50, 53] = -8.0
    lost = map_row(z, y, valid, points, np.empty((0, 2)), pairs, 256, cfg)
    assert lost["pairs_retained"] == 0 and lost["sites_missed"] == 2 and lost["false_maxima"] == 2


def test_saturated_logits_still_give_separate_maxima(tmp_path: Path) -> None:
    cfg = tiny_round6(tmp_path).r6["diagnostics"]
    points = np.array([[50.0, 50.0], [50.0, 52.0]])
    z = logits((50, 50, 60.0), (50, 51, 40.0), (50, 52, 60.0))                # all three probabilities are 1.0
    row = map_row(z, np.zeros_like(z), np.ones_like(z, bool), points, np.empty((0, 2)), np.array([[0, 1]]), 256, cfg)
    assert row["maxima"] == 2 and row["pairs_retained"] == 1


# ------------------------------------------------------------------------------------------------ guards of the job


def cgroup(root: Path, limit: int, current: int, file: int, shmem: int = 0) -> tuple[Path, Path]:
    folder = root / "cg" / "job" / "step"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "memory.max").write_text("max\n")
    job = folder.parent
    (job / "memory.max").write_text(f"{limit}\n")
    (job / "memory.current").write_text(f"{current}\n")
    (job / "memory.stat").write_text(f"anon 1\nfile {file}\nshmem {shmem}\n")
    (root / "self").write_text("0::/job/step\n")
    return root / "cg", root / "self"


def test_the_smallest_limit_counts_and_file_cache_does_not(tmp_path: Path) -> None:
    out = G.cgroup_memory(*cgroup(tmp_path, 1000, 900, 400, 100))
    assert out == {"limit": 1000, "current": 900, "working": 600, "peak": None}
    assert G.cgroup_memory(tmp_path / "none", tmp_path / "missing")["limit"] is None


@pytest.mark.parametrize("working,alarm", [(80, False), (95, True)])
def test_memory_near_the_limit_raises_the_alarm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, working: int,
                                                alarm: bool) -> None:
    s = tiny_round6(tmp_path)
    monkeypatch.setattr(G, "cgroup_memory", lambda: {"limit": 100, "current": working, "working": working,
                                                     "peak": working})
    with G.Monitor(s, {"job": "1", "token": "ab", "start": time.time()}, seconds=60.0) as m:
        assert bool(m.alarm) == alarm
    seen = json.loads((s.layout.budget / "observed" / "ab.json").read_text())
    assert seen["host_peak_bytes"] == working and seen["last"] >= seen["start"]


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A job on a frozen schedule with 100 minutes of balance and an hour of walltime; no data are read."""
    s = tiny_round6(tmp_path)
    s.v2["train"]["effective_batch"] = 16
    monkeypatch.setattr(G, "Assets", lambda s: None)
    monkeypatch.setattr(Stop, "flag", False)
    now = time.time()
    job = G.GpuJob(s, "cpu", {"start": now, "deadline": now + 3600, "cap": 6000 + 180, "charged_before": 0,
                              "job": "1", "token": None})
    cost = P.prior_timing("expected") | {"source": "measured", "setup_seconds": 0.0}
    write_json(s.layout.root / "timing.json", cost)
    P.freeze_plan(s, {"plan": {"seeds": [0], "epochs": 4, "role": "test"}, "rule": "cost"}, [0], cost, "feature")
    write_receipt(s, "plan", "training", [s.layout.plan_path])
    return job


def test_a_fit_pauses_for_each_reason(job: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert job.guard("MS16-s0", 1000, 0.2) is None
    assert job.guard("MS16-s0", 11792, 0.9) == "the frozen schedule no longer fits the GPU balance"
    job.deadline = time.time() + 30
    assert job.guard("MS16-s0", 1000, 0.2) == "deadline"
    assert job.guard("MS16-s0", 10, 0.2) is None                             # the last updates still fit
    job.monitor.alarm = "host memory"
    assert job.guard("MS16-s0", 1000, 0.2) == "host memory"
    monkeypatch.setattr(Stop, "flag", True)
    assert job.guard("MS16-s0", 1000, 0.2) == "signal"


def test_a_unit_starts_only_if_it_can_finish(job: Any) -> None:
    job.check(3000.0, "a unit")
    with pytest.raises(G.Paused, match="not enough job time"):
        job.check(3700.0, "a unit")


def test_a_frozen_schedule_beyond_the_balance_is_never_shortened(job: Any) -> None:
    before = job.s.layout.plan_path.read_text()
    assert job.freeze()["seeds"] == [0]
    job.grant["charged_before"] = 5000
    with pytest.raises(G.Infeasible, match="stays incomplete"):
        job.freeze()
    assert job.s.layout.plan_path.read_text() == before


def test_no_fit_starts_without_a_feasible_schedule(job: Any) -> None:
    s = job.s
    s.layout.plan_path.unlink()
    write_json(s.layout.root / "reuse_gpu.json", {"seeds": {"0": {"accepted": True}, "1": {"accepted": False}}})
    job.grant["charged_before"] = 5900
    with pytest.raises(G.Infeasible, match="no fit was started"):
        job.freeze()
    record = json.loads((s.layout.root / "forecast.json").read_text())
    assert record["plan"] is None and record["accepted_archives"] == [0] and not s.layout.plan_path.exists()


# ------------------------------------------------------------------------------------------------------- the package


def test_undefined_numbers_are_null_with_a_reason() -> None:
    row = X.undefined({"low": float("nan"), "mean": 0.1, "high": np.float64("inf")}, "no valid draw")
    assert row == {"low": None, "mean": 0.1, "high": None, "undefined": {"low": "no valid draw",
                                                                         "high": "no valid draw"}}
    assert X.nulls({"a": row}) == [] and X.nulls({"a": {"b": None}, "c": [None]}) == ["/a/b", "/c/0"]
    json.dumps(row, allow_nan=False)


def small_package(root: Path) -> Path:
    """The smallest folder that passes every check."""
    folder = root / "package"
    for name in ("tables", "figures", "examples", "metadata"):
        (folder / name).mkdir(parents=True)
    pd.DataFrame({"system": ["MS4"]}).to_csv(folder / "tables" / "endpoints.csv", index=False)
    Image.new("RGB", (4, 4)).save(folder / "figures" / "a.png")
    Image.new("L", (256, 256)).save(folder / "examples" / "x.png")
    np.savez(folder / "examples" / "x_MS4.npz", **{f"logits_{k}": np.zeros((k, k)) for k in (256, 128, 64, 32)})
    pd.DataFrame({"png": ["x.png"], "arrays": ["x_MS4.npz"]}).to_csv(folder / "examples" / "planes.csv", index=False)
    pd.DataFrame({"png": ["x.png"]}).to_csv(folder / "examples" / "progress.csv", index=False)
    needed = {k: "filled" for k in ("run", "lock_sha256", "methods", "schedule", "baseline_reuse",
                                    "transferred_cutoff", "efficiency", "examples", "limitations")}
    write_json(folder / "round6_summary.json", needed | {
        "schema": X.SCHEMA, "decision": {"verdict": "inconclusive"}, "estimates": {"ap": {"low": 0.1}},
        "tables": ["tables/endpoints.csv"], "figures": [{"file": "figures/a.png", "sources": "tables/endpoints.csv"}]})
    return folder


def test_a_complete_package_passes(tmp_path: Path) -> None:
    assert X.check_package(small_package(tmp_path)) == []


@pytest.mark.parametrize("damage,problem", [
    ("nan", "NaN in JSON"), ("null", "null without a reason"), ("table", "missing table"),
    ("figure", "figure list and folder differ"), ("source", "its source"), ("size", "not a 256 x 256"),
    ("maps", "3 maps"), ("schema", "wrong schema")])
def test_a_damaged_package_is_reported(tmp_path: Path, damage: str, problem: str) -> None:
    folder = small_package(tmp_path)
    path = folder / "round6_summary.json"
    payload = json.loads(path.read_text())
    if damage == "nan":
        (folder / "metadata" / "x.json").write_text('{"a": NaN}')
    elif damage == "null":
        payload["estimates"]["ap"]["low"] = None
    elif damage == "table":
        (folder / "tables" / "endpoints.csv").unlink()
    elif damage == "figure":
        Image.new("L", (4, 4)).save(folder / "figures" / "unlisted.png")
    elif damage == "source":
        payload["figures"][0]["sources"] = "tables/none.csv"
    elif damage == "size":
        Image.new("L", (4, 4)).save(folder / "examples" / "x.png")
    elif damage == "maps":
        np.savez(folder / "examples" / "x_MS4.npz", logits_256=np.zeros(1), logits_128=np.zeros(1),
                 logits_64=np.zeros(1))
    else:
        payload["schema"] = "spotiflow-round5-v1"
    path.write_text(json.dumps(payload))
    assert any(problem in p for p in X.check_package(folder)), X.check_package(folder)


def test_a_changed_file_breaks_the_seal(tmp_path: Path) -> None:
    folder = small_package(tmp_path)
    assert X.write_index(folder) == [] or all("examples/" in m for m in X.write_index(folder))
    X.seal(folder)
    assert X.check_archive(folder) == []
    (folder / "tables" / "endpoints.csv").write_text("system\nMS16\n")
    assert X.check_archive(folder) == ["checksum of tables/endpoints.csv"]
    (folder / "extra.txt").write_text("x")
    assert any("ZIP and the folder differ" in p for p in X.check_archive(folder))


def test_a_field_without_a_description_is_found(tmp_path: Path) -> None:
    folder = small_package(tmp_path)
    pd.DataFrame({"system": ["MS4"], "surprise": [1]}).to_csv(folder / "tables" / "endpoints.csv", index=False)
    assert "tables/endpoints.csv: surprise" in X.write_index(folder)
    assert all(len(row) == 4 and row[2] and row[3] for row in FIELDS)


@pytest.mark.parametrize("name", ["passed", "problems"])
def test_a_failed_recount_leaves_the_package_unverified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
                                                        ) -> None:
    folder = small_package(tmp_path)
    monkeypatch.setattr(X, "verify_lock", lambda s: {"content": {"fits": [["MS4", 0]]}})
    monkeypatch.setattr(X, "receipt", lambda s, unit: {})
    monkeypatch.setattr(X, "write_index", lambda folder: [])
    good = {"passed": True, "problems": [], "checked": {"endpoint": 1}}
    assert X.mark_verified(SimpleNamespace(), folder, good)["verified"]
    bad = good | ({"passed": False} if name == "passed" else {"problems": ["ap differs"]})
    record = X.mark_verified(SimpleNamespace(), folder, bad)
    assert not record["verified"]
    assert json.loads((folder / "round6_summary.json").read_text())["verified"] is False
