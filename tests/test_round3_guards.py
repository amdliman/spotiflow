"""Split isolation, the shared lock, comparator identity, and the self-check of the report folder (synthetic, CPU)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from round3_helpers import tiny_settings, write_split

from bragg_spotiflow.a8.export import write_checksums
from bragg_spotiflow.config import json_sha256, read_json, write_json
from bragg_spotiflow.round3 import evaluation as E
from bragg_spotiflow.round3 import export as X
from bragg_spotiflow.round3 import fcunet, plan, stages, test_labels
from bragg_spotiflow.round3.fields import METRICS, TABLES, describe
from bragg_spotiflow.round3.frames import cache_directory, load_labels, split_frames, verify_cache
from bragg_spotiflow.round3.settings import Settings, load_settings, require_open


@pytest.fixture
def s(cfg: dict[str, Any], tmp_path: Path) -> Settings:
    return tiny_settings(cfg, tmp_path)


def test_withheld_families_are_always_closed_and_test_waits_for_the_lock(s: Settings) -> None:
    manifest = pd.DataFrame({"frame_id": ["a", "b"], "split": ["test", "withheld"], "alpha_mrad": 1,
                             "thickness_A": 20.0, "uuid": ["a", "b"], "family_id": ["a", "b"]})
    require_open(s, "validation")
    for call in (lambda: require_open(s, "test"), lambda: load_labels(s, "test", manifest),
                 lambda: test_labels.build_test_labels(s, 1), lambda: E.verify_lock(s)):
        with pytest.raises(PermissionError, match="lock"):
            call()
    write_json(s.layout.lock_path, {})
    require_open(s, "test")
    for call in (lambda: require_open(s, "withheld"), lambda: split_frames(manifest, "withheld"),
                 lambda: load_labels(s, "withheld", manifest)):
        with pytest.raises(PermissionError, match="closed"):
            call()


def test_test_labels_live_in_their_own_folder(s: Settings) -> None:
    write_json(s.layout.lock_path, {})
    test, train = cache_directory(s, "test"), cache_directory(s, "train")
    assert test.is_relative_to(s.layout.root) and "evaluation_only" in test.parts
    assert not train.is_relative_to(s.layout.root) and train.is_relative_to(s.a8_root)


def test_labels_of_another_rule_or_order_are_refused(s: Settings) -> None:
    labels, _ = write_split(s, "validation", 3, 0)
    path = cache_directory(s, "validation") / "cache.json"
    good = read_json(path)
    with pytest.raises(RuntimeError):
        load_labels(s, "validation", labels.frames.iloc[::-1].reset_index(drop=True))
    s.r3["a8"]["label_sha256"] = good["label_sha256"]
    assert verify_cache(s, "validation", labels.frames) == good
    write_json(path, good | {"label_sha256": "other"})
    with pytest.raises(RuntimeError, match="another rule"):
        verify_cache(s, "validation", labels.frames)
    write_json(path, good)
    strength = path.with_name("peak_strength.npy")
    np.save(strength, np.load(strength) * 2)
    with pytest.raises(RuntimeError, match=r"peak_strength.npy changed"):
        verify_cache(s, "validation", labels.frames)


def test_production_configuration_is_the_approved_one() -> None:
    s = load_settings()
    assert s.r3["arms"] == {"E4": {"rule": "none"}, "E5": {"rule": "linear", "base": 0.75, "slope": 0.5},
                            "E6": {"rule": "weak", "boost": 1.5}}
    assert s.r3["seeds"] == [0, 1] and s.r3["budget"]["gpu_hours"] == 7 and s.r3["fcunet"]["passes"] == 5
    e = s.r3["evaluation"]
    assert e["win"] == {"weak_recall_points": 3.0, "ap_loss": 0.01, "fp_relative": 0.10}
    assert (e["match_radius_px"], e["ignore_radius_px"], e["primary_mark"]) == (2.0, 2.0, 50)
    assert s.layout.root.name == s.r3["experiment_id"] == s.package.name == "sf-bragg-round3"
    assert set(s.r3["source"]["frames"].values()) >= {52350, 6525, 12900}


# ---------------------------------------------------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def ready(s: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A run with validation records of every pipeline and stand-ins for the trained fits."""
    monkeypatch.setattr(plan, "check_pairing", lambda *a: {"same": True})
    monkeypatch.setattr(plan, "final_checkpoint", lambda s, arm, seed: (Path("x"), {"sha256": f"{arm}{seed}"}))
    write_json(s.layout.split_record, {"split_sha256": "x"})
    write_json(s.layout.plan_path, {"epochs": 2})
    write_json(s.layout.fcunet / "acceptance.json", {"route": "gpu", "failed": []})
    rng = np.random.default_rng(0)
    for p in E.pipelines(s, [*E.spotiflow_systems(s), "FCUNet"]):
        marks = {f"{m:g}": {"threshold": 0.1 * m, "weak_recall": rng.random()} for m in s.r3["evaluation"]["fp_marks"]}
        write_json(s.layout.root / "evaluation" / "validation" / f"{p.name}.json",
                   {"ap": 0.7 + 0.004 * rng.random(), "irap": 0.6, "marks": marks})
    return s


def test_lock_covers_both_systems_and_is_never_replaced(ready: Settings) -> None:
    lock = E.write_lock(ready)
    c = lock["content"]
    assert len(c["selected"]["spotiflow"]) == 2 and c["selected"]["fcunet"].startswith("FCUNet-")
    # Both seeds of every arm at the controlled radius, the selection, and the comparator.
    assert set(c["controlled"]) | {*c["selected"]["spotiflow"], c["selected"]["fcunet"]} == set(c["pipelines"])
    assert all(set(p["thresholds"]) == {f"{m:g}" for m in ready.r3["evaluation"]["fp_marks"]}
               for p in c["pipelines"].values())
    before = ready.layout.lock_path.read_bytes()
    assert E.write_lock(ready) == lock and ready.layout.lock_path.read_bytes() == before
    # Arm and radius maximize the seed mean, never a single seed.
    table, _ = E.selection_tables(ready)
    assert table["weak_recall"].tolist() == sorted(table["weak_recall"], reverse=True)
    assert np.allclose(table["weak_recall"], table[["weak_recall_s0", "weak_recall_s1"]].mean(axis=1))


@pytest.mark.parametrize("change", ["configuration", "evaluation code", "training plan", "FCU-Net acceptance",
                                    "lock content"])
def test_any_change_after_the_lock_stops_the_test(ready: Settings, monkeypatch: pytest.MonkeyPatch, change: str
                                                  ) -> None:
    E.write_lock(ready)
    if change == "configuration":
        ready.r3["evaluation"]["primary_mark"] = 100
    elif change == "evaluation code":
        monkeypatch.setattr(E, "package_digest", lambda *names: "edited")
    elif change == "training plan":
        write_json(ready.layout.plan_path, {"epochs": 3})
    elif change == "FCU-Net acceptance":
        write_json(ready.layout.fcunet / "acceptance.json", {"route": "cpu", "failed": []})
    else:
        lock = read_json(ready.layout.lock_path)
        lock["content"]["selected"]["nms_px"] = 9.0
        write_json(ready.layout.lock_path, lock)
    with pytest.raises(RuntimeError, match=change):
        E.verify_lock(ready)


def test_blocked_comparator_stops_the_lock_but_not_spotiflow(ready: Settings) -> None:
    write_json(ready.layout.fcunet / "acceptance.json", {"route": "blocked", "failed": ["registration_px"]})
    with pytest.raises(fcunet.Blocked, match="registration_px"):
        E.write_lock(ready)
    assert not ready.layout.lock_path.exists()
    for name in ("checks", "calibrate", "train-s0", "train-s1", "validate"):
        stages.mark(ready, name)
    assert stages.pending(ready) == ["fcunet-prepare", "fcunet", "lock", "test", "final"]
    ready.r3["seeds"] = [0, 1]
    ready.r3["evaluation"]["primary_mark"] = 20                        # another protocol reuses no stage record
    assert len(stages.pending(ready)) == 10


def test_changed_archive_is_refused(s: Settings, tmp_path: Path) -> None:
    fake = tmp_path / "weights.zip"
    fake.write_bytes(b"not the published archive")
    s.r3["fcunet"]["zip"] = str(fake)
    with pytest.raises((fcunet.Blocked, RuntimeError)):
        fcunet.verify_archive(s)


def test_interrupted_gpu_jobs_are_charged(s: Settings) -> None:
    with pytest.raises(ValueError), plan.gpu_time(s, "train-s0", 0.0):
        raise ValueError
    assert plan.ledger_seconds(s, "train-s0") > 1e9 and plan.ledger_seconds(s, "train-s1") == 0


# ---------------------------------------------------------------------------------------------------------------------
# Report folder
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """A minimal, consistent report folder with two frames and one example."""
    p, a, b = tmp_path / "package", "E6-s0@nms2", "FCUNet-height@nms2"
    n_ref, weak, pairs = np.array([10, 6]), np.array([2, 1]), np.array([3, 1])
    counts = {a: {"tp": [8, 5], "fp": [4, 2], "ignored": [1, 0], "weak_tp": [1, 1], "pair_both": [2, 1]},
              b: {"tp": [7, 5], "fp": [5, 1], "ignored": [0, 0], "weak_tp": [1, 0], "pair_both": [1, 1]}}
    frames = pd.DataFrame({"frame_id": ["f0", "f1"], "n_ref": n_ref, "weak_n": weak, "pair_n": pairs}
                          | {f"{s}|{k}": v for s, c in counts.items() for k, v in c.items()})
    value = {}
    for s, c in counts.items():
        t = {k: sum(v) for k, v in c.items()}
        value[s] = {"tp": t["tp"], "fp": t["fp"], "fn": 16 - t["tp"], "fp_per_frame": t["fp"] / 2, "recall":
                    t["tp"] / 16, "precision": t["tp"] / (t["tp"] + t["fp"]), "weak_recall": t["weak_tp"] / 3,
                    "pair_recall": t["pair_both"] / 4, "ap": 0.7, "irap": 0.6}
    shown = ("weak_recall", "ap", "fp_per_frame", "pair_recall")
    contrasts = pd.DataFrame([{"contrast": "primary", "metric": k, "matching_px": 2.0,
                               "difference": value[a][k] - value[b][k]} for k in shown])
    strata = pd.DataFrame([
        {"contrast": "primary", "alpha": 0, "group": "radius_px", "level": "0-32", "references": 16, "found_a": 13,
         "found_b": 12, "fp_a": 6, "fp_b": 6},
        {"contrast": "primary", "alpha": 0, "group": "pair_separation_px", "level": "2-3", "references": 4,
         "found_a": 3, "found_b": 2, "fp_a": 0, "fp_b": 0}])
    tables = {"test_frames": frames, "contrasts": contrasts, "strata": strata, "test_metrics": pd.DataFrame(
        [{"pipeline": s, "metric": k, "matching_px": 2.0, "value": v} for s, m in value.items() for k, v in m.items()])}
    X.write_tables(p / "tables", tables, 400)                         # small limit: some tables are split into parts
    X.field_table(tables).to_csv(p / "FIELDS.csv", index=False)
    write_json(p / "headline.json", {"selected": {"spotiflow": [a], "fcunet": b}, "pipelines": value, "contrasts": {
        "primary": contrasts.set_index("metric")[["difference"]].to_dict("index")}})
    folder = p / "examples" / "D1"
    folder.mkdir(parents=True)
    pd.DataFrame({"site_id": range(10), "kind": "peak"}).to_csv(folder / "a8_sites.csv", index=False)
    spots, rows = [], []
    for s in (a, b):
        c = {k: counts[s][k][0] for k in ("tp", "fp", "ignored")}
        spots.append(pd.DataFrame({"pipeline": s, "score": 1.0, "outcome": ["TP"] * c["tp"] + ["FP"] * c["fp"] + [
            "ignored"] * c["ignored"], "a8_site": [*range(c["tp"]), *[-1] * (c["fp"] + c["ignored"])]}))
        rows.append({"pipeline": s, "TP": c["tp"], "FP": c["fp"], "FN": 10 - c["tp"], "ignored": c["ignored"]})
    pd.concat(spots).to_csv(folder / "spots.csv", index=False)
    write_json(folder / "frame.json", {"counts_at_primary_threshold": rows, "thresholds": {
        s: {"50": 0.5} for s in (a, b)}})
    pd.DataFrame([{"example_id": "D1", "frame_id": "f0"} | {f"{r['pipeline']}:{k}": r[k] for r in rows for k in (
        "TP", "FP", "FN", "ignored")}]).to_csv(p / "examples" / "index.csv", index=False)
    write_checksums(p)
    return p


def test_consistent_package_passes_and_is_split_into_parts(package: Path) -> None:
    assert X.verify_package(package) == []
    assert len(list((package / "tables").glob("test_metrics__*.csv"))) > 1


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


@pytest.mark.parametrize("name,old,new,message", [
    ("tables/test_frames.csv", "f0,10,2,3,8", "f0,10,2,3,9", "tp (headline and frames)"),
    ("examples/D1/spots.csv", "FP", "TP", "counts differ"),
    ("headline.json", '"ap": 0.7', '"ap": 0.8', ""),
    ("tables/strata.csv", "0-32,16,13", "0-32,16,12", "found by A")])
def test_any_changed_file_is_found(package: Path, name: str, old: str, new: str, message: str) -> None:
    path = package / name if (package / name).is_file() else sorted((package / "tables").glob(
        Path(name).stem + "__*.csv"))[0]
    _edit(path, old, new)
    assert any(str(path.relative_to(package)) in p for p in X.verify_package(package))      # the checksum
    if message:                                                                             # and the recount itself
        assert any(message in p for p in X.verify_package(package, checksums=False))


def test_missing_file_and_undescribed_column_are_found(package: Path) -> None:
    _edit(package / "FIELDS.csv", "strata,fp_b", "strata,other")
    (package / "examples" / "index.csv").rename(package / "examples" / "kept.csv")
    assert "examples/index.csv" in (package / "SHA256SUMS").read_text()
    (package / "examples" / "kept.csv").rename(package / "examples" / "index.csv")
    assert any("without a description" in p for p in X.verify_package(package))
    (package / "examples" / "D1" / "frame.json").read_text()
    with pytest.raises(KeyError, match="no description"):
        describe("some new column")
    assert all(describe(k) == METRICS[k] for k in METRICS) and "contrasts" in TABLES


def test_lock_digest_is_reproducible() -> None:
    assert json_sha256({"a": 1, "b": [1.5]}) == json_sha256(json.loads(json.dumps({"b": [1.5], "a": 1})))
