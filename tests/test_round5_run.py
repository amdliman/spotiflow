"""Closed splits, the lock, receipts, background steps, paired changes, the absent Munshi metric and package checks."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from round3_helpers import write_split
from round5_helpers import tiny_round5

from bragg_spotiflow.config import PROJECT_ROOT, sha256_file, write_json
from bragg_spotiflow.round4.data import split_tables
from bragg_spotiflow.round5 import gpu
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.evaluate import common_sites, transitions
from bragg_spotiflow.round5.gpu import Background, Paused
from bragg_spotiflow.round5.lock import freeze_protocol, verify_lock, write_lock
from bragg_spotiflow.round5.settings import CODE, load_settings, receipt, require_open, write_receipt

# ---------------------------------------------------------------------------------------------------------------------
# Splits and lock
# ---------------------------------------------------------------------------------------------------------------------


def test_test_and_withheld_splits_are_closed_before_the_lock(tmp_path: Path) -> None:
    s = tiny_round5(tmp_path)
    for call in (lambda: require_open(s, "test"), lambda: split_tables(s, "test"), lambda: verify_lock(s)):
        with pytest.raises(PermissionError):
            call()
    write_json(s.layout.lock_path, {"content": {}, "content_sha256": "0" * 64})
    with pytest.raises(PermissionError):
        require_open(s, "withheld")                                # closed even with a lock


def test_the_lock_notices_every_change(tmp_path: Path) -> None:
    s = tiny_round5(tmp_path)
    freeze_protocol(s, {"inputs": {"a": 1}})
    freeze_protocol(s, {"inputs": {"a": 1}})
    with pytest.raises(RuntimeError, match="inputs"):
        freeze_protocol(s, {"inputs": {"a": 2}})
    path = s.layout.fits / "a.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    content = {"files": {"detector B0-s0": path}, "systems": [["B0", 0]], "cutoffs": {"B0-s0": {"50": 0.1}}}
    first = write_lock(s, content)
    assert write_lock(s, content)["content_sha256"] == first["content_sha256"] == verify_lock(s)["content_sha256"]
    with pytest.raises(RuntimeError, match="another content"):
        write_lock(s, content | {"cutoffs": {"B0-s0": {"50": 0.2}}})
    changed = tiny_round5(tmp_path)
    changed.r5["rules"]["pair_gain"] = 0.0
    with pytest.raises(PermissionError, match="configuration"):
        verify_lock(changed)
    path.write_bytes(b"other weights")
    with pytest.raises(PermissionError, match="detector B0-s0 changed"):
        verify_lock(s)


def test_resources_are_not_part_of_the_identity(tmp_path: Path) -> None:
    s, other = tiny_round5(tmp_path), tiny_round5(tmp_path)
    write_receipt(s, "unit", "measure")
    other.r5["resources"]["gpu_hours_ceiling"] = 99
    assert receipt(other, "unit") is not None
    other.r5["measurement"]["bright"] = 0.5
    assert receipt(other, "unit") is None


def test_receipts_notice_changed_outputs_and_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_round5(tmp_path)
    out = s.layout.root / "out.bin"
    out.parent.mkdir(parents=True)
    out.write_bytes(b"1234")
    write_receipt(s, "unit", "heads", [out])
    assert receipt(s, "unit", hashes=True) is not None
    out.write_bytes(b"4321")
    assert receipt(s, "unit") is not None and receipt(s, "unit", hashes=True) is None
    out.write_bytes(b"1")
    assert receipt(s, "unit") is None
    out.write_bytes(b"1234")
    monkeypatch.setitem(CODE, "heads", CODE["measure"])
    assert receipt(s, "unit") is None


def test_every_source_file_belongs_to_a_step() -> None:
    """A change of any scientific module makes something stale; the rest only starts, plans or describes work."""
    folder = PROJECT_ROOT / "src" / "bragg_spotiflow" / "round5"
    listed = {Path(p).name for files in CODE.values() for p in files if p.startswith("round5/")}
    free = {"__init__.py", "__main__.py", "accounting.py", "gpu.py", "settings.py", "smoke.py", "steps.py", "timing.py"}
    assert {p.name for p in folder.glob("*.py")} == listed | free and not listed & free


# ---------------------------------------------------------------------------------------------------------------------
# Background steps
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def background(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Background steps replaced by a script that logs its times and writes a receipt; ``bad`` steps fail."""
    s = tiny_round5(tmp_path)
    s.layout.stages.mkdir(parents=True)
    log = tmp_path / "log.txt"
    script = tmp_path / "step.py"
    script.write_text(f"""
import sys, time
from pathlib import Path
name = sys.argv[1]
start = time.time(); time.sleep(0.6)
open({str(log)!r}, "a").write(f"{{name}} {{start}} {{time.time()}}\\n")
if name.startswith("bad"): raise SystemExit(3)
Path({str(s.layout.stages)!r}, name).touch()
""")
    popen = subprocess.Popen

    def fake(command, env, stdout, stderr):
        assert env["CUDA_VISIBLE_DEVICES"] == "" and command[1:3] == ["-m", "bragg_spotiflow.round5"]
        return popen([sys.executable, str(script), command[4]], stdout=stdout, stderr=stderr)

    monkeypatch.setattr(gpu.subprocess, "Popen", fake)
    monkeypatch.setattr(gpu, "receipt", lambda _, name: {} if (s.layout.stages / name).exists() else None)
    bg = Background(s)
    yield bg, log
    bg.stop()


def test_background_steps_respect_order_and_slots(background) -> None:
    bg, log = background
    bg.submit("c", after=("a", "b"))
    for name in ("a", "b", "d", "a"):
        bg.submit(name)
    bg.wait("c")
    bg.wait()
    rows = {r.split()[0]: tuple(map(float, r.split()[1:])) for r in log.read_text().splitlines()}
    assert sorted(rows) == ["a", "b", "c", "d"]                                         # each once
    assert rows["c"][0] >= max(rows["a"][1], rows["b"][1])
    for start, _ in rows.values():
        assert sum(a <= start < b for a, b in rows.values()) <= bg.slots


def test_background_starts_the_next_step_without_the_main_thread(background) -> None:
    bg, log = background
    bg.submit("a")
    bg.submit("b", after=("a",))
    time.sleep(6)                                                                       # a fit is running
    assert [r.split()[0] for r in log.read_text().splitlines()] == ["a", "b"]


def test_a_failed_step_stops_the_run_and_impossible_waits_are_refused(background) -> None:
    bg, _ = background
    bg.submit("z", after=("never",))
    with pytest.raises(RuntimeError, match="can never finish"):
        bg.wait("z")
    bg.submit("bad")
    with pytest.raises(RuntimeError, match="bad failed with code 3"):
        bg.wait("bad")


def test_a_stop_signal_ends_a_wait(background, monkeypatch: pytest.MonkeyPatch) -> None:
    bg, _ = background
    monkeypatch.setattr(gpu.Stop, "flag", True)
    bg.submit("a")
    with pytest.raises(Paused):
        bg.wait("a")


# ---------------------------------------------------------------------------------------------------------------------
# Scoring one system
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A synthetic validation split and proposals near and away from its sites; any Munshi code raises."""
    from round5_helpers import tiny_kernels

    from bragg_spotiflow.round3 import scoring as R3
    from bragg_spotiflow.round4 import scoring as R4

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the adapted accuracy is not part of Round 5")

    for module in (R3, R4):
        for name in [n for n in dir(module) if "munshi" in n.lower() and callable(getattr(module, n))]:
            monkeypatch.setattr(module, name, forbidden)
    s = tiny_round5(tmp_path)
    s.r5["evaluation"]["bootstrap"]["draws"] = 20
    labels, _ = write_split(s, "validation", n=3, seed=5)
    refs = labels.references
    rng = np.random.default_rng(0)
    rows = []
    for f in range(3):
        rc = refs.loc[refs["frame"] == f, ["row", "col"]].to_numpy(float) if "frame" in refs else None
        near = rc + rng.normal(0, 0.6, rc.shape)
        far = rng.uniform(40, 216, (60, 2))
        pos = np.concatenate([near, far])
        rows.append(pd.DataFrame({"frame": f, "site": np.arange(len(pos)), "anchor_row": np.rint(pos[:, 0]).astype(int),
                                  "anchor_col": np.rint(pos[:, 1]).astype(int), "row": pos[:, 0], "col": pos[:, 1],
                                  "score": rng.normal(0, 1, len(pos)), "status": 0, "suppressor_2": -1}))
    table = pd.concat(rows, ignore_index=True)
    n = len(table)
    table = table.assign(I=rng.random(n), C=rng.random(n), valid_I=True, valid_C=True, lattice_px=np.nan)
    tiny_kernels().save(s.layout.measure / "kernels.npz")
    measured = pd.DataFrame({k: rng.random(len(refs)) for k in ("I", "C")} | {
        k: rng.random(len(refs)) > 0.5 for k in SC.FLAGS})
    from bragg_spotiflow.round4 import scoring as R4b

    ctx = R4b.build_context(s, "validation", labels=labels)
    for name in ("I", "C"):
        ctx.refs[f"measured_{name}"] = measured[name].to_numpy()
    for name in SC.FLAGS:
        ctx.refs[name] = measured[name].to_numpy()
    percentile = ctx.refs["percentile"].to_numpy()
    ctx.refs["bright_ref"] = ctx.refs["bright"]
    ctx.refs["strong_quarter"], ctx.refs["strong_decile"] = percentile <= 0.25, percentile <= 0.10
    ctx.refs["visible_weak"] = ctx.refs["visible"] & ctx.refs["weak"]
    t = SC.SplitTables(ctx, ctx.frames["alpha_mrad"].to_numpy(np.float64), None)
    path = SC.proposals_path(s, "B0", 0, "validation")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return s, t, table


def test_a_system_is_scored_without_the_adapted_accuracy_and_heads_only_reorder(scored) -> None:
    s, t, table = scored
    record = SC.score_events(s, "B0", 0, t)
    cutoffs = {"10": 0.5, "25": 0.3, "50": 0.0, "100": -0.5}
    out = SC.score_details(s, "B0", 0, t, cutoffs, 0.3, 0.2)
    text = str(record) + str(out)
    assert "munshi" not in text.lower() and "accuracy" not in text.lower()
    s.layout.scores.mkdir(parents=True, exist_ok=True)
    np.save(SC.scores_path(s, "B0.R1", 0, "validation"), table["score"].to_numpy())
    same = SC.score_events(s, "B0.R1", 0, t)
    assert str(same["scopes"]) == str(record["scopes"])             # zero correction, zero change (NaN included)
    np.save(SC.scores_path(s, "B0.R1", 0, "validation"), -table["score"].to_numpy())
    other = SC.score_events(s, "B0.R1", 0, t)
    assert other["scopes"]["all"]["ap"] != record["scopes"]["all"]["ap"]
    a, b = (pd.read_parquet(SC.result_folder(s, n, 0, "validation") / "events.parquet").sort_values(["frame", "site"])
            for n in ("B0", "B0.R1"))
    assert np.array_equal(a[["row", "col"]].to_numpy(), b[["row", "col"]].to_numpy())
    np.save(SC.scores_path(s, "B0.R1", 0, "validation"), table["score"].to_numpy()[:-1])
    with pytest.raises(RuntimeError):
        SC.load_table(s, "B0.R1", 0, "validation")                  # a truncated head output is refused


def test_lattice_frames_are_the_baselines_and_positions_conserve_counts(scored) -> None:
    s, t, table = scored
    path = SC.proposals_path(s, "B0", 0, "validation")
    table.assign(lattice_px=np.where(table["frame"] == 1, 0.4, np.nan)).to_parquet(path, index=False)
    SC.score_events(s, "B0", 0, t)
    ev = pd.read_parquet(SC.result_folder(s, "B0", 0, "validation") / "events.parquet")
    fitted = SC.fitted_frames(s, 0, "validation", 3)
    assert fitted.tolist() == [False, True, False]
    subsets = SC.subset_table(s, t, ev, 0).set_index("subset")
    in_frame = (t.ctx.refs["frame"] == 1).to_numpy()
    assert subsets.loc["lattice fit", ["frames", "sites"]].tolist() == [1, in_frame.sum()]
    assert subsets["sites"].sum() == len(t.ctx.refs) and subsets["frames"].sum() == 3
    # At 20 FP per frame the fitted frame alone has its own ranking: count it directly.
    one = np.ones((1, t.ctx.n_families), np.int64)
    own = ev[(ev["frame"] == 1) & (ev["status"] != SC.SC.IGNORED)].sort_values("logit", ascending=False)
    is_fp = (own["status"] == SC.SC.FP).to_numpy()
    before = np.searchsorted(np.cumsum(is_fp), 21)                  # the prefix just before the 21st FP
    expected = (~is_fp[:before]).sum() / in_frame.sum()
    assert SC.curves_of(s, t, ev, fitted).at_budget(one, 20.0)["all"][0] == pytest.approx(expected)

    out = SC.position_table(s, t, ev, 0.0)
    above = ev["logit"] >= 0.0
    for _, part in out.groupby("axis"):
        assert part["sites"].sum() == len(t.ctx.refs) and part["weak_sites"].sum() == t.ctx.refs["weak"].sum()
        assert part["candidates"].sum() == len(ev)
        assert part["fp"].sum() == (above & (ev["status"] == SC.SC.FP)).sum()
        assert part["sites_found"].sum() == part["tp"].sum() == (above & (ev["status"] == SC.SC.TP)).sum()
    distance = [min(np.hypot(*(c - r)) for c in ev.loc[ev["frame"] == f, ["row", "col"]].to_numpy())
                for f, r in zip(t.ctx.refs["frame"], t.ctx.refs[["row", "col"]].to_numpy(), strict=True)]
    assert out.loc[out["axis"] == "edge", "sites_near"].sum() == (np.array(distance) <= 2.0).sum()


def test_paired_changes_conserve_detections_and_sites(scored) -> None:
    s, t, table = scored
    SC.score_events(s, "B0", 0, t)
    ev = pd.read_parquet(SC.result_folder(s, "B0", 0, "validation") / "events.parquet")
    moved = ev.copy()
    moved["logit"] = -moved["logit"]
    moved = moved.sort_values(["frame", "logit"], ascending=[True, False]).reset_index(drop=True)
    moved["rank"] = moved.groupby("frame").cumcount()
    for same in (True, False):
        out = transitions(t, moved, ev, 0.0, 0.0, same)
        sides = out.groupby("side")["detections"].sum()
        assert sides["second"] == (ev["logit"] >= 0).sum() and sides["first"] == (moved["logit"] >= 0).sum()
        linked = out[out["link"] != "none"].groupby("side")["detections"].sum()
        assert linked.get("first", 0) == linked.get("second", 0)
    n = len(t.ctx.refs)
    a, b = np.where(np.arange(n) % 2, 0.5, np.inf), np.where(np.arange(n) % 3, 0.7, np.inf)
    table = common_sites(t, a, b)
    assert (table[["both", "first_only", "second_only", "neither"]].sum(axis=1) == table["sites"]).all()
    whole = table[table["subset"] == "all"]
    assert whole["sites"].sum() == n and whole["both"].sum() == (np.isfinite(a) & np.isfinite(b)).sum()


# ---------------------------------------------------------------------------------------------------------------------
# Production configuration and package
# ---------------------------------------------------------------------------------------------------------------------


def test_the_production_configuration_is_the_brief(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAGG_ROUND5_CONFIG", raising=False)
    s = load_settings()
    assert s.r5["experiment_id"] == "sf-bragg-round5" and s.r5["schedule"]["epochs"] == 4
    assert s.r5["schedule"]["branch_epoch"] == 2 and s.r5["seeds"] == [0, 1]
    assert s.r5["evaluation"]["bootstrap"]["draws"] == 2000 and s.r5["evaluation"]["budget"] == 50
    from bragg_spotiflow.round5.accounting import detector_epochs, forecast, prior_timing

    assert detector_epochs(s) == {"mandatory": 16, "width": 4, "gate": 8, "combination": 4}
    plan = forecast(s, prior_timing())
    order = [plan[f"{k}_gpu_hours"] for k in ("mandatory", "expected", "with_penalty", "worst")]
    assert order == sorted(order) and plan["with_penalty_gpu_hours"] <= plan["ceiling_gpu_hours"] == 5
    # One GPU without gaps costs least; packing several shortens the wait at a higher charge.
    charge = [row["allocated_gpu_hours"] for row in plan["layouts"]]
    assert charge == sorted(charge)


def test_archive_check_finds_a_changed_file(tmp_path: Path) -> None:
    from bragg_spotiflow.round4.export import seal
    from bragg_spotiflow.round5.export import check_archive

    folder = tmp_path / "package"
    (folder / "tables").mkdir(parents=True)
    (folder / "tables" / "a.csv").write_text("x\n1\n")
    archive = seal(folder)
    assert check_archive(folder) == [] and archive.is_file()
    digest = sha256_file(folder / "tables" / "a.csv")
    (folder / "tables" / "a.csv").write_text("x\n2\n")
    assert sha256_file(folder / "tables" / "a.csv") != digest and check_archive(folder)
    (folder / "extra.txt").write_text("y")
    assert any("differ" in p for p in check_archive(folder))
