"""Groups, pairs, reuse, the lock, the decision, the bootstrap and the independent recount of Round 6."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from round3_helpers import write_split
from round6_helpers import tiny_data, tiny_round6

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.metrics import bootstrap_multiplicity
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round5.evaluate import effect
from bragg_spotiflow.round5.scoring import SplitTables, curves_of
from bragg_spotiflow.round5.settings import Round5Layout
from bragg_spotiflow.round6 import evaluate as EV
from bragg_spotiflow.round6 import recount as RC
from bragg_spotiflow.round6 import reuse as RU
from bragg_spotiflow.round6 import scoring as SC
from bragg_spotiflow.round6.lock import freeze_protocol, verify_lock, write_lock
from bragg_spotiflow.round6.settings import Settings, archive_settings, require_open
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.train import configure_determinism, epoch_order


@pytest.fixture
def s(tmp_path: Path) -> Settings:
    return tiny_round6(tmp_path)


def tables(s: Settings, n: int = 9, seed: int = 0) -> SplitTables:
    """The tables of a synthetic split with many close pairs; the measured classes are random."""
    labels, _ = write_split(s, "validation", n=n, seed=seed, peaks=60)
    e, rng = s.r5["evaluation"], np.random.default_rng(seed)
    refs = labels.references.reset_index(drop=True).astype({"row": np.float64, "col": np.float64})
    second = np.flatnonzero((refs.groupby("frame").cumcount() % 2 == 1).to_numpy())
    angle, distance = rng.uniform(0, 2 * np.pi, len(second)), rng.uniform(1.8, 5.2, len(second))
    refs.loc[second, "row"] = refs["row"].to_numpy()[second - 1] + distance * np.cos(angle)
    refs.loc[second, "col"] = refs["col"].to_numpy()[second - 1] + distance * np.sin(angle)
    ctx = SC4.build_context(s, "validation", labels=replace(labels, references=refs))
    counts = np.bincount(ctx.refs["frame"], minlength=n)
    thickness = SC4.thickness_band(ctx.frames["thickness_A"].to_numpy(), e["thickness_bands_A"])
    ctx.frames = ctx.frames.assign(accepted_sites=counts, density=SC.density_level(counts, [0, 40, 50]),
                                   thickness_band=thickness)
    for name in ("visible", "bright_ref", "strong_quarter", "strong_decile", "visible_weak"):
        ctx.refs[name] = rng.random(len(ctx.refs)) < 0.5
    return SplitTables(ctx, ctx.frames["alpha_mrad"].to_numpy(np.float64), None)


def ranked_events(t: SplitTables, seed: int, tied: bool = True, false: int = 700) -> pd.DataFrame:
    """Random matched events of a detector that finds four fifths of the sites."""
    rng, refs, n = np.random.default_rng(seed), t.ctx.refs, len(t.ctx.frames)
    found = rng.permutation(len(refs))[: 4 * len(refs) // 5]
    ev = pd.concat([pd.DataFrame({"frame": refs["frame"].to_numpy()[found], "status": 1, "ref": found,
                                  "dist": rng.uniform(0, 2, len(found)), "logit": rng.normal(1, 1, len(found))}),
                    pd.DataFrame({"frame": rng.integers(0, n, false), "status": 0, "ref": -1, "dist": np.nan,
                                  "logit": rng.normal(0, 1, false)}),
                    pd.DataFrame({"frame": rng.integers(0, n, 40), "status": 2, "ref": -1, "dist": np.nan,
                                  "logit": 9.0})], ignore_index=True)      # claims of unresolved sites rank first
    if tied:
        ev["logit"] = ev["logit"].round(1)
    for name in ("bright", "brightest", "bright_C", "valid_I"):
        ev[name] = rng.random(len(ev)) < 0.5
    return ev


# ------------------------------------------------------------------------------------------------- groups and pairs


@pytest.mark.parametrize("tied", [True, False])
def test_every_group_counts_what_a_direct_loop_counts(s: Settings, tied: bool) -> None:
    t = tables(s)
    ev = ranked_events(t, 1, tied)
    c = SC.grid_curves(s, t, ev)
    refs, near = t.ctx.refs, SC.neighbor_pairs(t.ctx.refs, len(t.ctx.frames))
    one = np.ones((1, t.ctx.n_families))
    for cut in (2.0, 0.5, -1.0):
        on = ev[(ev["logit"] >= cut) & (ev["status"] == 1)]
        distance = np.full(len(refs), np.inf)
        distance[on["ref"]] = on["dist"]
        at = c.at_threshold(one, cut)
        for name, mask in SC.site_groups(s, t).items():
            if mask.sum():
                assert at[name][0] == pytest.approx(np.isfinite(distance)[mask].mean()), name
        for pairs, prefix, primary in ((t.ctx.pairs, "primary", True), (near, "nearest", False)):
            limit = np.minimum(2.0, pairs["separation_px"] / 2)
            both = ((distance[pairs["a"]] <= limit) & (distance[pairs["b"]] <= limit)).to_numpy()
            for name, mask in SC.pair_groups(s, t, pairs, prefix, primary).items():
                if mask.sum():
                    assert at[name][0] == pytest.approx(both[mask].mean()), name
        false = ev[(ev["logit"] >= cut) & (ev["status"] == 0)]
        assert at["fp"][0] == pytest.approx(len(false) / len(t.ctx.frames))
        assert at["unsupported_fp"][0] == pytest.approx((~false["valid_I"]).sum() / len(t.ctx.frames))


def test_divisions_are_complete_and_disjoint(s: Settings) -> None:
    t = tables(s)
    groups, refs = SC.site_groups(s, t), t.ctx.refs
    for division in ("angle", "thickness", "density", "strength", "neighbor"):
        assert np.array_equal(sum(m.astype(int) for k, m in groups.items() if k.startswith(f"{division}=")),
                              np.ones(len(refs)))
    assert np.array_equal(groups["strength=Q4"], refs["weak"].to_numpy(bool))
    d = t.ctx.pairs["separation_px"].to_numpy()
    primary = SC.pair_groups(s, t, t.ctx.pairs, "primary", True)
    for division in ("angle", "thickness", "density", "weak_members"):
        total = sum(m.astype(int) for k, m in primary.items() if k.startswith(f"primary_{division}="))
        assert np.array_equal(total, ((d >= 2.5) & (d < 4.0)).astype(int))


def test_neighbors_against_all_distances(s: Settings) -> None:
    t = tables(s, n=3)
    refs = t.ctx.refs
    expected = set()
    for _, one in refs.groupby("frame"):
        xy = one[["row", "col"]].to_numpy(float)
        d = np.hypot(*(xy[:, None] - xy).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        expected |= {tuple(sorted((one.index[i], one.index[j]))) for i, j in enumerate(d.argmin(axis=1))}
    found = SC.neighbor_pairs(refs, 3)
    assert set(zip(found["a"], found["b"], strict=True)) == expected and len(found) == len(expected)


def test_the_disk_diameter_follows_the_angle() -> None:
    d = SC.disk_diameter_px(np.array([1, 2, 4, 1]))
    assert d[1] == pytest.approx(2 * d[0]) and d[2] == pytest.approx(4 * d[0]) and d[0] == d[3]
    assert 4.9 < d[0] < 5.3


@pytest.mark.parametrize("separation,primary", [(2.4999, 0), (2.5, 1), (3.9999, 1), (4.0, 0)])
def test_the_primary_interval_is_half_open(separation: float, primary: int) -> None:
    refs = pd.DataFrame({"frame": [0, 0, 1], "row": [10.0, 10.0, 10.0], "col": [10.0, 10.0 + separation, 10.0]})
    a, b, d = RC.close_pairs(refs, 2.5, 4.0)
    assert len(d) == primary and (not primary or (a[0], b[0]) == (0, 1))


def test_a_pair_is_assigned_to_the_first_stage_that_loses_it(s: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    # Five equal pairs 3 px apart; each one loses a member at another step.
    n = 5
    refs = pd.DataFrame({"frame": np.repeat(np.arange(n), 2), "row": 50.0, "col": np.tile([50.0, 53.0], n)})
    pairs = pd.DataFrame({"frame": np.arange(n), "a": 2 * np.arange(n), "b": 2 * np.arange(n) + 1,
                          "separation_px": 3.0, "bin": 3})
    rows = []
    for f in range(n):
        for k, col in enumerate((50, 53)):
            if f == 1 and k:
                continue                                                 # no second raw maximum
            rows.append({"frame": f, "site": k, "anchor_row": 50, "anchor_col": col, "row": 50.0,
                         "col": 51.0 if (f == 3 and k) else float(col),   # refined away, still a raw maximum
                         "score": 1.0 - k, "suppressor_2": 0 if (f == 2 and k) else -1})
    table = pd.DataFrame(rows)
    found = table[(table["suppressor_2"] < 0) & ~((table["frame"] == 3) & (table["site"] == 1))]
    ev = pd.DataFrame({"frame": found["frame"], "status": 1, "ref": 2 * found["frame"] + found["site"], "dist": 0.0,
                       "logit": np.where((found["frame"] == 4) & (found["site"] == 1), -5.0, found["score"])})
    t = SimpleNamespace(ctx=SimpleNamespace(pairs=pairs, refs=refs, frames=pd.DataFrame(index=range(n))))
    out = SC.pair_stages(s, t, table, ev.reset_index(drop=True), 0.0)
    assert list(out["stage"]) == ["recovered", "no_raw_maximum", "suppressed", "refined_away", "ranked_too_low"]


# -------------------------------------------------------------------------------------------- the independent recount


@pytest.mark.parametrize("seed,tied", [(0, True), (1, False), (2, True)])
def test_the_recount_equals_the_scorer_for_points_and_draws(s: Settings, seed: int, tied: bool,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    e = s.r5["evaluation"]
    e["bootstrap"] = {"draws": 40, "seed": 0}
    t = tables(s, seed=seed)
    ev = ranked_events(t, seed + 10, tied)
    folder = s.layout.evaluation / "validation" / "MS16-s0"
    folder.mkdir(parents=True)
    ev.sample(frac=1.0, random_state=seed).to_parquet(folder / "events.parquet")
    target, cutoff = 0.4, 0.7
    theirs = SC.draws(s, t, ev, curves_of(s, t, ev), target, cutoff)
    monkeypatch.setattr(RC, "load_settings", lambda path: s)
    monkeypatch.setattr(RC, "load_labels", lambda settings, split: SimpleNamespace(
        references=t.ctx.labels.references, frames=t.ctx.labels.frames))
    mine = RC.evaluate(("config", "MS16", 0, "validation", target, cutoff))
    for k, name in RC.KEYS.items():
        assert len(mine[k]) == RC.DRAWS + 1
        np.testing.assert_allclose(mine[k], theirs[name][:RC.DRAWS + 1], atol=1e-10, err_msg=k)
    assert np.isfinite(mine["pair"]).all() and mine["pairs"][0] > 5
    # Claims of unresolved sites change nothing, although they rank first.
    ev[ev["status"] != 2].to_parquet(folder / "events.parquet")
    again = RC.evaluate(("config", "MS16", 0, "validation", target, cutoff))
    assert all(np.array_equal(mine[k], again[k], equal_nan=True) for k in mine)


def test_reading_a_curve_at_a_budget_or_a_recall() -> None:
    x, y = np.array([0.0, 1.0, 1.0, 3.0]), np.array([0.0, 0.2, 0.5, 0.6])
    assert RC.read_at(x, 1.0, y, last=True) == 0.5 and RC.read_at(x, 1.0, y, last=False) == 0.2
    assert RC.read_at(x, 2.0, y, last=True) == pytest.approx(0.55)
    assert math.isnan(RC.read_at(x, 3.1, y, last=True))                       # too few false positives: undefined


# ------------------------------------------------------------------------------------------ bootstrap and the decision


def test_draws_are_whole_families_and_shared_by_both_systems(s: Settings) -> None:
    b = s.r5["evaluation"]["bootstrap"]
    assert (b["draws"], b["seed"]) == (2000, 0)
    m = bootstrap_multiplicity(7, 50, 0)
    assert np.array_equal(m.sum(axis=1), np.full(50, 7)) and np.array_equal(m, bootstrap_multiplicity(7, 50, 0))
    # Two systems whose difference is constant have no uncertainty: the same families enter both.
    base = np.random.default_rng(0).random(51)
    out = effect([base + 0.03, base + 0.05], [base, base])
    assert out["delta"] == pytest.approx(0.04) and out["low"] == pytest.approx(0.04) == out["high"]


def one(delta: float, low: float, high: float, seeds: list[float] | None = None, valid: int = 2000) -> dict[str, Any]:
    return {"delta": delta, "low": low, "high": high, "seeds": seeds or [delta] * 3, "valid": valid, "draws": 2000}


SAFE = one(0.0, -0.005, 0.005)


@pytest.mark.parametrize("primary,ap,weak,full,verdict", [
    (one(0.02, 0.001, 0.04), SAFE, SAFE, True, "adoption supported"),
    (one(0.03, 0.01, 0.05), SAFE, SAFE, False, "favorable, exploratory"),
    (one(0.03, 0.01, 0.05), one(0, -0.0101, 0.01), SAFE, True, "failed safeguards"),
    (one(0.03, 0.01, 0.05), SAFE, one(0, -0.02, 0.01), False, "failed safeguards"),
    (one(0.03, 0.01, 0.05), one(0, -0.01, 0.01), SAFE, True, "adoption supported"),
    (one(0.005, -0.01, 0.0199), SAFE, SAFE, True, "gain excluded"),
    (one(0.03, 0.01, 0.05, [0.05, 0.05, -0.01]), SAFE, SAFE, True, "mixed seeds"),
    (one(0.03, 0.01, 0.05, [0.05, 0.04, 0.0]), SAFE, SAFE, True, "inconclusive"),
    (one(0.0199, 0.01, 0.03), SAFE, SAFE, True, "inconclusive"),
    (one(0.03, 0.0, 0.05), SAFE, SAFE, True, "inconclusive"),
    (one(0.03, 0.01, 0.05, valid=1979), SAFE, SAFE, True, "unsupported"),
    (one(0.03, 0.01, 0.05, valid=1980), SAFE, SAFE, True, "adoption supported"),
    (one(math.nan, math.nan, math.nan), SAFE, SAFE, True, "unsupported"),
    (one(0.03, 0.01, 0.05), SAFE, one(math.nan, math.nan, math.nan), True, "unsupported")])
def test_verdicts(s: Settings, primary: dict[str, Any], ap: dict[str, Any], weak: dict[str, Any], full: bool,
                  verdict: str) -> None:
    out = EV.decide(s.r6["rules"], primary, ap, weak, SAFE, full, 0.99)
    assert out["verdict"] == verdict and out["adopt"] == (verdict == "adoption supported")
    assert recounted(s, primary, ap, weak, full) == verdict


def recounted(s: Settings, primary: dict[str, Any], ap: dict[str, Any], weak: dict[str, Any], full: bool) -> str:
    effects = {k: {"mean": e["delta"], "low": e["low"], "high": e["high"], "seeds": e["seeds"],
                   "share": e["valid"] / e["draws"]} for k, e in (("pair", primary), ("ap", ap), ("weak", weak))}
    return RC.verdict(s.r6["rules"], effects, full, 0.99)


def test_both_decision_rules_agree_everywhere(s: Settings) -> None:
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(3000):
        effects = []
        for scale in (0.03, 0.01, 0.01):
            seeds = list(rng.normal(scale / 2, scale, 3).round(3))
            mean, width = float(np.mean(seeds)), rng.uniform(0, 0.03)
            effects.append(one(mean, mean - width, mean + width, seeds, int(rng.integers(1970, 2001))))
        full = bool(rng.random() < 0.5)
        verdict = EV.decide(s.r6["rules"], *effects, SAFE, full, 0.99)["verdict"]
        assert verdict == recounted(s, *effects, full)
        seen.add(verdict)
    assert len(seen) == 7


@pytest.mark.parametrize("drop,raised", [(-0.0101, True), (-0.01, False), (0.02, False)])
def test_the_4_mrad_alert(s: Settings, drop: float, raised: bool) -> None:
    out = EV.decide(s.r6["rules"], one(0.03, 0.01, 0.05), SAFE, SAFE, one(drop, -1, 1), True, 0.99)
    assert out["alert_4mrad_weak_recall"]["raised"] is raised and out["verdict"] == "adoption supported"


# ------------------------------------------------------------------------------------------------ the lock and the test


@pytest.fixture
def locked(s: Settings) -> Settings:
    freeze_protocol(s, {"labels": "x"}, {})
    checkpoint = s.layout.fits / "MS4-s0.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text("weights")
    write_lock(s, {"fits": [["MS4", 0]], "files": {"MS4-s0": checkpoint}, "cutoffs": {"MS4-s0": {"50": 0.1}}})
    return s


def test_the_test_split_is_sealed_before_the_lock(s: Settings) -> None:
    with pytest.raises(PermissionError, match="no Round 6 lock"):
        verify_lock(s)
    for split in ("test", "withheld", "new_materials"):
        with pytest.raises(PermissionError):
            require_open(s, split)
    with pytest.raises(PermissionError):
        SC.context(s, "test")
    with pytest.raises(PermissionError):
        EV.open_test_labels(s, 1)


def test_withheld_families_stay_closed_after_the_lock(locked: Settings) -> None:
    require_open(locked, "test")
    with pytest.raises(PermissionError, match="stay closed"):
        require_open(locked, "withheld")


@pytest.mark.parametrize("change", ["checkpoint", "content", "science", "code"])
def test_an_invalid_lock_is_rejected(locked: Settings, change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert verify_lock(locked)["content"]["cutoffs"] == {"MS4-s0": {"50": 0.1}}
    if change == "checkpoint":
        (locked.layout.fits / "MS4-s0.pt").write_text("other")
    elif change == "content":
        record = read_json(locked.layout.lock_path)
        record["content"]["cutoffs"]["MS4-s0"]["50"] = 0.2
        write_json(locked.layout.lock_path, record)
    elif change == "science":
        locked.r6["rules"]["pair_gain"] = 0.01
    else:
        monkeypatch.setattr("bragg_spotiflow.round6.lock.code_digest", lambda step: "changed")
    with pytest.raises(PermissionError, match="does not verify"):
        verify_lock(locked)


def test_a_lock_is_written_once(locked: Settings) -> None:
    content = {"fits": [["MS4", 0]], "files": {"MS4-s0": locked.layout.fits / "MS4-s0.pt"}}
    assert write_lock(locked, content | {"cutoffs": {"MS4-s0": {"50": 0.1}}})
    with pytest.raises(RuntimeError, match="another content"):
        write_lock(locked, content | {"cutoffs": {"MS4-s0": {"50": 0.3}}})


def test_a_changed_protocol_needs_a_new_run_once_fits_exist(s: Settings) -> None:
    freeze_protocol(s, {"labels": "x"}, {})
    freeze_protocol(s, {"labels": "y"}, {})                                  # nothing trained yet
    write_json(s.layout.fits / "MS4-s0" / "fit.json", {})
    with pytest.raises(RuntimeError, match="new experiment_id"):
        freeze_protocol(s, {"labels": "z"}, {})


# ------------------------------------------------------------------------------------------------ reuse of a baseline


@pytest.fixture
def archive(s: Settings, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """A complete archived fit made of small files, and its data."""
    data = tiny_data(s)
    layout = s.layout
    old = replace(archive_settings(s), v2=s.v2, r4=s.r4, layout=Round5Layout(
        layout.round5, layout.project, layout.source, layout.round3, layout.round4))
    monkeypatch.setattr(RU, "signature5", lambda *a: "signature")
    monkeypatch.setattr(RU.R5, "receipt", lambda *a, **k: {})
    arm, epochs, n = GridArm(s, "MS4", 0, 1, "cpu"), int(s.r6["full_epochs"]), len(data.train)
    updates = epochs * (n // 2)
    files = RU.archive_files(old, "B0", 0, epochs)
    for p in files.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": arm.model.state_dict()}, files["checkpoint"])
    write_json(files["sidecar"], {"sha256": sha256_file(files["checkpoint"]), "signature": "signature",
                                  "update": updates})
    write_json(files["fit"], {"data": data.signature, "train_frames": n, "horizon": updates,
                              "parameters": sum(p.numel() for p in arm.model.parameters())})
    write_json(files["done"], {"signature": "signature", "status": "complete", "epochs_completed": epochs,
                               "update": updates, "numerics": configure_determinism(s.v2), "init": arm.init,
                               "orders": {str(e): json_sha256(epoch_order(s.v2, 0, e, n).tolist())
                                          for e in range(epochs)}})
    pd.DataFrame({"update": [0, updates]}).to_csv(files["history"], index=False)
    pd.DataFrame({"frame": [0]}).to_parquet(files["proposals"])
    return old, data


def live(monkeypatch: pytest.MonkeyPatch, step: float = 0.0, **prediction: float) -> list[str]:
    """Stand-ins for the live checks; returns the list of their calls."""
    calls: list[str] = []
    result = {"common_anchors": 1.0, "largest_logit_difference": 0.0, "moved_share": 0.0}
    monkeypatch.setattr(RU, "step_parity", lambda *a: calls.append("step") or {"loss": step})
    monkeypatch.setattr(RU, "prediction_parity", lambda *a: calls.append("prediction") or result | prediction)
    return calls


def check(s: Settings, archive: tuple[Any, Any], earlier: Any = None, device: str = "cpu") -> dict[str, Any]:
    old, data = archive
    return RU.check_seed(s, old, 0, data, None, device, None, np.arange(2), earlier)


def test_an_intact_archive_is_accepted_and_checked_live(s: Settings, archive: tuple[Any, Any],
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    calls = live(monkeypatch)
    record = check(s, archive)
    assert record["accepted"], record["failed"]
    assert calls == ["step", "step", "prediction"]


@pytest.mark.parametrize("file,change,failed", [
    ("sidecar", {"sha256": "other"}, "checkpoint hash"), ("sidecar", {"update": 1}, "final update of the checkpoint"),
    ("done", {"signature": "other"}, "fit signature"), ("done", {"status": "paused"}, "complete"),
    ("done", {"orders": {}}, "example orders"), ("done", {"init": {}}, "initialization"),
    ("done", {"numerics": {}}, "numerics"), ("fit", {"data": {}}, "data digests"),
    ("fit", {"train_frames": 1}, "training rows"), ("fit", {"horizon": 1}, "horizon"),
    ("fit", {"parameters": 1}, "parameters"), ("history", None, "files present")])
def test_any_failed_record_rejects_the_archive_before_live_checks(
        s: Settings, archive: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, file: str,
        change: dict[str, Any] | None, failed: str) -> None:
    calls = live(monkeypatch)
    path = RU.archive_files(archive[0], "B0", 0, int(s.r6["full_epochs"]))[file]
    if change is None:
        path.unlink()
    else:
        write_json(path, read_json(path) | change)
    record = check(s, archive)
    assert not record["accepted"] and failed in record["failed"] and not calls
    with pytest.raises(RuntimeError, match="did not pass"):
        RU.adopt(s, archive[0], 0, record)
    assert not (s.layout.fits / "MS4-s0").exists()


ROUNDING = {"common_anchors": 0.997, "largest_logit_difference": 0.022, "moved_share": 0.0004}      # B0-s0 on the CPU


@pytest.mark.parametrize("result", [{"step": 1e-3}, *({k: v} for k, v in ROUNDING.items() if k != "moved_share"),
                                    {"moved_share": 0.0015}])
def test_a_failed_live_check_on_the_gpu_rejects_an_accepted_archive(
        s: Settings, archive: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, result: dict[str, float]) -> None:
    live(monkeypatch, **ROUNDING)
    earlier = check(s, archive)
    assert earlier["accepted"], "CPU rounding must not reject an archive"
    live(monkeypatch)
    assert check(s, archive, earlier, "cuda:0")["accepted"]
    live(monkeypatch, **result)
    assert not check(s, archive, earlier, "cuda:0")["accepted"]


@pytest.mark.parametrize("result", [{"common_anchors": 0.98}, {"largest_logit_difference": 0.1}, {"moved_share": 0.01}])
def test_differences_beyond_rounding_reject_on_the_cpu(s: Settings, archive: tuple[Any, Any],
                                                       monkeypatch: pytest.MonkeyPatch, result: dict[str, float]
                                                       ) -> None:
    live(monkeypatch, **ROUNDING | result)
    assert not check(s, archive)["accepted"]


def test_a_receipt_that_round5_code_no_longer_supports_rejects(s: Settings, archive: tuple[Any, Any],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    live(monkeypatch)
    monkeypatch.setattr(RU.R5, "receipt", lambda *a, **k: None)
    assert len(check(s, archive)["failed"]) == 2


def test_proposal_tables_are_compared_by_anchor() -> None:
    a = pd.DataFrame({"frame": [0, 0, 1], "anchor_row": [1, 5, 9], "anchor_col": [1, 5, 9], "row": [1.0, 5.0, 9.0],
                      "col": [1.0, 5.0, 9.0], "score": [0.3, 0.2, 0.1], "suppressor_2": [-1, 0, -1]})
    same = RU.compare_proposals(a, a.copy(), 2, 0.05)
    assert same["common_anchors"] == 1.0 and same["largest_logit_difference"] == 0.0
    b = a.assign(anchor_row=[1, 5, 8], score=[0.3, 0.25, 0.1], suppressor_2=[-1, -1, -1], col=[1.0, 5.3, 9.0])
    out = RU.compare_proposals(a, b, 2, 0.05)
    assert out["common_anchors"] == pytest.approx(4 / 6) and out["changed_suppression"] == 1
    assert out["largest_logit_difference"] == pytest.approx(0.05)
    assert out["largest_position_difference_px"] == pytest.approx(0.3) and out["moved_share"] == 0.5


def test_common_site_draws_match_direct_resampling() -> None:
    rng = np.random.default_rng(0)
    family = np.sort(rng.integers(0, 4, 50))
    d = {(n, w): rng.uniform(0, 2, 50) for n, w in itertools.product(("MS16", "MS4"), ("before", "after"))}
    sums = {"n": np.bincount(family, minlength=4).astype(float)}
    for (n, w), v in d.items():
        for key, x in (("sum", v), ("square", v**2), ("within_1px", (v <= 1).astype(float))):
            sums[f"{n}_{w}_{key}"] = np.bincount(family, weights=x, minlength=4)
    m = np.vstack([np.ones((1, 4)), [[2, 0, 1, 1]]])
    out = EV.common_draws(sums, m, [1])
    again = np.concatenate([d["MS16", "after"][family == f] for f in (0, 0, 2, 3)])
    assert out["mean_px_after"][0] == pytest.approx([d["MS16", "after"].mean(), again.mean()])
    assert out["rmse_px_after"][0][1] == pytest.approx(np.sqrt((again**2).mean()))
    assert out["within_1px_after"][0][1] == pytest.approx((again <= 1).mean())
