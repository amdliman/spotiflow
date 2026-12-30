"""A8 triplet grouping, access guard, exact text round trips, check records and the batch scripts (no data needed)."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from a8_helpers import RULE, spots

from bragg_spotiflow.a8 import cohort as CO
from bragg_spotiflow.a8 import export as EX
from bragg_spotiflow.a8 import settings as ST
from bragg_spotiflow.a8 import verify as VE
from bragg_spotiflow.a8.checks import Checks, all_checks
from bragg_spotiflow.a8.reference import locate_block
from bragg_spotiflow.a8.rule import label_mean, smooth
from bragg_spotiflow.config import PROJECT_ROOT


def frames(**change: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two depths of one specimen at three angles, and the catalog of its simulations."""
    rows = [{"uuid": "u", "depth_index": t, "alpha_mrad": a, "frame_id": f"u/s{a}/t{t:02d}", "sim_id": f"s{a}",
             "thickness_A": 20 * (t + 1), "split": "train", "family_id": "f", "rel_path": f"u/s{a}.h5",
             "pots_digest": f"{a}{t}"} for t in (0, 1) for a in (4, 1, 2)]
    table = pd.DataFrame(rows)
    for column, value in change.items():
        table[column] = table[column].astype(object)
        table.loc[0, column] = value                                # the 4 mrad map of depth 0
    return table, pd.DataFrame({"sim_id": ["s1", "s2", "s4"], "recipe_ok": True})


def test_grouping_keeps_the_angle_of_every_map() -> None:
    triplets, rejected = CO.group_triplets(*frames())
    assert len(triplets) == 2 and not len(rejected)
    first = triplets.set_index("depth_index").loc[0]
    assert [first[f"frame_id_{a}"] for a in (1, 2, 4)] == ["u/s1/t00", "u/s2/t00", "u/s4/t00"]
    assert first["pots_digest_4"] == "40" and first["thickness_A"] == 20


@pytest.mark.parametrize(("change", "reason"), [
    ({"alpha_mrad": 2}, "angles"), ({"split": "validation"}, "split"), ({"family_id": "g"}, "family"),
    ({"thickness_A": 25}, "thickness"), ({"sim_id": "s1"}, "twice"), ({"sim_id": "unknown"}, "recipe")])
def test_inconsistent_groups_are_rejected_not_repaired(change: dict[str, Any], reason: str) -> None:
    triplets, rejected = CO.group_triplets(*frames(**change))
    assert triplets["depth_index"].tolist() == [1]
    assert rejected["depth_index"].tolist() == [0] and reason in rejected["reason"].iloc[0]


def test_missing_and_repeated_maps_are_rejected() -> None:
    table, catalog = frames()
    for broken in (table.iloc[1:], pd.concat([table, table.iloc[:1]])):
        triplets, rejected = CO.group_triplets(broken, catalog)
        assert triplets["depth_index"].tolist() == [1] and rejected["depth_index"].tolist() == [0]
    catalog.loc[1, "recipe_ok"] = False
    assert not len(CO.group_triplets(table, catalog)[0])


def test_access_guard(tmp_path: Path) -> None:
    s = dataclasses.replace(ST.load_settings(), root=tmp_path)
    reviewed = sorted(ST.reviewed_planes(s))
    assert len(reviewed) == 6
    uuid, depth = reviewed[0]
    ST.check_access(s, "train", "any", range(25))
    ST.check_access(s, "validation", "any", range(25))
    with pytest.raises(PermissionError, match="locked"):
        ST.check_access(s, "test", uuid, [depth])
    ST.write_lock(s, {"content_sha256": "x"})
    ST.check_access(s, "test", uuid, [depth])
    for bad in ([depth, depth + 1], [24]):
        with pytest.raises(PermissionError, match="only the six"):
            ST.check_access(s, "test", uuid, bad)
    with pytest.raises(PermissionError, match="only the six"):
        ST.check_access(s, "test", "another", [depth])
    for split in ("withheld", "unknown"):
        with pytest.raises(PermissionError, match="stay closed"):
            ST.check_access(s, split, uuid, [depth])
    changed = dataclasses.replace(s, a8=s.a8 | {"rule": s.a8["rule"] | {"min_dip": 1.5}})
    with pytest.raises(PermissionError, match="locked"):
        ST.check_access(changed, "test", uuid, [depth])


def test_planes_and_tables_round_trip_exactly(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2**32, (256, 256), dtype=np.uint32).view(np.float32)      # every exponent, subnormals too
    plane = np.where(np.isfinite(bits), bits, np.float32(0))
    EX.write_plane(tmp_path / "plane.csv", plane)
    assert np.array_equal(VE.read_plane(tmp_path / "plane.csv", np.float32), plane)
    assert (tmp_path / "plane.csv").stat().st_size < 1_000_000                       # longest possible float32 text
    mask = rng.random((256, 256)) < 0.5
    EX.write_plane(tmp_path / "mask.csv", mask.astype(np.uint8))
    assert np.array_equal(VE.read_plane(tmp_path / "mask.csv", bool), mask)
    table = pd.DataFrame({"case_id": ["01"] * 4000, "z": rng.normal(size=4000) * 10.0 ** rng.integers(-30, 30, 4000),
                          "dip": np.where(rng.random(4000) < 0.3, np.nan, rng.random(4000))})
    EX.write_table(tmp_path / "table.csv", table)
    back = VE.read_table(tmp_path / "table.csv")
    assert back["case_id"].tolist() == table["case_id"].tolist()
    assert all(np.array_equal(back[c], table[c], equal_nan=True) for c in ("z", "dip"))


def test_close_pair_tables_rebuild_the_dip() -> None:
    mean = spots((60, 60, 5), (60, 64.4, 3), (90, 90, 4), (92, 93.5, 2))
    sites = label_mean(mean, RULE)
    sites.insert(0, "site_id", EX.site_names(sites))
    pairs, profiles = EX.pair_tables(sites, smooth(mean), RULE["prominence_within_px"])
    assert len(pairs) >= 2 and pairs["passes"].any()
    for pair in pairs.itertuples():
        steps = profiles[profiles["site_id"] == pair.site_id]
        assert steps["role"].iloc[0] == "start" and steps["role"].iloc[-1] == "end"
        inner = steps.loc[steps["role"] == "interior", "height"]
        assert pair.dip == ((steps["height"].iloc[0] - inner.min()) / pair.ring_spread if len(inner) else 0)


def test_checks_keep_all_three_states(tmp_path: Path) -> None:
    checks = Checks(tmp_path, "labels")
    for name, ok in (("a", True), ("b", False), ("c", None)):
        checks.add(name, ok, "detail", ["frame"] * 60)
    checks.save()
    saved = all_checks(tmp_path)
    assert [c["status"] for c in saved] == ["pass", "fail", "unavailable"]
    assert saved[0]["affected_count"] == 60 and len(saved[0]["affected"]) == 50


def test_junit_outcomes(tmp_path: Path) -> None:
    assert list(EX.test_results(tmp_path).columns) == ["test", "status", "seconds"]
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "junit.xml").write_text(
        '<testsuites><testsuite><testcase classname="m" name="a" time="0.5"/><testcase classname="m" name="b">'
        '<failure/></testcase><testcase classname="m" name="c"><skipped/></testcase></testsuite></testsuites>')
    assert EX.test_results(tmp_path)["status"].tolist() == ["pass", "fail", "unavailable"]


def test_published_blocks_are_found_by_content() -> None:
    values = np.random.default_rng(2).random((200, 3)).astype(np.float32)
    block = values[60:90].copy()
    block[0, 0] = values[60, 0] = np.inf
    assert locate_block(values, block) == [60]
    block[5, 1] += 1
    assert locate_block(values, block) == []


def test_forbidden_folders_cannot_be_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))    # no child process sees the real runs
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "x").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "scratch" / "x")
    code = ("import sys; from bragg_spotiflow.a8.verify import forbid; forbid([sys.argv[1]])\n"
            "for p in sys.argv[2:]:\n"
            "    try: open(p); print('opened')\n"
            "    except PermissionError: print('refused')\n")
    # In a child process: an audit hook cannot be removed again.
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "scratch"), str(tmp_path / "scratch" / "x"),
                          str(tmp_path / "link"), str(PROJECT_ROOT / "README.md")], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["refused", "refused", "opened"]


def test_configuration_matches_the_brief() -> None:
    s = ST.load_settings()
    rule = s.a8["rule"]
    assert (rule["min_spacing_px"], rule["peak_z"], rule["unresolved_z"], rule["prominence_within_px"],
            rule["min_dip"], rule["ignore_radius_px"]) == (1, 5.0, 3.0, 5.0, 2.0, 2.0)
    assert s.a8["scoring"] == {"match_radius_px": 2.0, "ignore_radius_px": 2.0} and s.a8["association_px"] == 0.75
    assert s.a8["splits"] == ["train", "validation"] and "only_uuids" not in s.a8 and "package" not in s.a8
    assert s.root.name == "sf-bragg-a8-v1" and s.root.parent == s.source.root.parent and s.root != s.source.root
    assert s.package == PROJECT_ROOT / "reports" / "sf-bragg-a8" / "visual_review_data"


def launcher(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run the launcher with a stand-in for Slurm that records its arguments and never submits."""
    return subprocess.run(["bash", str(PROJECT_ROOT / "slurm" / "launch_a8.sh"), *args], capture_output=True, text=True,
                          check=False, env=os.environ | env)


def test_launcher_submits_one_cpu_job(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    for name, body in (("sbatch", 'echo "sbatch $*" >> "$CALLS"; echo 4242'), ("squeue", 'echo "${QUEUED:-}"')):
        (tmp_path / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (tmp_path / name).chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "CALLS": str(calls), "SITE_ENV": str(tmp_path / "none"),
           "BRAGG_SPOTIFLOW_RUNS": str(tmp_path / "runs")}
    dry = launcher("submit", "--dry-run", **env)
    assert dry.returncode == 0 and dry.stdout.startswith("sbatch ") and not calls.exists()
    assert not (tmp_path / "runs").exists()
    for word in ("-C cpu", "a8_cpu.sbatch"):
        assert word in dry.stdout
    assert "gpu" not in dry.stdout.lower()
    done = launcher("submit", **env)
    assert done.returncode == 0, done.stderr
    lines = calls.read_text().splitlines()
    assert len(lines) == 2 and "--test-only" in lines[0] and "--test-only" not in lines[1]
    assert "4242" in done.stdout and "COMPLETE.json" in done.stdout
    assert (tmp_path / "runs" / "sf-bragg-a8-v1" / "logs" / "slurm").is_dir()
    again = launcher("submit", QUEUED="7 sfa8-labels RUNNING", **env)
    assert again.returncode != 0 and "already" in again.stderr and len(calls.read_text().splitlines()) == 2
    assert launcher("nonsense", **env).returncode == 2
