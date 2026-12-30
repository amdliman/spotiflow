"""Prices, the choice of the schedule and the launcher, with stand-ins for the Slurm commands. Nothing is submitted."""

from __future__ import annotations

import ast
import json
import math
import re
import shlex
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_round6_launcher import Slurm, slurm, walltime  # noqa: F401  (slurm is a fixture)

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256, read_json, write_json
from bragg_spotiflow.rotated import frozen as Z
from bragg_spotiflow.rotated import gpu as J
from bragg_spotiflow.rotated import guard as G
from bragg_spotiflow.rotated import launch as L
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.settings import (
    CENTERS,
    CODE,
    FITTED,
    SCHEDULES,
    SHARED,
    Study,
    check_config,
    gpu_limit,
    load_study,
    receipt,
    science_sha256,
    write_receipt,
)
from bragg_spotiflow.rotated.training import load_state
from bragg_spotiflow.round7.launch import Refused
from bragg_spotiflow.roundb import budget as B
from bragg_spotiflow.roundb.launch import call

HERE = {"GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "USER": "tester"}
ENVIRONMENT = HERE | {"GPU_QOS": "shared", "CPU_QOS": "regular"}                       # the unattended chain
COUNTS = {"updates_per_pass": 1002, "compare": 5550, "confirm": 9000}
USED, CAP = 0.64 * 3600, 28800
PHRASE = "confirm-rotated-test-families"


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Study:
    """The production configuration on an empty runs root, with the counts of the catalogs."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("BRAGG_ROTATED_CONFIG", raising=False)
    monkeypatch.setattr(P, "counts", lambda s: COUNTS)
    monkeypatch.setattr(L, "verify_protocol", lambda s: read_json(s.layout.root / "protocol.json"))
    s = load_study()
    return replace(s, package=tmp_path / "package")


def ledger(s: Study, slurm: Slurm, seconds: float = USED) -> None:  # noqa: F811
    """The finished GPU job of Round B on the shared ledger."""
    B.reserve(s.layout.budget, "0badcafe", 3600, 14400)
    B.submitted(s.layout.budget, "0badcafe", "77")
    slurm.set("accounts", slurm.finish("77", "sfbb-gpu-0badcafe", "COMPLETED", int(seconds)) + "|0")


def measured(s: Study, center: float, spotiflow: float = 0.113) -> None:
    """Prices as the GPU job measures them."""
    write_json(s.layout.root / "timing.json", {
        "source": "measured", "update": {SHARED: spotiflow, "spotiflow": spotiflow, **dict.fromkeys(CENTERS, center)},
        "frame": P.prices(s)["frame"], "pass_end": dict.fromkeys((SHARED, *FITTED), 12.0), "setup": 122.0})
    write_receipt(s, "timing", "schedule", [s.layout.root / "timing.json"])


def complete(s: Study, units: list[str]) -> None:
    for name in units:
        write_receipt(s, name, "training")


def choose(s: Study, plan: tuple[int, int]) -> None:
    write_receipt(s, "plan", "schedule", [], {"plan": list(plan)})


def run(s: Study, **more: Any) -> list[str]:
    return L.launch(s, environment=ENVIRONMENT, **more)


# ------------------------------------------------------------------------------------------------ prices and schedules


def test_the_work_of_every_schedule(s: Study) -> None:
    updates = {plan: sum(u.get("updates", 0) for u in P.units(s, plan)) for plan in P.schedules(s)}
    # The order of preference: four shared passes with 20, 19, ..., 4 further ones, then the two fallbacks.
    assert list(updates) == [*((4, b) for b in range(20, 3, -1)), (2, 4), (2, 3)] == list(SCHEDULES)
    assert all(n == 1002 * (a + 4 * b) for (a, b), n in updates.items())        # the shared fit counts once
    assert [updates[4, b] for b in (17, 15, 12)] == [72144, 64128, 52104]
    assert [P.limited(s, x) for x in updates] == [False] * 17 + [True] * 2
    names = [u["unit"] for u in P.units(s, (4, 17))]
    assert names == ["fcunet-maps", "fit-shared-s0", *(f"{x}-{k}-s0" for k in FITTED for x in ("fit", "proposals")),
                     "latency"]
    assert [u["unit"] for u in P.units(s, (0, 0), "confirm")] == ["fcunet-maps", *(f"proposals-{k}-s0" for k in FITTED)]


@pytest.mark.parametrize(("center", "plan", "later"), [
    (0.20, [4, 20], True), (0.33, [4, 17], True), (0.36, [4, 15], True), (0.64, [4, 9], True), (0.85, [4, 7], True),
    (1.20, [4, 5], True), (1.40, [4, 4], True), (1.604, [2, 4], True), (1.90, [2, 3], True), (2.20, [2, 3], False),
    (2.40, None, False)])
def test_the_schedule_follows_from_time_alone(s: Study, center: float, plan: list[int] | None, later: bool) -> None:
    measured(s, center)
    credit = CAP - USED - 300 - 270                                   # setup and timing have passed
    choice = P.choose_schedule(s, credit)
    assert choice["plan"] == plan and choice["covers_confirmation"] == later
    needed = [x["needed"] for x in choice["schedules"]]
    assert needed == sorted(needed, reverse=True) and all(x["sessions"] == 1 for x in choice["schedules"])
    if plan is None:
        assert choice["shortfall_seconds"] > 0
        return
    if not later:
        assert choice["confirmation_shortfall_seconds"] > 0           # disclosed, but Run 1 stays complete
    assert choice["horizons"] == {"shared": 1002 * plan[0], "further": 1002 * plan[1]}
    assert choice["updates"] == sum(u.get("updates", 0) for u in P.units(s, tuple(plan)))
    assert choice["limited_evidence"] == (plan in ([2, 4], [2, 3])) and choice["reason"]


def test_a_shorter_allocation_costs_a_session_but_does_not_choose_the_schedule(s: Study) -> None:
    measured(s, 0.345)
    credit, wall = CAP - USED - 570, 14400 - 270 - 122
    one, more = P.choose_schedule(s, credit), P.choose_schedule(s, credit, wall)
    assert one["plan"] == more["plan"] == [4, 16] and (one["sessions"], more["sessions"]) == (1, 2)
    # The second session pays its setup and its exit reserve from the same credit and is requested in whole minutes.
    at = list(SCHEDULES).index((4, 16))
    rest = one["schedules"][at]["needed"] - wall + 122 + 180
    assert more["schedules"][at]["needed"] == wall + P.whole_minutes(rest) and P.whole_minutes(rest) % 60 == 0
    usable = 14400 - 122 - 180
    assert [P.further_sessions(s, wall + x, wall) for x in (0, 1, usable, usable + 1)] == [0, 1, 1, 2]
    # Exactly at the edge of the credit the setup of the second session decides.
    edge = one["schedules"][at]["needed"] + one["confirmation_seconds"] + 100
    assert P.choose_schedule(s, edge)["plan"] == [4, 16] and P.choose_schedule(s, edge, wall)["plan"] == [4, 15]


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, 8.01, "9"])
def test_no_gpu_limit_above_eight_hours_or_without_a_size(value: Any) -> None:
    with pytest.raises(ValueError):
        gpu_limit(value)
    assert gpu_limit(8.0) == 8.0 and gpu_limit("2.5") == 2.5


def test_finished_units_and_saved_updates_are_not_paid_twice(s: Study) -> None:
    before = P.forecast(s, (2, 3))["work"]
    fits = [u for u in P.units(s, (2, 3)) if "updates" in u]
    complete(s, [fits[0]["unit"]])
    write_json(s.layout.fit_dir(fits[1]["system"], 0) / "resume.json", {"update": fits[1]["updates"] // 2})
    assert P.forecast(s, (2, 3))["work"] == pytest.approx(before - fits[0]["seconds"] - fits[1]["seconds"] / 2)
    complete(s, [u["unit"] for u in P.units(s, (2, 3))])
    done = P.forecast(s, (2, 3))
    assert done["work"] == done["expected"] == done["with_margin"] == 0


@pytest.mark.parametrize(("path", "value", "match"), [
    (("data", "kinds"), ["Z", "F", "U"], "must be Z and F"),
    (("confirmation", "role"), "withheld", "historical test role"),
    (("resources", "gpu_hours_ceiling"), 8.5, "8 GPU-hours|at most 8"),
    (("resources", "cpu_walltime"), "01:30:00", "60 min"),
    (("evaluation", "bootstrap"), {"draws": 500, "seed": 0}, "2,000 resamples"),
    (("training", "seeds"), [0, 1], "one training seed, 0"), (("training", "seeds"), [1], "one training seed, 0"),
    (("training", "seeds"), [], "one training seed, 0"),
    (("training", "schedules"), [[4, 8], [4, 7]], "schedules and their order"),
    (("training", "schedules"), [list(x) for x in reversed(SCHEDULES)], "schedules and their order")])
def test_a_configuration_against_the_brief_is_refused(s: Study, path: tuple[str, str], value: Any, match: str) -> None:
    cfg = s.cfg | {path[0]: s.cfg[path[0]] | {path[1]: value}}
    with pytest.raises(ValueError, match=match):
        check_config(cfg)


def test_nothing_of_an_earlier_version_is_accepted(s: Study) -> None:
    """Receipts, fits and choices of the two-seed study in the folder of this one count as missing."""
    old = replace(s, cfg=s.cfg | {"experiment_id": "sf-bragg-rotated-v2", "training": s.cfg["training"] | {
        "seeds": [0, 1], "schedules": [[4, 8], [4, 7]]}})
    names = ["timing", "plan", "choices", "report", *(u["unit"] for u in P.units(old, (4, 8)))]
    assert "fit-advanced-s1" in names
    for name in names:
        write_receipt(old, name, "training", [], {"plan": [4, 8]})
    assert all(receipt(old, name) for name in names) and not any(receipt(s, name) for name in names)
    assert P.chosen_plan(old) == (4, 8) and P.chosen_plan(s) is None and P.prices(s)["source"] == "assumed"
    # A new name alone is enough: it also changes every random stream.
    renamed = replace(s, cfg=s.cfg | {"experiment_id": "sf-bragg-rotated-v2"})
    write_receipt(renamed, "plan", "schedule", [], {"plan": [4, 8]})
    assert P.chosen_plan(s) is None
    write_json(s.layout.fit_dir("shared", 0) / "done.json", {
        "status": "complete", "science_sha256": science_sha256(renamed), "checkpoint": {"path": "x", "sha256": "x"}})
    with pytest.raises(RuntimeError, match="no complete fit of this configuration"):
        load_state(s, "shared", 0)


# ------------------------------------------------------------------------------------------------------------- Run 1


def test_run_1_is_three_jobs_with_one_gpu_and_asks_for_the_whole_balance(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    assert run(s) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    assert "-C cpu -q regular -N 1 -c 256 -t 01:00:00" in prepare and "rotated_cpu.sbatch prepare --mode" in prepare
    assert "-A test_g -C gpu&hbm40g -q shared --gpus=1 -c 32" in gpu and "--dependency=afterok:1001" in gpu
    assert "--dependency=afterok:1002 --kill-on-invalid-dep=yes" in post and "post --mode compare" in post
    assert all("--no-requeue" in x and "BRAGG_ROTATED_CONFIG=" in x and "array" not in x for x in (prepare, gpu, post))
    assert 0 <= CAP - USED - 300 - walltime(gpu) < 60 and "--gpu-hours 8.000000" in gpu
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    assert balance["charged"] + balance["reserved"] <= CAP


def test_by_default_the_jobs_run_here_one_after_another(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    assert L.launch(s, environment=HERE) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    assert "-C cpu -q interactive -N 1 -c 256 -t 01:00:00" in prepare and "rotated_cpu.sbatch prepare --mode" in prepare
    assert "-A test_g -C gpu&hbm40g -q shared_interactive --gpus=1 -c 32" in gpu and "post --mode compare" in post
    assert walltime(gpu) == 14400                                      # the limit of this QOS, not the whole balance
    assert all(x.startswith("-n1 --immediate=") and "--dependency" not in x and "debug" not in x
               for x in (prepare, gpu, post))


def two_sessions(s: Study, slurm: Slurm, reason: str = "shared-s0 paused at update 9: deadline",  # noqa: F811
                 following: bool = True, code: int = 75) -> None:
    """GPU sessions of 14,000 s; the first one ends with ``code`` and leaves the note of a paused job."""
    (s.layout.accounting).mkdir(parents=True, exist_ok=True)
    write_json(slurm.root / "note.json", {"job": "1002", "reason": reason, "next_session": following})
    slurm.write("srun", f"""
if [[ "$1" == --test-only ]]; then exit 0; fi
echo "$*" >> "{slurm.root}/sent"; id=$(( 1000 + $(wc -l < "{slurm.root}/sent") ))
while [[ "$1" != bash ]]; do case "$1" in -J) name=$2 ;; -o) out=$2 ;; esac; shift; done
out=${{out/\\%x/$name}}; echo ran > "${{out/\\%j/$id}}"
if [[ "$name" == sfbb-gpu-* ]]; then
    echo "$id|$name|FAILED|14000|billing=32,cpu=32,gres/gpu=1,node=1||2026-12-28T01:00:00|Unknown|0" \
        >> "{slurm.root}/accounts"
    if [[ $id == 1002 ]]; then cp "{slurm.root}/note.json" "{s.layout.accounting}/{P.LAST_PAUSE}"; exit {code}; fi
fi""")


def test_after_four_hours_the_same_command_goes_on_in_another_session(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    two_sessions(s, slurm)
    assert L.launch(s, environment=HERE) == ["1001", "1003", "1004"]
    _, first, second, post = slurm.sent()
    # The second reservation is a new one and holds only what the ledger left after the final charge of the first.
    assert walltime(first) == 14400 and 0 <= CAP - USED - 14000 - 300 - walltime(second) < 60 and "post" in post
    names = [re.search(r"-J (sfbb-gpu-\S+)", x)[1] for x in (first, second)]
    assert len(set(names)) == 2 and all(f"{B.TOKEN}={n.removeprefix('sfbb-gpu-')}" in x for n, x in zip(
        names, (first, second), strict=True))
    balance = B.balance(s.layout.budget, CAP, B.Scheduler())
    assert balance["charged"] == pytest.approx(USED + 28000, abs=1) and balance["open"] == []


@pytest.mark.parametrize(("note", "code", "match"), [
    ({"reason": "host memory", "following": False}, 75, "stopped: host memory"), ({}, 76, "exit code 76"),
    ({}, 1, "exit code 1")])
def test_no_session_follows_a_job_that_stopped_for_another_reason(
        s: Study, slurm: Slurm, note: dict[str, Any], code: int, match: str) -> None:  # noqa: F811
    ledger(s, slurm)
    two_sessions(s, slurm, **note, code=code)
    with pytest.raises(Refused, match=match):
        L.launch(s, environment=HERE)
    assert len(slurm.sent()) == 2


def test_no_session_starts_before_the_last_one_is_accounted(s: Study, slurm: Slurm, monkeypatch: pytest.MonkeyPatch  # noqa: F811
                                                             ) -> None:
    ledger(s, slurm)
    monkeypatch.setattr(L, "ACCOUNTING", (2, 0.0))
    write_json(s.layout.accounting / P.LAST_PAUSE, {"reason": "deadline", "next_session": True})
    B.reserve(s.layout.budget, "ab12cd34", 14400, CAP)
    with pytest.raises(Refused, match="no final accounting yet"):
        L.another_session(s, B.Scheduler(), CAP)


@pytest.mark.parametrize(("qos", "seconds"), [
    ({"GPU_QOS": "shared_interactive"}, 14400), ({"GPU_QOS": "interactive"}, 14400), (ENVIRONMENT, 172800),
    ({"GPU_QOS": "debug"}, None), ({"GPU_QOS": "shared_debug"}, None), ({"GPU_QOS": "gpu_special"}, None)])
def test_the_limit_of_every_qos(s: Study, qos: dict[str, str], seconds: int | None) -> None:
    if seconds is None:
        with pytest.raises(Refused, match=r"tests only|unknown here"):
            L.launch(s, environment=HERE | qos)
    else:
        assert L.wall_limit(s, qos["GPU_QOS"]) == seconds


def test_a_dry_run_and_a_preflight_change_nothing(s: Study, slurm: Slurm, capsys: pytest.CaptureFixture[str]  # noqa: F811
                                                  ) -> None:
    ledger(s, slurm)
    before = sorted(p for p in s.layout.root.parent.rglob("*"))
    assert run(s, dry=True) == [] and run(s, preflight=True) == []
    text = capsys.readouterr().out
    # The CPU jobs name their account even if only the GPU account is known.
    assert L.launch(s, dry=True, environment={"GPU_ACCOUNT": "test_g", "USER": "tester"}) == []
    assert capsys.readouterr().out.count("-A test -C cpu -q interactive") == 2
    assert text.count("\nsbatch ") == 3 and "Slurm accepts all 3 requests" in text and "dry run: nothing" in text
    assert slurm.sent() == [] and sorted(p for p in s.layout.root.parent.rglob("*")) == before


def test_nothing_is_sent_beside_active_jobs_or_beyond_the_balance(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    slurm.set("queue", "78|sfbb-post|PENDING")
    with pytest.raises(Refused, match="active"):
        run(s)
    slurm.set("queue", "")
    for wrong in (8.5, 9, 0, -1, math.nan, math.inf, "x"):
        with pytest.raises(B.BudgetError):
            run(s, hours=wrong)
    with pytest.raises(Refused, match="leanest schedule needs"):
        run(s, hours=2)
    assert slurm.sent() == []


def test_a_paused_run_resumes_without_its_margin_and_a_finished_one_asks_for_nothing(
        s: Study, slurm: Slurm, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    ledger(s, slurm, CAP - 2350)                                        # 2,350 s are left, 2,050 can be requested
    write_json(s.layout.root / "protocol.json", {"identity_sha256": "x"})
    choose(s, (2, 3))
    units = [u["unit"] for u in P.units(s, (2, 3))]
    complete(s, units[:-3])                                             # the last fit, its proposals, the latency
    work = P.forecast(s, (2, 3))
    assert work["with_margin"] > 2050 > work["expected"] + 180
    assert run(s) == ["1001", "1002"]
    gpu, post = slurm.sent()
    assert "--dependency" not in gpu and walltime(gpu) == 2040 and "post" in post
    complete(s, units[-3:])
    write_receipt(s, "report", "export")
    count = len(slurm.sent())
    slurm.set("accounts", slurm.finish("77", "sfbb-gpu-0badcafe", "COMPLETED", CAP - 2350) + "|0", slurm.finish(
        "1001", re.search(r"-J (\S+)", gpu)[1], "COMPLETED", 1200) + "|0")
    assert run(s) == [] and len(slurm.sent()) == count and "complete:" in capsys.readouterr().out


def test_results_under_another_protocol_are_never_continued(s: Study, slurm: Slurm, monkeypatch: pytest.MonkeyPatch  # noqa: F811
                                                            ) -> None:
    from bragg_spotiflow.round7.census import Blocked

    def stale(s: Study) -> None:
        raise Blocked("the code changed")

    write_json(s.layout.root / "protocol.json", {})
    monkeypatch.setattr(L, "verify_protocol", stale)
    assert L.finished(s) == {"prepare": False, "gpu": False, "post": False}         # only repeats the preparation
    write_json(s.layout.fit_dir("shared", 0) / "fit.json", {})
    with pytest.raises(Refused, match="Results exist under the old protocol"):
        run(s)


# ------------------------------------------------------------------------------------------------------------- Run 2


@pytest.fixture
def frozen_run(s: Study, slurm: Slurm, monkeypatch: pytest.MonkeyPatch) -> Study:  # noqa: F811
    """The confirmation of a finished Run 1 that kept Spotiflow; the check of its files is a stand-in."""
    sets = {"full": {"systems": list(FITTED), "contrasts": [["ordinary", "spotiflow"], ["advanced", "diffusion"]],
                     "omitted": []},
            "minimum": {"systems": ["spotiflow", "ordinary"], "contrasts": [["ordinary", "spotiflow"]], "omitted": []}}
    write_json(s.layout.root / G.MANIFEST, {"contents": {"decision": {"confirmation": sets}}})
    for module in (Z, L):
        monkeypatch.setattr(module, "unchanged", lambda s: read_json(s.first.layout.root / G.MANIFEST))
    choose(s, (2, 3))
    return s.confirmation


def test_run_2_needs_the_phrase_and_a_finished_run_1(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    with pytest.raises(Z.Blocked, match="not finished"):
        run(s.confirmation, phrase=PHRASE)
    assert slurm.sent() == [] and not s.confirmation.layout.root.exists()


def test_without_the_phrase_the_test_families_stay_closed(frozen_run: Study, slurm: Slurm,  # noqa: F811
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    ledger(frozen_run, slurm)
    for phrase in ("", "yes"):
        with pytest.raises(G.ClosedData, match="needs --authorize"):
            run(frozen_run, phrase=phrase)
    assert run(frozen_run, dry=True) == [] and "full confirmation" in capsys.readouterr().out
    assert slurm.sent() == [] and not (frozen_run.layout.root / G.AUTHORIZATION).exists()


def test_run_2_takes_all_systems_if_they_fit_and_asks_only_for_its_need(frozen_run: Study, slurm: Slurm  # noqa: F811
                                                                        ) -> None:
    ledger(frozen_run, slurm, 12000)
    assert len(run(frozen_run, phrase=PHRASE)) == 3
    record = G.authorized(frozen_run)
    assert record["locked"]["systems"] == list(FITTED) and record["locked"]["kind"] == "full"
    need = P.forecast(frozen_run, (0, 0))["with_margin"]
    assert 0 <= walltime(slurm.sent()[1]) - need < 60
    assert all("--mode confirm" in x for x in slurm.sent())


def test_a_small_balance_locks_the_minimum(frozen_run: Study, slurm: Slurm) -> None:  # noqa: F811
    full = P.forecast(frozen_run, (0, 0))["with_margin"]
    ledger(frozen_run, slurm, CAP - 300 - full + 60)
    run(frozen_run, phrase=PHRASE)
    assert G.authorized(frozen_run)["locked"]["systems"] == ["spotiflow", "ordinary"]
    name = re.search(r"-J (sfbb-gpu-\S+)", slurm.sent()[1])[1]
    # A later, larger balance does not add systems: the choice was made before the first test array was read.
    slurm.set("accounts", slurm.finish("77", "sfbb-gpu-0badcafe", "COMPLETED", 5000) + "|0",
              slurm.finish("1002", name, "FAILED", 100) + "|0")
    run(frozen_run, phrase=PHRASE)
    assert G.authorized(frozen_run)["locked"]["systems"] == ["spotiflow", "ordinary"]
    assert P.confirmed_systems(frozen_run) == ["spotiflow", "ordinary"]


def test_run_1_stays_exploratory_if_not_even_the_minimum_fits(frozen_run: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(frozen_run, slurm, CAP - 400)
    with pytest.raises(Z.Blocked, match="stays exploratory"):
        run(frozen_run, phrase=PHRASE)
    assert slurm.sent() == [] and not (frozen_run.layout.root / G.AUTHORIZATION).exists()


def test_a_permission_belongs_to_one_frozen_run(frozen_run: Study) -> None:
    locked = Z.lock(frozen_run, 9000.0)
    G.authorize(frozen_run, PHRASE, locked)
    write_json(frozen_run.first.layout.root / G.MANIFEST, {"another": True})
    with pytest.raises(G.ClosedData, match="changed after the authorization"):
        G.authorized(frozen_run)
    with pytest.raises(G.ClosedData, match="changed after the authorization"):
        G.authorize(frozen_run, PHRASE, locked)


@pytest.mark.parametrize("change", [
    lambda k: k["contrasts"].remove(["advanced", "diffusion"]), lambda k: k["contrasts"].reverse(),
    lambda k: k["systems"].remove("advanced"), lambda k: k["omitted"].append(["ordinary", "spotiflow"]),
    lambda k: k.update(kind="minimum"), lambda k: k.update(kind="other"), lambda k: k.update(note="mine")])
def test_only_the_frozen_confirmations_can_be_authorized(frozen_run: Study, change: Callable[[dict], Any]) -> None:
    locked, path = Z.lock(frozen_run, 1e5), frozen_run.layout.root / G.AUTHORIZATION
    edited = json.loads(json.dumps(locked))
    change(edited)
    with pytest.raises(G.ClosedData, match="neither the full nor the minimum"):
        G.authorize(frozen_run, PHRASE, edited)
    assert not path.exists()
    # The same change in the file of a given permission.
    G.authorize(frozen_run, PHRASE, locked)
    record = read_json(path)
    write_json(path, record | {"locked": edited})
    with pytest.raises(G.ClosedData, match="edited after it was given"):
        G.authorized(frozen_run)
    # Not even with a new digest: the list is compared with the frozen Run 1.
    plain = {k: v for k, v in record.items() if k != "sha256"} | {"locked": edited}
    write_json(path, plain | {"sha256": json_sha256(plain)})
    for repeat in (lambda: G.authorized(frozen_run), lambda: G.authorize(frozen_run, PHRASE, locked)):
        with pytest.raises(G.ClosedData, match="neither the full nor the minimum"):
            repeat()


def test_a_resumed_confirmation_keeps_its_lock_and_pays_only_what_is_left(frozen_run: Study, slurm: Slurm  # noqa: F811
                                                                          ) -> None:
    ledger(frozen_run, slurm, 12000)
    run(frozen_run, phrase=PHRASE)
    first = G.authorized(frozen_run)
    assert first["locked"]["kind"] == "full"
    # Two lists are done, and other charges have left less than a full confirmation would need now.
    complete(frozen_run, ["fcunet-maps", "proposals-spotiflow-s0"])
    left = P.forecast(frozen_run, (0, 0))["expected"] + 180
    name = re.search(r"-J (sfbb-gpu-\S+)", slurm.sent()[1])[1]
    slurm.set("accounts", slurm.finish("77", "sfbb-gpu-0badcafe", "COMPLETED", int(CAP - 300 - left - 160)) + "|0",
              slurm.finish("1002", name, "FAILED", 100) + "|0")
    with pytest.raises(Z.Blocked, match="stays exploratory"):
        Z.lock(frozen_run, left / 4)
    assert Z.lock(frozen_run, left)["kind"] == "minimum"                 # what a new decision would give
    run(frozen_run, phrase=PHRASE)
    assert G.authorized(frozen_run) == first and P.confirmed_systems(frozen_run) == list(FITTED)
    assert 0 <= walltime(slurm.sent()[4]) - left < 60


# --------------------------------------------------------------------------------------------------- ledger and scripts


def test_the_runner_needs_the_reservation_of_the_launcher(s: Study, slurm: Slurm) -> None:  # noqa: F811
    run(s)
    token = re.search(r"-J sfbb-gpu-(\S+)", slurm.sent()[1])[1]
    slurm.set("queue", f"1002|sfbb-gpu-{token}|RUNNING")
    with pytest.raises(B.BudgetError, match="needs a Slurm allocation"):
        B.authorize_runner(s.layout.budget, CAP, B.Scheduler(), {"SLURM_JOB_ID": "1002"}, 180)
    with pytest.raises(B.BudgetError, match="no budget reservation"):
        B.authorize_runner(s.layout.budget, CAP, B.Scheduler(), {"SLURM_JOB_ID": "1002", B.TOKEN: "ffffffff"}, 180)


def test_both_runs_share_the_ledger_of_round_b(s: Study) -> None:
    assert s.layout.budget == s.confirmation.layout.budget and s.layout.budget.name == "sf-bragg-roundb-budget"
    assert s.layout.root != s.confirmation.layout.root and s.package != s.confirmation.package


def test_status_reports_both_runs_and_changes_nothing(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    before = sorted(s.layout.root.parent.rglob("*"))
    out = L.status(s)
    assert out["run_1"] == out["run_2"] == {"prepare": False, "gpu": False, "post": False}
    assert out["gpu_hours"]["charged"] == pytest.approx(0.64) and out["queue"] == {}
    assert sorted(s.layout.root.parent.rglob("*")) == before and receipt(s, "plan") is None


def test_both_paths_warn_the_job_before_its_limit(s: Study, slurm: Slurm) -> None:  # noqa: F811
    """`srun ... bash script` never reads the directives of the script; `sbatch` does."""
    script = (PROJECT_ROOT / "slurm" / "rotated_gpu.sbatch").read_text()
    assert f"#SBATCH --signal=B:USR1@{J.WARNING}" in script
    here, batch = (shlex.join(call(L.command(s, "gpu", 3600, "ab12cd34", CAP, ("test_g", None), qos, None)))
                   for qos in (HERE, ENVIRONMENT))
    assert here.startswith("srun") and f"--signal=USR1@{J.WARNING}" in here
    assert batch.startswith("sbatch") and "--signal" not in batch
    # The job stops itself before that signal; only an early one can come first.
    reserve = s.cfg["resources"]["exit_reserve_seconds"]
    assert J.WARNING < reserve < J.WARNING + J.EARLY


@pytest.mark.parametrize(("text", "flag", "before_limit", "following"), [
    ("x paused: deadline", False, 500, True), ("not enough job time left for latency", False, 5000, True),
    ("x paused: signal", True, 205, True), ("stop signal received", True, 140, True),
    ("x paused: signal", True, 3000, False), ("host memory", False, 100, False),
    ("the remaining work no longer fits the GPU balance", False, 100, False)])
def test_only_the_end_of_the_allocation_asks_for_another_session(
        s: Study, monkeypatch: pytest.MonkeyPatch, text: str, flag: bool, before_limit: float, following: bool
        ) -> None:
    class Stopped:
        def __init__(self, *_: Any) -> None:
            pass

        def run(self) -> None:
            raise J.Paused(text)

    monkeypatch.setattr(J, "Job", Stopped)
    monkeypatch.setattr(J.Stop, "flag", flag)
    grant = {"deadline": time.time() + before_limit - s.cfg["resources"]["exit_reserve_seconds"], "job": "1002"}
    assert J.run_gpu(s, "cpu", grant) == J.PAUSED
    assert read_json(s.layout.accounting / P.LAST_PAUSE)["next_session"] is following


def test_the_lock_covers_every_module_that_the_steps_import() -> None:
    """Only code that submits, keeps the ledger or draws figures may change between the runs."""
    source = PROJECT_ROOT / "src" / "bragg_spotiflow"
    covered = {f for step, files in CODE.items() if step != "export" for f in files}
    outside = set()
    for file in covered:
        for node in ast.walk(ast.parse((source / file).read_text())):
            if file.startswith("rotated/") and isinstance(node, ast.ImportFrom) and node.module.startswith(
                    "bragg_spotiflow"):
                parts = node.module.split(".")[1:]
                for name in (parts, *([*parts, a.name] for a in node.names)):
                    path = source.joinpath(*name).with_suffix(".py") if name else source
                    if path.is_file():
                        outside.add(str(path.relative_to(source)))
    assert outside - covered - set(CODE["export"]) == set()              # the report draws numbers that exist already
    assert {"rotated/prepare.py", "rotated/plan.py", "rotated/gpu.py", "rotated/guard.py"} <= covered
    assert not covered & {"rotated/launch.py", "roundb/budget.py", "round7/budget.py", "roundb/launch.py"}


def test_the_job_scripts_use_this_checkout_and_the_study() -> None:
    folder = PROJECT_ROOT / "slurm"
    for name in ("rotated_gpu.sbatch", "rotated_cpu.sbatch"):
        text = (folder / name).read_text()
        assert 'PYTHONPATH="$PROJECT_DIR/src"' in text and "bragg_spotiflow.rotated run" in text
        assert "--no-requeue" in text and "roundb run" not in text and "sbatch " not in text.replace("sbatch`", "")
    text = (folder / "launch_rotated.sh").read_text()
    assert "bragg_spotiflow.rotated launch" in text and "scancel" not in text
