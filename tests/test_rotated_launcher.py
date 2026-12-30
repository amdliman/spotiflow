"""Prices, the choice of the schedule and the launcher, with stand-ins for the Slurm commands. Nothing is submitted."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_round6_launcher import Slurm, slurm, walltime  # noqa: F401  (slurm is a fixture)

from bragg_spotiflow.config import PROJECT_ROOT, read_json, write_json
from bragg_spotiflow.rotated import frozen as Z
from bragg_spotiflow.rotated import guard as G
from bragg_spotiflow.rotated import launch as L
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, Study, check_config, load_study, receipt, write_receipt
from bragg_spotiflow.round7.launch import Refused
from bragg_spotiflow.roundb import budget as B

HERE = {"GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "USER": "tester"}
ENVIRONMENT = HERE | {"GPU_QOS": "shared", "CPU_QOS": "regular"}                       # the unattended chain
COUNTS = {"updates_per_pass": 1002, "compare": 5550, "confirm": 9000}
USED = 0.64 * 3600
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


def measured(s: Study, center: float, spotiflow: float = 0.117) -> None:
    """Prices as the GPU job measures them."""
    cost = P.prices(s)
    write_json(s.layout.root / "timing.json", {
        "source": "measured", "update": {"spotiflow": spotiflow, **dict.fromkeys(CENTERS, center)},
        "frame": cost["frame"], "pass_end": 4.0, "setup": 120.0})
    write_receipt(s, "timing", "training", [s.layout.root / "timing.json"])


def complete(s: Study, units: list[str]) -> None:
    for name in units:
        write_receipt(s, name, "training")


def choose(s: Study, plan: tuple[int, int]) -> None:
    write_receipt(s, "plan", "training", [], {"plan": list(plan)})


def run(s: Study, **more: Any) -> list[str]:
    return L.launch(s, environment=ENVIRONMENT, **more)


# ------------------------------------------------------------------------------------------------ prices and schedules


def test_the_work_of_every_schedule(s: Study) -> None:
    updates = {plan: sum(u.get("updates", 0) for u in P.units(s, plan)) for plan in P.schedules(s)}
    assert updates == {(4, 4): 40080, (2, 4): 36072, (2, 3): 28056}
    names = [u["unit"] for u in P.units(s, (2, 3))]
    assert names[0] == "fcunet-maps" and names[-1] == "latency" and len(names) == 1 + 2 * 9 + 1
    # Whole paired comparisons first: everything of seed 0 comes before seed 1.
    assert max(i for i, n in enumerate(names) if n.endswith("s0")) < min(i for i, n in enumerate(names)
                                                                       if n.endswith("s1"))


@pytest.mark.parametrize(("center", "plan", "later"), [
    (0.15, [4, 4], True), (0.265, [2, 4], True), (0.30, [2, 3], True), (0.39, [2, 3], False), (0.50, None, False)])
def test_the_schedule_follows_from_time_alone(s: Study, center: float, plan: list[int] | None, later: bool) -> None:
    measured(s, center)
    left = 14400 - USED - 300 - 270                                   # setup and timing have passed
    choice = P.choose_schedule(s, left)
    assert choice["plan"] == plan and choice["covers_confirmation"] == later
    if plan is None:
        assert choice["shortfall_seconds"] > 0
    elif not later:
        assert choice["confirmation_shortfall_seconds"] > 0           # disclosed, but Run 1 stays complete
    needed = [x["needed"] for x in choice["schedules"]]
    assert needed == sorted(needed, reverse=True)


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
    (("resources", "gpu_hours_ceiling"), 5.0, "4 GPU-hours"),
    (("evaluation", "bootstrap"), {"draws": 500, "seed": 0}, "2,000 resamples")])
def test_a_configuration_against_the_brief_is_refused(s: Study, path: tuple[str, str], value: Any, match: str) -> None:
    cfg = s.cfg | {path[0]: s.cfg[path[0]] | {path[1]: value}}
    with pytest.raises(ValueError, match=match):
        check_config(cfg)


# ------------------------------------------------------------------------------------------------------------- Run 1


def test_run_1_is_three_jobs_with_one_gpu_and_asks_for_the_whole_balance(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    assert run(s) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    assert "-C cpu -q regular -N 1 -c 256 -t 00:30:00" in prepare and "rotated_cpu.sbatch prepare --mode" in prepare
    assert "-A test_g -C gpu&hbm40g -q shared --gpus=1 -c 32" in gpu and "--dependency=afterok:1001" in gpu
    assert "--dependency=afterok:1002 --kill-on-invalid-dep=yes" in post and "post --mode compare" in post
    assert all("--no-requeue" in x and "BRAGG_ROTATED_CONFIG=" in x and "array" not in x for x in (prepare, gpu, post))
    assert 0 <= 14400 - USED - 300 - walltime(gpu) < 60 and "--gpu-hours 4.000000" in gpu
    balance = B.balance(s.layout.budget, 14400, B.Scheduler())
    assert balance["charged"] + balance["reserved"] <= 14400


def test_by_default_the_jobs_run_here_one_after_another(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    assert L.launch(s, environment=HERE) == ["1001", "1002", "1003"]
    prepare, gpu, post = slurm.sent()
    assert "-C cpu -q interactive -N 1 -c 256 -t 00:30:00" in prepare and "rotated_cpu.sbatch prepare --mode" in prepare
    assert "-A test_g -C gpu&hbm40g -q shared_interactive --gpus=1 -c 32" in gpu and "post --mode compare" in post
    assert all(x.startswith("-n1 --immediate=") and "--dependency" not in x and "debug" not in x
               for x in (prepare, gpu, post))


def test_a_dry_run_and_a_preflight_change_nothing(s: Study, slurm: Slurm, capsys: pytest.CaptureFixture[str]  # noqa: F811
                                                  ) -> None:
    ledger(s, slurm)
    before = sorted(p for p in s.layout.root.parent.rglob("*"))
    assert run(s, dry=True) == [] and run(s, preflight=True) == []
    text = capsys.readouterr().out
    assert text.count("\nsbatch ") == 3 and "Slurm accepts all 3 requests" in text and "dry run: nothing" in text
    assert slurm.sent() == [] and sorted(p for p in s.layout.root.parent.rglob("*")) == before


def test_nothing_is_sent_beside_active_jobs_or_beyond_the_balance(s: Study, slurm: Slurm) -> None:  # noqa: F811
    ledger(s, slurm)
    slurm.set("queue", "78|sfbb-post|PENDING")
    with pytest.raises(Refused, match="active"):
        run(s)
    slurm.set("queue", "")
    with pytest.raises(B.BudgetError, match="at most at 4"):
        run(s, hours=5)
    with pytest.raises(Refused, match="leanest schedule needs"):
        run(s, hours=2)
    assert slurm.sent() == []


def test_a_paused_run_resumes_without_its_margin_and_a_finished_one_asks_for_nothing(
        s: Study, slurm: Slurm, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    ledger(s, slurm, 12100)                                             # 2,300 s are left, 2,000 can be requested
    write_json(s.layout.root / "protocol.json", {"identity_sha256": "x"})
    choose(s, (2, 3))
    units = [u["unit"] for u in P.units(s, (2, 3))]
    complete(s, units[:-3])                                             # the last fit, its proposals, the latency
    work = P.forecast(s, (2, 3))
    assert work["with_margin"] > 2000 > work["expected"] + 180
    assert run(s) == ["1001", "1002"]
    gpu, post = slurm.sent()
    assert "--dependency" not in gpu and walltime(gpu) == 1980 and "post" in post
    complete(s, units[-3:])
    write_receipt(s, "report", "export")
    count = len(slurm.sent())
    slurm.set("accounts", slurm.finish("77", "sfbb-gpu-0badcafe", "COMPLETED", 12100) + "|0", slurm.finish(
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
    sets = {"full": {"systems": list(FITTED), "contrasts": [["ordinary", "spotiflow"]], "omitted": []},
            "minimum": {"systems": ["spotiflow", "ordinary"], "contrasts": [["ordinary", "spotiflow"]], "omitted": []}}
    write_json(s.layout.root / G.MANIFEST, {"confirmation": sets, "contents": {}})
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
    ledger(frozen_run, slurm, 14400 - 300 - full + 120)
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
    ledger(frozen_run, slurm, 14400 - 400)
    with pytest.raises(Z.Blocked, match="stays exploratory"):
        run(frozen_run, phrase=PHRASE)
    assert slurm.sent() == [] and not (frozen_run.layout.root / G.AUTHORIZATION).exists()


def test_a_permission_belongs_to_one_frozen_run(frozen_run: Study) -> None:
    locked = Z.lock(frozen_run, 9000.0)
    G.authorize(frozen_run, PHRASE, locked)
    write_json(frozen_run.first.layout.root / G.MANIFEST, {"another": True})
    with pytest.raises(G.ClosedData, match="changed after the authorization"):
        G.authorized(frozen_run)
    with pytest.raises(G.ClosedData, match="another frozen Run 1"):
        G.authorize(frozen_run, PHRASE, locked)


# --------------------------------------------------------------------------------------------------- ledger and scripts


def test_the_runner_needs_the_reservation_of_the_launcher(s: Study, slurm: Slurm) -> None:  # noqa: F811
    run(s)
    token = re.search(r"-J sfbb-gpu-(\S+)", slurm.sent()[1])[1]
    slurm.set("queue", f"1002|sfbb-gpu-{token}|RUNNING")
    with pytest.raises(B.BudgetError, match="needs a Slurm allocation"):
        B.authorize_runner(s.layout.budget, 14400, B.Scheduler(), {"SLURM_JOB_ID": "1002"}, 180)
    with pytest.raises(B.BudgetError, match="no budget reservation"):
        B.authorize_runner(s.layout.budget, 14400, B.Scheduler(), {"SLURM_JOB_ID": "1002", B.TOKEN: "ffffffff"}, 180)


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


def test_the_job_scripts_use_this_checkout_and_the_study() -> None:
    folder = PROJECT_ROOT / "slurm"
    for name in ("rotated_gpu.sbatch", "rotated_cpu.sbatch"):
        text = (folder / name).read_text()
        assert 'PYTHONPATH="$PROJECT_DIR/src"' in text and "bragg_spotiflow.rotated run" in text
        assert "--no-requeue" in text and "roundb run" not in text and "sbatch " not in text.replace("sbatch`", "")
    text = (folder / "launch_rotated.sh").read_text()
    assert "bragg_spotiflow.rotated launch" in text and "scancel" not in text
