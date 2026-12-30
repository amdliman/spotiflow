"""Both runs of the rotated study end to end on synthetic patterns: pauses, small balances, stale files, permission.

The numbers mean nothing. One GPU job is shared by all tests of this module, so it takes some minutes; without a GPU
much longer.
"""

from __future__ import annotations

import json
import os
import signal
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from rotated_helpers import copy_runs, stand_in

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.rotated import evaluate as E
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import frozen as Z
from bragg_spotiflow.rotated import guard as G
from bragg_spotiflow.rotated import launch as L
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.gpu import INFEASIBLE, PAUSED, Job, run_gpu
from bragg_spotiflow.rotated.prepare import run_prepare
from bragg_spotiflow.rotated.recount import verify_run
from bragg_spotiflow.rotated.settings import Study, load_study, receipt, write_receipt
from bragg_spotiflow.rotated.smoke import make_smoke, open_test_families
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round7.census import Blocked

pytestmark = pytest.mark.slow
DEVICE, WORKERS, PHRASE = "cuda" if torch.cuda.is_available() else "cpu", 8, "confirm-rotated-test-families"


@dataclass
class Finished:
    """The finished synthetic Run 1 and what was seen on the way."""

    home: Path
    study: Study
    seen: dict[str, Any] = field(default_factory=dict)


def grant(cap: float = 1e5) -> dict[str, Any]:
    """The permission of the shared ledger for a job that starts now."""
    now = time.time()
    return {"start": now, "deadline": now + 1e5, "cap": cap, "charged_before": 0.0, "job": "synthetic", "token": None}


def job(s: Study, cap: float = 1e5) -> int:
    Stop.flag = False                                                    # a new process starts without the signal
    return run_gpu(s, DEVICE, grant(cap))


def hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Finished]:
    """Run 1 with a balance that is too small, then a signal in the middle of a fit, then the end of an allocation in
    another fit, then the rest."""
    home = tmp_path_factory.mktemp("study") / "mini"
    if DEVICE == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.2)                  # the GPU of a login node is shared
    with pytest.MonkeyPatch.context() as patch:
        for k, v in make_smoke(home).items():
            patch.setenv(k, v)
        stand_in(patch)
        s = load_study()
        run_prepare(s, WORKERS)
        seen: dict[str, Any] = {"small": job(s, cap=1.0), "after_small": hashes(s.layout.fits),
                                "plan_after_small": receipt(s, "plan"),
                                "choice_after_small": read_json(s.layout.accounting / "schedule_choice.json")}
        # Exactly the balance that the leanest schedule and the projected confirmation need.
        needs = P.choose_schedule(s, 0.0)
        enough = needs["schedules"][-1]["needed"] + needs["confirmation_seconds"] + 0.01
        original = Job.guard

        def interrupted(self: Job, name: str, left: int, pace: float) -> str | None:
            if name == "ordinary-s0" and left <= 5:
                os.kill(os.getpid(), signal.SIGUSR1)                     # as Slurm does before the time limit
                time.sleep(0.05)
            return original(self, name, left, pace)

        with pytest.MonkeyPatch.context() as short:
            short.setattr(Job, "credit", lambda self: enough)
            short.setattr(Job, "guard", interrupted)
            seen |= {"signal": job(s), "after_signal": {p.stem for p in s.layout.stages.glob("*.json")}}
        seen["half"] = read_json(s.layout.fit_dir("ordinary", 0) / "resume.json")
        seen["pause_signal"] = read_json(s.layout.accounting / P.LAST_PAUSE)
        with pytest.MonkeyPatch.context() as short:
            short.setattr(Job, "guard", lambda self, name, left, pace: "deadline" if name == "diffusion-s1"
                          and left <= 5 else original(self, name, left, pace))
            seen["session"] = job(s)
        seen["pause_session"] = read_json(s.layout.accounting / P.LAST_PAUSE)
        seen["resumed"] = job(s)
        E.run_post(s, WORKERS)
        yield Finished(home, s, seen)


@pytest.fixture
def copy(done: Finished, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Study:
    """Run 1 on its own copy of all results, for tests that change or continue it."""
    copy_runs(done.home, tmp_path / "runs")
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    return replace(load_study(), package=tmp_path / "package")


def forget(s: Study, *names: str) -> None:
    """Remove receipts, so that these steps run again."""
    for pattern in names:
        for path in s.layout.stages.glob(f"{pattern}.json"):
            path.unlink()


# ------------------------------------------------------------------------------------------------------------- Run 1


def test_a_balance_that_is_too_small_starts_no_fit(done: Finished) -> None:
    assert done.seen["small"] == INFEASIBLE and done.seen["after_small"] == {}
    assert done.seen["plan_after_small"] is None and done.seen["choice_after_small"]["shortfall_seconds"] > 0


def test_a_middle_balance_takes_the_leaner_schedule_and_keeps_it(done: Finished) -> None:
    choice = receipt(done.study, "plan")["record"]
    assert choice["plan"] == [2, 3] and choice["covers_confirmation"]    # the resumed job had time for more
    assert P.chosen_plan(done.study) == (2, 3)
    for system, passes in (("shared", 2), ("spotiflow", 3), ("ordinary", 3), ("diffusion", 3), ("advanced", 3)):
        for seed in done.study.seeds:
            assert receipt(done.study, f"fit-{system}-s{seed}")["record"]["updates"] == 3 * passes


def test_a_signal_pauses_the_fit_and_the_next_job_goes_on_from_there(done: Finished) -> None:
    seen = done.seen
    assert (seen["signal"], seen["session"], seen["resumed"]) == (PAUSED, PAUSED, 0)
    # Only the end of an allocation lets the launcher start another session by itself.
    assert not seen["pause_signal"]["next_session"] and seen["pause_session"]["next_session"]
    assert "diffusion-s1" in seen["pause_session"]["reason"]
    assert {"fit-shared-s0", "fit-spotiflow-s0", "proposals-spotiflow-s0"} <= seen["after_signal"]
    assert not {"fit-ordinary-s0", "fit-shared-s1"} & seen["after_signal"]
    assert 0 < seen["half"]["update"] < 9
    rows = [json.loads(x) for x in (done.study.layout.accounting / "gpu_units.jsonl").read_text().splitlines()]
    starts = [r["unit"] for r in rows if r["state"] == "start"]
    assert starts.count("fit-ordinary-s0") == starts.count("fit-diffusion-s1") == 2
    assert starts.count("fit-spotiflow-s0") == starts.count("timing") == 1


def test_a_finished_run_spends_no_gpu_time_and_changes_nothing(done: Finished, monkeypatch: pytest.MonkeyPatch
                                                               ) -> None:
    s = done.study
    monkeypatch.setattr(Job, "unit", lambda self, u: pytest.fail(f"{u['unit']} ran again"))
    monkeypatch.setattr(Job, "measure", lambda self: pytest.fail("the prices were measured again"))
    before = {k: hashes(getattr(s.layout, k)) for k in ("fits", "proposals", "stages")}
    assert job(s) == 0
    E.run_post(s, WORKERS)
    assert {k: hashes(getattr(s.layout, k)) for k in before} == before
    assert L.finished(s) == {"prepare": True, "gpu": True, "post": True}
    assert P.forecast(s, (2, 3))["with_margin"] == 0


def test_the_reports_hold_every_part_of_the_brief(done: Finished) -> None:
    s = done.study
    text, tables = (s.package / "report.md").read_text(), s.package / "tables"
    titles = ("Decision and scorecard", "Before and after the flow", "Direct contrasts", "Views and angles",
              "Close pairs", "Sites gained and lost against Spotiflow", "Training cost", "Figures", "Answers",
              "Provenance", "Strength of the evidence")
    places = [text.index(f"## {title}") for title in titles]
    assert places == sorted(places)                                      # the decision comes first
    card = pd.read_csv(tables / "scorecard.csv")
    assert set(card["system"]) == {"spotiflow", "ordinary", "diffusion", "advanced", "fcunet"}
    # Four systems before and after the flow, and FCU-Net once.
    learned = {"spotiflow", "ordinary", "diffusion", "advanced"}
    points = pd.read_parquet(tables / "points.parquet")
    assert set(points["system"]) == {"fcunet"} | learned | {f"{k}-raw" for k in learned}
    assert set(points["radius_px"]) == {0.5, 1.0, 2.0}
    flow = pd.read_csv(tables / "flow.csv")
    assert set(flow["system"]) == learned and set(flow["radius_px"]) == {0.5, 1.0, 2.0}
    assert (flow["found_refined"] - flow["found_raw"] == flow["gained"] - flow["lost"]).all()
    shown = {p.stem for p in (s.package / "figures").glob("*.png")}
    assert {"recall_curves", "flow", "differences", "by_angle", "learning_curves"} <= shown
    assert any(k.startswith("example_") and k.endswith("4mrad") for k in shown)
    exported = " ".join(p.name for p in s.package.rglob("*")) + text + " ".join(points.columns) + " ".join(card)
    assert "munshi" not in exported.lower() and "adapted" not in exported.lower()
    assert not list(s.package.rglob("*.html")) and not list(s.package.rglob("*.ipynb"))
    decisions = read_json(s.layout.root / "decisions.json")
    assert set(decisions["flow"]) == learned
    assert len(decisions["comparisons"]) == 10 and read_json(s.layout.root / "recount.json")["problems"] == []
    rows = [json.loads(x) for p in (s.layout.accounting / "access").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert {r["role"] for r in rows} == {"detector", "validation"}


def test_the_recount_stops_the_run_if_a_number_is_wrong(copy: Study) -> None:
    path = copy.layout.root / "decisions.json"
    record = read_json(path)
    name = next(iter(record["comparisons"]))
    record["comparisons"][name]["primary"]["delta"] += 1e-3
    write_json(path, record)
    old = read_json(copy.layout.stages / "decisions.json")
    forget(copy, "decisions", "recount", "report")
    write_receipt(copy, "decisions", "evaluation", [path], old["record"], after=["draws"])
    results = E.results_of(copy, False)
    with pytest.raises(RuntimeError, match="the recount disagrees"):
        verify_run(copy, results, WORKERS)
    assert receipt(copy, "recount") is None


@pytest.mark.parametrize(("failure", "route"), [("port_relative_l2", "cpu"), ("registration_px", "blocked"),
                                                ("probe at 1 mrad", "gpu"), ("probe at 4 mrad", "gpu")])
def test_the_evaluation_if_the_port_the_input_or_the_probe_check_failed(
        copy: Study, monkeypatch: pytest.MonkeyPatch, failure: str, route: str) -> None:
    original = F.acceptance

    def failed(*args: Any) -> tuple[dict[str, Any], pd.DataFrame]:
        record, table = original(*args)
        if failure.startswith("probe"):
            angle = int(failure.split()[2])
            return record, table.assign(probe_gain=table["probe_gain"].where(table["alpha_mrad"] != angle, -1.0))
        record["checks"][failure]["passed"] = False
        return record, table

    monkeypatch.setattr(F, "acceptance", failed)
    before = read_json(copy.layout.root / "decisions.json")
    forget(copy, "fcunet-acceptance", "fcunet-maxima", "fcunet-list", "scored-fcunet*", "choices", "draws", "decisions",
           "recount", "report")
    (copy.layout.root / G.MANIFEST).unlink()
    (copy.layout.scored / "fcunet_recipes.parquet").unlink()
    E.run_post(copy, WORKERS)
    assert receipt(copy, "fcunet-acceptance")["record"]["route"] == route
    after = read_json(copy.layout.root / "decisions.json")
    comparisons = after["comparisons"]
    against = [v for k, v in comparisons.items() if "fcunet" in k]
    usable = failure in ("port_relative_l2", "probe at 4 mrad")          # 4 mrad is shown and decides nothing
    assert len(comparisons) == 10 and len(against) == 4
    assert all((v["verdict"] == "unresolved") == (not usable) for v in against)
    assert all((v["primary"] is None) == (route == "blocked") for v in against)       # numbers without a verdict stay
    text = (copy.package / "report.md").read_text()
    assert ("describe and decide nothing" in text) == (failure == "probe at 1 mrad")
    # Whatever happens to FCU-Net, the learned systems keep their numbers, verdicts and selection.
    assert {k: v for k, v in comparisons.items() if "fcunet" not in k} == {
        k: v for k, v in before["comparisons"].items() if "fcunet" not in k}
    assert (after["selected"], after["flow"]) == (before["selected"], before["flow"])
    full = Z.unchanged(copy)["confirmation"]["full"]
    assert full["systems"] == ["spotiflow", "ordinary", "diffusion", "advanced"] and full["fcunet"] == usable
    assert len(full["contrasts"]) == (10 if usable else 6)
    assert P.uses_fcunet(copy.confirmation) == (usable and route == "gpu")


# ------------------------------------------------------------------------------------------------------------- Run 2


@pytest.mark.parametrize(("spoil", "match"), [
    (lambda s: s.layout.fit_dir("ordinary", 1).glob("*.pt"), "stale"),
    (lambda s: [s.layout.measure / "kernels.npz"], "stale"),
    (lambda s: [s.layout.root / "decisions.json"], "stale")])
def test_changed_files_of_run_1_keep_run_2_closed(copy: Study, spoil: Callable[[Study], Any], match: str) -> None:
    assert Z.unchanged(copy)["selected"]
    path = sorted(spoil(copy))[0]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(Blocked, match=match):
        Z.unchanged(copy)
    with pytest.raises(Blocked, match=match):
        Z.lock(copy.confirmation, 1e5)


def test_changed_code_or_packages_keep_run_2_closed(copy: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Z, "_version", lambda name: "0.0")
        with pytest.raises(Blocked, match="changed in"):
            Z.unchanged(copy)
    path = copy.layout.root / G.MANIFEST
    record = read_json(path)
    record["contents"]["plan"] = [4, 4]
    write_json(path, record)
    with pytest.raises(Blocked, match="changed in"):
        Z.unchanged(copy)


def test_the_confirmation_opens_the_test_families_once_after_permission(done: Finished) -> None:
    """A reduced confirmation from the refusal to its report; the last test, because it opens the files."""
    c = done.study.confirmation
    with pytest.raises(G.ClosedData, match="not authorized"):
        run_prepare(c, WORKERS)
    with pytest.raises(G.ClosedData, match="needs --authorize"):
        G.authorize(c, "please", {})
    assert not (c.layout.root / G.AUTHORIZATION).exists() and not (c.layout.accounting / "access").exists()
    with pytest.raises(Blocked, match="stays exploratory"):
        Z.lock(c, 1.0)
    whole = Z.lock(c, P.forecast(c, (0, 0), "confirm")["with_margin"])
    assert whole["kind"] == "full" and len(whole["contrasts"]) == 10
    # Which systems the minimum holds follows from meaningless numbers here, so a small set is written down.
    contrasts = [["ordinary", "spotiflow"], ["spotiflow", "fcunet"], ["ordinary", "fcunet"]]
    locked = whole | {"kind": "minimum", "systems": ["spotiflow", "ordinary"], "contrasts": contrasts}
    before = hashes(done.study.layout.fits)
    assert open_test_families(done.home) > 0
    G.authorize(c, PHRASE, locked)
    run_prepare(c, WORKERS)
    assert job(c) == 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(E.SC, "recipe_rows", lambda *a: pytest.fail("the confirmation compared FCU-Net recipes"))
        E.run_post(c, WORKERS)
    assert not list(c.layout.scored.glob("*recipes*"))
    assert receipt(c, "fcunet-list")["record"]["recipe"] == receipt(done.study, "choices")["record"]["recipe"]
    rows = [json.loads(x) for p in (c.layout.accounting / "access").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert rows and {r["role"] for r in rows} == {"test"}
    assert hashes(done.study.layout.fits) == before and not any(c.layout.fits.glob("*/*"))     # nothing was trained
    record = read_json(c.layout.root / "decisions.json")
    assert set(record["comparisons"]) == {" - ".join(x) for x in contrasts}
    assert {p.stem for p in c.layout.proposals.glob("*.parquet")} == {
        f"{k}_primary" for k in ("ordinary-s0", "ordinary-s1", "spotiflow-s0", "spotiflow-s1", "fcunet-s0")}
    assert read_json(c.layout.root / "recount.json")["problems"] == []
    assert receipt(c, "choices") is None                                 # recipes and cutoffs come from Run 1
    assert "frozen confirmation" in (c.package / "report.md").read_text()
    # With the test families open, Run 1 still cannot reach them, and a changed Run 1 closes them again.
    with pytest.raises(G.ClosedData, match="closed roles"):
        G.RotatedGuard(c.root("rotated_main"), pd.read_parquet(c.layout.manifest / "allowed_eligible.parquet"), None,
                       done.study.roles)
    write_json(done.study.layout.root / G.MANIFEST, {"changed": True})
    with pytest.raises(G.ClosedData, match="changed after the authorization"):
        run_prepare(c, WORKERS)
