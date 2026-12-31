"""The backbone comparison end to end on synthetic patterns and the CPU: a balance that is too small, a leaner schedule,
a signal, the end of an allocation, a crash, the evaluation, and the real job scripts under a simulated scheduler.

The numbers mean nothing: tiny networks see three updates. All tests share one run, which takes a quarter of an hour.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from rotated_helpers import copy_runs
from simulated_hr_slurm import REPEATS, HRSimulation

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small import budget as B
from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import launch as L
from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import recount as RC
from bragg_spotiflow.hr_small import report as RP
from bragg_spotiflow.hr_small import unmatched as M
from bragg_spotiflow.hr_small.gpu import INFEASIBLE, PAUSED, Job, run_gpu
from bragg_spotiflow.hr_small.prepare import run_prepare
from bragg_spotiflow.hr_small.settings import CONTRASTS, RAW, SYSTEMS, HRStudy, load_study, receipt
from bragg_spotiflow.hr_small.smoke import make_smoke
from bragg_spotiflow.rotated.settings import _outputs_sha256
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round7.census import Blocked

pytestmark = pytest.mark.slow
WORKERS, FRAMES, UPDATES = 6, 72, 3
AFTER_GPU = ("choices", "draws", "decisions", "recount", "frozen", "unmatched", "report")


@dataclass
class Finished:
    """The finished synthetic run and what was seen on the way."""

    home: Path
    study: HRStudy
    seen: dict[str, Any] = field(default_factory=dict)


def job(s: HRStudy) -> int:
    """One GPU job on the CPU, with a permission of the launcher for a long time."""
    Stop.flag = False                                                    # a new process starts without the signal
    now = time.time()
    return run_gpu(s, "cpu", {"start": now, "deadline": now + 1e5, "cap": 25200, "charged_before": 0.0,
                              "job": "synthetic", "token": None})


def hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): sha256_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def forget(s: HRStudy, *names: str) -> None:
    """Remove receipts, so that these steps run again."""
    for name in names:
        (s.layout.stages / f"{name}.json").unlink()


def sign_again(s: HRStudy, path: Path) -> None:
    """Give a changed file and all steps after it valid receipts, so that only the recount can notice the change."""
    own, records = str(path.relative_to(s.layout.root)), {p: read_json(p) for p in s.layout.stages.glob("*.json")}
    for p, r in records.items():
        if own in r["outputs"]:
            r["outputs"][own] |= {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            write_json(p, r)
    for _ in records:                                                    # a step is valid only after those before it
        for p, r in records.items():
            write_json(p, r | {"after": {n: _outputs_sha256(s, n) for n in r["after"]}})


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Finished]:
    """A balance that is too small after the timing, then one for a single pass, a signal in the second fit, the end of
    the allocation in the third, the rest of the GPU work and the evaluation."""
    home = tmp_path_factory.mktemp("study") / "mini"
    with pytest.MonkeyPatch.context() as patch:
        for k, v in make_smoke(home).items():
            patch.setenv(k, v)
        patch.setattr(I, "latency_rows", partial(I.latency_rows, repeats=REPEATS))
        s, credit, guard = load_study(), Job.credit, Job.guard
        run_prepare(s, WORKERS)
        seen: dict[str, Any] = {}

        def poor(self: Job) -> float:
            return 60.0 if receipt(self.s, "timing") is not None else credit(self)

        with pytest.MonkeyPatch.context() as short:
            short.setattr(Job, "credit", poor)
            seen |= {"small": job(s), "fits_after_small": hashes(s.layout.fits), "plan_after_small": P.chosen(s)}
        timing = (s.layout.root / "timing.json").read_bytes()
        seen["small_again"] = job(s)                                     # more credit, but nothing was changed
        forget(s, "plan")                                                # what a changed configuration would do
        prices = P.choose(s, read_json(s.layout.root / "timing.json"), 0.0)["options"][0]["schedules"]
        enough = next(x["needed"] for x in prices if x["passes"] == 1) + 0.5

        def interrupted(self: Job, name: str, left: int, pace: float) -> str | None:
            if name == "hrformer_s-s0":
                os.kill(os.getpid(), signal.SIGUSR1)                     # as Slurm does before the time limit
                time.sleep(0.05)
            return "deadline" if name == "hrvmamba_s-s0" else guard(self, name, left, pace)

        with pytest.MonkeyPatch.context() as short:
            short.setattr(Job, "guard", interrupted)
            with pytest.MonkeyPatch.context() as lean:
                # The credit matters where it decides the schedule; the clock of this machine must not end the job.
                lean.setattr(Job, "credit", lambda self: enough if hasattr(self, "hashing") and P.chosen(
                    self.s) is None else 1e5)
                seen["signal"] = job(s)
            seen["after_signal"] = {p.stem for p in s.layout.stages.glob("*.json")}
            seen["half"] = read_json(s.layout.fit_dir("hrformer_s", 0) / "resume.json")
            seen["pause_signal"] = read_json(s.layout.accounting / P.LAST_PAUSE)
            short.setattr(Job, "guard", lambda self, name, left, pace: "deadline" if name == "hrvmamba_s-s0" else guard(
                self, name, left, pace))
            seen["session"] = job(s)
            seen["pause_session"] = read_json(s.layout.accounting / P.LAST_PAUSE)
        seen["resumed"] = job(s)
        assert (s.layout.root / "timing.json").read_bytes() == timing
        E.run_post(s, WORKERS)
        yield Finished(home, s, seen)


@pytest.fixture
def copy(done: Finished, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HRStudy:
    """The run on its own copy of all results, for tests that change or continue it."""
    copy_runs(done.home, tmp_path / "runs")
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    return replace(load_study(), package=tmp_path / "package")


# ------------------------------------------------------------------------------------------------- schedule and pauses


def test_a_study_that_does_not_fit_trains_nothing_and_is_not_measured_again(done: Finished) -> None:
    seen = done.seen
    assert (seen["small"], seen["small_again"]) == (INFEASIBLE, INFEASIBLE) and seen["fits_after_small"] == {}
    plan = seen["plan_after_small"]
    assert plan["passes"] is None and all(x["shortfall"] > 0 for x in plan["options"][0]["schedules"])
    rows = [json.loads(x) for x in (done.study.layout.accounting / "gpu_units.jsonl").read_text().splitlines()]
    starts = [r["unit"] for r in rows if r["state"] == "start"]
    assert starts.count("checks") == starts.count("timing") == 1


def test_a_middle_balance_gives_all_systems_the_same_leaner_schedule(done: Finished) -> None:
    plan = P.chosen(done.study)
    assert plan["passes"] == 1 and plan["limited_evidence"] and plan["updates_per_system"] == UPDATES
    for system in SYSTEMS:
        assert receipt(done.study, f"fit-{system}-s0")["record"]["updates"] == UPDATES
        trace = pd.read_parquet(done.study.layout.fit_dir(system, 0) / "trace.parquet")
        assert trace["update"].tolist() == list(range(UPDATES)) and np.isfinite(trace["loss"]).all()


def test_a_signal_and_the_end_of_the_allocation_pause_and_the_next_job_goes_on(done: Finished) -> None:
    seen = done.seen
    assert (seen["signal"], seen["session"], seen["resumed"]) == (PAUSED, PAUSED, 0)
    # Only the end of an allocation lets the launcher start another session by itself.
    assert not seen["pause_signal"]["next_session"] and seen["pause_session"]["next_session"]
    assert "hrvmamba_s-s0" in seen["pause_session"]["reason"] and seen["half"]["update"] == 2
    assert {"fit-spotiflow-s0", "proposals-spotiflow-s0", "film-spotiflow-s0"} <= seen["after_signal"]
    assert not {"fit-hrformer_s-s0", "fit-hrvmamba_s-s0"} & seen["after_signal"]
    rows = [json.loads(x) for x in (done.study.layout.accounting / "gpu_units.jsonl").read_text().splitlines()]
    starts = [r["unit"] for r in rows if r["state"] == "start"]
    assert starts.count("fit-hrformer_s-s0") == starts.count("fit-hrvmamba_s-s0") == 2
    assert starts.count("fit-spotiflow-s0") == starts.count("latency") == 1


def test_a_finished_run_spends_no_gpu_time_and_changes_nothing(done: Finished, monkeypatch: pytest.MonkeyPatch
                                                               ) -> None:
    s = done.study
    monkeypatch.setattr(Job, "unit", lambda self, u: pytest.fail(f"{u['unit']} ran again"))
    before = {k: hashes(getattr(s.layout, k)) for k in ("fits", "proposals", "stages", "scored", "manifest")}
    report = (s.package / "report.md").read_bytes()
    assert job(s) == 0
    E.run_post(s, WORKERS)
    assert {k: hashes(getattr(s.layout, k)) for k in before} == before
    assert (s.package / "report.md").read_bytes() == report
    assert L.finished(s) == {"prepare": True, "gpu": True, "post": True} and P.remaining(s)["work"] == 0


# ------------------------------------------------------------------------------------------------------------- results


def test_every_frame_has_exactly_one_result_of_every_system(done: Finished) -> None:
    s = done.study
    files = {p.name for p in s.layout.proposals.glob("*_primary.parquet")}
    assert files == {f"{k}-s0_primary.parquet" for k in SYSTEMS}
    for system in SYSTEMS:
        t = pd.read_parquet(I.table_path(s, system))
        assert t["frame"].is_monotonic_increasing and not t.duplicated(["frame", "site"]).any()
        # Incomplete last batch: 72 frames in batches of 5. Each frame is in the table or has no maximum at all.
        assert set(t["frame"]) <= set(range(FRAMES)) and P.chosen(s)["policy"]["predict"] in (5, 1)
        assert receipt(s, f"proposals-{system}-s0")["record"]["statistics"]["frames"] == FRAMES
        assert not t.duplicated(["frame", "anchor_row", "anchor_col"]).any()
    matched = {p.name.split("_primary")[0] for p in s.layout.matches.glob("*_primary.parquet")}
    assert matched == {f"{k}-s0" for k in (*SYSTEMS, *RAW.values())}


def test_the_report_holds_every_part_of_the_brief(done: Finished) -> None:
    s = done.study
    text, tables = (s.package / "report.md").read_text(), {p.name for p in (s.package / "tables").iterdir()}
    d = read_json(s.package / "decisions.json")
    for part in (RP.decision_text(d, E.names_of(s)), "One training run per system", "Weak @50", "Visible @50", "IR-AP",
                 "joint 95%", "State of the guards", "Former point test of bright FP", "within 0.5 px",
                 "Where the differences come from", "**sum = difference**", "ignored charged", "Signed errors",
                 "What the flow changes", "Views and angles", "Rescued and missed sites", "Cost",
                 "Bright detections without a site", "None of it proves dynamical diffraction", "18 passes, h",
                 "does not show convergence", "with the running statistics of the training", "historical context",
                 "Statistics of batch normalization", "limited training evidence", "Use of the angle input",
                 "Batch normalization saw", "Provenance", "reports/sf-bragg-hr-small-preflight.md",
                 "updates of 8 frames", "### Prediction in batches", "Local control, %", "with 1 / 2 partners",
                 "It cannot show by itself what causes the feature"):
        assert part in text, part
    if P.chosen(s)["policy"]["batch"] <= 2:
        assert "**All three systems were trained with only" in text
    assert {"scorecard.csv", "flow_scorecard.csv", "flow_gains.csv", "missed.csv", "radius_counts.csv", "cost.csv",
            "paired_errors.csv", "film.csv", "latency.csv", "learning.csv", "parameters.csv", "schedules.csv",
            "contributions.csv", "cells.csv", "residuals.csv", "diagnostics.csv", "normalization.csv", "measured.csv",
            "target_coverage.csv", "unmatched.csv", "unmatched_summary.csv", "unmatched_examples.csv",
            "batch_agreement.csv"} <= tables
    check = A.require(s)
    assert text.count("| passed |") == 3 and f"{check['rows']['hrvmamba_s']['logit_rms']:.2e}" in text
    assert "accounting/batch_agreement.json" in read_json(s.layout.root / "frozen.json")["files"]
    figures = {p.name for p in (s.package / "figures").glob("*.png")}
    assert {"recall_curves.png", "differences.png", "flow.png", "by_angle.png", "learning_curves.png",
            "sampling.png", "unmatched_trend.png", "unmatched_examples.png"} <= figures
    assert all(f"figures/{x}" in text for x in figures)
    for line in (s.package / "checksums.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((s.package / name.lstrip("*")).read_bytes()).hexdigest() == digest, name
    m = read_json(s.package / "run_manifest.json")
    assert m["recount"]["problems"] == [] and set(m["fits"]) == set(SYSTEMS) and m["test_access"].startswith("none")
    assert len(m["revision"]) == 40 and isinstance(m["uncommitted"], list)
    assert set(m["normalization"]) == set(SYSTEMS) and m["unmatched"]
    assert m["batch_agreement"]["rows"] == check["rows"] and m["batch_agreement"]["problems"] == []
    assert set(d["comparisons"]) == {f"{a} - {b}" for a, b in CONTRASTS} and d["selection"]["viable"]
    assert read_json(s.layout.root / "frozen.json")["fits"].keys() == set(SYSTEMS)


@pytest.mark.parametrize("spoil", ["brightness", "coordinate"])
def test_a_wrong_measured_value_or_coordinate_stops_the_recount(copy: HRStudy, spoil: str) -> None:
    root = copy.layout.root
    path = root / ("matches/spotiflow-s0_primary.parquet" if spoil == "brightness" else
                   "proposals/spotiflow-s0_primary.parquet")
    table = pd.read_parquet(path)
    column = "I" if spoil == "brightness" else "col"
    i = table.index[table[column].notna()][len(table) // 2]
    table.loc[i, column] += 0.05
    table.to_parquet(path)
    sign_again(copy, path)
    forget(copy, "recount")
    with pytest.raises(RuntimeError, match="the recount disagrees"):
        RC.verify_run(copy, WORKERS)
    assert receipt(copy, "recount") is None and receipt(copy, "report") is None


def test_the_inspection_of_bright_detections_changes_nothing_else(done: Finished, copy: HRStudy) -> None:
    """Labels, references, lists, matches and decisions stay byte for byte; a repeat writes the same tables."""
    own = {str(p.relative_to(copy.layout.root)) for k, p in M.paths(copy).items()}
    before = {k: v for k, v in hashes(copy.layout.root).items() if k not in own}
    first = {k: sha256_file(p) for k, p in M.paths(copy).items()}
    for p in M.paths(copy).values():
        p.unlink()
    forget(copy, "unmatched")
    M.inspect(copy, 2)                                                    # another number of processes
    after = {k: v for k, v in hashes(copy.layout.root).items() if k not in own}
    signed = str((copy.layout.stages / "unmatched.json").relative_to(copy.layout.root))              # holds the time
    assert after.keys() == before.keys() and [k for k in after if after[k] != before[k]] == [signed]
    assert {k: sha256_file(p) for k, p in M.paths(copy).items()} == first
    records = pd.read_parquet(M.paths(copy)["records"])
    counts = pd.read_parquet(copy.layout.root / "analysis" / "candidates.parquet")
    assert len(counts) and set(records["population"]) <= {"bright_fp", "bright_ignored", "bright_found"}


def test_a_final_model_that_depends_on_its_batch_never_gives_a_result(
        copy: HRStudy, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The real networks, one of them with an offset in batches: the job ends, and no later command gives a verdict."""
    forget(copy, *AFTER_GPU, "latency")
    for p in (A.path(copy), copy.layout.root / "frozen.json", copy.package / "report.md", *copy.package.glob("*.json")):
        p.unlink()
    kept = {k: hashes(getattr(copy.layout, k)) for k in ("fits", "proposals", "stages")}
    whole, ran, unit = Job.model, [], Job.unit

    def spoiled(self: Job, system: str) -> torch.nn.Module:
        model = whole(self, system)
        if system == "hrformer_s":
            model.register_forward_hook(lambda m, args, out: out | {"heatmaps": [
                out["heatmaps"][0] + 0.05 * (len(args[0]) > 1), *out["heatmaps"][1:]]})
        return model

    monkeypatch.setattr(Job, "unit", lambda self, u: (ran.append(u["unit"]), unit(self, u))[1])
    with monkeypatch.context() as patch:
        patch.setattr(Job, "model", spoiled)
        assert job(copy) == INFEASIBLE and ran == ["latency"]
    check = read_json(A.path(copy))
    row, = check["problems"]
    assert (row["system"], row["metric"], row["limit"]) == ("hrformer_s", "logit_rms", 0.005)
    assert row["observed"] == pytest.approx(0.05, rel=0.01)
    # The unspoiled networks now: the saved failure closes the study, for the job, the evaluation and the status.
    assert job(copy) == INFEASIBLE and ran == ["latency"]
    with pytest.raises(Blocked, match=r"hrformer_s: logit_rms 0\.05"):
        E.run_post(copy, WORKERS)
    assert "hrformer_s: logit_rms 0.05" in L.status(copy)["stopped"] and "hrformer_s" in capsys.readouterr().out
    assert {k: hashes(getattr(copy.layout, k)) for k in kept} == kept and read_json(A.path(copy)) == check
    assert not (copy.layout.root / "frozen.json").exists() and not (copy.package / "report.md").exists()


def test_changed_statistics_stop_the_run_and_a_lost_file_is_made_again(copy: HRStudy) -> None:
    path, _ = N.paths(copy, "hrformer_s")
    raw, last = path.read_bytes(), hashes(copy.layout.proposals)
    data = bytearray(raw)
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))
    forget(copy, "latency")
    with pytest.raises(RuntimeError, match="no other statistics take its place"):
        job(copy)
    path.unlink()
    assert job(copy) == 0                                                 # estimated again from the same final weights
    assert path.read_bytes() == raw and hashes(copy.layout.proposals) == last
    assert L.finished(copy)["gpu"]


def test_damaged_weights_are_never_used(copy: HRStudy) -> None:
    path = next(copy.layout.fit_dir("hrformer_s", 0).glob("pass-*.pt"))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1                                            # the same size, one bit of difference
    path.write_bytes(bytes(data))
    forget(copy, "latency")
    with pytest.raises(RuntimeError, match="missing or its files changed"):
        job(copy)


# --------------------------------------------------------------------------------- the job scripts, a fake scheduler


@pytest.fixture
def simulated(done: Finished, copy: HRStudy, tmp_path: Path) -> Callable[[dict[str, Any]], tuple[HRSimulation, dict]]:
    """A scheduler for a copy in which HRFormer-Small and everything after it is undone; one-hour sessions."""
    shutil.rmtree(copy.layout.fit_dir("hrformer_s", 0))
    forget(copy, *(f"{k}-hrformer_s-s0" for k in ("fit", "normalization", "proposals", "film", "scored")), "latency",
           *AFTER_GPU)

    def make(events: dict[str, Any]) -> tuple[HRSimulation, dict[str, str]]:
        config = yaml.safe_load((done.home / "hr_small_smoke.yaml").read_text()) | {"package": str(copy.package)}
        config["resources"]["session_hours"] = 1.0
        path = tmp_path / "hr_small.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return HRSimulation(tmp_path / "slurm", events, torch.get_num_threads()), {
            "BRAGG_HR_SMALL_CONFIG": str(path), "BRAGG_SPOTIFLOW_RUNS": str(copy.layout.root.parent)}

    return make


def test_the_real_scripts_continue_over_sessions_and_a_crash(done: Finished, copy: HRStudy, simulated: Callable
                                                             ) -> None:
    """A crash in the middle of a fit, late accounting, the repeated command, the end of an allocation with the next
    session, the evaluation, and a command with nothing to do."""
    fit = ["hrformer_s", 0]
    slurm, environment = simulated({"1": {"event": "crash", "fit": fit},
                                    "2": {"event": "deadline", "fit": fit, "file": "done.json"}})
    first = slurm.launch("compare", environment)
    assert first.returncode and "exit code 1" in first.stdout + first.stderr, first.stdout + first.stderr
    half = read_json(copy.layout.fit_dir("hrformer_s", 0) / "resume.json")["update"]
    assert 0 < half < receipt(done.study, "fit-hrformer_s-s0")["record"]["updates"]
    for _ in range(3):                                                  # until Slurm has closed the crashed job
        again = slurm.launch("compare", environment)
        if again.returncode == 0:
            break
    assert again.returncode == 0 and "next session" in again.stdout + again.stderr, again.stdout + again.stderr
    assert [j["code"] for j in slurm.jobs()] == [1, 75, 0, 0]
    jobs = slurm.jobs()
    assert jobs[-1]["gpus"] == 0 and "post" in jobs[-1]["script"] and jobs[-1]["code"] == 0
    for j in (j for j in jobs if j["gpus"]):
        assert "--signal=USR1@150" in j["options"] and "--gpus=1" in j["options"] and j["limit"] <= 3600
    # The same frames and starting values give the same weights and losses, whatever stopped the fit in between.
    a, b = (read_json(x.layout.fit_dir("hrformer_s", 0) / "done.json") for x in (copy, done.study))
    assert a["final"] == b["final"] and a["streams"] == b["streams"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", f"{slurm.root / 'bin'}:{os.environ['PATH']}")
        patch.setenv("SIMULATED_SLURM", str(slurm.root))
        balance = [B.balance(copy.layout.budget, 25200, B.Scheduler()) for _ in range(2)][-1]
    gpu = [j for j in jobs if j["gpus"]]
    assert balance["open"] == [] and len({a["token"] for a in balance["attempts"]}) == len(gpu)
    assert balance["charged"] == pytest.approx(sum(j["elapsed"] for j in gpu), abs=8)
    assert read_json(copy.layout.root / "recount.json")["problems"] == [] and (copy.package / "report.md").is_file()
    last = slurm.launch("compare", environment)
    assert last.returncode == 0 and "complete" in last.stdout and len(slurm.jobs()) == len(jobs)
    status = slurm.launch("status", environment)
    out = json.loads(status.stdout)
    assert out["finished"] == {"prepare": True, "gpu": True, "post": True} and out["report"] and out["queue"] == {}


def test_the_batch_chain_runs_the_same_scripts(copy: HRStudy, simulated: Callable) -> None:
    """One GPU job that Slurm stops early: the evaluation behind it never starts."""
    slurm, environment = simulated({"1": {"event": "crash", "fit": ["hrformer_s", 0]}})
    first = slurm.launch("compare", environment | {"GPU_QOS": "shared", "CPU_QOS": "shared"})
    assert first.returncode == 0, first.stdout + first.stderr
    gpu, post = slurm.jobs()
    assert "--signal=B:USR1@150" in gpu["directives"] and post["after"] == str(gpu["id"])
    assert not any(x.startswith("--signal") for x in gpu["options"]) and "--gpus=1" in gpu["options"]
    slurm.drain()
    assert [(j["state"], j["code"]) for j in slurm.jobs()] == [("FAILED", 1), ("CANCELLED", None)]
    assert read_json(copy.layout.fit_dir("hrformer_s", 0) / "resume.json")["update"] == 2
