"""The run with a fixed number of epochs: links, best weights, pauses, the table and one whole run on synthetic data."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
import yaml
from hr_small_helpers import AGREES, save_check, sign_check, signed_models, tiny_data, tiny_study
from simulated_hr_slurm import REPEATS

from bragg_spotiflow.config import PROJECT_ROOT, read_json, sha256_file
from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small import epochs as X
from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import gpu as G
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import report as RP
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.prepare import LARGE, run_prepare
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, load_study, receipt, write_receipt
from bragg_spotiflow.hr_small.smoke import make_smoke
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round7.census import Blocked

RUN = yaml.safe_load(X.CONFIG.read_text())


def scored(s: HRStudy, values: dict[int, float], monkeypatch: pytest.MonkeyPatch) -> tuple[X.BestWeights, dict]:
    """A panel that keeps three states and gets its scores from ``values``; also the weights at every check."""
    panel, seen, waiting = X.BestWeights.__new__(X.BestWeights), {}, []
    panel.s, panel.keep, panel.by, panel.held = s, 3, "val_all50", {}

    def start(_self: T.Progress, arm: T.Arm, row: dict[str, Any], angles: bool = False) -> None:
        if "pass" in row:
            seen[row["pass"]] = {k: v.clone() for k, v in arm.model.state_dict().items()}
            row["val_all50"] = values.get(row["pass"], 0.0)
        waiting.append(row)

    def finish(_self: T.Progress) -> list[dict[str, Any]]:
        rows = list(waiting)
        waiting.clear()
        return rows

    monkeypatch.setattr(T.Progress, "start", start)
    monkeypatch.setattr(T.Progress, "finish", finish)
    return panel, seen


def test_the_settings_are_those_the_pi_decided() -> None:
    assert (RUN["epochs"], RUN["passes_per_epoch"], RUN["batch"], RUN["keep_best"]) == (5, 10, 4, 3)
    s, run = X.load_run()
    study = load_study()
    assert run == RUN and s.layout.root.name == RUN["run_id"] != study.layout.root.name
    assert s.cfg == study.cfg and set(RUN["update_seconds"]) == set(SYSTEMS)


def test_the_best_three_weights_of_a_fit_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Six passes with a pause; the kept files hold the weights at their checks, not later ones."""
    s = tiny_study(tmp_path)
    values = {0: 0.99, 1: 0.5, 2: 0.7, 3: math.nan, 4: 0.6, 5: 0.7, 6: 0.4}      # the start is never kept
    panel, seen = scored(s, values, monkeypatch)
    data, policy = tiny_data(s, 32), T.Policy("fp32", 2, 2)
    first = T.run_fit(s, "spotiflow", 6, policy, data, "cpu", progress=panel, max_updates=7)
    folder = s.layout.fit_dir("spotiflow", 0) / "best"
    assert first["status"] == "paused" and [r["pass"] for r in read_json(folder / "best.json")["best"]] == [2, 1]
    last = T.run_fit(s, "spotiflow", 6, policy, data, "cpu", progress=panel)
    assert {f.name for f in folder.glob("*.pt")} == {f"pass-00{k}.pt" for k in (1, 2, 4, 5, 6)}     # none given up yet
    X.settle(s, "spotiflow", 3)
    X.settle(s, "spotiflow", 3)
    best = read_json(folder / "best.json")["best"]
    assert last["status"] == "complete" and [(r["pass"], r["value"]) for r in best] == [(2, 0.7), (5, 0.7), (4, 0.6)]
    assert {f.name for f in folder.iterdir()} == {"best.json", "pass-002.pt", "pass-004.pt", "pass-005.pt"}
    for r in best:
        saved = torch.load(folder / r["file"], weights_only=True)
        assert saved["pass"] == r["pass"] and saved["update"] == 3 * r["pass"]
        assert all(torch.equal(v, seen[r["pass"]][k]) for k, v in saved["model"].items())
    assert not torch.equal(*(next(iter(seen[k].values())) for k in (2, 5))) and not panel.held
    assert (folder.parent / "pass-6.pt").is_file()                               # the final weights stay as well


def test_a_repeated_check_replaces_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    panel, _ = scored(s, {}, monkeypatch)
    for value in (0.5, 0.4):
        panel.offer("spotiflow", {"w": torch.tensor(value)}, {"pass": 3, "update": 9, "val_all50": value})
    folder = s.layout.fit_dir("spotiflow", 0) / "best"
    assert [r["value"] for r in read_json(folder / "best.json")["best"]] == [0.4]
    assert float(torch.load(folder / "pass-003.pt", weights_only=True)["model"]["w"]) == pytest.approx(0.4)


@pytest.mark.parametrize(("again", "expected"), [(0.6, [1, 2, 3]), (math.nan, [1, 2, 3]), (0.95, [6, 1, 2]),
                                                 (0.75, [1, 2, 6])])
def test_an_interrupted_save_loses_none_of_the_best_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            again: float, expected: list[int]) -> None:
    """The last check ranks first, the job dies before the checkpoint, and the repeated check gets another score."""
    s = tiny_study(tmp_path)
    values = {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.1, 5: 0.1, 6: 0.95}
    panel, seen = scored(s, values, monkeypatch)
    data, policy, commit = tiny_data(s, 32), T.Policy("fp32", 2, 2), T.commit_state
    folder = s.layout.fit_dir("spotiflow", 0) / "best"

    def dies(where: Path, state: dict[str, Any], record: dict[str, Any]) -> Path:
        if record["update"] == 18:
            raise KeyboardInterrupt
        return commit(where, state, record)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(T, "commit_state", dies)
        T.run_fit(s, "spotiflow", 6, policy, data, "cpu", progress=panel)
    assert [r["pass"] for r in read_json(folder / "best.json")["best"]] == [6, 1, 2]
    assert (folder / "pass-003.pt").is_file()                               # displaced, but no checkpoint says so yet
    X.settle(s, "spotiflow", 3)                                             # what the next job does first
    assert [r["pass"] for r in read_json(folder / "best.json")["best"]] == [1, 2, 3]
    assert not (folder / "pass-006.pt").exists()
    values[6] = again
    assert T.run_fit(s, "spotiflow", 6, policy, data, "cpu", progress=panel)["status"] == "complete"
    X.settle(s, "spotiflow", 3)
    assert [r["pass"] for r in read_json(folder / "best.json")["best"]] == expected
    assert {f.name for f in folder.glob("*.pt")} == {f"pass-00{k}.pt" for k in expected}
    for k in expected:
        saved = torch.load(folder / f"pass-00{k}.pt", weights_only=True)
        assert saved["value"] == values[k] and all(torch.equal(v, seen[k][n]) for n, v in saved["model"].items())


def test_a_repeated_check_without_a_value_leaves_the_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    panel, _ = scored(s, {}, monkeypatch)
    for value in (0.5, math.inf):
        panel.offer("spotiflow", {"w": torch.tensor(0.0)}, {"pass": 3, "update": 9, "val_all50": value})
    record = read_json(s.layout.fit_dir("spotiflow", 0) / "best" / "best.json")
    assert record["best"] == record["ranked"] == []


# ---------------------------------------------------------------------------------------------------------------------
# The final check of all three models
# ---------------------------------------------------------------------------------------------------------------------

LAST = {"unit": "latency", "seconds": 1.0}
WORSE = {k: AGREES | {"logit_rms": 0.05} for k in SYSTEMS}


def final_jobs(s: HRStudy, monkeypatch: pytest.MonkeyPatch, work: Callable[[], None]) -> tuple[list[X.EpochJob], list]:
    """The jobs of the three models at their end; ``work`` stands for the measurement and is logged when it starts."""
    signed_models(s)
    monkeypatch.setattr(X, "POLL", 0.02)
    ran: list[str] = []

    def unit(self: X.EpochJob, u: dict[str, Any]) -> None:
        ran.append(self.system)
        work()
        if A.problem(s):
            raise G.Infeasible(A.problem(s))
        sign_check(s)

    monkeypatch.setattr(X.EpochJob, "unit", unit)
    return [X.EpochJob(s, RUN, k, "cpu", time.time() + 1e5) for k in SYSTEMS], ran


@pytest.mark.parametrize("rows", [None, WORSE], ids=["passes", "fails"])
def test_jobs_that_end_together_make_one_final_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     rows: dict[str, Any] | None) -> None:
    s, inside, most = tiny_study(tmp_path), [0], [0]

    def work() -> None:
        inside[0] += 1
        most[0] = max(most[0], inside[0])
        time.sleep(0.3)                                           # long enough for the others to reach the lock
        save_check(s, rows, sign=False)
        inside[0] -= 1

    jobs, ran = final_jobs(s, monkeypatch, work)
    gate, ends = threading.Barrier(3), []

    def end(job: X.EpochJob) -> None:
        gate.wait()
        try:
            job.final(LAST)
            ends.append("done")
        except G.Infeasible as err:
            ends.append(str(err))

    threads = [threading.Thread(target=end, args=(job,)) for job in jobs]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(ran) == most[0] == 1 and len(ends) == 3
    if rows is None:
        assert ends == ["done"] * 3 and A.require(s)["problems"] == []
    else:
        assert all("logit_rms 0.05" in x for x in ends) and receipt(s, A.UNIT) is None


def test_a_saved_failure_survives_every_relaunch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    jobs, ran = final_jobs(s, monkeypatch, lambda: save_check(s, sign=False))         # would pass now
    save_check(s, WORSE, sign=False)
    before = A.path(s).read_bytes()
    for job in jobs:
        with pytest.raises(G.Infeasible, match=r"logit_rms 0\.05"):
            job.final(LAST)
    assert ran == [] and A.path(s).read_bytes() == before and "logit_rms 0.05" in X.refusal(s)


def test_a_signed_check_is_verified_and_not_repeated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    jobs, ran = final_jobs(s, monkeypatch, lambda: save_check(s, sign=False))
    jobs[0].final(LAST)
    signature = (s.layout.stages / "latency.json").read_bytes()
    jobs[1].final(LAST)
    assert ran == ["spotiflow"] and (s.layout.stages / "latency.json").read_bytes() == signature
    for text in (A.path(s).read_text().replace("1002", "1003"), A.path(s).read_text() + " "):      # same and other size
        A.path(s).write_text(text)
        with pytest.raises(G.Infeasible, match="signed"):
            jobs[2].final(LAST)
    assert len(ran) == 1


@pytest.mark.parametrize("left", ["nothing", "a table", "numbers that pass"])
def test_an_interrupted_final_check_is_repeated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: str) -> None:
    s, cut = tiny_study(tmp_path), [True]

    def work() -> None:
        if left != "nothing":
            s.layout.accounting.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"x": [1.0]}).to_parquet(s.layout.accounting / "latency.parquet")
        if left == "numbers that pass" or not cut[0]:
            save_check(s, sign=False)
        if cut[0]:
            raise KeyboardInterrupt

    jobs, ran = final_jobs(s, monkeypatch, work)
    with pytest.raises(KeyboardInterrupt):
        jobs[0].final(LAST)
    assert receipt(s, A.UNIT) is None
    cut[0] = False
    jobs[1].final(LAST)
    assert ran == ["spotiflow", "hrformer_s"] and A.require(s)["problems"] == []


def test_the_final_check_waits_for_all_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_study(tmp_path)
    jobs, ran = final_jobs(s, monkeypatch, lambda: save_check(s, sign=False))
    (s.layout.stages / "normalization-hrformer_s-s0.json").unlink()
    jobs[0].final(LAST)
    assert ran == [] and not A.path(s).exists()


def test_the_lock_ends_with_its_holder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A killed job frees the lock, and a job without time left does not wait for it."""
    monkeypatch.setattr(X, "POLL", 0.02)
    path = tmp_path / "final.lock"
    code = ("import fcntl, sys, time; f = open(sys.argv[1], 'a'); fcntl.flock(f, fcntl.LOCK_EX); print(1, flush=True); "
            "time.sleep(600)")
    holder = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True)
    waits = []

    def late() -> None:
        raise G.Paused("no time")

    def wait() -> None:
        waits.append(1)
        if len(waits) == 3:
            holder.kill()

    try:
        assert holder.stdout.readline().strip() == "1"
        with pytest.raises(G.Paused), X.alone(path, late):
            pass
        with X.alone(path, wait):
            assert len(waits) >= 3
    finally:
        holder.kill()
        holder.communicate()


# ---------------------------------------------------------------------------------------------------------------------
# The input arrays and the space
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def fitting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[HRStudy, list[int]]:
    """A run with three small input files; every job of it trains one update, saves it and pauses."""
    s, trained = tiny_study(tmp_path), []
    for k in LARGE:
        (s.layout.root / k).mkdir(parents=True)
        (s.layout.root / k / "x.npy").write_bytes(k.encode())
        write_receipt(s, k, "hr-prepare", [s.layout.root / k / "x.npy"])
    write_receipt(s, "plan", "hr-schedule", [], {"passes": 1, "cost": {}, "policy": {"precision": "fp32", "batch": 2,
                                                                                     "predict": 2}})
    folder = s.layout.fit_dir("hrvmamba_s", 0)

    def unit(self: X.EpochJob, u: dict[str, Any]) -> None:
        trained.append(1)
        T.commit_state(folder, {"update": len(trained)}, {"update": len(trained)})
        raise G.Paused("signal")

    monkeypatch.setattr(X.EpochJob, "unit", unit)
    monkeypatch.setattr(X, "verify_protocol", lambda _: {})
    monkeypatch.setattr(P, "units", lambda *_: [{"unit": "fit-hrvmamba_s-s0", "system": "hrvmamba_s"}, LAST])
    return s, trained


def job(s: HRStudy) -> int:
    return X.train(s, RUN, "hrvmamba_s", "cpu", time.time() + 1e5)


@pytest.mark.parametrize("step", LARGE)
@pytest.mark.parametrize("resumed", [False, True])
def test_changed_inputs_of_the_same_size_stop_the_job_first(fitting: tuple[HRStudy, list[int]], step: str,
                                                            resumed: bool) -> None:
    s, trained = fitting
    assert not resumed or job(s) == G.PAUSED
    file, before = s.layout.root / step / "x.npy", len(trained)
    good = file.read_bytes()
    file.write_bytes(good[:-1] + b"?")
    assert job(s) == G.INFEASIBLE and len(trained) == before
    record, state = read_json(s.layout.accounting / X.CHANGED), s.layout.fit_dir("hrvmamba_s", 0) / "resume.json"
    assert record["changed"] == [step] and record["saved_updates"] == ({"hrvmamba_s": 1} if resumed else {})
    assert state.is_file() == resumed and (not resumed or read_json(state)["update"] == 1)
    file.write_bytes(good)                                           # restored, but the saved state stays suspicious
    assert job(s) == G.INFEASIBLE and len(trained) == before
    (s.layout.accounting / X.CHANGED).unlink()                       # somebody decided
    assert job(s) == G.PAUSED and len(trained) == before + 1


def test_a_failed_hash_stops_the_job_first(fitting: tuple[HRStudy, list[int]], monkeypatch: pytest.MonkeyPatch) -> None:
    s, trained = fitting

    def broken(_: HRStudy) -> list[str]:
        raise OSError("storage target down")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="storage target down"):
        patch.setattr(X, "altered", broken)
        job(s)
    assert trained == [] and not (s.layout.accounting / X.CHANGED).exists()
    assert job(s) == G.PAUSED and trained == [1]


def test_inputs_are_hashed_again_only_after_a_write(fitting: tuple[HRStudy, list[int]], monkeypatch: pytest.MonkeyPatch
                                                    ) -> None:
    s, _ = fitting
    hashed, altered = [], X.altered
    monkeypatch.setattr(X, "altered", lambda x: hashed.append(1) or altered(x))
    one = X.EpochJob(s, RUN, "hrvmamba_s", "cpu", time.time() + 1e5)
    one.intact()
    one.intact()
    assert len(hashed) == 1
    file = s.layout.root / "planes" / "x.npy"
    os.utime(file)                                                   # written, but the content is the same
    one.intact()
    assert len(hashed) == 2
    file.unlink()                                                    # while the job runs
    with pytest.raises(G.Infeasible, match="planes"):
        one.intact()


def test_a_job_needs_space(fitting: tuple[HRStudy, list[int]], monkeypatch: pytest.MonkeyPatch) -> None:
    s, trained = fitting
    assert X.writable(s) > 0
    quota = subprocess.CompletedProcess([], 0, stdout="  /pscratch 1000* 1500 2000 - 1 10 20 -\n")
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", lambda *_, **__: quota)
        assert X.writable(s) == 500 * 1024 and "GB may still be written" in X.refusal(s)
        assert job(s) == G.INFEASIBLE and trained == []


# ---------------------------------------------------------------------------------------------------------------------
# Accounting of the run
# ---------------------------------------------------------------------------------------------------------------------


def test_the_report_counts_the_jobs_of_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One job ended, one was killed and wrote only memory samples, one died before Python started."""
    s = tiny_study(tmp_path)
    for folder in (s.layout.accounting, s.layout.logs):
        folder.mkdir(parents=True, exist_ok=True)
    rows = [{"job": "11", "time": 0.0, "unit": "job", "system": "spotiflow"},
            {"job": "11", "time": 3600.0, "unit": "job"},
            {"job": "12", "time": 100.0, "unit": "job", "system": "hrvmamba_s"}]
    (s.layout.accounting / "gpu_units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (s.layout.logs / "memory_12.csv").write_text("120,1,1,1,1,0\n7300,1,1,1,1,0\n")
    for k in (11, 12, 13):
        (s.layout.logs / f"gpu_util_{k}.csv").write_text("")
    asked: list[tuple[str, ...]] = []

    def sacct(_: Any, *command: str) -> str:
        asked.append(command)
        return "".join(f"{k}|x-5ep|{state}|{t}|billing=32,gres/gpu:a100=1,gres/gpu=1\n" for k, state, t in (
            (11, "COMPLETED", 3700), (12, "TIMEOUT", 7300), (13, "FAILED", 40)))

    monkeypatch.setattr(RP.Scheduler, "run", sacct)
    found = RP.run_jobs(s)
    assert "11,12,13" in asked[0] and found["charged_gpu_hours"] == pytest.approx(11040 / 3600)
    assert found["observed_gpu_hours"] == pytest.approx((3600 + 7200) / 3600)
    assert [(r["job"], r["system"], r["state"]) for r in found["attempts"]] == [
        ("11", "spotiflow", "COMPLETED"), ("12", "hrvmamba_s", "TIMEOUT"), ("13", None, "FAILED")]

    def silent(*_: Any) -> str:
        raise RP.BudgetError("sacct is not available")

    monkeypatch.setattr(RP.Scheduler, "run", silent)
    assert RP.run_jobs(s)["charged_gpu_hours"] is None and RP.run_jobs(s)["observed_gpu_hours"] > 2


def test_frames_of_more_passes_than_the_study_prepared(tmp_path: Path) -> None:
    """50 passes against a prepared schedule that ends after 22."""
    s = tiny_study(tmp_path)
    write_receipt(s, "schedule", "hr-prepare", [], {"seen": {"22": {"frames_shown": 352704,
                                                                    "distinct_frames": 160173}}})
    assert RP.frames_shown(s, 22) == (352704, 160173)
    with pytest.raises(KeyError):
        RP.frames_shown(s, 50)                                       # the study itself never had them
    (s.layout.root / "run.json").write_text(json.dumps({"run": RUN, "shown": [
        {"epoch": k, "frames": 160320 * k, "different": 160173} for k in range(1, 6)]}))
    assert RP.frames_shown(s, 50) == (801600, 160173)
    with pytest.raises(RuntimeError, match="5 epochs, not of 40 passes"):
        RP.frames_shown(s, 40)


def test_links_protect_the_first_study(tmp_path: Path) -> None:
    source, target = tmp_path / "a", tmp_path / "b"
    for name in ("receipts/plan.json", "receipts/labels.json", "cache/train/inputs.npy", "timing.json", "logs/x.out"):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(name)
    assert X.link_prepared(source, target) == X.link_prepared(source, target) == 3
    assert (target / "cache" / "train" / "inputs.npy").read_text() == "cache/train/inputs.npy"
    assert not (target / "receipts" / "plan.json").exists() and not (target / "logs").exists()
    (target / "receipts" / "plan.json").write_text("new")
    (target / "cache" / "train" / "new.npy").write_text("new")
    assert (source / "receipts" / "plan.json").read_text() == "receipts/plan.json"
    assert not (source / "cache" / "train" / "new.npy").exists()


def test_the_table_compares_equal_epochs(tmp_path: Path) -> None:
    s, run = tiny_study(tmp_path), RUN | {"epochs": 5}
    assert X.progress_table(s, run).count("no check yet") == 3
    for system, passes, gain in (("spotiflow", 20, 0.01), ("hrformer_s", 7, 0.02)):
        k = pd.Series(range(passes + 1))
        rows = pd.DataFrame({"pass": k, "update": 1002 * k, "train_seconds": 180.0 * k, "val_all50": 0.3 + gain * k,
                             "val_weak50": 0.1, "val_loss_Z": 1.0, "val_loss_F": 3.0})
        rows.loc[rows.index[-1], "val_all50"] = math.nan                          # still being ranked
        s.layout.fit_dir(system, 0).mkdir(parents=True)
        rows.to_csv(s.layout.fit_dir(system, 0) / "history.csv", index=False)
    text = X.progress_table(s, run)
    cells = {r.split(" | ")[0].strip("| "): [c.strip(" |") for c in r.split(" | ")[1:]] for r in text.splitlines()
             if r.startswith("| ")}
    assert cells["0.5"] == ["35.00", "40.00", "-", "10.00", "10.00", "-", "2.00", "2.00", "-"]
    assert cells["2"][0] == "-" and list(cells) == ["Epoch", "0", "0.5", "0.7", "1", "1.5", "2"]
    assert "1.9 of 5 epochs, 0.9 h of training, about 1.6 h left; best 49.00 at epoch 1.9" in text
    assert "change over the last epoch +10.00" in text and "HRVMamba-Small: no check yet" in text


def test_the_batch_script_names_the_run() -> None:
    text = (PROJECT_ROOT / "slurm" / "hr_small_train.sbatch").read_text()
    options = dict(re.findall(r"^#SBATCH (-\w|--[\w-]+)[ =]?(.*)$", text, re.M))
    assert {"-q": "shared", "-A": "m5483_g", "-C": "gpu&hbm80g", "--gpus": "1", "--dependency": "singleton"}.items() \
        <= options.items() and "--no-requeue" in options
    assert set(re.findall(r"sf-bragg-[\w-]+", text)) == {RUN["run_id"]}


@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[HRStudy, dict[str, Any]]]:
    """The synthetic study up to its measurements, then this run: a signal in one fit, and one job per model."""
    home = tmp_path_factory.mktemp("epochs") / "mini"
    with pytest.MonkeyPatch.context() as patch:
        for k, v in make_smoke(home).items():
            patch.setenv(k, v)
        own = home / "run.yaml"
        own.write_text(yaml.safe_dump(RUN | {"run_id": "five", "epochs": 3, "passes_per_epoch": 1, "batch": 2,
                                             "keep_best": 1}))                   # the study prepared only two passes
        patch.setenv("BRAGG_HR_SMALL_RUN", str(own))
        patch.setattr(I, "latency_rows", partial(I.latency_rows, repeats=REPEATS))
        study, now = load_study(), time.time()
        run_prepare(study, 6)
        with pytest.MonkeyPatch.context() as short:                   # as job 64276327: measured, then nothing fits
            credit = G.Job.credit
            short.setattr(G.Job, "credit", lambda self: 60.0 if receipt(self.s, "timing") else credit(self))
            assert G.run_gpu(study, "cpu", {"start": now, "deadline": now + 1e5, "cap": 25200, "charged_before": 0.0,
                                            "job": "synthetic", "token": None}) == G.INFEASIBLE
        s, run = X.load_run()
        before = {p: sha256_file(p) for p in study.layout.root.rglob("*") if p.is_file()}
        seen: dict[str, Any] = {"record": X.prepare_run(s, run, study), "codes": [], "ready": X.ready(s)}
        end = time.time() + 1e5
        with pytest.MonkeyPatch.context() as short:
            short.setattr(X.EpochJob, "guard", lambda *_: "signal")
            seen["codes"].append(X.train(s, run, "hrformer_s", "cpu", end))
        pointer = s.layout.fit_dir("hrformer_s", 0) / "resume.json"
        seen["saved"], state = read_json(pointer)["update"], pointer.read_bytes()
        array = s.layout.root / "cache" / "train" / "inputs.npy"                  # one byte of the linked file
        with open(array, "r+b") as fh:
            fh.seek(-1, os.SEEK_END)
            last = fh.read(1)
            fh.seek(-1, os.SEEK_END)
            fh.write(bytes([last[0] ^ 1]))
        Stop.flag = False
        code = X.train(s, run, "hrformer_s", "cpu", end)
        seen["changed"] = code, pointer.read_bytes() == state, X.ready(s)["problems"]
        with open(array, "r+b") as fh:
            fh.seek(-1, os.SEEK_END)
            fh.write(last)
        (s.layout.accounting / X.CHANGED).unlink()
        for system in ("spotiflow", "hrvmamba_s", "hrformer_s", "hrformer_s"):
            Stop.flag = False
            seen["codes"].append(X.train(s, run, system, "cpu", end))
            seen[f"latency_{len(seen['codes'])}"] = receipt(s, "latency") is not None
        seen["untouched"] = before == {p: sha256_file(p) for p in before}
        yield s, seen


@pytest.mark.slow
def test_every_model_is_trained_by_its_own_job(whole: tuple[HRStudy, dict[str, Any]]) -> None:
    s, seen = whole
    assert seen["codes"] == [G.PAUSED, 0, 0, 0, 0] and 0 < seen["saved"] < 9 and seen["untouched"]
    assert [x for x in seen["ready"]["problems"] if "not committed" not in x] == [] == seen["ready"]["fits"]
    assert seen["changed"][:2] == (G.INFEASIBLE, True) and any("inputs differ" in x for x in seen["changed"][2])
    assert [seen[f"latency_{k}"] for k in (2, 3, 4)] == [False, False, True]      # by the job that ends last
    done = {k: read_json(s.layout.fit_dir(k, 0) / "done.json") for k in SYSTEMS}
    assert T.check_fits(done) == [] and {r["passes"] for r in done.values()} == {3}
    for k in SYSTEMS:
        assert all(receipt(s, f"{x}-{k}-s0") for x in ("fit", "normalization", "proposals", "film"))
        assert len(read_json(s.layout.fit_dir(k, 0) / "best" / "best.json")["best"]) == 1
        assert len(list((s.layout.fit_dir(k, 0) / "best").glob("*.pt"))) == 1
    text = X.progress_table(s, X.load_run()[1])
    assert text.count("3 of 3 epochs") == 3
    E.run_post(s, 6)                                                              # the evaluation accepts every file
    assert receipt(s, "report") is not None
    report, m = (s.package / "report.md").read_text(), read_json(s.package / "run_manifest.json")
    last, study = seen["record"]["shown"][-1], load_study()
    assert f"{last['frames']:,} frames in the same order, {last['different']:,} of them distinct" in report
    assert "Run `five`" in report and f"parent study `{study.cfg['experiment_id']}`" in report
    assert "its GPU limit did not hold for this run" in report and "the launcher's `status`" not in report
    assert m["run_id"] == "five" and m["revision"] == seen["record"]["revision"]["commit"]
    assert m["parent"]["protocol"] == m["protocol"] and m["parent"]["folder"] == str(study.layout.root)
    assert [a["job"] for a in m["gpu"]["attempts"]] == ["local"] and m["gpu"]["observed_gpu_hours"] > 0


@pytest.mark.slow
def test_a_started_run_is_not_prepared_again(whole: tuple[HRStudy, dict[str, Any]]) -> None:
    s, seen = whole
    with pytest.raises(Blocked, match="a fit exists"):
        X.prepare_run(s, X.load_run()[1], load_study())
    code = s.layout.root / "code"
    assert sha256_file(code / "src/bragg_spotiflow/hr_small/epochs.py") == sha256_file(Path(X.__file__))
    assert set(seen["record"]["sources"]) == {str(p.relative_to(code)) for p in code.rglob("*") if p.is_file()}
