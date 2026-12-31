"""The run with a fixed number of epochs: links, best weights, pauses, the table and one whole run on synthetic data."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
import yaml
from hr_small_helpers import tiny_data, tiny_study
from simulated_hr_slurm import REPEATS

from bragg_spotiflow.config import PROJECT_ROOT, read_json, sha256_file
from bragg_spotiflow.hr_small import epochs as X
from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import gpu as G
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.prepare import run_prepare
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, load_study, receipt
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
        own.write_text(yaml.safe_dump(RUN | {"run_id": "five", "epochs": 2, "passes_per_epoch": 1, "batch": 2,
                                             "keep_best": 1}))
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
        seen: dict[str, Any] = {"record": X.prepare_run(s, run, study), "codes": []}
        end = time.time() + 1e5
        with pytest.MonkeyPatch.context() as short:
            short.setattr(X.EpochJob, "guard", lambda *_: "signal")
            seen["codes"].append(X.train(s, run, "hrformer_s", "cpu", end))
        seen["saved"] = read_json(s.layout.fit_dir("hrformer_s", 0) / "resume.json")["update"]
        for system in ("spotiflow", "hrvmamba_s", "hrformer_s", "hrformer_s"):
            Stop.flag = False
            seen["codes"].append(X.train(s, run, system, "cpu", end))
            seen[f"latency_{len(seen['codes'])}"] = receipt(s, "latency") is not None
        seen["untouched"] = before == {p: sha256_file(p) for p in before}
        yield s, seen


@pytest.mark.slow
def test_every_model_is_trained_by_its_own_job(whole: tuple[HRStudy, dict[str, Any]]) -> None:
    s, seen = whole
    assert seen["codes"] == [G.PAUSED, 0, 0, 0, 0] and 0 < seen["saved"] < 6 and seen["untouched"]
    assert [seen[f"latency_{k}"] for k in (2, 3, 4)] == [False, False, True]      # by the job that ends last
    done = {k: read_json(s.layout.fit_dir(k, 0) / "done.json") for k in SYSTEMS}
    assert T.check_fits(done) == [] and {r["passes"] for r in done.values()} == {2}
    for k in SYSTEMS:
        assert all(receipt(s, f"{x}-{k}-s0") for x in ("fit", "normalization", "proposals", "film"))
        assert len(read_json(s.layout.fit_dir(k, 0) / "best" / "best.json")["best"]) == 1
    text = X.progress_table(s, X.load_run()[1])
    assert text.count("2 of 2 epochs") == 3
    E.run_post(s, 6)                                                              # the evaluation accepts every file
    assert (s.package / "report.md").is_file() and receipt(s, "report") is not None


@pytest.mark.slow
def test_a_started_run_is_not_prepared_again(whole: tuple[HRStudy, dict[str, Any]]) -> None:
    s, seen = whole
    with pytest.raises(Blocked, match="a fit exists"):
        X.prepare_run(s, X.load_run()[1], load_study())
    code = s.layout.root / "code"
    assert sha256_file(code / "src/bragg_spotiflow/hr_small/epochs.py") == sha256_file(Path(X.__file__))
    assert set(seen["record"]["sources"]) == {str(p.relative_to(code)) for p in code.rglob("*") if p.is_file()}
