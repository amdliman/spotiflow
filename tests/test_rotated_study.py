"""Both runs of the rotated study end to end on synthetic patterns: pauses, small balances, stale files, permission.

The numbers mean nothing. One GPU job is shared by all tests of this module, so it takes some minutes; without a GPU
much longer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from rotated_helpers import copy_runs, stand_in
from simulated_slurm import Simulation

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.rotated import decide as D
from bragg_spotiflow.rotated import evaluate as E
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import frozen as Z
from bragg_spotiflow.rotated import guard as G
from bragg_spotiflow.rotated import launch as L
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated import recount as RC
from bragg_spotiflow.rotated import scorecard as SC
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.arms import start_centers
from bragg_spotiflow.rotated.gpu import INFEASIBLE, PAUSED, Job, run_gpu
from bragg_spotiflow.rotated.prepare import run_prepare
from bragg_spotiflow.rotated.recount import verify_run
from bragg_spotiflow.rotated.settings import ONE_SEED, SAME_WEIGHTS, Study, load_study, receipt, write_receipt
from bragg_spotiflow.rotated.smoke import make_smoke, open_test_families
from bragg_spotiflow.round2.training import Stop
from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.sampler import slot_order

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
        leanest, = (x["needed"] for x in needs["schedules"] if x["plan"] == [2, 3])
        enough = leanest + needs["confirmation_seconds"] + 0.01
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
            short.setattr(Job, "guard", lambda self, name, left, pace: "deadline" if name == "diffusion-s0"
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


class Here(Executor):
    """Runs every task at once in this process, where a replaced function is seen; a spawned worker would not see it."""

    def __init__(self, *_: Any, **__: Any) -> None:
        super().__init__()

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        out: Future = Future()
        out.set_result(fn(*args, **kwargs))
        return out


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
        assert receipt(done.study, f"fit-{system}-s0")["record"]["updates"] == 3 * passes
    # Five fits of the one seed; the shared one is a single unit and is counted once.
    fits = {f"fit-{k}-s0" for k in ("shared", "spotiflow", "ordinary", "diffusion", "advanced")}
    assert {p.stem for p in done.study.layout.stages.glob("fit-*.json")} == fits
    assert choice["updates"] == 3 * (2 + 4 * 3) and choice["horizons"] == {"shared": 6, "further": 9}


def test_a_signal_pauses_the_fit_and_the_next_job_goes_on_from_there(done: Finished) -> None:
    seen = done.seen
    assert (seen["signal"], seen["session"], seen["resumed"]) == (PAUSED, PAUSED, 0)
    # Only the end of an allocation lets the launcher start another session by itself.
    assert not seen["pause_signal"]["next_session"] and seen["pause_session"]["next_session"]
    assert "diffusion-s0" in seen["pause_session"]["reason"]
    assert {"fit-shared-s0", "fit-spotiflow-s0", "proposals-spotiflow-s0"} <= seen["after_signal"]
    assert not {"fit-ordinary-s0", "fit-diffusion-s0"} & seen["after_signal"]
    assert 0 < seen["half"]["update"] < 9
    rows = [json.loads(x) for x in (done.study.layout.accounting / "gpu_units.jsonl").read_text().splitlines()]
    starts = [r["unit"] for r in rows if r["state"] == "start"]
    assert starts.count("fit-ordinary-s0") == starts.count("fit-diffusion-s0") == 2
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
              "Close pairs", "Sites gained and lost against Spotiflow", "Learning curves", "Training cost", "Figures",
              "Answers",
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
    assert set(decisions["flow"]) == learned and ONE_SEED == decisions["scope"]
    # Nine final lists, and nothing that belongs to another seed or repeats the only one.
    assert len(read_json(s.layout.root / "recount.json")["lists"]) == 9
    one_seed(s)
    assert ONE_SEED in text[:places[1]] and SAME_WEIGHTS not in text
    learning = pd.read_csv(tables / "learning_summary.csv").set_index("system")
    assert set(learning.index) == learned and set(learning["further_passes"]) == {3}
    assert learning["recall_pass7"].isna().all() and learning["train_loss_final"].notna().all()
    for system in learned:
        h = pd.read_csv(s.layout.fit_dir(system, 0) / "history.csv").set_index("pass")
        assert learning.loc[system, "recall_final"] == pytest.approx(h.loc[5, "val_all50"])
        assert learning.loc[system, "train_loss_change_last"] == pytest.approx(
            h.loc[5, "train_loss"] - h.loc[4, "train_loss"])
    plan = receipt(s, "schedule")["record"]["plans"]["2+3"]
    assert f"{plan['distinct_frames']} distinct ones and {plan['repeats']} repeats" in text
    assert len(decisions["comparisons"]) == 10 and read_json(s.layout.root / "recount.json")["problems"] == []
    rows = [json.loads(x) for p in (s.layout.accounting / "access").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert {r["role"] for r in rows} == {"detector", "validation"}


def one_seed(s: Study) -> None:
    """No table, column, point or sentence of a report speaks of a second training seed."""
    for p in sorted((s.package / "tables").iterdir()):
        t = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        assert not [c for c in t if re.search(r"seed_?\d|base_seed", c)], p.name
        assert "seed" not in t or set(t["seed"]) == {0}, p.name
    text = (s.package / "report.md").read_text()
    assert not re.search(r"seeds 0|seed 1|both seeds|two seeds|each seed|the seeds|-s1\b", text, re.I)
    assert "seeds" not in json.dumps(read_json(s.package / "decisions.json")["comparisons"])


def test_the_protocol_names_the_random_streams_that_are_really_used(done: Finished) -> None:
    s = done.study
    record = read_json(s.layout.root / "protocol.json")
    streams = {r["stream"]: r for r in record["random_streams"]}
    assert ONE_SEED in record["statements"] and list(record["initial_state_sha256"]) == ["0"]
    assert {r["seed"] for r in streams.values()} == {0} and len(streams) == 7
    own = {k for k, r in streams.items() if r["experiment_id"] == s.cfg["experiment_id"]}
    assert own == {"set", "slot-order", "center-noise", "contrastive", "start-centers"}
    order, schedule = streams["slot-order"], receipt(s, "schedule")["record"]
    slots = slot_order(schedule["slots"], 0, 0, s.cfg["experiment_id"])
    assert (np.random.default_rng(order["example_seed"]).permutation(schedule["slots"]) == slots).all()
    name, draw = streams["start-centers"]["example_key"]
    g = torch.Generator().manual_seed(streams["start-centers"]["example_seed"] % 2**63)
    assert torch.equal(torch.rand((5, 2), generator=g) * 255,
                       start_centers(5, [name], s.cfg["experiment_id"], 0, draw)[0])
    assert detector_model(s, 0).info["init_seed"] == streams["init"]["example_seed"]
    assert len(schedule["streams"]) == 24                                # every pass of the longest schedule


@pytest.mark.parametrize(("table", "column"), [
    ("flow", "gained"), ("pair_rescues", "rescues"), ("counts", "tp"), ("center_errors", "median_px"),
    ("rescues", "own_candidate"), ("scorecard", "recall"), ("flow_scorecard", "delta"), ("effects", "low"),
    ("points", "value")])
def test_a_wrong_cell_in_an_exported_table_stops_the_report(copy: Study, table: str, column: str) -> None:
    """The altered file gets a new, valid receipt, so only the recount can notice it."""
    path, old = copy.layout.scored / f"{table}.parquet", read_json(copy.layout.stages / "decisions.json")
    t = pd.read_parquet(path)
    # Rows that every reader looks at: the pair effect at 50 false positives, close pairs, or simply the first one.
    rows = {"points": (t.get("group") == "pair_primary") & (t.get("point") == "50") & t["scope"].isin(["Z", "F"])
            if table == "points" else None, "flow_scorecard": t.get("quantity") == "pair_recall",
            "effects": (t.get("quantity") == "all@50") & (t.get("scope") == "Z") if table == "effects" else None,
            "pair_rescues": t.get("group") == "pair_2.5_4"}.get(table)
    i = t.index[0] if rows is None else t.index[rows & t[column].notna()][0]
    value = t.loc[i, column]
    t.loc[i, column] = not value if t[column].dtype == bool else value + 1 if t[column].dtype.kind == "i" else \
        value + 1e-4
    t.to_parquet(path)
    forget(copy, "decisions", "recount", "report")
    outputs = [copy.layout.root / name for name in old["outputs"]]
    write_receipt(copy, "decisions", "evaluation", outputs, old["record"], after=["draws"])
    (copy.package / "report.md").unlink(missing_ok=True)
    with pytest.raises(RuntimeError, match="the recount disagrees") as failure:
        E.run_post(copy, WORKERS)
    assert table.replace("_", " ") in str(failure.value).replace("_", " ")
    assert receipt(copy, "recount") is None and not (copy.package / "report.md").exists()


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
    full = Z.unchanged(copy)["contents"]["decision"]["confirmation"]["full"]
    assert full["systems"] == ["spotiflow", "ordinary", "diffusion", "advanced"] and full["fcunet"] == usable
    assert len(full["contrasts"]) == (10 if usable else 6)
    assert P.uses_fcunet(copy.confirmation) == (usable and route == "gpu")


# ------------------------------------------------------------------------------------------------------------- Run 2


@pytest.mark.parametrize(("spoil", "match"), [
    (lambda s: s.layout.fit_dir("ordinary", 0).glob("*.pt"), "stale"),
    (lambda s: [s.layout.measure / "kernels.npz"], "stale"),
    (lambda s: [s.layout.root / "decisions.json"], "stale")])
def test_changed_files_of_run_1_keep_run_2_closed(copy: Study, spoil: Callable[[Study], Any], match: str) -> None:
    assert Z.unchanged(copy)["contents"]["decision"]["selected"]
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
        with pytest.raises(Blocked, match="changed in versions"):
            Z.unchanged(copy)
    original = Z.code_digest
    for step in ("prepare", "schedule", "job", "support", "recount"):
        monkeypatch.setattr(Z, "code_digest", lambda name, step=step: "0" if name == step else original(name))
        with pytest.raises(Blocked, match="changed in code"):
            Z.unchanged(copy)


def decided(s: Study, best: str) -> dict[str, Any]:
    """Freeze a synthetic Run 1 again whose best challenger is ``best``, so that the minimum follows from the rules."""
    path, old = s.layout.root / "decisions.json", read_json(s.layout.stages / "decisions.json")
    recount, record = read_json(s.layout.stages / "recount.json"), read_json(path)
    record["primary_scores"][best] = 0.99
    verdicts = {tuple(k.split(" - ")): v for k, v in record["comparisons"].items()}
    choice = D.select(verdicts, record["primary_scores"])
    record |= {"selection": choice, "selected": choice["selected"], "confirmation": D.confirmation_sets(
        choice["selected"], record["primary_scores"], verdicts, not record["fcunet_reason"])}
    write_json(path, record)
    write_receipt(s, "decisions", "evaluation", [s.layout.root / k for k in old["outputs"]], old["record"],
                  after=["draws"])
    write_receipt(s, "recount", "recount", [s.layout.root / "recount.json"], recount["record"],
                  after=["decisions", "draws"])
    (s.layout.root / G.MANIFEST).unlink()
    return Z.freeze(s)


def forged(path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    """Change the manifest or the authorization and give it a new digest, as a careful forger would."""
    record = read_json(path)
    if "contents" in record:
        change(record["contents"]["decision"])
        record["contents_sha256"] = json_sha256(record["contents"])
    else:
        change(record)
        record["sha256"] = json_sha256({k: v for k, v in record.items() if k != "sha256"})
    write_json(path, record)


def no_verdict(d: dict[str, Any]) -> None:
    d["fcunet"] = {"eligible": not d["fcunet"]["eligible"], "reason": "changed"}


FORGERIES: dict[str, Callable[[dict[str, Any]], Any]] = {
    "a dropped contrast": lambda d: d["confirmation"]["full"]["contrasts"].remove(["advanced", "diffusion"]),
    "another order": lambda d: d["confirmation"]["full"]["contrasts"].reverse(),
    "another winner": lambda d: d.update(selected="advanced" if d["selected"] != "advanced" else "diffusion"),
    "another claim": lambda d: d["claims"].update({"advanced - diffusion": "useful gain!"}),
    "other controls in the minimum": lambda d: d["confirmation"]["minimum"]["systems"].append("extra"),
    "other controls": lambda d: d["controls"].update(advanced=["ordinary"]),
    "another use of FCU-Net": no_verdict,
    "another rule": lambda d: d.update(rule="always the minimum")}


def test_nothing_of_the_decision_can_be_changed_before_the_confirmation(
        copy: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    """One change at a time, before and after the permission. The test files are closed: reading one would fail with
    another error, and the record of opened stacks stays absent."""
    s, c = copy, copy.confirmation
    decided(s, "ordinary")
    manifest, permission = s.layout.root / G.MANIFEST, c.layout.root / G.AUTHORIZATION
    good = manifest.read_bytes()
    locked = Z.lock(c, 1e6)

    def closed(match: str, error: type[Exception] = Blocked) -> None:
        for action in (lambda: run_prepare(c, WORKERS), lambda: job(c), lambda: E.run_post(c, WORKERS)):
            with pytest.raises(error, match=match):
                action()
        assert not (c.layout.accounting / "access").exists() and not c.layout.manifest.exists()

    for name, change in FORGERIES.items():
        forged(manifest, change)
        for action in (lambda: Z.unchanged(c), lambda: Z.lock(c, 1e6), lambda: Z.freeze(s),
                       lambda: G.authorize(c, PHRASE, locked)):
            with pytest.raises(Blocked, match="decision"):
                action()
        assert not permission.exists(), name
        manifest.write_bytes(good)
    # Fields beside the frozen contents, and contents whose digest was not renewed.
    for change in ({"confirmation": {}}, {"contents_sha256": "0"}):
        write_json(manifest, json.loads(good) | change)
        with pytest.raises(Blocked, match="of the manifest"):
            Z.lock(c, 1e6)
        manifest.write_bytes(good)

    # A second seed, another schedule or an earlier version, each with a digest that fits.
    for key, value in (("seeds", [0, 1]), ("plan", [4, 8]), ("experiment_id", "sf-bragg-rotated-v2"),
                       ("science_sha256", "0")):
        record = json.loads(good)
        record["contents"][key] = value
        write_json(manifest, record | {"contents_sha256": json_sha256(record["contents"])})
        with pytest.raises(Blocked, match=f"changed in {key}"):
            Z.lock(c, 1e6)
        manifest.write_bytes(good)

    G.authorize(c, PHRASE, locked)
    given = permission.read_bytes()
    assert G.authorize(c, PHRASE, Z.lock(c, 1e6)) == json.loads(given)               # a repeated call keeps the first
    for change in FORGERIES.values():
        forged(manifest, change)
        closed("changed after the authorization", G.ClosedData)
        # Even a permission that was made to fit the changed manifest.
        forged(permission, lambda a: a.update(manifest_sha256=sha256_file(manifest)))
        closed("decision|neither the full nor the minimum", (Blocked, G.ClosedData))
        manifest.write_bytes(good)
        permission.write_bytes(given)
    forged(permission, lambda a: a["locked"]["contrasts"].remove(["advanced", "diffusion"]))
    closed("neither the full nor the minimum", G.ClosedData)
    permission.write_bytes(given)
    write_json(permission, json.loads(given) | {"utc": "later"})
    closed("edited after it was given", G.ClosedData)
    permission.write_bytes(given)
    original = Z.code_digest
    monkeypatch.setattr(Z, "code_digest", lambda name: "0" if name == "prepare" else original(name))
    closed("changed in code")
    monkeypatch.setattr(Z, "code_digest", original)
    # The same decision written into the results of Run 1 with a valid receipt contradicts its own effects.
    path, old = s.layout.root / "decisions.json", read_json(s.layout.stages / "decisions.json")
    write_json(path, read_json(path) | {"selected": "advanced" if json.loads(good)["contents"]["decision"][
        "selected"] != "advanced" else "diffusion"})
    write_receipt(s, "decisions", "evaluation", [s.layout.root / k for k in old["outputs"]], old["record"],
                  after=["draws"])
    closed("contradicts the fixed rules|stale")


@pytest.mark.parametrize("absent", ["cutoff", "target", "recipe"])
def test_an_absent_choice_of_run_1_keeps_run_2_closed(copy: Study, absent: str) -> None:
    path = copy.layout.stages / "choices.json"
    record = read_json(path)
    if absent == "cutoff":
        record["record"]["cutoffs"]["ordinary-s0"].pop("F")
    elif absent == "target":
        record["record"]["targets"].pop("Z")
    else:
        record["record"].pop("recipe")
    write_json(path, record)
    with pytest.raises(RuntimeError, match="did not freeze"):
        E.choices_of(copy)
    with pytest.raises(Blocked, match="did not freeze"):
        Z.lock(copy.confirmation, 1e6)


# --------------------------------------------------------------------------------- the job scripts, a fake scheduler


def simulated(s: Study, home: Path, root: Path, events: dict[str, Any]) -> tuple[Simulation, dict[str, str]]:
    """A scheduler for this copy of Run 1, and the environment of its launcher: one-hour sessions, its own report."""
    config = yaml.safe_load((home / "rotated_smoke.yaml").read_text()) | {"package": str(s.package)}
    config["resources"]["session_hours"] = 1.0
    path = root / "rotated.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    slurm = Simulation(root / "slurm", events, DEVICE, torch.get_num_threads())
    return slurm, {"BRAGG_ROTATED_CONFIG": str(path), "BRAGG_SPOTIFLOW_RUNS": str(s.layout.root.parent)}


def again(slurm: Simulation, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """The same command once more. Until the scheduler has closed the last job, it only asks to be repeated."""
    for _ in range(3):
        out = slurm.launch("compare", environment)
        if "run the same command again" not in out.stderr and "no final accounting yet" not in out.stderr:
            break
    assert out.returncode == 0, out.stdout + out.stderr
    return out


def unfinished(s: Study, systems: Sequence[str]) -> None:
    """Undo these fits and everything after them."""
    for system in systems:
        shutil.rmtree(s.layout.fit_dir(system, 0))
        forget(s, f"fit-{system}-s0", f"proposals-{system}-s0", f"scored-{system}-s0")
    forget(s, "latency", "choices", "draws", "decisions", "recount", "report")
    (s.layout.root / G.MANIFEST).unlink()


def same_fits(s: Study, reference: Study, systems: Sequence[str]) -> None:
    """The continued fits equal those of the reference: weights, losses and delivered frames."""
    for system in systems:
        a, b = (read_json(x.layout.fit_dir(system, 0) / "done.json") for x in (s, reference))
        assert a["final"] == b["final"] and a["streams"] == b["streams"], system
        a, b = (pd.read_parquet(x.layout.fit_dir(system, 0) / "trace.parquet")[["update", "loss"]]
                for x in (s, reference))
        assert a.equals(b) and a["update"].tolist() == list(range(9))


def test_the_real_scripts_continue_over_sessions_and_stop_at_another_failure(done: Finished, copy: Study,
                                                                             tmp_path: Path) -> None:
    """Deadline, early signal to the whole job, late accounting, a crash, the repeated command and the CPU evaluation.

    Only the scheduler is simulated. Every job is `slurm/rotated_*.sbatch` as the launcher starts it.
    """
    fits = ("ordinary", "diffusion", "advanced")
    unfinished(copy, fits)
    slurm, environment = simulated(copy, done.home, tmp_path, {
        "1": {"event": "deadline", "fit": ["ordinary", 0]}, "2": {"event": "signal", "fit": ["diffusion", 0]},
        "3": {"event": "crash", "fit": ["advanced", 0]}})
    first = slurm.launch("compare", environment)
    text, jobs = first.stdout + first.stderr, slurm.jobs()
    assert [(j["gpus"], j["code"]) for j in jobs] == [(1, 75), (1, 75), (1, 1)], text
    assert first.returncode == 2 and text.count("next session") == 2 and "exit code 1" in text
    pause = read_json(copy.layout.accounting / P.LAST_PAUSE)
    assert "signal" in pause["reason"] and pause["next_session"] and pause["job"] == "1002"
    for j in jobs:
        # srun passes the script to bash, so only the option counts; one GPU, and the environment of the token.
        assert "--signal=USR1@150" in j["options"] and "--gpus=1" in j["options"] and j["limit"] <= 3600
    again(slurm, environment)
    jobs = slurm.jobs()
    assert [(j["gpus"], j["code"]) for j in jobs[3:]] == [(1, 0), (0, 0)] and "post" in jobs[4]["script"]
    same_fits(copy, done.study, fits)
    # Finished updates are never repeated: every start is the last saved state.
    for system, updates in (("ordinary", [0, 8]), ("diffusion", [0, 3]), ("advanced", [0, 2])):
        starts = [json.loads(x) for x in (copy.layout.fit_dir(system, 0) / "starts.jsonl").read_text().splitlines()]
        assert starts[0]["update"] == updates[0] and starts[1]["update"] >= 2 and len(starts) == 2, (system, starts)
    # Every session is charged once, with its own reservation, and the last request still fits what they left.
    from bragg_spotiflow.roundb import budget as B

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PATH", f"{slurm.root / 'bin'}:{os.environ['PATH']}")
        patch.setenv("SIMULATED_SLURM", str(slurm.root))
        assert len(B.balance(copy.layout.budget, 28800, B.Scheduler())["open"]) == 1       # the last record is late
        balance = B.balance(copy.layout.budget, 28800, B.Scheduler())
    gpu = [j for j in jobs if j["gpus"]]
    assert balance["open"] == [] and len(balance["attempts"]) == len({a["token"] for a in balance["attempts"]}) == 4
    assert balance["charged"] == pytest.approx(sum(j["elapsed"] for j in gpu), abs=8)
    used = 0.0
    for j in gpu:
        assert j["limit"] <= 28800 - 300 - used
        used += j["elapsed"]
    assert read_json(copy.layout.root / "recount.json")["problems"] == []
    assert (tmp_path / copy.cfg["experiment_id"] / "report.md").is_file() and Z.unchanged(copy)
    count = len(jobs)
    last = slurm.launch("compare", environment)
    assert last.returncode == 0 and "complete" in last.stdout and len(slurm.jobs()) == count


def test_the_batch_chain_runs_the_same_scripts(done: Finished, copy: Study, tmp_path: Path) -> None:
    """One GPU job that Slurm stops early: the evaluation behind it never starts, and the same command finishes."""
    unfinished(copy, ["advanced"])
    slurm, environment = simulated(copy, done.home, tmp_path, {"1": {"event": "signal", "fit": ["advanced", 0]}})
    environment |= {"GPU_QOS": "shared", "CPU_QOS": "regular"}
    first = slurm.launch("compare", environment)
    assert first.returncode == 0, first.stdout + first.stderr
    gpu, post = slurm.jobs()
    assert "--signal=B:USR1@150" in gpu["directives"] and post["after"] == str(gpu["id"])
    assert not any(x.startswith("--signal") for x in gpu["options"]) and "--gpus=1" in gpu["options"]
    slurm.drain()
    assert [(j["state"], j["code"]) for j in slurm.jobs()] == [("FAILED", 75), ("CANCELLED", None)]
    assert "paused" in Path(gpu["out"].replace("%x", gpu["name"]).replace("%j", str(gpu["id"]))).read_text()
    again(slurm, environment)
    slurm.drain()
    assert [j["code"] for j in slurm.jobs()[2:]] == [0, 0]
    same_fits(copy, done.study, ["advanced"])
    assert read_json(copy.layout.root / "recount.json")["problems"] == []


# ------------------------------------------------------------------------------------ Run 2 with the test families open


def confirmed_run(c: Study, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """All steps of a confirmation in which every search for a cutoff or a recipe fails the test."""
    def never(*_: Any, **__: Any) -> None:
        pytest.fail("the confirmation searched for a cutoff or a recipe")

    run_prepare(c, WORKERS)
    assert job(c) == 0
    with monkeypatch.context() as patch:
        for owner, names in ((SC, ("recipe_rows", "choose_recipe", "validation_cutoffs")), (RC, ("best_cutoff",)),
                             (TB.Ranked, ("real_cutoff",))):
            for name in names:
                patch.setattr(owner, name, never)
        # In this process, because spawned workers would import the original functions.
        patch.setattr(E, "decode_pool", Here)
        patch.setattr(SC, "decode_pool", Here)
        patch.setattr(RC, "ProcessPoolExecutor", Here)
        return E.run_post(c, WORKERS)


def test_a_full_confirmation_keeps_every_threshold_whatever_the_scores_are(
        done: Finished, copy: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    c = copy.confirmation
    locked = Z.lock(c, 1e6)
    assert locked["kind"] == "full" and len(locked["contrasts"]) == 10
    G.authorize(c, PHRASE, locked)
    open_test_families(done.home)
    record = confirmed_run(c, monkeypatch)
    assert list(record["comparisons"]) == [" - ".join(x) for x in locked["contrasts"]]
    assert record["intervals"].startswith("simultaneous") and record["scope"] == f"{ONE_SEED} {SAME_WEIGHTS}"
    one_seed(c)
    frozen = E.choices_of(c)["cutoffs"]

    def counts() -> pd.DataFrame:
        t = pd.read_parquet(c.layout.scored / "counts.parquet")
        for x in t.itertuples():
            assert x.cutoff == frozen[f"{x.system.removesuffix('-raw')}-s{x.seed}"][x.scope[0]]
        return t.set_index(["system", "seed", "scope"])

    before = counts()
    exported = {p.name: set(pd.read_parquet(p).columns) for p in (c.package / "tables").glob("*.parquet")}
    assert exported and not any("best" in x for v in exported.values() for x in v)
    assert not any("best_on_this_run" in p.read_text() for p in c.layout.scored.glob("*.json"))
    # A finished confirmation is never opened again.
    files = {k: hashes(getattr(c.layout, k)) for k in ("proposals", "scored", "stages")}
    assert L.finished(c) == {"prepare": True, "gpu": True, "post": True}
    monkeypatch.setattr(Job, "unit", lambda self, u: pytest.fail(f"{u['unit']} ran again"))
    assert job(c) == 0 and E.run_post(c, WORKERS)["utc"] == record["utc"]
    assert {k: hashes(getattr(c.layout, k)) for k in files} == files
    # Other scores on the test frames change what is found, and no threshold. Doubling is exact, so the order stays.
    path = SC.paths(c, "ordinary", 0)["proposals"]
    old, t = read_json(c.layout.stages / "proposals-ordinary-s0.json"), pd.read_parquet(path)
    t.assign(score=t["score"] * 2).to_parquet(path)
    write_receipt(c, "proposals-ordinary-s0", "inference", [path], old["record"], after=["protocol"])
    forget(c, "scored-ordinary-s0", "draws", "decisions", "recount", "report")
    with monkeypatch.context() as patch:
        patch.setattr(E, "decode_pool", Here)
        patch.setattr(SC, "decode_pool", Here)
        E.run_post(c, WORKERS)
    after = counts()
    moved = [("ordinary", 0, "Z"), ("ordinary", 0, "F")]
    assert (after.loc[moved, "detections"] != before.loc[moved, "detections"]).any()
    other = before.index.difference(after.query("system in ('ordinary', 'ordinary-raw') and seed == 0").index)
    assert after.loc[other].equals(before.loc[other])


def test_the_confirmation_opens_the_test_families_once_after_permission(
        done: Finished, monkeypatch: pytest.MonkeyPatch) -> None:
    """The minimum confirmation from the refusal to its report; the last test, because it opens the files."""
    c = done.study.confirmation
    with pytest.raises(G.ClosedData, match="not authorized"):
        run_prepare(c, WORKERS)
    with pytest.raises(G.ClosedData, match="needs --authorize"):
        G.authorize(c, "please", {})
    assert not (c.layout.root / G.AUTHORIZATION).exists() and not (c.layout.accounting / "access").exists()
    with pytest.raises(Blocked, match="stays exploratory"):
        Z.lock(c, 1.0)
    # The numbers are meaningless, so ordinary DETR is made the best challenger; the minimum follows by the rules.
    sets = decided(done.study, "ordinary")["contents"]["decision"]["confirmation"]
    whole = Z.lock(c, P.forecast(c, (0, 0), "confirm")["with_margin"])
    assert whole["kind"] == "full" and len(whole["contrasts"]) == 10
    locked = Z.lock(c, whole["needed_seconds"] - 1e-3)
    contrasts = [["ordinary", "spotiflow"], ["spotiflow", "fcunet"], ["ordinary", "fcunet"]]
    assert locked["kind"] == "minimum" and locked["contrasts"] == sets["minimum"]["contrasts"] == contrasts
    before = hashes(done.study.layout.fits)
    open_test_families(done.home)
    G.authorize(c, PHRASE, locked)
    record = confirmed_run(c, monkeypatch)
    assert not list(c.layout.scored.glob("*recipes*"))
    assert receipt(c, "fcunet-list")["record"]["recipe"] == receipt(done.study, "choices")["record"]["recipe"]
    rows = [json.loads(x) for p in (c.layout.accounting / "access").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert rows and {r["role"] for r in rows} == {"test"}
    assert hashes(done.study.layout.fits) == before and not any(c.layout.fits.glob("*/*"))     # nothing was trained
    assert list(record["comparisons"]) == [" - ".join(x) for x in contrasts]
    assert {p.stem for p in c.layout.proposals.glob("*.parquet")} == {
        f"{k}_primary" for k in ("ordinary-s0", "spotiflow-s0", "fcunet-s0")}
    assert read_json(c.layout.root / "recount.json")["problems"] == []
    assert receipt(c, "choices") is None                                 # recipes and cutoffs come from Run 1
    text = (c.package / "report.md").read_text()
    assert "frozen confirmation" in text and f"{ONE_SEED} {SAME_WEIGHTS}" in text[:text.index("## Decision")]
    one_seed(c)
    # With the test families open, Run 1 still cannot reach them, and a changed Run 1 closes them again.
    with pytest.raises(G.ClosedData, match="closed roles"):
        G.RotatedGuard(c.root("rotated_main"), pd.read_parquet(c.layout.manifest / "allowed_eligible.parquet"), None,
                       done.study.roles)
    forged(done.study.layout.root / G.MANIFEST, FORGERIES["a dropped contrast"])
    with pytest.raises(G.ClosedData, match="changed after the authorization"):
        run_prepare(c, WORKERS)
