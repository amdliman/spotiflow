"""Round 2 guards: label-free inference, digests, test lock, split membership, budget cap, overlays and launcher."""

from __future__ import annotations

import copy
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from round2_helpers import synthetic_split, tiny_settings

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import PROJECT_ROOT, sha256_file, write_json
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS, frame_table_sha256
from bragg_spotiflow.model import build_model
from bragg_spotiflow.round2 import evaluate as EVAL
from bragg_spotiflow.round2 import scoring as SC
from bragg_spotiflow.round2.figures import classify
from bragg_spotiflow.round2.ledger import authorized_hours, ledger_event, used_seconds
from bragg_spotiflow.round2.network import strength_head
from bragg_spotiflow.round2.settings import load_settings, round2_sha256
from bragg_spotiflow.round2.sources import check_membership
from bragg_spotiflow.round2.training import predict

RADII = {1: 2.5, 2: 5.1, 4: 10.2}


@pytest.fixture(scope="module", autouse=True)
def _threads() -> Iterator[None]:
    # Restored afterwards: the v2 tests run in the same process and one of them depends on the thread count.
    before = torch.get_num_threads()
    torch.set_num_threads(8)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def run(cfg: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A saved untrained checkpoint, its predictions on synthetic validation frames, and the files the lock reads."""
    s = tiny_settings(cfg, tmp_path_factory.mktemp("run"))
    data = synthetic_split(6, 3, prefix="v")
    model, _ = build_model(s.v2, "random", 0)
    head = strength_head(int(model._backbone.out_channels_list[0]), int(s.r2["strength"]["hidden"]), 0)
    path = s.layout.fits / "E2-s0" / "epochs" / "e001.pt"
    path.parent.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "head": head.state_dict()}, path)
    write_json(s.layout.root / "training.json", {"seeds": {"0": {"checkpoints": {"E2": {
        "common": {"tag": "e001", "sha256": sha256_file(path)}}}}}})
    write_json(s.layout.plan_path, {"seeds": [0]})
    test = synthetic_split(6, 4, prefix="x").frames.assign(split="test")
    s.layout.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([data.frames.assign(split="validation"), test]).to_parquet(s.layout.manifest_path)
    ckpts = EVAL.checkpoints(s)
    EVAL.predict_split_all(s, ckpts, "validation", data, "cpu", 2)
    return {"s": s, "data": data, "ckpts": ckpts, "model": model.eval(), "head": head.eval(), "path": path}


def test_inference_uses_no_reference_information(run: dict[str, Any]) -> None:
    s, data = run["s"], run["data"]
    saved = pd.read_parquet(EVAL.prediction_path(s, "E2-s0-e001", "validation"))
    # Other labels, strengths and rejected sites; everything the network and the decoder return must stay the same.
    other = copy.copy(data)
    object.__setattr__(other, "references", data.references.assign(row=5.0, col=5.0, I_G=1e6, z=99.0))
    object.__setattr__(other, "ignore", data.ignore.iloc[:0])
    again = predict(s, run["model"], run["head"], other, "cpu", None, at_references=True)
    pd.testing.assert_frame_equal(again["candidates"].reset_index(drop=True), saved.drop(columns="I_G_hat"))
    np.testing.assert_allclose(saved["I_G_hat"], 0.5 * saved["u_hat"].astype(np.float64) ** 4, rtol=1e-6)  # s = 0.5
    assert not {"I_G", "z", "ref", "tp"} & set(saved.columns)
    assert len(saved) and np.isfinite(saved["u_hat"]).all() and (saved["u_hat"] >= 0).all()


def test_changed_checkpoint_or_table_is_refused(run: dict[str, Any], tmp_path: Path) -> None:
    s, row = run["s"], run["ckpts"].iloc[0].to_dict()
    EVAL.load_model(s, row, "cpu")
    copy_path = tmp_path / "other.pt"
    copy_path.write_bytes(run["path"].read_bytes() + b"0")
    with pytest.raises(RuntimeError, match="recorded digest"):
        EVAL.load_model(s, row | {"path": str(copy_path)}, "cpu")
    table = EVAL.prediction_path(s, row["id"], "validation")
    original, meta = table.read_bytes(), table.with_suffix(".json")
    refs = MT.reference_table(run["data"].references, run["data"].frames, 0.75, 0.10, RADII)
    EVAL.load_events(s, row["id"], "validation", refs)
    try:
        pd.read_parquet(table).assign(logit=0.0).to_parquet(table)
        with pytest.raises(RuntimeError, match="sidecar"):
            EVAL.load_events(s, row["id"], "validation", refs)
    finally:
        table.write_bytes(original)
    # A finished prediction is reused, not repeated.
    before = meta.stat().st_mtime_ns
    EVAL.predict_split_all(s, run["ckpts"], "validation", run["data"], "cpu", 1)
    assert meta.stat().st_mtime_ns == before


def test_test_split_needs_the_lock_and_the_lock_cannot_drift(run: dict[str, Any]) -> None:
    s, ckpts = run["s"], run["ckpts"]
    with pytest.raises(PermissionError, match="lock"):
        EVAL.predict_split_all(s, ckpts, "test", run["data"], "cpu", 1)
    selection = EVAL.select(s, ckpts, run["data"])
    cuts = selection["cutoffs"]["E2-s0-e001"]
    assert set(cuts) == set(SC.POLICIES) and cuts["weak_cap"]["fp_per_frame"] <= 50
    lock = EVAL.write_lock(s, ckpts, selection)
    assert EVAL.write_lock(s, ckpts, EVAL.select(s, ckpts, run["data"])) == lock        # selection is reproducible
    changed = copy.deepcopy(selection)
    changed["cutoffs"]["E2-s0-e001"]["f1"]["cutoff"] += 0.1
    with pytest.raises(RuntimeError, match="cutoffs"):
        EVAL.write_lock(s, ckpts, changed)
    # Figure frames come from the manifest alone and only from the test split.
    assert lock["test_figure_frames"] and all(f.startswith("x") for f in lock["test_figure_frames"])


def test_overlay_counts_equal_scores(run: dict[str, Any]) -> None:
    s, data = run["s"], run["data"]
    refs = MT.reference_table(data.references, data.frames, 0.75, 0.10, RADII)
    ev = EVAL.load_events(s, "E2-s0-e001", "validation", refs)
    cutoff = float(ev["logit"].quantile(0.5))
    counts = SC.frame_counts(ev, refs, data.frames, cutoff)
    for f in range(len(data.frames)):
        cand = {k: ev.loc[ev["frame"] == f, k].to_numpy() for k in ("logit", "refined_row", "refined_col")}
        got = classify(cand, refs.loc[refs["frame"] == f, ["row", "col"]].to_numpy(), cutoff)
        assert [len(got[k]) for k in ("TP", "FP", "FN")] == counts.loc[f, ["tp", "fp", "fn"]].astype(int).tolist()


def test_split_membership_problems_are_found() -> None:
    f = pd.concat([synthetic_split(6, i, prefix=p).frames.assign(split=k) for i, (p, k) in enumerate(
        (("t", "train"), ("v", "validation"), ("x", "test")))], ignore_index=True)
    f = f.assign(**{c: "" for c in MANIFEST_HASH_COLUMNS if c not in f}).sort_values("frame_id")
    record = {"split_sha256": frame_table_sha256(f, MANIFEST_HASH_COLUMNS),
              "manifest_sha256": frame_table_sha256(f, list(f.columns))}
    expected = {"split_sha256": None, "manifest_sha256": None, "frames": {}, "families": {}}
    assert check_membership(f, record, expected) == []
    moved = f.assign(family_id=np.where(f["frame_id"] == "t000|0", "vF0", f["family_id"]))
    assert any("famil" in p for p in check_membership(moved, record, expected))
    assert check_membership(f, record | {"split_sha256": "0"}, expected)
    assert check_membership(f, record, expected | {"split_sha256": "0"})
    assert check_membership(f, record, expected | {"frames": {"train": 7}})


def test_gpu_cap_changes_only_by_authorization(cfg: dict[str, Any], tmp_path: Path) -> None:
    s = tiny_settings(cfg, tmp_path)
    assert authorized_hours(s) == 3.0 and used_seconds(s) == 0
    (s.layout.root / "authorization.jsonl").write_text('{"gpu_hours": 4.0}\n{"gpu_hours": 6.5}\n')
    assert authorized_hours(s) == 6.5
    ledger_event(s, "7", "start", 100.0)
    ledger_event(s, "7", "end", 460.0)
    assert used_seconds(s) == 360
    # A different cap is the same experiment; any other changed setting is not.
    base = round2_sha256(s)
    s.r2["budget"]["gpu_hours"] = 9
    assert round2_sha256(s) == base
    s.r2["strength"]["power"] = 0.5
    assert round2_sha256(s) != base


def test_round2_never_writes_into_v2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = (PROJECT_ROOT / "configs" / "round2.yaml").read_text()
    s = load_settings()
    assert s.layout.root != s.layout.source and s.layout.source not in s.layout.root.parents
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace(f"experiment_id: {s.r2['experiment_id']}", f"experiment_id: {s.layout.source.name}", 1))
    with pytest.raises(ValueError, match="v2 run"):
        load_settings(bad)


# ---------------------------------------------------------------------------------------------------------------------
# Launcher with stand-ins for Slurm (nothing reaches the real scheduler)
# ---------------------------------------------------------------------------------------------------------------------

LAUNCHER = PROJECT_ROOT / "slurm" / "launch_round2.sh"


def launch(tmp: Path, *args: str, reject: str = "") -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the launcher with fake ``sbatch``/``squeue``; returns the process and the submitted command lines."""
    bin_dir, log = tmp / "bin", tmp / "submitted.txt"
    bin_dir.mkdir(exist_ok=True)
    log.write_text("")
    (bin_dir / "sbatch").write_text(f"""#!/bin/bash
if [[ "$1" == --test-only ]]; then
    if [[ -n "{reject}" && "$*" == *"{reject}"* ]]; then echo "rejected" >&2; exit 1; fi
    exit 0
fi
echo "$*" >> "{log}"
echo "$(( 1000 + $(wc -l < "{log}") ))"
""")
    (bin_dir / "squeue").write_text("#!/bin/bash\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env = os.environ | {"PATH": f"{bin_dir}:{os.environ['PATH']}", "BRAGG_SPOTIFLOW_RUNS": str(tmp / "runs"),
                        "GPU_ACCOUNT": "test_g", "SBATCH_ACCOUNT": "test", "SITE_ENV": str(tmp / "none")}
    res = subprocess.run(["bash", str(LAUNCHER), *args], env=env, capture_output=True, text=True, timeout=300)
    return res, log.read_text().splitlines()


def test_launcher_dry_run_shows_the_chain_and_leaves_no_trace(tmp_path: Path) -> None:
    res, sent = launch(tmp_path, "all", "--dry-run")
    assert res.returncode == 0, res.stderr
    lines = [x for x in res.stderr.splitlines() if x.startswith("sbatch")]
    assert [("audit" in lines[0]), ("round2_gpu.sbatch" in lines[1]), ("evaluate" in lines[2])] == [True] * 3
    assert "-t 03:00:00" in lines[1] and "--gpus=1" in lines[1] and "GPU_SECONDS=10800" in lines[1]
    assert "afterok" not in lines[0] and "afterok" in lines[1] and "afterok" in lines[2]
    assert not sent and not list((tmp_path / "runs").rglob("*.*"))


def test_launcher_resume_stays_within_the_cap(tmp_path: Path) -> None:
    root = tmp_path / "runs" / load_settings().r2["experiment_id"]
    res, sent = launch(tmp_path, "resume")
    assert res.returncode == 2 and "audit" in res.stderr and not sent
    write_json(root / "audit" / "audit.json", {})
    res, sent = launch(tmp_path, "resume")
    assert res.returncode == 2 and "nothing to resume" in res.stderr and not sent
    write_json(root / load_settings().layout.plan_path.name, {})
    (root / "gpu_ledger.jsonl").write_text('{"run": "1", "event": "start", "time": 0}\n'
                                           '{"run": "1", "event": "end", "time": 7200}\n')
    res, sent = launch(tmp_path, "resume", reject="round2_cpu.sbatch")       # the second request is not acceptable
    assert res.returncode != 0 and not sent
    res, sent = launch(tmp_path, "resume")
    assert res.returncode == 0, res.stderr
    assert "-t 01:00:00" in sent[0] and "GPU_SECONDS=3600" in sent[0] and "afterok:1001" in sent[1]
    (root / "gpu_ledger.jsonl").write_text('{"run": "1", "event": "start", "time": 0}\n'
                                           '{"run": "1", "event": "end", "time": 10000}\n')
    res, sent = launch(tmp_path, "resume")
    assert res.returncode == 2 and "--gpu-hours" in res.stderr and not sent
    res, sent = launch(tmp_path, "resume", "--gpu-hours", "4")
    assert res.returncode == 0 and "GPU_SECONDS=4400" in sent[0]
    assert '"gpu_hours": 4.0' in (root / "authorization.jsonl").read_text()
