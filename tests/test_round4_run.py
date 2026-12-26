"""Locks and barriers, frozen decisions, receipts, exact resume and early stops, the auxiliary arms and the budget."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from round4_helpers import tiny_fit_data, tiny_round4

from bragg_spotiflow.config import sha256_file, write_json
from bragg_spotiflow.round4 import accounting, smoke
from bragg_spotiflow.round4.data import ProbeBank, split_tables
from bragg_spotiflow.round4.lock import frozen, verify_lock, write_lock
from bragg_spotiflow.round4.settings import arm_spec, load_settings, receipt, require_open, write_receipt
from bragg_spotiflow.round4.training import Arm, checkpoint_at, loader, run_fit


def test_the_test_split_stays_closed_before_the_lock(tmp_path: Path) -> None:
    s = tiny_round4(tmp_path)
    for call in (lambda: require_open(s, "test"), lambda: split_tables(s, "test"),
                 lambda: ProbeBank.load(s, "test", None), lambda: verify_lock(s)):
        with pytest.raises(PermissionError):
            call()
    with pytest.raises(PermissionError):
        require_open(s, "withheld")


def test_a_stale_or_tampered_lock_is_refused(tmp_path: Path) -> None:
    s = tiny_round4(tmp_path)
    checkpoint = s.layout.root / "fits" / "a.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    write_json(s.layout.protocol_path, {"identity_sha256": "0" * 64})
    content = {"checkpoints": {"M0-s0": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)}}}
    write_lock(s, content)
    write_lock(s, content)                                      # a repeated invocation is harmless
    assert verify_lock(s)["content"]["checkpoints"]
    with pytest.raises(RuntimeError):
        write_lock(s, content | {"extra": 1})
    changed = tiny_round4(tmp_path)
    changed.r4["decision"]["min_gain"] = 0.02
    with pytest.raises(PermissionError, match="configuration"):
        verify_lock(changed)
    checkpoint.write_bytes(b"other weights")
    with pytest.raises(PermissionError, match="checkpoint"):
        verify_lock(s)


def test_decisions_are_frozen_and_receipts_notice_changes(tmp_path: Path) -> None:
    s = tiny_round4(tmp_path)
    frozen(s.layout.parent_path, {"parent": "M3"})
    assert frozen(s.layout.parent_path, {"parent": "M3"})["parent"] == "M3"
    with pytest.raises(RuntimeError):
        frozen(s.layout.parent_path, {"parent": "M4"})
    out = s.layout.root / "out.bin"
    out.write_bytes(b"1234")
    write_receipt(s, "unit", "export", [out])
    assert receipt(s, "unit", hashes=True) is not None
    out.write_bytes(b"4321")
    assert receipt(s, "unit") is not None and receipt(s, "unit", hashes=True) is None
    out.write_bytes(b"12")
    assert receipt(s, "unit") is None


def test_an_interrupted_fit_resumes_bit_identically(tmp_path: Path) -> None:
    whole, parts = tiny_round4(tmp_path / "a"), tiny_round4(tmp_path / "b")
    spec = arm_spec(whole, "M4")
    done = run_fit(whole, "M4", spec, 0, tiny_fit_data(whole), "cpu")
    data = tiny_fit_data(parts)
    paused = run_fit(parts, "M4", spec, 0, data, "cpu", max_updates=3)
    assert paused["status"] == "paused" and paused["update"] == 3
    with pytest.raises(RuntimeError, match="no checkpoint"):
        checkpoint_at(parts, "M4", 0, 2)
    resumed = run_fit(parts, "M4", spec, 0, data, "cpu")
    assert resumed["status"] == done["status"] == "complete" and resumed["orders"] == done["orders"]
    a, b = (torch.load(checkpoint_at(s, "M4", 0, 2), map_location="cpu", weights_only=False) for s in (whole, parts))
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert all(torch.equal(v, b["head"][k]) for k, v in a["head"].items())
    assert (parts.layout.fits / "M4-s0" / "captures" / "e002.npz").is_file()
    assert run_fit(parts, "M4", spec, 0, data, "cpu") == resumed            # a finished fit is not repeated


def test_a_screened_fit_continues_exactly_to_the_confirmation_epoch(tmp_path: Path) -> None:
    whole, staged = tiny_round4(tmp_path / "a"), tiny_round4(tmp_path / "b")
    spec = arm_spec(whole, "M3")
    run_fit(whole, "M3", spec, 0, tiny_fit_data(whole), "cpu")
    data = tiny_fit_data(staged)
    screened = run_fit(staged, "M3", spec, 0, data, "cpu", stop_epoch=1)
    assert screened["status"] == "complete" and screened["epochs_completed"] == 1
    early = checkpoint_at(staged, "M3", 0, 1)
    before = sha256_file(early)
    assert run_fit(staged, "M3", spec, 0, data, "cpu", stop_epoch=1) == screened          # the screen is not repeated
    confirmed = run_fit(staged, "M3", spec, 0, data, "cpu", stop_epoch=2)
    assert confirmed["epochs_completed"] == 2 and sha256_file(early) == before
    a, b = (torch.load(checkpoint_at(s, "M3", 0, 2), map_location="cpu", weights_only=False) for s in (whole, staged))
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    history = (staged.layout.fits / "M3-s0" / "history.csv").read_text().splitlines()
    assert [row.split(",")[0] for row in history[1:]] == ["1", "2"]


@pytest.mark.parametrize("arm,term", [("M6", "coverage"), ("M7", "consistency")])
def test_an_auxiliary_arm_trains_its_term(tmp_path: Path, arm: str, term: str) -> None:
    s = tiny_round4(tmp_path)
    spec = arm_spec(s, arm, parent="M3")
    data = tiny_fit_data(s, levels=spec["levels"])
    assert spec[term] and spec["condition"] == "angle_probe"
    n = len(data.train)
    if term == "consistency":
        ref, target = np.tile([100, 90], (n, 1)).astype(np.int16), np.tile([100.4, 89.7], (n, 1)).astype(np.float32)
        data.train.teacher = {"offsets": np.arange(n + 1), "ref": ref, "target": target, "mask": np.full(n, 2**25 - 1)}
    else:
        data.train.coverage = np.random.default_rng(0).integers(0, 4, (n, 256, 256)).astype(np.uint8)
    model = Arm(s, spec, 0, 4, "cpu", data.probes, np.ones(4))
    batch = next(iter(loader(s, data.train, [0, 1], "cpu")))
    assert model.step([batch], 0)[term] > 0
    assert model.gradient_norms(batch)[f"grad_{term}"] > 0


def test_the_gpu_smoke_gate_runs_once_and_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_round4(tmp_path)
    calls: list[list[str]] = []
    status = [0]

    def run(command: list[str], env: dict[str, str], **_: object) -> subprocess.CompletedProcess[str]:
        assert env["BRAGG_ROUND4_CONFIG"] == "smoke.yaml"
        calls.append(command)
        return subprocess.CompletedProcess(command, status[0])

    monkeypatch.setattr(smoke, "make_smoke", lambda s, device: {"BRAGG_ROUND4_CONFIG": "smoke.yaml"})
    monkeypatch.setattr(smoke.subprocess, "run", run)
    assert smoke.gpu_gate(s, "cpu") is None and not calls
    assert smoke.gpu_gate(s, "cuda") == smoke.gpu_gate(s, "cuda") and len(calls) == 1          # a pass is remembered
    assert calls[0][-3:] == ["run-gpu", "--device", "cuda"]
    s.r4["decision"]["min_gain"], status[0] = 0.02, 1                  # another experiment, and it fails
    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"gpu_smoke\.log"):       # a failure is never remembered
            smoke.gpu_gate(s, "cuda")
    assert len(calls) == 3


def test_walltime_request_and_slurm_parsing(tmp_path: Path) -> None:
    s = replace(load_settings(), layout=tiny_round4(tmp_path).layout)     # the production schedule, empty run folder
    budget = accounting.forecast(s, accounting.prior_timing(), int(s.r4["resources"]["train_frames"]))
    assert budget["expected_gpu_hours"] <= budget["worst_gpu_hours"] <= 4          # the protocol fits its budget
    request = accounting.request_seconds(s)
    assert request["seconds"] == 4 * 3600 >= request["worst"] * 3600                # and can never exceed it
    assert accounting.request_seconds(s, 3.0)["seconds"] == 3 * 3600
    s.layout.root.mkdir(parents=True, exist_ok=True)
    (s.layout.root / "authorization.jsonl").write_text('{"gpu_hours": 5}\n')
    assert accounting.ceiling_hours(s) == 5
    assert accounting.cpu_seconds("1-02:03:04") == 93784 and accounting.cpu_seconds("03:04.500") == 184.5
    log = tmp_path / "util.csv"
    log.write_text("t, 0, 10, 1\nt, 100, 30, 1\nt, 90, 20, 1\nt, [N/A], 0, 0\n")
    use = accounting.utilization(log)
    assert use["samples"] == 3 and use["idle_fraction"] == pytest.approx(1 / 3) and use["peak_memory_MiB"] == 30
