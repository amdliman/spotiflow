"""Calibration, the frozen training plan and the GPU training job of one seed.

Calibration runs once, on the allocated GPU: update and panel times, then the gradient comparison of the three arms on
identical batches after a short shared E4 warm-up. It stops the workflow if a gradient is broken or not finite, and
reports small effects as they are. The plan gives all six fits the same number of epochs: the largest number that fits
the GPU ceiling. If that is below ``min_epochs`` nothing is trained and the required hours are reported.

.. code-block:: python

    run_calibration(s, "cuda", job_start=t0)
    run_training(s, seed=0, device="cuda", job_start=t0, job_end=t1, workers=16)
"""

from __future__ import annotations

import itertools
import json
import math
import os
import socket
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import Executor
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round2.ledger import ledger_event
from bragg_spotiflow.round2.network import forward_shared
from bragg_spotiflow.round2.plan import acquire_lock, release_lock
from bragg_spotiflow.round2.training import atomic_parquet, atomic_torch_save
from bragg_spotiflow.round3.objective import (
    base_weight,
    multiplier,
    normalized_weight,
    round3_denominators,
    round3_loss,
)
from bragg_spotiflow.round3.predict import load_checkpoint, spotiflow_table
from bragg_spotiflow.round3.settings import ARMS, Settings, round3_sha256, utc
from bragg_spotiflow.round3.training import (
    Arm,
    TrainingData,
    load_training_data,
    loader,
    panel_point,
    run_arm,
    training_digest,
)
from bragg_spotiflow.train import configure_determinism, decode_pool, epoch_order

REGIONS = ("q1_strongest", "q2", "q3", "q4_weakest", "positive_unranked", "background")


class BrokenGradients(RuntimeError):
    """A gradient is not finite, or a weighting arm does not change the loss as defined."""


class InfeasibleBudget(RuntimeError):
    """The GPU ceiling cannot pay for ``min_epochs`` common epochs of all six fits; nothing was trained."""


# ---------------------------------------------------------------------------------------------------------------------
# Gradient diagnostics
# ---------------------------------------------------------------------------------------------------------------------


def gradient_diagnostics(s: Settings, model: torch.nn.Module, batches: list[Mapping[str, torch.Tensor]], device: str
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weight and gradient of E5 and E6 relative to E4 on the same batches and the same network state.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Per batch and arm: weight redistributed, gradient norms on the shared features of the E4 heatmap term, the
        flow term and the change from E4, their ratios and cosine. Per batch, arm and region (strength quartile of the
        nearest center, other positive pixels, background): pixels, target mass, base and new weight, and the summed
        absolute gradient with respect to the finest logits.

    .. code-block:: python

        summary, regions = gradient_diagnostics(s, arm.model, batches, "cuda")
        summary.groupby("arm")["change_over_heatmap"].mean()
    """
    lc, weak_pct = s.v2["loss"], float(s.v2["evaluation"]["weak_percentile"])
    rows, parts_rows = [], []
    for k, batch in enumerate(batches):
        batch = {n: v.to(device) for n, v in batch.items()}
        out, features = forward_shared(model, batch["img"])
        den = round3_denominators(batch, 4)
        z0, y0 = out["heatmaps"][0], batch["heatmap_lv0"]
        w, p = base_weight(z0, batch, lc), batch["percentile_map"]
        residual = (torch.sigmoid(z0) - y0).detach()
        positive = (y0 >= lc["positive_threshold"]) & batch["valid_lv0"].bool()
        quartile = torch.where(p >= 0, (p * 4).floor().clamp(max=3), torch.full_like(p, 4.0))
        # The weakest quarter is p > 0.75, as in the multiplier and in the evaluation.
        quartile = torch.where(p == weak_pct, torch.full_like(p, 2.0), quartile)
        region = torch.where(positive, quartile, torch.full_like(p, 5.0)).long()
        valid = batch["valid_lv0"].bool()
        base = round3_loss(out, batch, s.r3["arms"]["E4"], weak_pct, lc, den)
        g_heat, g_flow = (torch.autograd.grad(base[n], features, retain_graph=True)[0] for n in ("heatmap", "flow"))
        for name in ARMS:
            b = multiplier(p, s.r3["arms"][name], weak_pct)
            new = w if b is None else normalized_weight(w, b.to(w.dtype))
            row: dict[str, Any] = {
                "batch": k, "arm": name, "weight_redistributed": float((new - w).abs().sum() / (2 * w.sum())),
                "largest_frame_weight_error": float(((new.flatten(1).sum(1) - w.flatten(1).sum(1)).abs()
                                                     / w.flatten(1).sum(1).clamp_min(1e-12)).max()),
                "grad_heatmap": float(g_heat.norm()), "grad_flow": float(g_flow.norm())}
            if b is not None:
                parts = round3_loss(out, batch, s.r3["arms"][name], weak_pct, lc, den)
                change = torch.autograd.grad(parts["loss"] - base["loss"], features, retain_graph=True)[0]
                row |= {"grad_change": float(change.norm()),
                        "change_over_heatmap": float(change.norm() / g_heat.norm()),
                        "change_over_flow": float(change.norm() / g_flow.norm()),
                        "change_over_total": float(change.norm() / (g_heat + g_flow).norm()),
                        "cosine_change_heatmap": float(F.cosine_similarity(change.flatten(), g_heat.flatten(), dim=0))}
            else:
                row |= dict.fromkeys(("grad_change", "change_over_heatmap", "change_over_flow", "change_over_total",
                                      "cosine_change_heatmap"), 0.0)
            rows.append(row)
            for r, label in enumerate(REGIONS):
                m = (region == r) & valid
                parts_rows.append({"batch": k, "arm": name, "region": label, "pixels": int(m.sum()),
                                   "target_mass": float(y0[m].sum()), "weight_base": float(w[m].sum()),
                                   "weight_new": float(new[m].sum()),
                                   "logit_gradient_base": float((w * residual).abs()[m].sum() / den["lv0"]),
                                   "logit_gradient_new": float((new * residual).abs()[m].sum() / den["lv0"])})
    return pd.DataFrame(rows), pd.DataFrame(parts_rows)


def check_gradients(summary: pd.DataFrame, regions: pd.DataFrame) -> dict[str, bool]:
    """Pass/fail of the definitions; small but correct effects pass and are reported.

    Raises
    ------
    BrokenGradients
        If any check fails.

    .. code-block:: python

        check_gradients(summary, regions)["finite"]
    """
    r = regions.groupby(["arm", "region"])[["weight_base", "weight_new"]].sum()
    gain = (r["weight_new"] / r["weight_base"].where(r["weight_base"] > 0)).unstack("region")
    change = summary.groupby("arm")["grad_change"].min()
    checks = {
        "finite": bool(np.isfinite(summary.drop(columns=["arm"]).to_numpy(np.float64)).all()),
        "baseline_gradients_nonzero": bool((summary[["grad_heatmap", "grad_flow"]] > 0).all().all()),
        "frame_weight_preserved": bool(summary["largest_frame_weight_error"].max() < 1e-4),
        "e4_unchanged": bool(change["E4"] == 0 and np.allclose(gain.loc["E4"].dropna(), 1.0)),
        "e5_e6_change_gradients": bool(change["E5"] > 0 and change["E6"] > 0),
        "e5_favors_strong": bool(gain.loc["E5", "q1_strongest"] > 1 > gain.loc["E5", "q4_weakest"]),
        "e6_favors_weak": bool(gain.loc["E6", "q4_weakest"] > 1 > gain.loc["E6", "q1_strongest"])}
    if not all(checks.values()):
        raise BrokenGradients(f"gradient diagnostics failed: {[k for k, v in checks.items() if not v]}")
    return checks


# ---------------------------------------------------------------------------------------------------------------------
# Calibration and plan
# ---------------------------------------------------------------------------------------------------------------------


def calibrate(s: Settings, data: TrainingData, device: str, pool: Executor | None) -> dict[str, Any]:
    """Timing on real batches, then the gradient diagnostics after the shared warm-up; the model is discarded.

    .. code-block:: python

        calibrate(s, data, "cuda", pool)["seconds_per_update"]
    """
    c, t = s.r3["calibration"], s.v2["train"]
    configure_determinism(s.v2)
    cuda = device.startswith("cuda")
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    warm, skip, timed, probe = (int(c[k]) for k in ("gradient_updates", "warmup_updates", "timed_updates",
                                                    "gradient_batches"))
    per_epoch = data.n_train // eff
    need = warm + skip + timed + probe
    order = np.concatenate([epoch_order(s.v2, 0, e, data.n_train) for e in range(-(-need // per_epoch))])
    it = iter(loader(s, data.train_set, order[:need * eff], device))

    def updates(arm: Arm, n: int, first: int) -> float:
        # Seconds per update including the wait for data, without the first few updates.
        start = time.time()
        for u in range(n):
            if u == skip:
                if cuda:
                    torch.cuda.synchronize()
                start = time.time()
            arm.step([next(it) for _ in range(eff // micro)], first + u)
        if cuda:
            torch.cuda.synchronize()
        return (time.time() - start) / max(1, n - skip)

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    shared = Arm(s, "E4", 0, max(2, need), device)
    seconds = {"E4": updates(shared, warm, 0)}
    batches = list(itertools.islice(it, probe * (eff // micro)))
    summary, regions = gradient_diagnostics(s, shared.model, batches, device)
    folder = s.layout.root / "calibration"
    atomic_parquet(summary, folder / "gradients.parquet")
    atomic_parquet(regions, folder / "gradient_regions.parquet")
    checks = check_gradients(summary, regions)
    weighted = Arm(s, "E6", 0, max(2, need), device)
    seconds["E6"] = updates(weighted, skip + timed, 0)
    t0 = time.time()
    panel_point(s, shared, data, pool)
    s_panel = time.time() - t0
    t0 = time.time()
    tmp = folder / "checkpoint.tmp"
    atomic_torch_save({"model": shared.model.state_dict(), "optimizer": shared.optimizers[0].state_dict()}, tmp)
    s_save, size = time.time() - t0, tmp.stat().st_size
    tmp.unlink()
    return {"utc": utc(), "device": torch.cuda.get_device_name(0) if cuda else "cpu", "host": socket.gethostname(),
            "seconds_per_update": seconds, "seconds_per_panel": s_panel, "seconds_per_checkpoint": s_save,
            "checkpoint_bytes": size, "updates_per_epoch": per_epoch, "gradient_checks": checks,
            "gradient_warmup_updates": warm, "gradient_batches": probe,
            "gpu_peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None}


def make_plan(calibration: Mapping[str, Any], budget: Mapping[str, Any], training: Mapping[str, Any], used_s: float,
              gpu_hours: float, n_fits: int) -> dict[str, Any]:
    """The common number of epochs that fits the ceiling after calibration and reserves.

    Raises
    ------
    InfeasibleBudget
        If fewer than ``min_epochs`` fit; the message states the hours that would be needed.

    .. code-block:: python

        make_plan(calibration, s.r3["budget"], s.r3["training"], 600.0, 7.0, 6)["epochs"]
    """
    c, safety = calibration, float(budget["safety"])
    per_epoch = int(c["updates_per_epoch"])
    saves = per_epoch // int(training["checkpoint_every_updates"]) + 2
    epoch_s = safety * (per_epoch * max(c["seconds_per_update"].values()) + c["seconds_per_panel"]
                        + saves * c["seconds_per_checkpoint"])
    fixed = float(budget["fit_overhead_s"]) + safety * c["seconds_per_panel"]
    jobs, reserve = int(budget["jobs"]), 60.0 * float(budget["reserve_minutes"])
    per_job = (3600 * gpu_hours - used_s) / jobs
    fits_per_job = -(-n_fits // jobs)
    epochs = min(int(training["max_epochs"]), math.floor(((per_job - reserve) / fits_per_job - fixed) / epoch_s))

    def hours(e: int) -> float:
        return (used_s + jobs * (reserve + fits_per_job * (fixed + e * epoch_s))) / 3600

    if epochs < int(training["min_epochs"]):
        raise InfeasibleBudget(f"{gpu_hours:g} GPU-hours give {max(0, epochs)} common epochs for {n_fits} fits; "
                               f"{training['min_epochs']} epochs need about {hours(int(training['min_epochs'])):.1f} "
                               "GPU-hours. Nothing was trained")
    return {"epochs": epochs, "updates_per_epoch": per_epoch, "updates": epochs * per_epoch,
            "epoch_seconds_with_safety": epoch_s, "fixed_seconds_per_fit": fixed, "seconds_per_job_cap": per_job,
            "predicted_gpu_hours": hours(epochs), "gpu_hours_ceiling": gpu_hours, "calibration_gpu_seconds": used_s}


def gpu_ceiling(s: Settings) -> float:
    """GPU-hour ceiling: the last value authorized with the launcher's ``--gpu-hours``, else the configuration.

    .. code-block:: python

        gpu_ceiling(s)   # 7.0
    """
    path = s.layout.root / "authorization.jsonl"
    if path.is_file() and (lines := path.read_text().splitlines()):
        return float(json.loads(lines[-1])["gpu_hours"])
    return float(s.r3["budget"]["gpu_hours"])


def plan_identity(s: Settings, scale: float) -> dict[str, Any]:
    """What a plan depends on: configuration, code of the training path and strength scale.

    .. code-block:: python

        plan_identity(s, 0.02)["training_code_sha256"]
    """
    return {"round3_sha256": round3_sha256(s), "training_code_sha256": training_digest(), "strength_scale": scale}


@contextmanager
def gpu_time(s: Settings, name: str, job_start: float) -> Iterator[None]:
    """Charge the block to the GPU ledger under ``name:<job>``, with a heartbeat in case the job is killed.

    .. code-block:: python

        with gpu_time(s, "calibration", t0): ...
    """
    run = f"{name}:{os.environ.get('SLURM_JOB_ID', f'local-{os.getpid()}')}:{int(job_start)}"
    ledger_event(s, run, "start", job_start, host=socket.gethostname())
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            ledger_event(s, run, "heartbeat")

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        yield
    finally:
        stop.set()
        ledger_event(s, run, "end")


def ledger_seconds(s: Settings, name: str) -> float:
    """GPU seconds charged to one stage (``calibration``, ``train-s0``, ...), over all its jobs.

    .. code-block:: python

        ledger_seconds(s, "train-s1") / 3600
    """
    path, jobs = s.layout.root / "gpu_ledger.jsonl", {}
    for line in path.read_text().splitlines() if path.is_file() else []:
        e = json.loads(line)
        if e["run"].split(":")[0] == name:
            first, last = jobs.get(e["run"], (e["time"], e["time"]))
            jobs[e["run"]] = (min(first, e["time"]), max(last, e["time"]))
    return float(sum(b - a for a, b in jobs.values()))


def run_calibration(s: Settings, device: str, job_start: float, workers: int) -> dict[str, Any]:
    """Calibrate once and freeze ``plan.json``; an existing plan is checked and returned.

    .. code-block:: python

        run_calibration(s, "cuda", time.time(), 16)["epochs"]
    """
    scale = float(read_json(s.layout.root / "strength_scale.json")["scale"])
    identity, path = plan_identity(s, scale), s.layout.plan_path
    if path.is_file():
        plan = read_json(path)
        if plan["identity"] != identity:
            changed = [k for k in identity if plan["identity"].get(k) != identity[k]]
            raise RuntimeError(f"plan.json was frozen for another {changed}; use a new experiment_id")
        return plan
    with gpu_time(s, "calibration", job_start), decode_pool(workers) as pool:
        calibration = calibrate(s, load_training_data(s), device, pool)
    write_json(s.layout.root / "calibration" / "calibration.json", calibration)
    n_fits = len(ARMS) * len(s.r3["seeds"])
    try:
        plan = make_plan(calibration, s.r3["budget"], s.r3["training"], ledger_seconds(s, "calibration"),
                         gpu_ceiling(s), n_fits)
    except InfeasibleBudget as exc:
        write_json(s.layout.root / "plan_infeasible.json", {"utc": utc(), "message": str(exc)})
        raise
    (s.layout.root / "plan_infeasible.json").unlink(missing_ok=True)
    plan |= {"created_utc": utc(), "identity": identity, "seeds": list(s.r3["seeds"]), "arms": list(ARMS),
             "calibration": calibration, "code": code_revision(s.layout.project)}
    write_json(path, plan)
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# Training job
# ---------------------------------------------------------------------------------------------------------------------


def maxima_record(path: Any, table: pd.DataFrame, **identity: Any) -> dict[str, Any]:
    """Write a table of raw maxima and its record (written last, so the record marks a complete table).

    .. code-block:: python

        maxima_record(s.layout.maxima / "E4-s0_validation.parquet", table, checkpoint_sha256=sha)
    """
    path.with_suffix(".json").unlink(missing_ok=True)
    atomic_parquet(table, path)
    frames = int(identity["frames"])
    record = identity | {"utc": utc(), "rows": len(table), "per_frame": len(table) / frames,
                         "frames_without_maxima": frames - int(table["frame"].nunique()), "sha256": sha256_file(path)}
    write_json(path.with_suffix(".json"), record)
    return record


def final_checkpoint(s: Settings, name: str, seed: int) -> tuple[Any, dict[str, Any]]:
    """Path and record of a fit's common final epoch after verifying the file.

    .. code-block:: python

        path, record = final_checkpoint(s, "E4", 0)
    """
    plan = read_json(s.layout.plan_path)
    path = s.layout.fits / f"{name}-s{seed}" / "epochs" / f"e{plan['epochs']:03d}.pt"
    record = read_json(path.with_suffix(".json"))
    if sha256_file(path) != record["sha256"] or record["update"] != plan["updates"]:
        raise RuntimeError(f"{path} is not the verified final checkpoint")
    return path, record


def infer_split(s: Settings, name: str, seed: int, split: str, inputs: np.ndarray, frames: pd.DataFrame, device: str,
                pool: Executor | None) -> dict[str, Any]:
    """Raw maxima of a final checkpoint on one split, kept if they already belong to it.

    .. code-block:: python

        infer_split(s, "E4", 0, "validation", x, frames, "cuda", pool)
    """
    path, record = final_checkpoint(s, name, seed)
    out = s.layout.maxima / f"{name}-s{seed}_{split}.parquet"
    if out.with_suffix(".json").is_file():
        old = read_json(out.with_suffix(".json"))
        if old["checkpoint_sha256"] == record["sha256"] and sha256_file(out) == old["sha256"]:
            return old
    configure_determinism(s.v2)
    model, head = load_checkpoint(s, path, device)
    start = time.time()
    table = spotiflow_table(s, model, head, inputs, frames["alpha_mrad"].to_numpy(), device, pool)
    return maxima_record(out, table, system=f"{name}-s{seed}", split=split, frames=len(frames), device=device,
                         checkpoint_sha256=record["sha256"], seconds=time.time() - start,
                         frame_order_sha256=json_sha256(frames["frame_id"].tolist()))


def run_training(s: Settings, seed: int, device: str, job_start: float, job_end: float, workers: int
                 ) -> dict[str, Any]:
    """The three fits of one seed and their validation maxima; ``status`` is ``complete`` or ``paused``.

    .. code-block:: python

        run_training(s, 0, "cuda", t0, t0 + 11700, 16)["status"]
    """
    from bragg_spotiflow.inputs import open_inputs
    from bragg_spotiflow.round3.frames import load_manifest, split_frames

    if s.layout.lock_path.is_file():
        raise RuntimeError("the evaluation is locked; training cannot continue")
    plan, stage = read_json(s.layout.plan_path), f"train-s{seed}"
    cap = (3600 * gpu_ceiling(s) - plan["calibration_gpu_seconds"]) / int(s.r3["budget"]["jobs"])
    deadline = min(job_end - 120, job_start + cap - ledger_seconds(s, stage))
    run, lock = os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}"), _SeedLock(s, seed)
    acquire_lock(lock, run)
    try:
        with gpu_time(s, stage, job_start), decode_pool(workers) as pool:
            data = load_training_data(s)
            if plan_identity(s, data.scale) != plan["identity"]:
                raise RuntimeError("configuration or training code changed after the plan was frozen")
            records = {}
            for name in ARMS:
                rec = run_arm(s, data, name, seed, plan["epochs"], device, deadline=deadline, pool=pool)
                records[name] = {k: rec[k] for k in ("status", "reason", "update")}
                if rec["status"] != "complete":
                    return {"status": "paused", "seed": seed, "fits": records}
            check_pairing(s, seed, plan["epochs"])
            frames = split_frames(load_manifest(s), "validation")
            inputs = open_inputs(s.layout, "validation", frames)
            for name in ARMS:
                infer_split(s, name, seed, "validation", inputs, frames, device, pool)
        return {"status": "complete", "seed": seed, "fits": records}
    finally:
        release_lock(lock, run)


class _SeedLock:
    """The part of ``Settings`` that the Round 2 lock functions read, with one lock folder per seed."""

    def __init__(self, s: Settings, seed: int) -> None:
        self.layout = type("L", (), {"root": s.layout.root / "locks" / f"s{seed}"})


def check_pairing(s: Settings, seed: int, epochs: int) -> dict[str, bool]:
    """Same initial states, frame order, schedule and update count in the three arms of a seed.

    Raises
    ------
    RuntimeError
        If the arms are not paired.

    .. code-block:: python

        check_pairing(s, 0, 8)["same_detector_init"]
    """
    rec = {a: read_json(s.layout.fits / f"{a}-s{seed}" / "done.json") for a in ARMS}

    def same(f: Any) -> bool:
        return len({json.dumps(f(r), sort_keys=True) for r in rec.values()}) == 1

    checks = {"same_detector_init": same(lambda r: r["init"]["detector_sha256"]),
              "same_head_init": same(lambda r: r["init"]["head_sha256"]), "same_order": same(lambda r: r["orders"]),
              "same_updates": same(lambda r: [r["update"], r["epochs"]]) and rec["E4"]["epochs"] == epochs}
    if not all(checks.values()):
        raise RuntimeError(f"seed {seed}: the arms are not paired: {checks}")
    return checks
