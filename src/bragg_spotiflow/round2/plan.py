"""GPU budget of Round 2: calibration of both arms, the frozen plan, the usage ledger and the single GPU job.

The plan is written once, before any scored training, from times measured on the allocated GPU:

- ``usable = cap - time already used - reserve``; each arm's epoch costs ``safety * (updates * s/update + panel)``.
- E1 gets ``e1_share`` of a seed's time and E2 the rest, but E2 never fewer epochs than E1.
- Two paired seeds are used only if E1 still reaches ``two_seed_min_epochs`` per seed; otherwise seed 0 alone. A longer
  common horizon has priority over a second seed.
- The common cosine schedule spans E2's planned epochs (the longest per-seed horizon). E1 follows the same schedule and
  stops at its own planned epoch.

Every GPU job appends start, heartbeat and end events to ``gpu_ledger.jsonl``; a job that died is charged up to its last
heartbeat. The cap changes only through ``--gpu-hours`` of the launcher, recorded in ``authorization.jsonl``.

.. code-block:: python

    make_plan(calibration, budget, available_s=9500, per_epoch=3271, max_epochs=30, n_seeds=2, training=...)
    run_gpu_job(s, "cuda", job_start=t0, job_end=t1, workers=16)
"""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Executor
from typing import Any

import torch

from bragg_spotiflow.config import code_revision, read_json, sha256_file, write_json
from bragg_spotiflow.round2.batches import collate_round2
from bragg_spotiflow.round2.ledger import authorized_hours, ledger_event, used_seconds, utc
from bragg_spotiflow.round2.objective import round2_denominators
from bragg_spotiflow.round2.settings import Settings, round2_sha256
from bragg_spotiflow.round2.training import (
    Arm,
    TrainingData,
    atomic_torch_save,
    load_training_data,
    panel_point,
    run_arm,
    training_digest,
)
from bragg_spotiflow.train import configure_determinism, decode_pool, epoch_order

ARMS = ("E1", "E2")
WARMUP = 5
EXIT_PAUSED = 75


class InfeasibleBudget(RuntimeError):
    """The budget cannot pay for a common horizon beyond the v2 update count; nothing was trained."""


# ---------------------------------------------------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------------------------------------------------


def slurm_state(job_id: str) -> str | None:
    """Slurm state of a job still known to the queue, else ``None`` (also when Slurm is unreachable or absent).

    .. code-block:: python

        slurm_state("12345")   # 'RUNNING'
    """
    try:
        res = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return res.stdout.strip() or None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(s: Settings, run: str) -> None:
    """Take the training lock; refuse while its owner still runs, replace it when the owner is gone.

    .. code-block:: python

        acquire_lock(s, os.environ.get("SLURM_JOB_ID", "local"))
    """
    path = s.layout.root / "training.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        old = read_json(path)
        busy = slurm_state(old["run"]) in ("RUNNING", "COMPLETING", "SUSPENDED") if old["run"].isdigit() else (
            old["host"] == socket.gethostname() and _alive(int(old["pid"])))
        if busy and old["run"] != run:
            raise RuntimeError(f"another training job ({old['run']} on {old['host']}) is running")
        path.unlink()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        json.dump({"run": run, "host": socket.gethostname(), "pid": os.getpid(), "utc": utc()}, fh)


def release_lock(s: Settings, run: str) -> None:
    """Remove the lock if this run owns it.

    .. code-block:: python

        release_lock(s, run)
    """
    path = s.layout.root / "training.lock"
    if path.is_file() and read_json(path)["run"] == run:
        path.unlink()


# ---------------------------------------------------------------------------------------------------------------------
# Calibration and plan
# ---------------------------------------------------------------------------------------------------------------------


def calibrate_arm(s: Settings, data: TrainingData, name: str, device: str, pool: Executor | None) -> dict[str, Any]:
    """Seconds per update, per panel point and per checkpoint of one arm on real batches, and loss-term gradients.

    Mining is switched on for E2 (its cost after the warm-up epoch). The gradient norms of every weighted loss term on
    the shared features come from one training batch after the timed updates. The model is discarded afterwards.

    .. code-block:: python

        calibrate_arm(s, data, "E2", "cuda", pool)["seconds_per_update"]
    """
    t = s.v2["train"]
    eff, micro, n = int(t["effective_batch"]), int(t["microbatch"]), int(s.r2["budget"]["calibration_updates"])
    cuda = device.startswith("cuda")
    per_epoch = len(data.train.frames) // eff
    arm = Arm(s, name, 0, max(2, WARMUP + n), device)
    epochs = -(-(WARMUP + n + 1) // per_epoch)
    order = [i for e in range(epochs) for i in epoch_order(s.v2, 0, e, len(data.train.frames)).tolist()]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data.train_set, order[:(WARMUP + n + 1) * eff]),
                                         batch_size=micro, num_workers=int(t["num_workers"]),
                                         collate_fn=collate_round2, pin_memory=cuda)
    it = iter(loader)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    mining = arm.spec.extra_copies > 0
    wait, start = 0.0, time.time()
    logs: dict[str, float] = {}
    for u in range(WARMUP + n):
        if u == WARMUP:
            if cuda:
                torch.cuda.synchronize()
            wait, start = 0.0, time.time()
        t0 = time.time()
        mbs = [next(it) for _ in range(eff // micro)]
        wait += time.time() - t0
        logs = arm.step(mbs, u, mining)
    if cuda:
        torch.cuda.synchronize()
    s_update = (time.time() - start) / n
    mb = {k: v.to(device) for k, v in next(it).items()}
    parts, readout, features = arm.losses(mb, round2_denominators(mb, 4), mining)
    weights = {"heatmap": 1.0, "flow": 1.0, "dice": arm.spec.dice, "mined": arm.spec.extra_copies,
               "strength": arm.spec.strength}
    terms = {k: w * parts[k] for k, w in weights.items() if k in parts and w > 0}
    if "heatmap_weak" in parts:
        terms["weak_reweighting"] = parts["heatmap_weak"] - parts["heatmap_lv0"]
    grads = {k: float(torch.autograd.grad(v, features, retain_graph=True)[0].norm()) for k, v in terms.items()}
    if readout is not None:
        grads["strength_readout_on_shared_features"] = 0.0 if torch.autograd.grad(
            readout, features, allow_unused=True)[0] is None else float("nan")
    del it, loader
    panel_loader = torch.utils.data.DataLoader(data.panel_set, batch_size=int(s.r2["training"]["panel_batch"]),
                                               num_workers=min(8, int(t["num_workers"])), collate_fn=collate_round2)
    tv = time.time()
    _, cand, _ = panel_point(s, arm, data, panel_loader, pool)
    s_panel = time.time() - tv
    tc = time.time()
    tmp = s.layout.root / "benchmark" / f"{name}_checkpoint.tmp"
    atomic_torch_save({"model": arm.model.state_dict(), "optimizers": [o.state_dict() for o in arm.optimizers]}, tmp)
    s_save, size = time.time() - tc, tmp.stat().st_size
    tmp.unlink()
    return {"arm": name, "device": device, "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "seconds_per_update": s_update, "seconds_per_panel": s_panel, "seconds_per_checkpoint": s_save,
            "resume_bytes": size, "loader_wait_fraction": wait / max(1e-9, s_update * n), "timed_updates": n,
            "panel_candidates_per_frame_untrained": len(cand) / len(data.panel.frames),
            "gradient_norm_on_shared_features": grads, "last_loss_terms": logs,
            "gpu_peak_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None}


def make_plan(calibration: Mapping[str, Mapping[str, float]], budget: Mapping[str, Any], available_s: float,
              per_epoch: int, max_epochs: int, seeds: list[int], checkpoint_every: int) -> dict[str, Any]:
    """Epochs per arm and seeds that fit in ``available_s`` seconds (see the module docstring for the rules).

    Raises
    ------
    InfeasibleBudget
        If even one seed cannot give a common horizon of ``min_common_updates``; the message states the budget it needs.

    .. code-block:: python

        make_plan(calib, s.r2["budget"], 9500.0, 3271, 30, [0, 1], 500)["epochs"]   # {'E1': 7, 'E2': 12}
    """
    safety, overhead = float(budget["safety"]), float(budget["fit_overhead_s"])
    c = {a: calibration[a] for a in ARMS}
    # Panel points at every epoch plus update 0 and the historical update (the two extra ones are in the fixed cost).
    epoch_s = {a: safety * (per_epoch * c[a]["seconds_per_update"] + c[a]["seconds_per_panel"]
                            + (per_epoch // checkpoint_every + 1) * c[a]["seconds_per_checkpoint"]) for a in ARMS}
    fixed = {a: overhead + 2 * safety * c[a]["seconds_per_panel"] for a in ARMS}

    def epochs_for(seconds: float) -> dict[str, int]:
        e1 = min(max_epochs, math.floor((float(budget["e1_share"]) * seconds - fixed["E1"]) / epoch_s["E1"]))
        while e1 >= 1:
            e2 = min(max_epochs, math.floor((seconds - fixed["E1"] - e1 * epoch_s["E1"] - fixed["E2"])
                                            / epoch_s["E2"]))
            if e2 >= e1:
                return {"E1": e1, "E2": e2}
            e1 -= 1
        return {"E1": 0, "E2": 0}

    def seconds_for(e: Mapping[str, int]) -> float:
        return sum(fixed[a] + e[a] * epoch_s[a] for a in ARMS)

    options = {n: epochs_for(available_s / n) for n in range(1, len(seeds) + 1)}
    n = max([k for k, e in options.items() if k == 1 or e["E1"] >= int(budget["two_seed_min_epochs"])])
    need = -(-int(budget["min_common_updates"]) // per_epoch)
    if options[1]["E1"] < need:
        hours = (seconds_for({"E1": need, "E2": need}) + 60 * float(budget["reserve_minutes"])) / 3600
        raise InfeasibleBudget(f"one paired seed reaches {options[1]['E1']} common epochs; {need} are needed for more "
                               f"than the v2 update count. Estimated minimum: {hours:.2f} GPU-hours in total "
                               "(plus time already used). Nothing was trained")
    epochs = options[n]
    return {"seeds": list(seeds[:n]), "epochs": epochs, "horizon_epochs": epochs["E2"], "updates_per_epoch": per_epoch,
            "common_updates_planned": epochs["E1"] * per_epoch, "options": {str(k): v for k, v in options.items()},
            "epoch_seconds_with_safety": epoch_s, "fixed_seconds": fixed, "available_seconds": available_s,
            "predicted_gpu_seconds": n * seconds_for(epochs), "limitation": None if n > 1 else
            "one paired seed: seed-to-seed variation is not measured in this round"}


def forecast(plan: Mapping[str, Any], calibration: Mapping[str, Any], frames: Mapping[str, int]) -> dict[str, Any]:
    """Expected CPU evaluation time and storage of a plan, scaled from the measured v2 evaluation.

    v2 measured about 20 frames/s for CPU inference on half a node and 90 (validation) to 180 MB (test) per candidate
    table; raw maxima about double that. Scoring was timed on the saved C2 candidates: about 8 min per validation and
    17 min per test table, mostly the bootstrap; the two v2 fits and the two filter rankings are scored as well.

    .. code-block:: python

        forecast(plan, calib, {"validation": 6525, "test": 12900})
    """
    n = len(plan["seeds"])
    val_ckpt, test_ckpt = 7 * n, 5 * n        # upper bounds: early, common, best, extended, last
    inference = (val_ckpt * frames["validation"] + test_ckpt * frames["test"]) / 20.0
    epochs = n * sum(plan["epochs"].values())
    size = calibration["E1"]["resume_bytes"] / 3
    gb = (epochs * (size + 25e6) + 2 * n * 3 * size + val_ckpt * 0.27e9 + test_ckpt * 0.54e9) / 1e9
    scoring = (8 * (val_ckpt + 2) + 17 * (test_ckpt + 2 + 2 * n)) / 60
    return {"cpu_evaluation_hours": round(inference / 3600 + scoring + 0.5, 1),
            "storage_gb": round(gb, 1), "checkpoints_validation_max": val_ckpt, "checkpoints_test_max": test_ckpt}


def freeze_plan(s: Settings, data: TrainingData, device: str, deadline: float, pool: Executor | None
                ) -> dict[str, Any]:
    """Calibrate both arms and write ``plan.json`` (or return the existing one after checking it still applies).

    .. code-block:: python

        plan = freeze_plan(s, data, "cuda", deadline, pool)
    """
    path = s.layout.plan_path
    identity = {"round2_sha256": round2_sha256(s), "training_code_sha256": training_digest(),
                "split_sha256": read_json(s.layout.split_record)["split_sha256"], "strength_scale": data.scale}
    if path.is_file():
        plan = read_json(path)
        if plan["identity"] != identity:
            changed = [k for k in identity if plan["identity"].get(k) != identity[k]]
            raise RuntimeError(f"plan.json was frozen for other {changed}; use a new experiment_id")
        return plan
    configure_determinism(s.v2)
    calibration = {a: calibrate_arm(s, data, a, device, pool) for a in ARMS}
    write_json(s.layout.root / "benchmark" / "calibration.json", calibration)
    b, t = s.r2["budget"], s.r2["training"]
    available = deadline - time.time() - 60 * float(b["reserve_minutes"])
    try:
        plan = make_plan(calibration, b, available, len(data.train.frames) // int(s.v2["train"]["effective_batch"]),
                         int(t["max_epochs"]), list(map(int, s.r2["seeds"])), int(t["checkpoint_every_updates"]))
    except InfeasibleBudget as exc:
        write_json(s.layout.root / "plan_infeasible.json", {"utc": utc(), "message": str(exc), "calibration":
                                                            calibration, "available_seconds": available})
        raise
    frames = {k: int(v) for k, v in s.r2["source"]["frames"].items()}
    plan |= {"created_utc": utc(), "identity": identity, "gpu_hours_cap": authorized_hours(s),
             "calibration": calibration, "forecast": forecast(plan, calibration, frames) if frames else {},
             "code": code_revision(s.layout.project)}
    write_json(path, plan)
    return plan


# ---------------------------------------------------------------------------------------------------------------------
# The GPU job
# ---------------------------------------------------------------------------------------------------------------------


def training_summary(s: Settings, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Pairing checks, common horizon and reported checkpoints of every seed; raises if the arms are not paired.

    Reported checkpoints: ``common`` (last epoch completed by both arms), ``best`` (highest panel IR-AP up to that
    epoch), ``early`` (the v2 update count, validation only) and for E2 ``extended`` (highest panel IR-AP over all its
    epochs, listed only when E2 ran past the common epoch).

    .. code-block:: python

        training_summary(s, plan)["seeds"]["0"]["common_epoch"]
    """
    out: dict[str, Any] = {"seeds": {}}
    historical = f"u{int(s.r2['training']['historical_update']):06d}"
    v2_init = s.layout.source / "fits"
    for seed in plan["seeds"]:
        rec, hist = {}, {}
        for a in ARMS:
            d = s.layout.fits / f"{a}-s{seed}"
            done = d / "done.json"
            rec[a] = read_json(done if done.is_file() else d / "status.json")
            rows = [json.loads(p.read_text()) | {"tag": p.stem} for p in sorted((d / "epochs").glob("e*.json"))]
            hist[a] = {int(r["tag"][1:]): r for r in rows}
        common = min(rec[a]["epochs_completed"] for a in ARMS)
        checks = {"same_detector_init": rec["E1"]["init"]["detector_sha256"] == rec["E2"]["init"]["detector_sha256"],
                  "same_head_init": rec["E1"]["init"]["head_sha256"] == rec["E2"]["init"]["head_sha256"],
                  "same_batch_order": all(rec["E1"]["orders"][str(e)] == rec["E2"]["orders"][str(e)]
                                          for e in range(common))}
        v2_fit = v2_init / f"{s.r2['source']['baseline']}-s{seed}" / "fit.json"
        if v2_fit.is_file():
            checks["same_init_as_v2"] = read_json(v2_fit)["init"]["state_sha256"] == rec["E1"]["init"][
                "detector_sha256"]
        if not all(checks.values()):
            raise RuntimeError(f"seed {seed}: arms are not paired: {checks}")
        row: dict[str, Any] = {"checks": checks, "common_epoch": common,
                               "common_updates": common * plan["updates_per_epoch"],
                               "status": {a: {k: rec[a][k] for k in ("status", "reason", "epochs_completed")}
                                          for a in ARMS}, "checkpoints": {}}
        for a in ARMS if common else ():
            best = max(range(1, common + 1), key=lambda e: (hist[a][e]["val_irap"], -e))
            labels = {"common": f"e{common:03d}", "best": f"e{best:03d}"}
            if (s.layout.fits / f"{a}-s{seed}" / "epochs" / f"{historical}.pt").is_file():
                labels["early"] = historical
            last = rec[a]["epochs_completed"]
            if a == "E2" and last > common:
                top = max(range(1, last + 1), key=lambda e: (hist[a][e]["val_irap"], -e))
                labels |= {"extended": f"e{top:03d}"}
            row["checkpoints"][a] = {k: {"tag": v, "sha256": read_json(
                s.layout.fits / f"{a}-s{seed}" / "epochs" / f"{v}.json")["sha256"]} for k, v in labels.items()}
        out["seeds"][str(seed)] = row
    out["common_updates_min"] = min(r["common_updates"] for r in out["seeds"].values())
    return out


def run_gpu_job(s: Settings, device: str, job_start: float, job_end: float, workers: int) -> dict[str, Any]:
    """The GPU job: load data, calibrate and freeze the plan (first run), then train E1 and E2 of every planned seed.

    The deadline is the earlier of the Slurm end and the time at which the authorized GPU cap would be used up.
    Returns ``status`` ``complete`` when both arms of every seed have a common horizon beyond the v2 update count
    (E2 may have stopped at the budget), else ``paused``.

    .. code-block:: python

        run_gpu_job(s, "cuda", job_start=t0, job_end=t0 + 10800, workers=16)["status"]
    """
    if s.layout.lock_path.is_file():
        raise RuntimeError("the evaluation is locked; training cannot continue")
    run = os.environ.get("SLURM_JOB_ID", f"local-{os.getpid()}")
    acquire_lock(s, run)
    before = used_seconds(s)
    deadline = min(job_end, job_start + 3600 * authorized_hours(s) - before)
    ledger_event(s, run, "start", job_start, host=socket.gethostname(), device=device, cap_hours=authorized_hours(s),
                 deadline=deadline)
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(60):
            ledger_event(s, run, "heartbeat")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    status = "failed"
    try:
        data = load_training_data(s, workers)
        with decode_pool(workers) as pool:
            plan = freeze_plan(s, data, device, deadline, pool)
            records = {}
            order = [(seed, a) for seed in plan["seeds"] for a in ARMS]
            for k, (seed, a) in enumerate(order):
                # A slow fit stops at an epoch boundary early enough for every later fit to reach the common epoch.
                later = sum(plan["fixed_seconds"][b] + plan["epochs"]["E1"] * plan["epoch_seconds_with_safety"][b]
                            for sd, b in order[k + 1:] if not (s.layout.fits / f"{b}-s{sd}" / "done.json").is_file())
                rec = run_arm(s, data, a, seed, plan["epochs"][a], plan["horizon_epochs"], device,
                              deadline=deadline - 180 - later, pool=pool)
                records[f"{a}-s{seed}"] = {k: rec[k] for k in ("status", "reason", "epochs_completed", "update")}
                if rec["status"] == "paused" and rec["reason"] == "signal":
                    break
        ready = len(records) == len(ARMS) * len(plan["seeds"])
        if ready:
            summary = training_summary(s, plan)
            ready = summary["common_updates_min"] >= int(s.r2["budget"]["min_common_updates"])
            if ready:
                write_json(s.layout.root / "training.json", summary | {"utc": utc(), "plan_sha256": sha256_file(
                    s.layout.plan_path), "gpu_seconds_before_this_job": before})
        status = "complete" if ready else "paused"
        return {"status": status, "fits": records, "plan": {k: plan[k] for k in ("seeds", "epochs", "horizon_epochs")}}
    finally:
        stop.set()
        ledger_event(s, run, "end", status=status)
        release_lock(s, run)
