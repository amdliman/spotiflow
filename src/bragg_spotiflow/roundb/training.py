"""One fit of any Round B arm on the frozen slot schedule of the reference arm, with exact resumption.

The loop is that of Round 7: same slots in the same order, cosine schedule over four passes, delivered frames hashed
against the schedule, complete state every 500 updates and at every pass end. The bright-error arms start from the
complete state of the reference fit after two passes (weights, optimizer, random state) and run passes three and four,
so their unchanged counterpart is the finished Round A fit itself and costs nothing.

.. code-block:: python

    run_arm(b, plan, "context", "attention", 0, data, "cuda", progress=progress)["status"]
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_parquet, atomic_torch_save
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.sampler import stream_sha256
from bragg_spotiflow.round7.settings import KINDS, fit_name, utc
from bragg_spotiflow.round7.training import FitData, Progress, fit_data, keep_state
from bragg_spotiflow.roundb.arms import ContextArm, PenaltyArm, SetArm, center_tables, site_examples
from bragg_spotiflow.roundb.setloss import finish_assignment, set_loss, start_assignment
from bragg_spotiflow.roundb.settings import RoundB, code_digest, science_sha256
from bragg_spotiflow.train import configure_determinism, lr_at

PASSES = 4
TRAINED = ("context", "bright", "set", "diffusion")               # stages whose arms this module trains
Arm = ContextArm | PenaltyArm | SetArm


def stage_arms(b: RoundB, stage: str) -> list[str]:
    """Arms of a stage in the order in which they are trained.

    .. code-block:: python

        stage_arms(b, "diffusion")        # ['D3', 'D2']
    """
    if stage in ("set", "diffusion"):
        return [k for k, v in b.cfg["set"]["arms"].items() if v["denoise"] == (stage == "diffusion")]
    return list(b.cfg[stage]["arms"])


def code_step(stage: str) -> str:
    """Name of the code digest behind the fits of a stage.

    .. code-block:: python

        code_step("diffusion")        # 'set'
    """
    return "set" if stage == "diffusion" else stage


def stage_data(b: RoundB, stage: str) -> FitData:
    """Round 7's training frames and schedule; batches carry site lists for the stages that need them.

    .. code-block:: python

        stage_data(b, "set").examples[0]["accepted"]
    """
    data = fit_data(b.a)
    return data if stage == "context" else replace(data, examples=site_examples(b, data.part))


def build_arm(b: RoundB, plan: Mapping[str, Any], stage: str, arm: str, seed: int, horizon: int, device: str) -> Arm:
    """A fresh arm at its declared starting point.

    .. code-block:: python

        build_arm(b, plan, "set", "D1", 0, 4008, "cuda").queries
    """
    if stage == "context":
        return ContextArm(b, arm, seed, horizon, device)
    if stage == "bright":
        kernels = Kernels.load(b.a.layout.measure / "kernels.npz")
        return PenaltyArm(b, kernels, arm, seed, horizon, horizon // PASSES, device)
    # One trained encoder per seed for D0 to D3; it is fine-tuned with the new parts, which start from random values.
    start = load_reference(b, plan, seed, PASSES)["model"]
    return SetArm(b, arm, seed, horizon, device, int(plan["queries"]["value"]), start)


class SetProgress(Progress):
    """The learning panel of Round 7 for movable centers: deployed inference, loss of every evaluation, ranking.

    .. code-block:: python

        progress = SetProgress(b, "cuda", pool, part)
        progress.start(arm, {"pass": 0}); progress.finish()
    """

    def __init__(self, b: RoundB, device: str, pool: Executor | None, part: Part | None = None,
                 positions: np.ndarray | None = None) -> None:
        part = load_part(b.a, "primary") if part is None else part
        if positions is None:
            positions = pd.read_parquet(b.a.layout.manifest / "progress.parquet")["frame"].to_numpy(np.int64)
        super().__init__(b.a, device, pool, part, positions)
        examples, size = site_examples(b, part, positions), int(b.a.v2["train"]["microbatch"])
        self.positions, self.batches = positions, []
        for kind in KINDS:
            rows = np.flatnonzero(self.kind == kind)
            for k, batch in enumerate(loader(b.a, examples, rows.tolist(), device)):
                few = {n: batch[n] for n in ("img", "angle", "valid_lv0", "accepted", "accepted_offsets")}
                self.batches.append((kind, rows[k * size:(k + 1) * size], few))

    @torch.no_grad()
    def start(self, arm: SetArm, row: dict[str, Any], draw: int = 0) -> None:
        arm.model.eval()
        totals: dict[tuple[str, str], float] = {}
        jobs = []
        for kind, frames, batch in self.batches:
            sites = [g.to(arm.device) for g in arm.sites(batch)]
            x, angle, valid = (batch[k].to(arm.device) for k in ("img", "angle", "valid_lv0"))
            kept: list[tuple[torch.Tensor, torch.Tensor]] = []
            logit, center = arm.predict(x, angle, self.positions[frames].tolist(), draw, kept)
            for k, (z, c) in enumerate(kept):
                pairs = finish_assignment(start_assignment(z, c, sites, arm.cfg, arm.threads), arm.device)
                for name, v in set_loss(z, c, sites, valid, pairs, arm.cfg).items():
                    for key in (name, f"{name}_{k}") if name in ("loss", "confidence", "center") else (name,):
                        share = 1.0 if key.endswith(f"_{k}") else 1.0 / len(kept)
                        totals[kind, key] = totals.get((kind, key), 0.0) + share * float(v) * len(frames)
            job = (logit.float().cpu().numpy(), center.float().cpu().numpy(), batch["angle"].numpy())
            jobs.append((frames, self.pool.submit(center_tables, job) if self.pool else center_tables(job)))
        arm.model.train()
        count = {k: int((self.kind == k).sum()) for k in KINDS}
        for name in sorted({k for _, k in totals}):
            row[f"val_{name}"] = sum(totals.get((k, name), 0.0) for k in KINDS) / len(self.kind)
        row |= {f"val_loss_{k}": totals[k, "loss"] / n for k, n in count.items() if n}
        self.waiting.append(self.thread.submit(self._score, jobs, row))

    def _score(self, jobs: Any, row: dict[str, Any]) -> dict[str, Any]:
        jobs = [(f, j if isinstance(j, list) else j.result()) for f, j in jobs]
        removed = sum(int((t["suppressor_2"] >= 0).sum()) for _, tables in jobs for t in tables)
        return super()._score(jobs, row) | {"val_suppressed_per_frame": removed / len(self.kind)}


def fit_signature(b: RoundB, plan: Mapping[str, Any], stage: str, arm: str, seed: int, data: FitData) -> str:
    """Identity of a fit: science, plan, arm, seed, frames, labels, schedule and training code.

    .. code-block:: python

        fit_signature(b, plan, "context", "conv", 0, data)
    """
    reference = plan["reference"]["arm"]
    return json_sha256({"science": science_sha256(b), "plan": plan["identity_sha256"], "arm": arm, "seed": int(seed),
                        "data": data.signature, "code": code_digest(code_step(stage)),
                        "streams": [data.schedule.digest(reference, seed, j) for j in range(PASSES)]})


def load_reference(b: RoundB, plan: Mapping[str, Any], seed: int, passes: int) -> dict[str, Any]:
    """The complete state of the reference fit after some passes, verified against the plan.

    Raises
    ------
    RuntimeError
        If the file changed since the plan was resolved or holds another number of updates.

    .. code-block:: python

        load_reference(b, plan, 0, 2)["state"]["update"]        # 2004
    """
    arm, j = plan["reference"]["arm"], int(passes)
    path, known = b.a.layout.fit_dir(arm, seed) / f"pass-{j}.pt", plan["identity"]["checkpoints"][fit_name(arm, seed)]
    if sha256_file(path) != known[f"pass-{j}.pt"]:
        raise RuntimeError(f"{path} differs from the resolved plan")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["state"]["update"] != j * known["updates_per_pass"]:
        raise RuntimeError(f"{path} is not the state after {j} passes")
    return state


def run_arm(b: RoundB, plan: Mapping[str, Any], stage: str, arm_name: str, seed: int, data: FitData, device: str, *,
            progress: Progress | None = None, guard: Callable[[int, float], str | None] | None = None,
            max_updates: int | None = None) -> dict[str, Any]:
    """Train or resume one fit. A paused fit continues exactly where it stopped.

    ``guard(updates_left, seconds_per_update)`` is asked every hundred updates; a reason saves the state and pauses.

    .. code-block:: python

        run_arm(b, plan, "bright", "shuffled", 1, data, "cuda")["update"]        # 4008
    """
    s, name = b.a, fit_name(arm_name, seed)
    fit_dir = b.s.layout.fit_dir(arm_name, seed)
    fit_dir.mkdir(parents=True, exist_ok=True)
    numerics, t = configure_determinism(s.v2), s.v2["train"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    per_pass, reference = data.schedule.slots // eff, plan["reference"]["arm"]
    signature = fit_signature(b, plan, stage, arm_name, seed, data)
    if (fit_dir / "done.json").is_file():
        done = read_json(fit_dir / "done.json")
        if done["signature"] != signature:
            raise RuntimeError(f"{name} was trained under another configuration, plan, data or code")
        return done
    horizon = PASSES * per_pass
    arm = build_arm(b, plan, stage, arm_name, seed, horizon, device)
    first = int(b.cfg["bright"]["parent_pass"]) * per_pass if stage == "bright" else 0
    state: dict[str, Any] = {"update": first, "history": [], "trace": [], "wall": 0.0, "delivered": [], "streams": {}}
    resume = fit_dir / "resume.pt"

    def restore(saved: Mapping[str, Any]) -> None:
        arm.model.load_state_dict(saved["model"])
        arm.optimizer.load_state_dict(saved["optimizer"])
        _set_rng_state(saved["rng"])

    if resume.is_file():
        if sha256_file(resume) != read_json(resume.with_suffix(".json"))["sha256"]:
            raise RuntimeError(f"{name}: resume.pt differs from its record")
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise RuntimeError(f"{name}: resume file from another configuration, plan, data or code")
        restore(saved)
        state = saved["state"]
    else:
        if stage == "bright":
            restore(load_reference(b, plan, seed, int(b.cfg["bright"]["parent_pass"])))
        write_json(fit_dir / "fit.json", {
            "stage": stage, "arm": arm_name, "seed": seed, "signature": signature, "init": arm.init,
            "numerics": numerics, "first_update": first, "horizon": horizon, "updates_per_pass": per_pass,
            "effective_batch": eff, "optimizer": {k: t[k] for k in ("lr", "min_lr", "weight_decay", "betas")},
            "data": data.signature, "slots_of": reference, "queries": getattr(arm, "queries", None),
            "times": getattr(arm, "times", None), "input_noise_px": getattr(arm, "input_noise_px", None),
            "parameters": sum(p.numel() for p in arm.model.parameters())})
    with open(fit_dir / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()

    def save(wait: bool = True) -> None:
        if wait and progress is not None:
            ranked = {r["pass"]: r for r in progress.finish()}
            state["history"] = [ranked.get(r["pass"], r) for r in state["history"]]
        pd.DataFrame(state["history"]).to_csv(fit_dir / "history.csv", index=False)
        if state["trace"]:
            atomic_parquet(pd.DataFrame(state["trace"]), fit_dir / "trace.parquet")
        atomic_torch_save({"signature": signature, "arm": arm_name, "seed": seed, "model": arm.model.state_dict(),
                           "optimizer": arm.optimizer.state_dict(), "rng": _rng_state(), "state": state}, resume)
        write_json(resume.with_suffix(".json"), {"sha256": sha256_file(resume), "update": state["update"],
                                                 "signature": signature, "utc": utc()})

    def observe(index: int) -> None:
        """Losses and ranking of the state after ``index`` passes."""
        row = {"pass": index, "update": state["update"], "lr": lr_at(s.v2, max(state["update"] - 1, 0), horizon),
               "train_seconds": state["wall"]}
        if state["trace"]:
            recent = pd.DataFrame(state["trace"][-per_pass:]).drop(columns=["update", "lr"]).mean()
            row |= {f"train_{k}": float(v) for k, v in recent.items()}
            row["images_per_second"] = (state["update"] - first) * eff / max(state["wall"], 1e-9)
        if device.startswith("cuda"):
            row |= {"gpu_peak_bytes": int(torch.cuda.max_memory_allocated()),
                    "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        if progress is not None:
            progress.start(arm, row)
        state["history"].append(dict(row))

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"stage": stage, "arm": arm_name, "seed": seed, "status": status, "reason": reason,
               "update": state["update"], "first_update": first, "horizon": horizon, "passes": PASSES,
               "updates_per_pass": per_pass, "signature": signature, "init": arm.init, "streams": state["streams"],
               "train_seconds": state["wall"], "numerics": numerics}
        if status == "complete":
            path = fit_dir / f"pass-{PASSES}.pt"
            keep_state(resume, path)
            rec["checkpoint"] = {"path": path.name, "sha256": sha256_file(path)}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            for old in (fit_dir / "status.json", resume, resume.with_suffix(".json")):
                old.unlink(missing_ok=True)
        return rec

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if not state["history"]:
        observe(first // per_pass)
    elif progress is not None and "val_weak50_ZF" not in state["history"][-1]:
        progress.start(arm, state["history"][-1])       # stopped before the ranking of this pass was saved
    every, ask = int(b.cfg["resources"]["checkpoint_every_updates"]), int(b.cfg["resources"]["pace_check_updates"])
    while state["update"] < horizon:
        index, step = divmod(state["update"], per_pass)
        order = data.schedule.positions(reference, seed, index)
        batches = iter(loader(s, data.examples, order[step * eff:].tolist(), device))
        t0, since = time.time(), step
        for _ in range(step, per_pass):
            group = [next(batches) for _ in range(eff // micro)]
            logs = arm.step(group, state["update"])
            state["delivered"] += [int(i) for x in group for i in x["index"]]
            state["trace"].append({"update": state["update"], "lr": arm.optimizer.param_groups[0]["lr"], **logs})
            state["update"] += 1
            u = state["update"]
            if u % per_pass == 0:
                break
            here = u % per_pass - since
            reason = "signal" if Stop.flag else "max_updates" if max_updates is not None and u >= max_updates else None
            if reason is None and guard is not None and u % ask == 0 and here >= min(ask, 50):
                reason = guard(horizon - u, (time.time() - t0) / here)
            # A checkpoint a few updates before the end of a pass would only repeat the one written there.
            if reason or (u % every == 0 and per_pass - u % per_pass > every // 10):
                state["wall"] += time.time() - t0
                save()
                t0, since = time.time(), u % per_pass
            if reason:
                return finish("paused", reason)
        state["wall"] += time.time() - t0
        digest = stream_sha256(np.array(state["delivered"]))
        if digest != data.schedule.digest(reference, seed, index):
            raise RuntimeError(f"{name}: pass {index} did not deliver the scheduled frames")
        state["streams"][str(index)], state["delivered"] = digest, []
        observe(index + 1)
        halt = Stop.flag or (max_updates is not None and state["update"] >= max_updates)
        save(wait=halt or state["update"] == horizon)
        if halt and state["update"] < horizon:
            return finish("paused", "signal" if Stop.flag else "max_updates")
    return finish("complete", "planned_passes")


def load_arm(b: RoundB, plan: Mapping[str, Any], stage: str, arm: str, seed: int, device: str) -> Arm:
    """A finished fit with verified weights in evaluation mode.

    Raises
    ------
    RuntimeError
        If the fit is incomplete or its checkpoint differs from its record.

    .. code-block:: python

        load_arm(b, plan, "set", "D1", 0, "cuda").predict(x, angle, [0, 1])
    """
    folder = b.s.layout.fit_dir(arm, seed)
    done = read_json(folder / "done.json") if (folder / "done.json").is_file() else None
    path = folder / f"pass-{PASSES}.pt"
    if done is None or sha256_file(path) != done["checkpoint"]["sha256"]:
        raise RuntimeError(f"{fit_name(arm, seed)}: no verified final checkpoint")
    out = build_arm(b, plan, stage, arm, seed, done["horizon"], device)
    out.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    out.model.eval().requires_grad_(False)
    return out


__all__ = ["PASSES", "TRAINED", "SetProgress", "build_arm", "code_step", "fit_signature", "load_arm", "load_reference",
           "run_arm", "stage_arms", "stage_data"]
