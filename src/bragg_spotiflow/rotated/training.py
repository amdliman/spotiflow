"""One fit of the study: the shared Spotiflow of a seed, or one of its four further-trained copies.

All fits use the loop of Round 7: a frozen slot order, a cosine schedule over the passes of this fit, delivered frames
hashed against the schedule, the complete state every 500 updates and at every pass end. The shared fit runs passes
0 to W - 1. Each of the four others loads its final weights from the file, gets a new optimizer and its own schedule
over B passes, and sees passes W to W + B - 1 of the same stream.

.. code-block:: python

    data = fit_data(s)
    run_fit(s, "shared", 0, (2, 3), data, "cuda", progress=progress)
    run_fit(s, "ordinary", 0, (2, 3), data, "cuda", progress=progress)["status"]
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.loss import denominators
from bragg_spotiflow.model import state_sha256
from bragg_spotiflow.rotated.arms import CenterArm, make_arm
from bragg_spotiflow.rotated.arrays import load_part
from bragg_spotiflow.rotated.capacity import make_schedule
from bragg_spotiflow.rotated.detector import flow_loss
from bragg_spotiflow.rotated.positions import RAW, REFINED, map_tables, query_tables, view
from bragg_spotiflow.rotated.sampler import SiblingSchedule
from bragg_spotiflow.rotated.settings import CENTERS, KINDS, SHARED, Study, code_digest, finished, science_sha256, utc
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_parquet, atomic_torch_save
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round6.network import LEVELS
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.sampler import stream_sha256
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.round7.training import keep_state, masked_ranking
from bragg_spotiflow.roundb.arms import site_examples
from bragg_spotiflow.roundb.setloss import finish_assignment, set_loss, start_assignment
from bragg_spotiflow.train import configure_determinism, lr_at

Arm = GridArm | CenterArm
HEADS = {"net._post": "heatmap", "net._flow": "flow"}   # the center detectors lose the first and keep the second


def configure(s: Study) -> dict[str, Any]:
    """Deterministic settings of the earlier rounds, made strict and without the filling of every new buffer.

    The earlier rounds only warn about operations without a fixed order. The gradient of the fused attention has one in
    strict mode only. PyTorch fills uninitialized memory in deterministic mode to expose programs that read it. That
    costs about a twentieth of an update and changes no result of a program that does not.

    The record says which numbers a GPU really uses: 16-bit floats in the attention between queries, and TF32 (inputs
    with 11 significant bits, 32-bit sums) in convolutions and matrix products where the two flags are on.

    .. code-block:: python

        configure(s)["cudnn_allow_tf32"]
    """
    numerics = configure_determinism(s.v2)
    torch.use_deterministic_algorithms(numerics["deterministic"])
    torch.utils.deterministic.fill_uninitialized_memory = False
    return numerics | {"strict": numerics["deterministic"], "autocast": torch.is_autocast_enabled("cuda"),
                       "weights": "float32", "query_attention_gpu": "bfloat16",
                       "matmul_precision": torch.get_float32_matmul_precision()}


@dataclass
class FitData:
    """Training frames with their targets, the schedule over them and the digests that identify both.

    ``sites`` are the same frames with their lists of accepted and unresolved centers, for the center detectors.

    .. code-block:: python

        data = fit_data(s); data.schedule.slots
    """

    part: Part
    maps: DetectorExamples
    sites: DetectorExamples
    schedule: SiblingSchedule
    signature: dict[str, Any]

    def examples(self, system: str) -> DetectorExamples:
        return self.sites if system in CENTERS else self.maps


def fit_data(s: Study) -> FitData:
    """The training part with the frozen schedule.

    .. code-block:: python

        len(fit_data(s).maps)        # every eligible zone and free frame of the training parents
    """
    part, record = load_part(s, "train", tables=False), finished(s, "schedule")["record"]
    plain = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), np.arange(len(part.frames)))
    return FitData(part, plain, site_examples(s.centers, part), make_schedule(s, part), {
        "schedule": record["schedule_sha256"], "frames": part.labels.cache.record["frame_order_sha256"],
        "labels": part.labels.cache.record["sha256"]})


def queries(s: Study) -> int:
    """The frozen number of queries of all center detectors.

    .. code-block:: python

        queries(s)        # 2000
    """
    return int(finished(s.first, "capacity")["record"]["queries"]["value"])


# ---------------------------------------------------------------------------------------------------------------------
# Progress panel
# ---------------------------------------------------------------------------------------------------------------------


class Progress:
    """The fixed learning panel of validation frames: losses and deployed predictions now, ranking in the background.

    Its curves describe the training. They choose no checkpoint, start or recipe. Every system is ranked with the
    refined positions and with the raw ones (``_raw``), the center detectors also after their first decoder evaluation
    (``_step1``, raw).

    .. code-block:: python

        progress = Progress(s, "cuda", pool)
        progress.start(arm, {"pass": 0}); rows = progress.finish()
    """

    def __init__(self, s: Study, device: str, pool: Executor | None, part: Part | None = None,
                 positions: np.ndarray | None = None, labels: Labels | None = None) -> None:
        # ``labels`` holds the site tables of ``positions`` if the part was loaded without tables.
        part = load_part(s, "primary") if part is None else part
        if positions is None:
            positions = pd.read_parquet(s.layout.manifest / "progress.parquet")["frame"].to_numpy(np.int64)
        self.s, self.device, self.pool = s, device, pool
        self.ctx = SC.build_context(s, "validation", positions, part.labels) if labels is None else \
            SC.build_context(s, "validation", None, labels)
        self.kind, self.names = self.ctx.frames["kind"].to_numpy(), self.ctx.frames["frame_id"].to_numpy(object)
        examples, size = site_examples(s.centers, part, positions), int(s.v2["train"]["microbatch"])
        # Batches hold one kind only, so that its losses can be told apart. Site lists stay on the CPU.
        self.batches = []
        for kind in KINDS:
            rows = np.flatnonzero(self.kind == kind)
            for k, batch in enumerate(loader(s, examples, rows.tolist(), device)):
                own = {n: v if n.startswith(("accepted", "unresolved")) else v.to(device) for n, v in batch.items()}
                self.batches.append((kind, rows[k * size:(k + 1) * size], own))
        self.thread = ThreadPoolExecutor(1)
        self.waiting: list[Future] = []

    @torch.no_grad()
    def start(self, arm: Arm, row: dict[str, Any], draw: int = 0) -> None:
        """Evaluate the present weights in evaluation mode; :meth:`finish` returns the completed row."""
        arm.model.eval()
        totals: dict[tuple[str, str], float] = {}
        jobs: list[tuple[str, np.ndarray, Any]] = []
        limits = float(self.s.v2["loss"]["sigma_px"]), float(self.s.v2["decode"]["max_offset_px"])
        for kind, frames, batch in self.batches:
            losses, outputs = self._centers(arm, frames, batch, draw) if isinstance(arm, CenterArm) \
                else self._maps(arm, batch)
            for name, v in losses.items():
                totals[name, kind] = totals.get((name, kind), 0.0) + float(v) * len(frames)
            angle = batch["angle"].cpu().numpy()
            jobs += [(step, frames, self.pool.submit(work, (*job, angle, *limits)) if self.pool
                      else work((*job, angle, *limits))) for step, work, job in outputs]
        arm.model.train()
        row |= {f"val_{name}_{kind}": v / int((self.kind == kind).sum()) for (name, kind), v in totals.items()}
        self.waiting.append(self.thread.submit(self._score, jobs, row))

    def _maps(self, arm: GridArm, batch: Mapping[str, torch.Tensor]) -> tuple[dict[str, Any], list[Any]]:
        out = arm.forward(batch)
        maps = torch.cat([out["heatmaps"][0], out["flow"]], dim=1).float().cpu().numpy()
        losses = arm.losses(out, batch, denominators(batch, LEVELS))
        return {k: losses[k] for k in ("loss", "heatmap", "flow")}, [("", map_tables, (maps,))]

    def _centers(self, arm: CenterArm, frames: np.ndarray, batch: Mapping[str, torch.Tensor], draw: int
                 ) -> tuple[dict[str, Any], list[Any]]:
        sites, kept = [g.to(arm.device) for g in arm.sites(batch)], {}
        *_, vectors = arm.predict(batch["img"], batch["angle"], self.names[frames].tolist(), draw, kept)
        steps = kept["steps"]
        parts = [set_loss(z, c, sites, batch["valid_lv0"], finish_assignment(start_assignment(
            z, c, sites, arm.cfg, arm.threads), arm.device), arm.cfg) for z, c in steps]
        losses = {k: sum(p[k] for p in parts) / len(parts) for k in ("loss", "confidence", "center")}
        flow = flow_loss(kept["flow"], batch, denominators(batch, LEVELS)["flow"], self.s.v2["loss"])
        losses |= {"set": losses["loss"], "flow": flow, "loss": losses["loss"] + flow}
        losses |= {f"set_step{k + 1}": p["loss"] for k, p in enumerate(parts)}
        return losses, [(name, query_tables, tuple(v.float().cpu().numpy() for v in (*steps[k], vectors)))
                        for name, k in (("_step1", 0), ("", -1))]

    def _score(self, jobs: Sequence[tuple[str, np.ndarray, Any]], row: dict[str, Any]) -> dict[str, Any]:
        budget = float(self.s.cfg["evaluation"]["budget"])
        for step in dict.fromkeys(name for name, _, _ in jobs):
            tables: dict[int, Any] = {}
            for name, frames, job in jobs:
                if name == step:
                    tables |= dict(zip(frames.tolist(), job.result() if isinstance(job, Future) else job, strict=True))
            order = sorted(tables)
            maxima, one = concat_frames([tables[i] for i in order], order), np.ones((1, self.ctx.n_families))
            row[f"val_kept_per_frame{step}"] = float((maxima["suppressor_2"] < 0).sum() / len(self.kind))
            # The flow belongs to the last evaluation, so the first one is shown at its raw positions only.
            for label, name in ((step, RAW),) if step else (("_raw", RAW), ("", REFINED)):
                ev = SC.match_events(self.s, self.ctx, view(maxima, name), pool=None)
                for kind in KINDS:
                    ranking = masked_ranking(self.ctx, ev, self.kind == kind)
                    row |= {f"val_{g}50{label}_{kind}": float(ranking.froc(one, budget, g)["y"][0])
                            for g in ("all", "weak")}
                row |= {f"val_{g}50{label}": float(np.mean([row[f"val_{g}50{label}_{k}"] for k in KINDS]))
                        for g in ("all", "weak")}
        return row

    def finish(self) -> list[dict[str, Any]]:
        """Wait for all rankings and return their rows."""
        rows = [f.result() for f in self.waiting]
        self.waiting = []
        return rows


# ---------------------------------------------------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------------------------------------------------


def digests(model: torch.nn.Module) -> dict[str, str]:
    """Hashes of the U-Net with its angle conditioning, the heatmap head, the flow head and the center decoder.

    The names inside the U-Net are the same in all systems, so equal weights have equal hashes.

    .. code-block:: python

        digests(arm.model)["encoder"][:12]
    """
    groups: dict[str, dict[str, torch.Tensor]] = {}
    state = model.state_dict()
    centers = any(k.startswith("image.") for k in state)
    for name, v in state.items():
        own = name.removeprefix("image.")
        head = next((v for k, v in HEADS.items() if own.startswith(k)), "encoder")
        group = "decoder" if centers and own == name else head
        groups.setdefault(group, {})[own] = v
    return {k: state_sha256(v) for k, v in groups.items()}


def passes_of(system: str, plan: Sequence[int]) -> tuple[int, int]:
    """First pass of the stream and number of passes of a fit under a plan ``(shared, further)``.

    .. code-block:: python

        passes_of("ordinary", (2, 3))        # (2, 3)
    """
    shared, further = map(int, plan)
    return (0, shared) if system == SHARED else (shared, further)


def fit_signature(s: Study, system: str, seed: int, plan: Sequence[int], data: FitData, start: str | None) -> str:
    """Identity of a fit: science, plan, system, seed, frames, labels, streams, training code and starting weights.

    .. code-block:: python

        fit_signature(s, "shared", 0, (2, 3), data, None)
    """
    first, count = passes_of(system, plan)
    return json_sha256({"science": science_sha256(s), "system": system, "seed": int(seed), "plan": list(plan),
                        "data": data.signature, "code": code_digest("training"), "start": start,
                        "streams": [data.schedule.digest(seed, first + j) for j in range(count)]})


def load_state(s: Study, system: str, seed: int) -> dict[str, Any]:
    """The final state of a complete fit of this study; no other checkpoint can be loaded through the study.

    Raises
    ------
    RuntimeError
        If the fit is incomplete, or its file differs from the record or belongs to another configuration.

    .. code-block:: python

        load_state(s, "advanced", 1)["model"]
    """
    fit_dir, name = s.first.layout.fit_dir(system, seed), fit_name(system, seed)
    done = read_json(fit_dir / "done.json") if (fit_dir / "done.json").is_file() else None
    if done is None or done["status"] != "complete" or done["science_sha256"] != science_sha256(s.first):
        raise RuntimeError(f"{name}: no complete fit of this configuration")
    path = fit_dir / done["checkpoint"]["path"]
    if sha256_file(path) != done["checkpoint"]["sha256"]:
        raise RuntimeError(f"{name}: the final checkpoint differs from its record")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["signature"] != done["signature"] or state["state"]["update"] != done["horizon"]:
        raise RuntimeError(f"{name}: the checkpoint is not the end of the recorded fit")
    return state


def run_fit(s: Study, system: str, seed: int, plan: Sequence[int], data: FitData, device: str, *,
            progress: Progress | None = None, guard: Callable[[int, float], str | None] | None = None,
            max_updates: int | None = None) -> dict[str, Any]:
    """Train or resume one fit. A paused fit continues where it stopped, with the same weights, optimizer and stream.

    ``guard(updates_left, seconds_per_update)`` is asked every hundred updates; a reason saves the state and pauses.

    .. code-block:: python

        run_fit(s, "diffusion", 1, (4, 4), data, "cuda")["update"]        # 4008
    """
    name, fit_dir = fit_name(system, seed), s.layout.fit_dir(system, seed)
    fit_dir.mkdir(parents=True, exist_ok=True)
    numerics, t = configure(s), s.v2["train"]
    eff, micro = int(t["effective_batch"]), int(t["microbatch"])
    per_pass, (first, count) = data.schedule.slots // eff, passes_of(system, plan)
    if data.schedule.slots % eff or eff % micro:
        raise ValueError(f"invalid schedule: batch {eff}/{micro}, {data.schedule.slots} slots")
    start = None if system == SHARED else load_state(s, SHARED, seed)
    signature = fit_signature(s, system, seed, plan, data, None if start is None else start["signature"])
    if (fit_dir / "done.json").is_file():
        done = read_json(fit_dir / "done.json")
        if done["signature"] != signature:
            raise RuntimeError(f"{name} was trained under another configuration, plan, data or code")
        return done
    horizon = count * per_pass
    arm = make_arm(s, system, seed, horizon, device, queries(s) if system in CENTERS else None,
                   None if start is None else start["model"], data.part.frames["frame_id"].to_numpy(object))
    state: dict[str, Any] = {"update": 0, "history": [], "trace": [], "wall": 0.0, "delivered": [], "streams": {}}
    trained = {id(p) for g in arm.optimizer.param_groups for p in g["params"]}
    fork = {"start": digests(arm.model), "optimizer_states": len(arm.optimizer.state),
            "flow_trained": all(id(p) in trained for n, p in arm.model.named_parameters() if "net._flow." in n),
            "optimizer": {k: t[k] for k in ("lr", "min_lr", "weight_decay", "betas")}}
    resume = fit_dir / "resume.pt"
    if resume.is_file():
        if sha256_file(resume) != read_json(resume.with_suffix(".json"))["sha256"]:
            raise RuntimeError(f"{name}: resume.pt differs from its record")
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise RuntimeError(f"{name}: resume file from another configuration, plan, data or code")
        arm.model.load_state_dict(saved["model"])
        arm.optimizer.load_state_dict(saved["optimizer"])
        _set_rng_state(saved["rng"])
        state = saved["state"]
    else:
        write_json(fit_dir / "fit.json", {
            "system": system, "seed": seed, "plan": list(plan), "signature": signature, "numerics": numerics,
            "first_pass": first, "passes": count, "updates_per_pass": per_pass, "horizon": horizon, "fork": fork,
            "effective_batch": eff, "data": data.signature, "queries": getattr(arm, "queries", None),
            "times": getattr(arm, "times", None), "input_noise_px": getattr(arm, "input_noise_px", None),
            "parameters": sum(p.numel() for p in arm.model.parameters()),
            "parameters_flow": sum(p.numel() for n, p in arm.model.named_parameters() if "net._flow." in n)})
    del start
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
        atomic_torch_save({"signature": signature, "system": system, "seed": seed, "model": arm.model.state_dict(),
                           "optimizer": arm.optimizer.state_dict(), "rng": _rng_state(), "state": state}, resume)
        write_json(resume.with_suffix(".json"), {"sha256": sha256_file(resume), "update": state["update"],
                                                 "signature": signature, "utc": utc()})

    def observe(index: int) -> None:
        """Losses and ranking of the state after ``index`` passes of this fit; ``pass`` counts from the shared fit."""
        row = {"pass": first + index, "update": state["update"], "train_seconds": state["wall"],
               "lr": lr_at(s.v2, max(state["update"] - 1, 0), horizon)}
        if index:
            recent = pd.DataFrame(state["trace"][-per_pass:]).drop(columns=["update", "lr"]).mean()
            row |= {f"train_{k}": float(v) for k, v in recent.items()}
        if device.startswith("cuda"):
            row |= {"gpu_peak_bytes": int(torch.cuda.max_memory_allocated()),
                    "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        if progress is not None:
            progress.start(arm, row)
        state["history"].append(dict(row))

    def finish(status: str, reason: str) -> dict[str, Any]:
        rec = {"system": system, "seed": seed, "plan": list(plan), "status": status, "reason": reason,
               "update": state["update"], "horizon": horizon, "first_pass": first, "passes": count,
               "updates_per_pass": per_pass, "signature": signature, "science_sha256": science_sha256(s),
               "fork": fork, "streams": state["streams"], "train_seconds": state["wall"], "numerics": numerics}
        if status == "complete":
            path = fit_dir / f"pass-{first + count}.pt"
            keep_state(resume, path)
            rec |= {"checkpoint": {"path": path.name, "sha256": sha256_file(path)}, "final": digests(arm.model)}
        write_json(fit_dir / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            for old in (fit_dir / "status.json", resume, resume.with_suffix(".json")):
                old.unlink(missing_ok=True)
        return rec

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    if not state["history"]:
        observe(0)
    elif progress is not None and "val_all50" not in state["history"][-1]:
        progress.start(arm, state["history"][-1])       # stopped before the ranking of this pass was saved
    every, ask = (int(s.cfg["resources"][k]) for k in ("checkpoint_every_updates", "pace_check_updates"))
    while state["update"] < horizon:
        index, step = divmod(state["update"], per_pass)
        order = data.schedule.positions(seed, first + index)
        batches = iter(loader(s, data.examples(system), order[step * eff:].tolist(), device))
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
        if digest != data.schedule.digest(seed, first + index):
            raise RuntimeError(f"{name}: pass {first + index} did not deliver the scheduled frames")
        state["streams"][str(first + index)], state["delivered"] = digest, []
        observe(index + 1)
        halt = Stop.flag or (max_updates is not None and state["update"] >= max_updates)
        save(wait=halt or state["update"] == horizon)
        if halt and state["update"] < horizon:
            return finish("paused", "signal" if Stop.flag else "max_updates")
    return finish("complete", "planned_passes")


def check_forks(records: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """What breaks the paired design of a seed, from the ``done.json`` records of its five fits; empty if nothing does.

    All four copies must start from the final U-Net and flow head of the shared fit and train both, with an empty
    optimizer, the same schedule, number of updates and frames. Only Spotiflow keeps the heatmap head. The center
    detectors must share their first decoder weights.

    .. code-block:: python

        check_forks({k: read_json(s.layout.fit_dir(k, 0) / "done.json") for k in ("shared", *FITTED)})
    """
    shared, others = records[SHARED], {k: v for k, v in records.items() if k != SHARED}
    one = next(iter(others.values()))
    wrong = []
    for k, r in others.items():
        begin = r["fork"]["start"]
        for part in ("encoder", "flow", *(() if k in CENTERS else ("heatmap",))):
            if begin.get(part) != shared["final"][part]:
                wrong.append(f"{k} did not start from the shared {part}")
        if k in CENTERS and ("heatmap" in begin or
                             begin["decoder"] != others[CENTERS[0]]["fork"]["start"]["decoder"]):
            wrong.append(f"{k} has a heatmap head or another decoder at the start")
        if not r["fork"]["flow_trained"] or r["final"]["flow"] == begin.get("flow"):
            wrong.append(f"the flow head of {k} was not trained")
        if r["fork"]["optimizer_states"] or r["fork"]["optimizer"] != one["fork"]["optimizer"]:
            wrong.append(f"{k} did not start with the common new optimizer")
        if (r["horizon"], r["update"], r["streams"]) != (one["horizon"], one["horizon"], one["streams"]):
            wrong.append(f"{k} differs in updates or frames")
    ends = {json_sha256(r["final"]) for r in records.values()}
    if len(ends) != len(records) or len({r["final"]["flow"] for r in records.values()}) != len(records):
        wrong.append("two fits ended with identical weights, so they were not independent")
    return wrong


__all__ = ["FitData", "Progress", "check_forks", "configure", "digests", "fit_data", "fit_signature", "load_state",
           "passes_of", "queries", "run_fit"]
