"""One fit: the common loss, optimizer, frame stream and schedule around any of the three detectors.

All updates use the native four-grid loss of the project (MS4) with 32-bit reductions over the 16 images of an update,
also if they pass the network in several smaller batches. Only the weights after the last scheduled pass are used;
the progress curves choose nothing. The learning rate rises linearly over the first 500 updates and then falls along a
cosine; both belong to the horizon of the fit. A flat curve at its end shows a small learning rate, not convergence.

Every update looks at its loss and at all gradients before the optimizer does. If one of them is not finite, the fit
stops there, its last saved state stays, and a record keeps an unchanged study from another attempt.

Dropout and drop path of an update draw from a stream named after that update. A resumed fit therefore continues as an
uninterrupted one would, up to the atomic additions in the backward pass of the DCNv4 kernel.

Every saved state is a file of its own, named after its hash. It counts once ``resume.json`` points to it, and the state
before it is deleted only after that. A crash at any moment leaves one complete state that the pointer names.

.. code-block:: python

    data = fit_data(s)
    run_fit(s, "hrformer_s", 18, policy, data, "cuda", progress=progress)["status"]
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.hr_small.checks import gradient_problems
from bragg_spotiflow.hr_small.models import build_model, identity, matched_hashes, save_memory
from bragg_spotiflow.hr_small.prepare import make_schedule
from bragg_spotiflow.hr_small.settings import (
    KINDS,
    LEVELS,
    SYSTEMS,
    HRStudy,
    batched,
    code_digest,
    finished,
    science_sha256,
    utc,
)
from bragg_spotiflow.loss import denominators, merge_denominators
from bragg_spotiflow.model import state_sha256, stream_seed
from bragg_spotiflow.rotated.arrays import load_part
from bragg_spotiflow.rotated.positions import RAW, REFINED, map_tables, view
from bragg_spotiflow.rotated.sampler import SiblingSchedule
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state, atomic_parquet
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round3.maxima import concat_frames
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round6.grids import coefficients
from bragg_spotiflow.round6.loss import grid_loss
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES
from bragg_spotiflow.round7.sampler import stream_sha256
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.round7.training import masked_ranking
from bragg_spotiflow.train import configure_determinism

FP32, BF16 = "fp32", "bf16"
LOSS = "MS4"                                   # the four native grids with factors 1, 1/4, 1/16 and 1/64
FAILURE = "nonfinite.json"                     # in the folder of a fit; closes the study until someone decides


@dataclass(frozen=True)
class Policy:
    """How the hardware is used; the same for all three systems.

    ``batch`` images pass the network at once, ``16 / batch`` such groups make one update. ``save_memory`` recomputes
    the blocks of the new backbones in the backward pass. ``strict`` refuses operations without a fixed order.

    .. code-block:: python

        Policy("fp32", 16, 32)
    """

    precision: str
    batch: int
    predict: int
    save_memory: bool = False
    strict: bool = True


def configure(s: HRStudy, strict: bool = True) -> dict[str, Any]:
    """Deterministic settings of the rotated study, with the numbers that a GPU really uses.

    .. code-block:: python

        configure(s)["cudnn_allow_tf32"]        # True: 32-bit sums of factors with 11 significant bits
    """
    numerics = configure_determinism(s.v2)
    torch.use_deterministic_algorithms(numerics["deterministic"], warn_only=not strict)
    torch.utils.deterministic.fill_uninitialized_memory = False
    return numerics | {"strict": strict, "weights": "float32", "loss": "float32", "dcnv4_and_scan": "float32",
                       "matmul_precision": torch.get_float32_matmul_precision(),
                       "not_deterministic": ["DCNv4 backward (atomic additions)"]}


@dataclass
class FitData:
    """Training frames with their targets, the frame order and the digests that identify both.

    .. code-block:: python

        data = fit_data(s); data.schedule.slots
    """

    part: Part
    examples: DetectorExamples
    schedule: SiblingSchedule
    signature: dict[str, Any]


def fit_data(s: HRStudy) -> FitData:
    """The training part with the frozen frame order.

    .. code-block:: python

        len(fit_data(s).examples)        # 160350
    """
    part, record = load_part(s, "train", tables=False), finished(s, "schedule")["record"]
    examples = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), np.arange(len(part.frames)))
    return FitData(part, examples, make_schedule(s, part), {
        "schedule": record["schedule_sha256"], "frames": part.labels.cache.record["frame_order_sha256"],
        "labels": part.labels.cache.record["sha256"]})


# ---------------------------------------------------------------------------------------------------------------------
# Learning rate
# ---------------------------------------------------------------------------------------------------------------------


def warm_updates(s: HRStudy, horizon: int) -> int:
    """Updates of the linear warm-up: 500, but at least two and at most a quarter of the horizon.

    Every allowed number of passes has more than 10,000 updates, so only synthetic fits get a shorter one.

    .. code-block:: python

        warm_updates(s, 10020), warm_updates(s, 12)        # (500, 3)
    """
    return min(int(s.cfg["training"]["warmup"]["updates"]), max(2, horizon // 4))


def lr_at(s: HRStudy, update: int, horizon: int) -> float:
    """Learning rate of an update: linear from the start value to ``lr``, then a cosine to ``min_lr`` at the last one.

    The first ``warm_updates`` indices do not depend on the horizon in the study, whatever number of passes is chosen.

    .. code-block:: python

        [lr_at(s, u, 18036) for u in (0, 499, 18035)]        # [1e-05, 0.0001, 1e-06]
    """
    t, peak = s.v2["train"], warm_updates(s, horizon) - 1                            # index with the full rate
    if update <= peak:
        part = update / peak
        return float(t["lr"] * part + float(s.cfg["training"]["warmup"]["start"]) * (1.0 - part))
    part = (update - peak) / (horizon - 1 - peak)
    return float(t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1.0 + math.cos(math.pi * part)))


def schedule_record(s: HRStudy, horizon: int) -> dict[str, Any]:
    """What fixes the learning rate of every update of a fit; saved with each state and compared on resuming.

    .. code-block:: python

        schedule_record(s, 18036)["warmup_updates"]        # 500
    """
    t = s.v2["train"]
    return {"horizon": int(horizon), "warmup_updates": warm_updates(s, horizon),
            "start": float(s.cfg["training"]["warmup"]["start"]), "peak": float(t["lr"]), "end": float(t["min_lr"])}


def probe_horizon(s: HRStudy, slots: int) -> int:
    """Updates of the longest schedule, for throwaway updates: with an index below 500 they get the learning rate that
    this update has in every allowed schedule.

    .. code-block:: python

        probe_horizon(s, 16032)        # 22044
    """
    return max(s.cfg["training"]["passes"]) * int(slots) // int(s.v2["train"]["effective_batch"])


# ---------------------------------------------------------------------------------------------------------------------
# One update
# ---------------------------------------------------------------------------------------------------------------------


class NonFinite(FloatingPointError):
    """A loss or a gradient that is not finite, found before the optimizer used it.

    .. code-block:: python

        NonFinite("hrformer_s", 7, ["flow: nan"]).quantities        # ['flow: nan']
    """

    def __init__(self, system: str, update: int, quantities: Sequence[str]) -> None:
        more = f"; and {len(quantities) - 3} more" if len(quantities) > 3 else ""
        super().__init__(f"{system}: not finite at update {update}: {'; '.join(quantities[:3])}{more}")
        self.system, self.update, self.quantities = system, int(update), list(quantities)


def component(name: str) -> str:
    """The part of a detector that a parameter belongs to.

    .. code-block:: python

        component("net._post.heads.0.0.block.0.weight")        # 'heatmap_heads'
    """
    for prefix, part in (("net._post", "heatmap_heads"), ("net._flow", "flow_head"), ("condition", "angle_encoder"),
                         ("films", "film")):
        if name.startswith(prefix):
            return part
    return "backbone"


class Arm:
    """A detector with its optimizer and the one training step of the study.

    .. code-block:: python

        arm = Arm(s, "hrvmamba_s", horizon=18036, device="cuda", policy=policy)
        arm.step(microbatches, update=0)["loss"]
    """

    def __init__(self, s: HRStudy, system: str, horizon: int, device: str, policy: Policy) -> None:
        self.s, self.system, self.horizon, self.device, self.policy = s, system, int(horizon), device, policy
        self.seed = int(s.cfg["training"]["seeds"][0])
        self.model = build_model(s, system)
        self.init = identity(self.model)
        save_memory(self.model, policy.save_memory)
        self.model.to(device).train()
        t = s.v2["train"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                           weight_decay=t["weight_decay"])
        self.factors = coefficients(s.r6, LOSS)
        own = s.cfg["training"]
        self.every, self.near = int(own["gradient_every"]), float(own["inspected"]["near"])
        self.marks = {int(u) for u in own["inspected"]["updates"]}           # a fit adds the ends of its passes

    def forward(self, batch: Mapping[str, torch.Tensor], precision: str | None = None) -> dict[str, Any]:
        """The four heatmaps and the flow of a batch on the device, in the precision of the policy."""
        reduced = (precision or self.policy.precision) == BF16
        with torch.autocast(torch.device(self.device).type, torch.bfloat16, enabled=reduced):
            return self.model(batch["img"], batch["angle"])

    def losses(self, out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], den: Mapping[str, Any]
               ) -> dict[str, torch.Tensor]:
        """The terms of the native four-grid loss with the denominators of the whole update.

        Pixel weights of the finest heatmap and of the flow are 11 where the target or the raw logit reaches 0.01, and
        1 elsewhere. The target-only weight of the previous comparison with query detectors is not used.
        """
        cfg = self.s.v2["loss"]
        return grid_loss(out, batch, den, {}, self.factors, float(cfg["pos_weight"]), float(cfg["positive_threshold"]))

    def inspected(self, update: int) -> bool:
        """Whether an update also logs its norms and the use of the loss weights."""
        return update % self.every == 0 or update in self.marks

    def weighting(self, out: Mapping[str, Any], batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Pixels of a microbatch on the full grid: valid, background, background with the weight 11, and valid ones
        whose logit lies close to the threshold of this weight. The comparisons are those of the loss."""
        z, threshold = out["heatmaps"][0].detach(), float(self.s.v2["loss"]["positive_threshold"])
        valid = batch["valid_lv0"] > 0
        background = valid & (batch["heatmap_lv0"].to(z.dtype) < threshold)
        near = valid & ((z.float() - threshold).abs() <= self.near)
        return torch.stack([x.sum() for x in (valid, background, background & (z >= threshold), near)])

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One update: accumulate the gradients of all microbatches, step once and return the logged terms.

        Raises
        ------
        NonFinite
            If a term of the loss or a gradient is not finite. Weights and optimizer are then unchanged.
        """
        den = merge_denominators([denominators(b, LEVELS) for b in microbatches])
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(self.s, update, self.horizon)
        torch.manual_seed(stream_seed(self.s.cfg["experiment_id"], self.seed, "stochastic", self.system, update)
                          % 2**63)
        self.optimizer.zero_grad(set_to_none=True)
        logs: dict[str, Any] = {}
        inspected, pixels = self.inspected(update), []
        for cpu in microbatches:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in cpu.items()}
            out = self.forward(batch)
            terms = self.losses(out, batch, den)
            terms["loss"].backward()
            if inspected:
                pixels.append(self.weighting(out, batch))
            for k, v in terms.items():
                logs[k] = logs.get(k, 0.0) + v.detach()
        logs |= {f"scaled_{side}": logs[f"raw_{side}"] * f for side, f in self.factors.items()}
        # The largest entry is finite only if every entry of every gradient is.
        logs["gradient_max"] = torch.nn.utils.get_total_norm(
            [p.grad for p in self.model.parameters() if p.grad is not None], math.inf)
        if inspected:
            valid, background, weighted, near = torch.stack(pixels).sum(dim=0)
            logs |= self.norms() | {
                "valid_pixels": valid, "background_pixels": background,
                "background_weight_11": weighted / background.clamp(min=1), "logit_near": near / valid.clamp(min=1)}
        values = dict(zip(logs, torch.stack([v.float() for v in logs.values()]).tolist(), strict=True))
        bad = [f"{k}: {v}" for k, v in values.items() if not math.isfinite(v)]
        if bad:
            raise NonFinite(self.system, update, [x for x in bad if not x.startswith("gradient_max")]
                            + gradient_problems(self.model))
        self.optimizer.step()
        return values

    def norms(self) -> dict[str, torch.Tensor]:
        """L2 norms of the present gradients of each part of the detector and of all together, and of the weights of
        the backbone before the update."""
        parts: dict[str, list[torch.Tensor]] = {}
        weights = []
        for name, p in self.model.named_parameters():
            if p.grad is not None:
                parts.setdefault(component(name), []).append(p.grad.float().square().sum())
            if component(name) == "backbone":
                weights.append(p.detach().float().square().sum())
        squares = {k: torch.stack(v).sum() for k, v in parts.items()}
        return {f"gradient_{k}": v.sqrt() for k, v in (squares | {"all": sum(squares.values())}).items()} | {
            "weights_backbone": torch.stack(weights).sum().sqrt()}


# ---------------------------------------------------------------------------------------------------------------------
# Progress panel
# ---------------------------------------------------------------------------------------------------------------------


class Progress:
    """The fixed learning panel of validation frames: losses now, rankings in the background.

    The curves describe the training. They choose no checkpoint, schedule or system. Every row holds the metrics with
    the refined positions and with the raw ones (``_raw``). Predictions are made in 32-bit floats, with the running
    statistics that batch normalization has at that moment. ``angles`` adds the recall of every view and angle.

    .. code-block:: python

        progress = Progress(s, 32, "cuda", pool)
        progress.start(arm, {"pass": 0}); rows = progress.finish()
    """

    def __init__(self, s: HRStudy, batch: int, device: str, pool: Executor | None, part: Part | None = None,
                 positions: np.ndarray | None = None, labels: Labels | None = None) -> None:
        # ``labels`` holds the site tables of ``positions`` if the part was loaded without tables.
        part = load_part(s, "primary") if part is None else part
        if positions is None:
            positions = pd.read_parquet(s.layout.manifest / "progress.parquet")["frame"].to_numpy(np.int64)
        self.s, self.device, self.pool = s, device, pool
        self.ctx = SC.build_context(s, "validation", positions, part.labels) if labels is None else \
            SC.build_context(s, "validation", None, labels)
        self.kind = self.ctx.frames["kind"].to_numpy()
        self.angle = self.ctx.frames["alpha_mrad"].to_numpy().astype(int)
        examples = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), positions)
        # A batch holds one kind of view only, so that its losses can be told apart.
        self.batches = []
        for kind in KINDS:
            rows = np.flatnonzero(self.kind == kind)
            for k, own in enumerate(loader(batched(s, batch), examples, rows.tolist(), device)):
                self.batches.append((kind, rows[k * batch:(k + 1) * batch], {n: v.to(device) for n, v in own.items()}))
        self.thread = ThreadPoolExecutor(1)
        self.waiting: list[Future] = []

    @torch.no_grad()
    def start(self, arm: Arm, row: dict[str, Any], angles: bool = False) -> None:
        """Evaluate the present weights in evaluation mode; :meth:`finish` returns the completed row."""
        arm.model.eval()
        totals: dict[tuple[str, str], float] = {}
        jobs: list[tuple[np.ndarray, Any]] = []
        limits = float(self.s.v2["loss"]["sigma_px"]), float(self.s.v2["decode"]["max_offset_px"])
        for kind, frames, batch in self.batches:
            out = arm.forward(batch, FP32)
            losses = arm.losses(out, batch, denominators(batch, LEVELS))
            for name in ("loss", "heatmap", "flow"):
                totals[name, kind] = totals.get((name, kind), 0.0) + float(losses[name]) * len(frames)
            maps = torch.cat([out["heatmaps"][0], out["flow"]], dim=1).cpu().numpy()
            job = (maps, batch["angle"].cpu().numpy(), *limits)
            jobs.append((frames, self.pool.submit(map_tables, job) if self.pool else map_tables(job)))
        arm.model.train()
        row |= {f"val_{name}_{kind}": v / int((self.kind == kind).sum()) for (name, kind), v in totals.items()}
        self.waiting.append(self.thread.submit(self._score, jobs, row, angles))

    def _score(self, jobs: Sequence[tuple[np.ndarray, Any]], row: dict[str, Any], angles: bool) -> dict[str, Any]:
        budget, tables = float(self.s.cfg["evaluation"]["budget"]), {}
        for frames, job in jobs:
            tables |= dict(zip(frames.tolist(), job.result() if isinstance(job, Future) else job, strict=True))
        order = sorted(tables)
        maxima, one = concat_frames([tables[i] for i in order], order), np.ones((1, self.ctx.n_families))
        row["val_kept_per_frame"] = float((maxima["suppressor_2"] < 0).sum() / len(self.kind))
        for label, name in (("_raw", RAW), ("", REFINED)):
            ev = SC.match_events(self.s, self.ctx, view(maxima, name), pool=None)
            for kind in KINDS:
                ranking = masked_ranking(self.ctx, ev, self.kind == kind)
                row |= {f"val_{g}50{label}_{kind}": float(ranking.froc(one, budget, g)["y"][0])
                        for g in ("all", "weak")}
                for a in ANGLES if angles else ():               # NaN if a list ends below 50 false positives per frame
                    ranking = masked_ranking(self.ctx, ev, (self.kind == kind) & (self.angle == a))
                    row[f"val_all50{label}_{kind}_{a}"] = float(ranking.froc(one, budget, "all")["y"][0])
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


def fit_signature(s: HRStudy, system: str, passes: int, policy: Policy, data: FitData) -> str:
    """Identity of a fit: science, system, passes, hardware policy, frames, labels, frame order and training code.

    .. code-block:: python

        fit_signature(s, "spotiflow", 18, policy, data)
    """
    seed = int(s.cfg["training"]["seeds"][0])
    return json_sha256({"science": science_sha256(s), "system": system, "seed": seed, "passes": int(passes),
                        "policy": vars(policy), "data": data.signature, "code": code_digest("hr-training"),
                        "streams": [data.schedule.digest(seed, j) for j in range(passes)]})


def sync(path: Path) -> None:
    """Wait until a file, or the names in a folder, are on the disk.

    .. code-block:: python

        sync(path); sync(path.parent)
    """
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def commit_state(folder: Path, state: Mapping[str, Any], record: Mapping[str, Any]) -> Path:
    """Save a state beside the last one, then make it the valid one with a single atomic change of ``resume.json``.

    .. code-block:: python

        commit_state(folder, {"model": model.state_dict()}, {"update": 500}).name        # 'resume-3f0c...pt'
    """
    folder.mkdir(parents=True, exist_ok=True)
    draft, pointer = folder / "resume.tmp", folder / "resume.json"
    torch.save(dict(state), draft)
    sync(draft)
    digest = sha256_file(draft)
    path = folder / f"resume-{digest[:16]}.pt"             # never the name of another state, so nothing is overwritten
    os.replace(draft, path)
    sync(folder)
    new = folder / "resume.json.new"
    write_json(new, {**record, "file": path.name, "sha256": digest})
    sync(new)
    os.replace(new, pointer)                                                              # from here on it counts
    sync(folder)
    for old in folder.glob("resume-*.pt"):
        if old != path:
            old.unlink()
    return path


def committed_state(folder: Path) -> Path | None:
    """The file of the last committed state after a check of its hash; ``None`` before the first one.

    Files that no pointer names come from an interrupted save and are ignored.

    Raises
    ------
    RuntimeError
        If the committed file is missing or changed.

    .. code-block:: python

        torch.load(committed_state(folder), weights_only=False)["state"]["update"]
    """
    pointer = folder / "resume.json"
    if not pointer.is_file():
        return None
    record = read_json(pointer)
    path = folder / record["file"]
    if not path.is_file() or sha256_file(path) != record["sha256"]:
        raise RuntimeError(f"{folder.parent.name}/{folder.name}: the saved state {path.name} is missing or differs "
                           "from its record")
    return path


def record_failure(s: HRStudy, system: str, err: NonFinite, details: Mapping[str, Any]) -> Path:
    """Write why a fit stopped at a value that is not finite, atomically and once.

    .. code-block:: python

        record_failure(s, "spotiflow", NonFinite("spotiflow", 7, ["loss: nan"]), {"pass": 0, "precision": "fp32"})
    """
    folder = s.layout.fit_dir(system, int(s.cfg["training"]["seeds"][0]))
    path, new = folder / FAILURE, folder / f"{FAILURE}.new"
    write_json(new, {"system": system, "update": err.update, "quantities": err.quantities[:20],
                     "quantities_in_total": len(err.quantities), "experiment_id": s.cfg["experiment_id"],
                     "science_sha256": science_sha256(s), "code_sha256": code_digest("hr-training"), "utc": utc(),
                     "job": os.environ.get("SLURM_JOB_ID"), **details})
    sync(new)
    os.replace(new, path)
    sync(folder)
    return path


def failures(s: HRStudy) -> list[str]:
    """One line per fit that stopped at a value that is not finite; a record that cannot be read counts as well.

    Repeating such a fit unchanged would reach the same update, so any record closes the study until someone decides.

    .. code-block:: python

        failures(s)        # ['hrformer_s stopped at update 7 (pass 1, fp32): loss: nan']
    """
    out = []
    for path in sorted(s.layout.fits.glob(f"*/*/{FAILURE}")):
        try:
            r = read_json(path)
            out.append(f"{r['system']} stopped at update {r['update']} (pass {r['pass'] + 1}, {r['precision']}): "
                       f"{'; '.join(r['quantities'][:3])}; see {path}")
        except (OSError, ValueError, KeyError, TypeError) as err:
            out.append(f"the record {path} of a value that is not finite cannot be read ({type(err).__name__})")
    return out


def load_state(s: HRStudy, system: str) -> dict[str, Any]:
    """The final state of a complete fit of this study; no other checkpoint can be loaded through the study.

    Raises
    ------
    RuntimeError
        If the fit is incomplete, or its file differs from the record or belongs to another configuration.

    .. code-block:: python

        load_state(s, "hrformer_s")["model"]
    """
    seed = int(s.cfg["training"]["seeds"][0])
    folder, name = s.layout.fit_dir(system, seed), fit_name(system, seed)
    done = read_json(folder / "done.json") if (folder / "done.json").is_file() else None
    if done is None or done["status"] != "complete" or done["science_sha256"] != science_sha256(s):
        raise RuntimeError(f"{name}: no complete fit of this configuration")
    path = folder / done["checkpoint"]["path"]
    if sha256_file(path) != done["checkpoint"]["sha256"]:
        raise RuntimeError(f"{name}: the final checkpoint differs from its record")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["signature"] != done["signature"] or state["state"]["update"] != done["horizon"]:
        raise RuntimeError(f"{name}: the checkpoint is not the end of the recorded fit")
    return state


def run_fit(s: HRStudy, system: str, passes: int, policy: Policy, data: FitData, device: str, *,
            initial: Mapping[str, Any] | None = None, progress: Progress | None = None,
            guard: Callable[[int, float], str | None] | None = None, max_updates: int | None = None
            ) -> dict[str, Any]:
    """Train or resume one fit. A paused fit continues where it stopped, with the same weights, optimizer and stream.

    ``initial`` is the frozen starting identity of the system; other starting weights are refused.
    ``guard(updates_left, seconds_per_update)`` is asked every hundred updates; a reason saves the state and pauses.

    Raises
    ------
    NonFinite
        If a loss or a gradient is not finite. The last saved state stays valid and :func:`failures` names the fit.

    .. code-block:: python

        run_fit(s, "spotiflow", 18, policy, data, "cuda")["update"]        # 18036
    """
    numerics, t, seed = configure(s, policy.strict), s.v2["train"], int(s.cfg["training"]["seeds"][0])
    name, folder, own = fit_name(system, seed), s.layout.fit_dir(system, seed), batched(s, policy.batch)
    folder.mkdir(parents=True, exist_ok=True)
    eff = int(t["effective_batch"])
    per_pass = data.schedule.slots // eff
    if data.schedule.slots % eff or eff % policy.batch:
        raise ValueError(f"invalid schedule: batch {eff}/{policy.batch}, {data.schedule.slots} slots")
    signature, horizon = fit_signature(s, system, passes, policy, data), passes * per_pass
    rate = schedule_record(s, horizon)
    if (folder / "done.json").is_file():
        done = read_json(folder / "done.json")
        if done["signature"] != signature:
            raise RuntimeError(f"{name} was trained under another configuration, schedule, data or code")
        return done
    arm = Arm(s, system, horizon, device, policy)
    arm.marks |= {k * per_pass - 1 for k in range(1, passes + 1)}
    if initial is not None and any(arm.init[k] != initial[k] for k in arm.init):
        raise RuntimeError(f"{name} does not start from the frozen weights")
    trained = {id(p) for g in arm.optimizer.param_groups for p in g["params"]}
    listed = [id(p) for g in arm.optimizer.param_groups for p in g["params"]]
    if len(listed) != len(trained) or trained != {id(p) for p in arm.model.parameters()}:
        raise RuntimeError(f"{name}: the optimizer does not hold every parameter exactly once")
    begin = {"init": arm.init, "optimizer_states": len(arm.optimizer.state), "parameter_groups": len(
        arm.optimizer.param_groups), "schedule": rate,
        "optimizer": {k: t[k] for k in ("lr", "min_lr", "weight_decay", "betas")}}
    state: dict[str, Any] = {"update": 0, "history": [], "trace": [], "wall": 0.0, "delivered": [], "streams": {}}
    resume = committed_state(folder)
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise RuntimeError(f"{name}: resume file from another configuration, schedule, data or code")
        if saved["schedule"] != rate or not 0 < saved["state"]["update"] <= horizon:
            raise RuntimeError(f"{name}: the saved learning-rate schedule {saved['schedule']} is not {rate}")
        arm.model.load_state_dict(saved["model"])
        arm.optimizer.load_state_dict(saved["optimizer"])
        _set_rng_state(saved["rng"])
        state = saved["state"]
    else:
        write_json(folder / "fit.json", {
            "system": system, "seed": seed, "passes": passes, "signature": signature, "numerics": numerics,
            "policy": vars(policy), "updates_per_pass": per_pass, "horizon": horizon, "begin": begin,
            "effective_batch": eff, "data": data.signature,
            "parameters": sum(p.numel() for p in arm.model.parameters())})
    with open(folder / "starts.jsonl", "a") as fh:
        fh.write(json.dumps({"utc": utc(), "update": state["update"], "host": socket.gethostname(),
                             "command": sys.argv, "code": code_revision(s.layout.project),
                             "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    Stop.install()

    def save(wait: bool = True) -> None:
        """Write logs and the complete state; a replay after a crash starts from here and rewrites later log rows."""
        if wait and progress is not None:
            ranked = {r["pass"]: r for r in progress.finish()}
            state["history"] = [ranked.get(r["pass"], r) for r in state["history"]]
        pd.DataFrame(state["history"]).to_csv(folder / "history.csv", index=False)
        if state["trace"]:
            atomic_parquet(pd.DataFrame(state["trace"]), folder / "trace.parquet")
        commit_state(folder, {"signature": signature, "system": system, "seed": seed, "model": arm.model.state_dict(),
                              "optimizer": arm.optimizer.state_dict(), "rng": _rng_state(), "state": state,
                              "schedule": rate},
                     {"update": state["update"], "horizon": horizon, "signature": signature, "utc": utc()})

    def observe(index: int) -> None:
        """Losses and ranking of the state after ``index`` passes."""
        row = {"pass": index, "update": state["update"], "train_seconds": state["wall"],
               "lr": lr_at(s, max(state["update"] - 1, 0), horizon)}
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
        rec = {"system": system, "seed": seed, "passes": passes, "status": status, "reason": reason,
               "update": state["update"], "horizon": horizon, "updates_per_pass": per_pass, "policy": vars(policy),
               "signature": signature, "science_sha256": science_sha256(s), "begin": begin,
               "streams": state["streams"], "train_seconds": state["wall"], "numerics": numerics}
        if status == "complete":
            path = folder / f"pass-{passes}.pt"
            path.unlink(missing_ok=True)
            os.link(committed_state(folder), path)
            rec |= {"checkpoint": {"path": path.name, "sha256": sha256_file(path)},
                    "final": {"state_sha256": state_sha256(arm.model), "matched": matched_hashes(arm.model)}}
        write_json(folder / ("done.json" if status == "complete" else "status.json"), rec)
        if status == "complete":
            for old in (folder / "status.json", folder / "resume.json", *folder.glob("resume-*.pt")):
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
        order = data.schedule.positions(seed, index)
        batches = iter(loader(own, data.examples, order[step * eff:].tolist(), device))
        t0, since = time.time(), step
        for _ in range(step, per_pass):
            group = [next(batches) for _ in range(eff // policy.batch)]
            try:
                logs = arm.step(group, state["update"])
            except NonFinite as err:
                saved = read_json(folder / "resume.json") if committed_state(folder) else {"update": 0, "file": None}
                record_failure(s, system, err, {
                    "seed": seed, "pass": index, "precision": policy.precision, "batch": policy.batch,
                    "horizon": horizon, "signature": signature, "frames": [int(i) for x in group for i in x["index"]],
                    "last_valid_state": {k: saved.get(k) for k in ("update", "file", "sha256")},
                    "recent": state["trace"][-10:]})
                raise
            state["delivered"] += [int(i) for x in group for i in x["index"]]
            state["trace"].append({"update": state["update"], "lr": arm.optimizer.param_groups[0]["lr"], **logs})
            state["update"] += 1
            u = state["update"]
            if u % per_pass == 0:
                break
            here = u % per_pass - since
            reason = "signal" if Stop.flag else "max_updates" if max_updates is not None and u >= max_updates else None
            if reason is None and guard is not None and u % ask == 0 and here >= min(ask, 20):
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
        if digest != data.schedule.digest(seed, index):
            raise RuntimeError(f"{name}: pass {index} did not deliver the scheduled frames")
        state["streams"][str(index)], state["delivered"] = digest, []
        observe(index + 1)
        halt = Stop.flag or (max_updates is not None and state["update"] >= max_updates)
        save(wait=halt or state["update"] == horizon)
        if halt and state["update"] < horizon:
            return finish("paused", "signal" if Stop.flag else "max_updates")
    return finish("complete", "planned_passes")


def check_fits(records: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """What breaks the matched design, from the ``done.json`` records of the three fits; empty if nothing does.

    All systems need the same frames in the same order, updates, optimizer, hardware policy and starting values of
    heads, flow head and angle input. Their final weights must differ, or they were not independent.

    .. code-block:: python

        check_fits({k: read_json(s.layout.fit_dir(k, 0) / "done.json") for k in SYSTEMS})
    """
    if tuple(records) != SYSTEMS:
        return [f"expected the fits of {SYSTEMS}, found {tuple(records)}"]
    one, wrong = records[SYSTEMS[0]], []
    same = {"updates": lambda r: (r["horizon"], r["update"]), "frames": lambda r: r["streams"],
            "optimizer": lambda r: (r["begin"]["optimizer"], r["begin"]["parameter_groups"]),
            "learning-rate schedule": lambda r: r["begin"]["schedule"],
            "hardware policy": lambda r: r["policy"], "numerical settings": lambda r: r["numerics"],
            "starting heads and angle input": lambda r: r["begin"]["init"]["matched"]}
    for system, r in records.items():
        wrong += [f"{system} differs from {SYSTEMS[0]} in its {k}" for k, get in same.items() if get(r) != get(one)]
        if r["begin"]["optimizer_states"] or r["update"] != r["horizon"]:
            wrong.append(f"{system} did not run from a new optimizer to the end of the schedule")
        wrong += [f"{system}: {k} did not change in training" for k, v in r["final"]["matched"].items()
                  if v == r["begin"]["init"]["matched"][k]]
    for part in one["final"]["matched"]:
        if len({r["final"]["matched"][part] for r in records.values()}) != len(records):
            wrong.append(f"two fits ended with identical {part}, so they were not independent")
    return wrong


__all__ = ["BF16", "FAILURE", "FP32", "Arm", "FitData", "NonFinite", "Policy", "Progress", "check_fits", "commit_state",
           "committed_state", "component", "configure", "failures", "fit_data", "fit_signature", "load_state", "lr_at",
           "probe_horizon", "record_failure", "run_fit", "schedule_record", "sync", "warm_updates"]
