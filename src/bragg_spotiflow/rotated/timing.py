"""What every GPU step costs, measured in the allocation with throwaway models before a schedule is chosen.

Only rotated detector-training frames are used, also for the end of a pass and for FCU-Net, so that no prediction on a
validation frame exists when the schedule is fixed. The clock is read after the GPU has finished. The random state is
restored afterwards.

.. code-block:: python

    cost = measure(s, data, "cuda", pool, setup=118.0, source="measured in job 1234")
    cost["update"]["diffusion"], cost["systems"]["diffusion"]["update"]["p90"]
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.config import sha256_file
from bragg_spotiflow.rotated import arms as A
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated import predict as I
from bragg_spotiflow.rotated import training as T
from bragg_spotiflow.rotated.arrays import sites_per_frame
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, KINDS, SHARED, Study
from bragg_spotiflow.round2.training import _rng_state, _set_rng_state, atomic_torch_save
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round6.gpu import cgroup_memory
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES

ALLOWANCE = 1.25                 # on the end of a pass, whose file system time varies most; all else is measured


def now(device: str) -> float:
    """Seconds after all work of the GPU has finished.

    .. code-block:: python

        start = now("cuda")
    """
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def spread(seconds: Sequence[float]) -> dict[str, float]:
    """Mean, typical and slow values of repeated measurements.

    .. code-block:: python

        spread([0.30, 0.31, 0.40])["median"]        # 0.31
    """
    v = np.asarray(seconds, np.float64)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)),
            "slowest": float(v.max()), "samples": len(v)}


def training_panel(s: Study, part: Part) -> np.ndarray:
    """Training frames in place of the progress panel: as many per view and angle, spread evenly over the part.

    .. code-block:: python

        len(training_panel(s, data.part))        # 384
    """
    n, frames, chosen = int(s.cfg["panels"]["progress"]["frames"]), part.frames, []
    for kind in KINDS:
        for angle in ANGLES:
            own = np.flatnonzero((frames["kind"] == kind).to_numpy() & (frames["alpha_mrad"] == angle).to_numpy())
            chosen.append(own[np.linspace(0, len(own) - 1, min(n, len(own))).astype(int)])
    return np.sort(np.concatenate(chosen))


def crowded(s: Study, part: Part) -> np.ndarray:
    """The training frames with the most sites, for the worst case of memory and assignment.

    .. code-block:: python

        crowded(s, data.part)[0]
    """
    return np.argsort(-sum(sites_per_frame(part)), kind="stable")[:int(s.cfg["panels"]["crowded"])]


@contextmanager
def watched(arm: T.Arm, device: str) -> Iterator[dict[str, list[float]]]:
    """Seconds of the parts of an update while the block runs. Every part waits for the GPU, so an update is slower
    here than in training; the parts show where the time goes and are not used as prices.

    .. code-block:: python

        with watched(arm, "cuda") as parts:
            arm.step(group, 1)
    """
    seen: dict[str, list[float]] = defaultdict(list)
    undo: list[Callable[[], None]] = []

    def watch(owner: Any, name: str, label: str) -> None:
        original, own = getattr(owner, name), name in vars(owner)

        def call(*args: Any, **kwargs: Any) -> Any:
            start = now(device)
            out = original(*args, **kwargs)
            seen[label].append(now(device) - start)
            return out

        setattr(owner, name, call)
        undo.append(lambda: setattr(owner, name, original) if own else delattr(owner, name))

    net = (arm.model.image if isinstance(arm, A.CenterArm) else arm.model).net
    watch(net._flow, "forward", "flow_head_forward")
    watch(arm.optimizer, "step", "optimizer")
    if isinstance(arm, A.CenterArm):
        watch(arm.model, "encode", "encoder_with_flow_forward")
        watch(arm.model, "decode", "decoder_forward")
        watch(A, "finish_assignment", "assignment_after_decoder")
        watch(A, "set_loss", "set_loss_forward")
        if arm.contrastive:
            watch(arm, "auxiliary", "auxiliary_forward")
    try:
        yield seen
    finally:
        for restore in reversed(undo):
            restore()


def parts_of(arm: T.Arm, group: Sequence[Mapping[str, torch.Tensor]], device: str, repeats: int = 3
             ) -> dict[str, float]:
    """Median seconds of the parts of an update, and of the backward pass of every loss term alone.

    .. code-block:: python

        parts_of(arm, group, "cuda")["flow_backward"]
    """
    with watched(arm, device) as seen:
        for k in range(repeats):
            arm.step(group, k * arm_every(arm) + 1)                 # never an update that also measures gradients
    out = {k: float(np.median(np.sum(np.reshape(v, (repeats, -1)), axis=1))) for k, v in seen.items()}
    batch, = group
    if isinstance(arm, A.CenterArm):
        terms, _ = arm.terms(batch, 1)
        terms = {k: terms[k] for k in ("set", "flow", "auxiliary") if k in terms}
    else:
        own = {k: v.to(device) for k, v in batch.items()}
        found = arm.losses(arm.forward(own), own, A.denominators(batch, A.LEVELS))
        terms = {k: found[k] for k in ("heatmap", "flow")}
    weights = [p for p in arm.model.parameters() if p.requires_grad]
    for name, loss in terms.items():
        times = []
        for _ in range(repeats):
            start = now(device)
            torch.autograd.grad(loss, weights, retain_graph=True, allow_unused=True)
            times.append(now(device) - start)
        out[f"{name}_backward"] = float(np.median(times))
    return out


def arm_every(arm: T.Arm) -> int:
    """Updates between two measurements of the gradient norms; the native Spotiflow step never measures them."""
    return int(getattr(arm, "every", 1))


def measure(s: Study, data: T.FitData, device: str, pool: Executor | None, setup: float, source: str
            ) -> dict[str, Any]:
    """Seconds per update, end of a pass and predicted frame of every system, their parts, and peak memory.

    Every state starts from random weights and is discarded. The first step is made twice from the same start and must
    give the same loss. Updates on the most crowded training frames show the largest memory. A price is the mean of
    the synchronized updates plus the share of the gradient measurement; the slow values stand beside it.

    Raises
    ------
    RuntimeError
        If the same first step gives two different losses.

    .. code-block:: python

        measure(s, data, "cuda", pool, 118.0, "measured in job 1234")["pass_end"]["ordinary"]
    """
    r, size, saved = s.cfg["resources"], int(s.v2["train"]["effective_batch"]), _rng_state()
    steps, warm, cuda = int(r["timed_updates"]), int(r["warmup_updates"]), device.startswith("cuda")
    every, per_group = int(s.cfg["training"]["gradient_every"]), size // int(s.v2["train"]["microbatch"])
    order, worst = np.resize(data.schedule.positions(s.seeds[0], 0), size * (steps + warm)), crowded(s, data.part)
    names = data.part.frames["frame_id"].to_numpy(object)
    few = replace(data.part, frames=data.part.frames.iloc[:min(256, len(data.part.frames))])
    random = A.make_arm(s, SHARED, s.seeds[0], 1, "cpu").model.state_dict()
    chosen = training_panel(s, data.part)
    panel = T.Progress(s, device, pool, data.part, chosen, F.labels_at(data.part, chosen))
    scratch, table = s.layout.root / "timing.pt", s.layout.root / "timing.parquet"
    out: dict[str, Any] = {
        "source": source, "device": torch.cuda.get_device_name() if cuda else "cpu", "frames": "detector training only",
        "update": {}, "pass_end": {}, "frame": {}, "systems": {}, "setup": setup,
        "allowances": {"pass_end_factor": ALLOWANCE}}

    def fresh(system: str) -> T.Arm:
        return A.make_arm(s, system, s.seeds[0], 1000, device, T.queries(s) if system in CENTERS else None,
                          None if system == SHARED else random, names)

    def groups(system: str, positions: np.ndarray) -> Iterator[list[Any]]:
        batches = iter(loader(s, data.examples(system), positions.tolist(), device))
        for _ in range(len(positions) // size):
            yield [next(batches) for _ in range(per_group)]

    for system in (SHARED, *FITTED):
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        first = [fresh(system).step(next(groups(system, order[:size])), 0)["loss"]]
        arm, times = fresh(system), []
        start = now(device)
        for k, group in enumerate(groups(system, order)):              # the time of the loader is part of an update
            logs = arm.step(group, k)
            if k == 0:
                first.append(logs["loss"])
            times.append(now(device) - start)
            start = now(device)
        if first[0] != first[1]:
            raise RuntimeError(f"{system}: the same first step gave the losses {first}")
        with_gradients, full = [], []
        for k, group in enumerate(groups(system, np.resize(worst, 4 * size))):
            start = now(device)
            arm.step(group, every if k % 2 else 1)
            (with_gradients if k % 2 else full).append(now(device) - start)
        plain, extra = spread(times[warm:]), max(0.0, float(np.median(with_gradients)) - float(np.median(full)))
        parts = parts_of(arm, next(groups(system, order[:size])), device)
        start = now(device)
        for _ in range(2):                                              # one is written within a pass and one after it
            atomic_torch_save({"model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict()}, scratch)
            sha256_file(scratch)
        files = now(device) - start
        panels = []
        for _ in range(3 if system == SHARED else 2):                   # the very first one starts the workers
            start = now(device)
            panel.start(arm, {"pass": 0})
            panel.finish()
            panels.append(now(device) - start)
        frames = []
        for _ in range(3 if system != SHARED else 0):                   # the first pass starts the workers
            start = now(device)
            arm.model.eval()
            I.write_predictions(s, arm, few, device, pool, table)
            frames.append((now(device) - start) / len(few.frames))
        out["update"][system] = plain["mean"] + extra / every
        out["pass_end"][system] = ALLOWANCE * (max(panels[-2:]) + files)
        if frames:
            out["frame"][system] = max(frames[1:])
        out["systems"][system] = {
            "update": plain, "crowded_update": spread(full), "gradient_measurement": extra, "parts": parts,
            "progress_panel": panels, "two_checkpoints": files, "predicted_frame": frames,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None,
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if cuda else None}
        del arm
    for path in (scratch, table):
        path.unlink(missing_ok=True)
    out["frame"]["fcunet"] = F.panel_seconds(s, device) if P.uses_fcunet(s) else 0.0
    _set_rng_state(saved)
    return out | {"host_memory": cgroup_memory()}


__all__ = ["ALLOWANCE", "crowded", "measure", "parts_of", "spread", "training_panel", "watched"]
