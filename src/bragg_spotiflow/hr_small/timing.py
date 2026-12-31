"""Memory and time of every GPU step, measured with throwaway models before the schedule is fixed.

Only rotated detector-training frames are used, also for the end of a pass and for predictions, so no prediction of a
validation frame exists when the schedule is chosen. The clock is read after the GPU has finished. The random state is
restored afterwards and no weight of a throwaway model reaches a fit.

Every throwaway update is refused if a gradient holds NaN or infinity. In 32-bit floats that ends the study before any
fit; in BF16 it only rules out BF16.

Throwaway updates take their learning rate from the longest schedule. The first 500 indices belong to the warm-up and
are the same in every schedule, so the timed updates 0 to 24 run at the small rates of a real start. BF16 is compared
with FP32 at index 499, where the rate has its largest value, 1e-4.

.. code-block:: python

    timing = measure_all(s, data, "cuda", pool, setup=140.0, source="job 1234")
    timing["policies"][0]["cost"]["update"]["hrvmamba_s"]
"""

from __future__ import annotations

import copy
import gc
import hashlib
import shutil
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Executor
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import predict as I
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.checks import distance, nonfinite, quiet
from bragg_spotiflow.hr_small.prepare import comparison_frames
from bragg_spotiflow.hr_small.settings import BASE, SYSTEMS, HRStudy, batched
from bragg_spotiflow.rotated.fcunet import labels_at
from bragg_spotiflow.rotated.timing import crowded, now, spread, training_panel
from bragg_spotiflow.round2.training import _rng_state, _set_rng_state
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round6.gpu import cgroup_memory

HEAVY_FIRST = ("hrvmamba_s", "hrformer_s", "spotiflow")          # a batch that fits the first one is tried on the rest
ALLOWANCE = 1.25                 # on the end of a pass, whose file system time varies most; all else is measured
Ask = Callable[[str], None]                                      # raises if the allocation is about to end


class FailedCheck(RuntimeError):
    """Throwaway updates in ``precision`` gave a value that is not finite or did not repeat; it must not be trained.

    .. code-block:: python

        FailedCheck("bf16", "spotiflow: ...").precision        # 'bf16'
    """

    def __init__(self, precision: str, text: str) -> None:
        super().__init__(f"{precision}: {text}")
        self.precision = precision


def clean(device: str) -> None:
    """Give the memory of deleted models back to the GPU.

    .. code-block:: python

        clean("cuda")
    """
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def out_of_memory(err: RuntimeError) -> bool:
    """Whether an error means that the GPU memory was not enough.

    .. code-block:: python

        out_of_memory(torch.OutOfMemoryError("CUDA out of memory"))        # True
    """
    return isinstance(err, torch.OutOfMemoryError) or "out of memory" in str(err).lower()


def groups(s: HRStudy, data: T.FitData, positions: np.ndarray, batch: int, device: str) -> Iterator[list[Any]]:
    """The microbatches of consecutive updates on ``positions``, from the loader of the fits.

    .. code-block:: python

        next(groups(s, data, positions, 4, "cuda"))        # four batches of four images
    """
    eff = int(s.v2["train"]["effective_batch"])
    batches = iter(loader(batched(s, batch), data.examples, positions.tolist(), device))
    for _ in range(len(positions) // eff):
        yield [next(batches) for _ in range(eff // batch)]


def probe_step(arm: T.Arm, group: list[Any], update: int) -> dict[str, float]:
    """One throwaway update, which looks at the loss and at every gradient like an update of a fit; the logged terms.

    Raises
    ------
    FailedCheck
        If the loss or a gradient is not finite. The weights are then unchanged.

    .. code-block:: python

        probe_step(arm, group, 0)["loss"]
    """
    try:
        return arm.step(group, update)
    except T.NonFinite as err:
        raise FailedCheck(arm.policy.precision, f"batch {arm.policy.batch}, throwaway update, {err}") from err


def free_limit(s: HRStudy, device: str) -> float:
    """Bytes that a run may reserve: the memory of the GPU without the configured reserve; unlimited on a CPU.

    .. code-block:: python

        free_limit(s, "cuda") / 1e9
    """
    if not device.startswith("cuda"):
        return float("inf")
    return torch.cuda.mem_get_info()[1] - 1e9 * float(s.cfg["resources"]["memory_reserve_gb"])


# ---------------------------------------------------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------------------------------------------------


def try_updates(s: HRStudy, system: str, data: T.FitData, policy: T.Policy, device: str) -> dict[str, Any]:
    """One update on a typical sample and two on the most crowded training frames, with the optimizer state.

    ``fits`` needs all three below the memory limit. ``untrained`` names parameters without a gradient in the last of
    them; the sampling offsets of DCNv4 can only get one after the first update, and so can the angle encoder.

    .. code-block:: python

        try_updates(s, "hrvmamba_s", data, policy, "cuda")["fits"]
    """
    eff, horizon = int(s.v2["train"]["effective_batch"]), T.probe_horizon(s, data.schedule.slots)
    typical, worst = data.schedule.positions(0, 0)[:eff], np.resize(crowded(s, data.part), 2 * eff)
    clean(device)
    row: dict[str, Any] = {"system": system, "precision": policy.precision, "batch": policy.batch,
                           "save_memory": policy.save_memory, "fits": False}
    arm = None
    try:
        arm = T.Arm(s, system, horizon, device, policy)
        for k, group in enumerate(groups(s, data, np.concatenate([typical, worst]), policy.batch, device)):
            probe_step(arm, group, k + 1)
        if device.startswith("cuda"):
            row |= {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        row["fits"] = row.get("peak_reserved_bytes", 0) <= free_limit(s, device)
        row["untrained"] = [n for n, p in arm.model.named_parameters() if p.grad is None or not p.grad.any()]
    except RuntimeError as err:
        if not out_of_memory(err):
            raise
        row["error"] = "out of memory"
    del arm
    clean(device)
    return row


def training_batch(s: HRStudy, data: T.FitData, precision: str, strict: bool, device: str, ask: Ask
                   ) -> tuple[T.Policy | None, list[dict[str, Any]]]:
    """The largest physical batch that all three systems can train with, and every attempt.

    Blocks are recomputed in the backward pass only if not even single frames fit without it, because that costs time.

    .. code-block:: python

        training_batch(s, data, "fp32", True, "cuda", ask)[0].batch
    """
    rows, sizes = [], list(s.cfg["training"]["batches"])
    for save in (False, True):
        at = 0
        for system in HEAVY_FIRST:
            while at < len(sizes):
                ask("a memory test")
                rows.append(try_updates(s, system, data, T.Policy(precision, sizes[at], 1, save, strict), device))
                if rows[-1]["fits"]:
                    break
                at += 1
        if at < len(sizes):
            return T.Policy(precision, sizes[at], 1, save, strict), rows
    return None, rows


def prediction_batch(s: HRStudy, data: T.FitData, policy: T.Policy, states: Mapping[str, Any], device: str, ask: Ask
                     ) -> tuple[int | None, list[dict[str, Any]]]:
    """The largest batch in which all systems predict within the memory limit and as they do frame by frame.

    ``states`` holds the briefly trained weights. The frames are training frames, and their number leaves the last
    batch incomplete.

    .. code-block:: python

        prediction_batch(s, data, policy, states, "cuda", ask)[0]        # 32
    """
    rows, limit = [], s.cfg["checks"]
    alphas = data.part.frames["alpha_mrad"].to_numpy(np.float64)
    for size in s.cfg["training"]["prediction_batches"]:
        good = True
        for system in HEAVY_FIRST:
            ask("a prediction test")
            clean(device)
            row: dict[str, Any] = {"system": system, "batch": size}
            arm = T.Arm(s, system, 1, device, policy)
            arm.model.load_state_dict(states[system]["model"])
            arm.model.eval()
            positions = np.sort(data.schedule.positions(0, 1)[:size + max(1, size // 2)])
            try:
                # The progress panel needs more memory than a prediction: it uses all four heads.
                batch = next(iter(loader(batched(s, size), data.examples, positions[:size].tolist(), device)))
                with torch.no_grad():
                    arm.forward({k: v.to(device) for k, v in batch.items()}, T.FP32)
                row |= I.batch_agreement(s, arm.model, data.part.windows[positions], alphas[positions], size, device)
                if device.startswith("cuda"):
                    row["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
                row["fits"] = (row.get("peak_reserved_bytes", 0) <= free_limit(s, device)
                               and row["logit_rms"] <= limit["batch_logit"] and row["flow_rms"] <= limit["batch_flow"])
            except RuntimeError as err:
                if not out_of_memory(err):
                    raise
                row |= {"fits": False, "error": "out of memory"}
            del arm
            rows.append(row)
            good &= row["fits"]
            if not good:
                break
        if good:
            clean(device)
            return int(size), rows
    clean(device)
    return None, rows


# ---------------------------------------------------------------------------------------------------------------------
# Times
# ---------------------------------------------------------------------------------------------------------------------


def time_updates(s: HRStudy, system: str, data: T.FitData, policy: T.Policy, device: str
                 ) -> tuple[T.Arm, dict[str, Any]]:
    """Seconds of complete updates, loading included, after a warm-up; the first step is made twice.

    Raises
    ------
    FailedCheck
        If the same first step gives two losses that differ by more than the tolerance for repeated kernels, or a loss
        or gradient is not finite.

    .. code-block:: python

        time_updates(s, "spotiflow", data, policy, "cuda")[1]["update"]["mean"]
    """
    r, eff = s.cfg["resources"], int(s.v2["train"]["effective_batch"])
    warm, steps, every = int(r["warmup_updates"]), int(r["timed_updates"]), int(s.cfg["training"]["gradient_every"])
    order, horizon = np.resize(data.schedule.positions(0, 0), eff * (warm + steps)), T.probe_horizon(
        s, data.schedule.slots)
    clean(device)
    group = next(groups(s, data, order[:eff], policy.batch, device))
    first = [probe_step(T.Arm(s, system, horizon, device, policy), group, 0)]
    clean(device)
    arm, times, start = T.Arm(s, system, horizon, device, policy), [], now(device)
    for k, group in enumerate(groups(s, data, order, policy.batch, device)):
        logs = probe_step(arm, group, k)
        times.append(now(device) - start)
        if k == 0:
            first.append(logs)
        start = now(device)
    losses = [f["loss"] for f in first]
    if abs(losses[0] - losses[1]) > float(s.cfg["checks"]["repeat"]) * abs(losses[0]):
        raise FailedCheck(policy.precision, f"{system}: the same first step gave the losses {losses}")
    group = next(groups(s, data, order[:eff], policy.batch, device))
    pair = []
    for update in (every, every + 1):                              # with and without norms and pixel counts
        start = now(device)
        probe_step(arm, group, update)
        pair.append(now(device) - start)
    return arm, {"update": spread(times[warm:]), "inspection": max(0.0, pair[0] - pair[1]),
                 "first_loss_twice": losses,
                 "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else None,
                 "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if device.startswith("cuda") else None}


def snapshot(arm: T.Arm) -> dict[str, Any]:
    """Weights and optimizer state of a throwaway arm on the CPU.

    .. code-block:: python

        snapshot(arm)["model"]
    """
    state = arm.optimizer.state_dict()
    return {"model": {k: v.detach().cpu().clone() for k, v in arm.model.state_dict().items()},
            "optimizer": state | {"state": {k: {n: v.detach().cpu().clone() for n, v in x.items()}
                                            for k, x in state["state"].items()}}}


def restore(arm: T.Arm, state: Mapping[str, Any]) -> None:
    """Load a snapshot and leave it as it is.

    An optimizer keeps loaded tensors of the right type and device, on a GPU still the count of the steps, and would
    change them in place. Without the copy the next user of the snapshot would start from another state.

    .. code-block:: python

        restore(arm, snapshot(other))
    """
    arm.model.load_state_dict(state["model"])
    arm.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))


def measure(s: HRStudy, data: T.FitData, policy: T.Policy, device: str, pool: Executor | None, ask: Ask
            ) -> tuple[T.Policy | None, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Prices of updates, pass ends, predicted frames and latency runs under one policy.

    Returns
    -------
    tuple
        The policy with its prediction batch (``None`` without one), the prices, the states of the throwaway arms and
        the attempts to find the prediction batch.

    .. code-block:: python

        policy, cost, states, rows = measure(s, data, policy, "cuda", pool, ask)
    """
    share = inspected_share(s, data.schedule.slots)
    cost: dict[str, Any] = {k: {} for k in ("update", "pass_end", "normalization", "frame", "latency", "details")}
    states = {}
    for system in SYSTEMS:
        ask("the timing of updates")
        arm, seen = time_updates(s, system, data, policy, device)
        states[system], cost["details"][system] = snapshot(arm), seen
        cost["update"][system] = seen["update"]["mean"] + seen["inspection"] * share
        del arm
    size, rows = prediction_batch(s, data, policy, states, device, ask)
    if size is None:
        return None, cost, states, rows
    policy = replace(policy, predict=size)
    part = data.part
    few = replace(part, frames=part.frames.iloc[:min(8 * size, 256, len(part.frames))])
    chosen = training_panel(s, part)
    panel = T.Progress(s, size, device, pool, part, chosen, labels_at(part, chosen))
    scratch, table = s.layout.root / "timing-state", s.layout.root / "timing.parquet"
    panel_, alphas = N.panel_frames(s), part.frames["alpha_mrad"].to_numpy(np.float64)
    group = N.panel_batch(s, size, len(panel_))
    some = panel_[:min(len(panel_), 4 * group)]
    for system in SYSTEMS:
        ask("the timing of predictions")
        clean(device)
        arm = T.Arm(s, system, 1, device, policy)
        restore(arm, states[system])
        start = now(device)
        for _ in range(2):                                      # one is written within a pass and one after it
            T.commit_state(scratch, {"model": arm.model.state_dict(), "optimizer": arm.optimizer.state_dict()}, {})
        files, panels, frames = now(device) - start, [], []
        for _ in range(3 if system == BASE else 2):             # the very first one starts the workers
            start = now(device)
            panel.start(arm, {"pass": 0})
            panel.finish()
            panels.append(now(device) - start)
        for _ in range(2):
            start = now(device)
            I.write_predictions(s, arm.model, few, size, device, pool, table)
            frames.append((now(device) - start) / len(few.frames))
        start = now(device)
        arm.model.eval()
        I.latency_rows(s, arm.model, part, latency_frames(part, size), [1, size], device, repeats=5)
        cost["pass_end"][system] = ALLOWANCE * (max(panels[-2:]) + files)
        cost["frame"][system], cost["latency"][system] = max(frames), 3.5 * (now(device) - start)
        # The final statistics: one run over the panel, two evaluations of the progress panel, files and hashes.
        start = now(device)
        N.reestimate(arm.model, part.windows, alphas, some, group, device)
        again = (now(device) - start) * len(panel_) / len(some)
        cost["normalization"][system] = ALLOWANCE * (again + 2 * max(panels[-2:]) + files)
        cost["details"][system] |= {"progress_panel": panels, "two_checkpoints": files, "predicted_frame": frames,
                                    "normalization_panel": again, "normalization_batch": group}
        del arm
    shutil.rmtree(scratch, ignore_errors=True)
    table.unlink(missing_ok=True)
    return policy, cost, states, rows


def inspected_share(s: HRStudy, slots: int) -> float:
    """Share of the updates that also log norms and pixel counts, in the shortest schedule, where it is largest.

    .. code-block:: python

        inspected_share(s, 16032)        # 0.0052
    """
    per_pass, own = slots // int(s.v2["train"]["effective_batch"]), s.cfg["training"]
    horizon = min(own["passes"]) * per_pass
    marks = {*range(0, horizon, int(own["gradient_every"])), *range(per_pass - 1, horizon, per_pass),
             *(u for u in own["inspected"]["updates"] if u < horizon)}
    return len(marks) / horizon


def latency_frames(part: Any, batch: int) -> np.ndarray:
    """Frames of a latency run, spread evenly over a part; the same for every system.

    .. code-block:: python

        len(latency_frames(part, 32))        # 64
    """
    n = min(len(part.frames), max(35, 2 * batch))
    return np.linspace(0, len(part.frames) - 1, n).astype(int)


# ---------------------------------------------------------------------------------------------------------------------
# The optional 16-bit policy
# ---------------------------------------------------------------------------------------------------------------------


def state_sha256(state: Any) -> str:
    """Digest of nested weights and optimizer values, independent of the file format.

    .. code-block:: python

        state_sha256(snapshot(arm))[:12]
    """
    digest = hashlib.sha256()

    def add(name: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for k in value:
                add(f"{name}/{k}", value[k])
        elif isinstance(value, torch.Tensor):
            digest.update(f"{name}{value.dtype}{tuple(value.shape)}".encode())
            digest.update(value.contiguous().numpy().tobytes())
        else:
            digest.update(f"{name}{value}".encode())

    add("", state)
    return digest.hexdigest()


def compare_precisions(s: HRStudy, system: str, data: T.FitData, state: Mapping[str, Any], policy: T.Policy,
                       device: str) -> dict[str, Any]:
    """BF16 against FP32 for one system: outputs, loss, gradient and one update from the same trained state.

    ``nonfinite`` lists what is not finite in BF16; the row then has no metrics.

    Raises
    ------
    FailedCheck
        If the reference itself is not finite.

    .. code-block:: python

        compare_precisions(s, "hrformer_s", data, state, policy, "cuda")["cosine"]
    """
    row: dict[str, Any] = {"system": system, "batch": policy.batch, "save_memory": policy.save_memory}
    positions, found = np.array(comparison_frames(s, data.schedule)), []
    horizon = T.probe_horizon(s, data.schedule.slots)
    peak = T.warm_updates(s, horizon) - 1
    row |= {"update_index": peak, "learning_rate": T.lr_at(s, peak, horizon)}
    for precision in (T.FP32, T.BF16):
        clean(device)
        arm = T.Arm(s, system, horizon, device, replace(policy, precision=precision))
        restore(arm, state)
        quiet(arm.model)
        group = next(groups(s, data, positions, policy.batch, device))
        try:
            arm.model.eval()
            with torch.no_grad():
                out = arm.forward({k: v.to(device) for k, v in group[0].items()})
            bad = [*nonfinite("heatmap 0", out["heatmaps"][0]), *nonfinite("flow", out["flow"])]
            if bad:
                raise FailedCheck(precision, f"{system}: {'; '.join(bad)}")
            maps = torch.cat([out["heatmaps"][0], out["flow"]], dim=1).double().cpu().flatten()
            arm.model.train()
            before = torch.cat([p.detach().double().cpu().flatten() for p in arm.model.parameters()])
            loss = probe_step(arm, group, peak)["loss"]
        except FailedCheck as err:
            if precision == T.FP32:
                raise
            return row | {"nonfinite": [str(err)], "passed": False}
        gradient = torch.cat([p.grad.double().cpu().flatten() for p in arm.model.parameters()])
        after = torch.cat([p.detach().double().cpu().flatten() for p in arm.model.parameters()])
        found.append((maps, loss, gradient, after - before))
        del arm, out
    (a, la, ga, ua), (b, lb, gb, ub) = found
    row |= {"output": distance(b, a, 2), "loss": abs(lb - la) / (abs(la) or 1.0), "gradient": distance(gb, ga, 2),
            "cosine": float(ga @ gb / (ga.norm() * gb.norm())), "update": distance(ub, ua, 2)}
    return row | {"passed": not P.outside(row, s.cfg["checks"]["bf16"])}


def precision_evidence(s: HRStudy, data: T.FitData, states: Mapping[str, Any], policy: T.Policy, device: str,
                       ask: Ask) -> dict[str, Any]:
    """The comparison of BF16 with FP32 for all three systems, with everything that identifies it.

    It uses the memory-saving mode of ``policy``, the FP32 policy that was timed, and its batch. If the two copies of
    the results need more memory than that left, all three systems are compared in the next smaller batch.

    .. code-block:: python

        precision_evidence(s, data, states, policy, "cuda", ask)["rows"][0]["cosine"]
    """
    out: dict[str, Any] = {
        "identity": P.evidence_identity(s), "precisions": [T.FP32, T.BF16], "save_memory": policy.save_memory,
        "strict": policy.strict, "states": {k: state_sha256(v) for k, v in states.items()},
        "frames": comparison_frames(s, data.schedule),
        "limits": dict(s.cfg["checks"]["bf16"]), "batch": None, "rows": [], "out_of_memory": []}
    for size in (n for n in s.cfg["training"]["batches"] if n <= policy.batch):
        rows = []
        try:
            for system in SYSTEMS:
                ask("the comparison of BF16 with FP32")
                rows.append(compare_precisions(s, system, data, states[system], replace(policy, batch=size), device)
                            | {"state": out["states"][system]})
        except RuntimeError as err:
            if not out_of_memory(err):
                raise
            out["out_of_memory"].append({"batch": size, "system": SYSTEMS[len(rows)]})
        clean(device)
        if len(rows) == len(SYSTEMS):
            return out | {"batch": size, "rows": rows}
    return out


def measure_all(s: HRStudy, data: T.FitData, device: str, pool: Executor | None, *, setup: float, source: str,
                strict: bool, ask: Ask, seconds: Callable[[], tuple[float, float]]) -> dict[str, Any]:
    """Measure 32-bit floats, and BF16 only if they do not reach the target range and its numbers pass.

    BF16 is timed only after a complete comparison with FP32, which therefore must have trained first. Whatever fails
    in BF16, memory included, leaves the measured FP32 policy as it is. A failed check in FP32 is returned in
    ``failed``: nothing may be trained then. ``seconds()`` gives the credit and the wall time that are left now.

    .. code-block:: python

        measure_all(s, data, "cuda", pool, setup=140.0, source="job 1", strict=True, ask=ask, seconds=left)
    """
    saved, policies, attempts, failed = _rng_state(), [], [], []
    states: dict[str, Any] = {}
    out: dict[str, Any] = {"source": source, "frames": "detector training only", "setup": setup, "device":
                           torch.cuda.get_device_name() if device.startswith("cuda") else "cpu"}
    began = time.time()
    for name in (T.FP32, T.BF16):
        entry: dict[str, Any] = {"policy": {"precision": name, "batch": None}, "usable": False}
        try:
            if name == T.BF16:
                choice = P.choose(s, {"policies": policies}, *seconds())
                if choice["passes"] is not None and choice["passes"] >= int(s.cfg["training"]["target_passes"]):
                    break
                # Without a state trained in FP32 there is nothing that BF16 could be compared with.
                reference = T.Policy(**policies[0]["policy"]) if states else None
                entry["evidence"] = precision_evidence(s, data, states, reference, device, ask) if states else None
                problem = P.evidence_problem(s, entry["evidence"], strict)
                if problem:
                    policies.append(entry | {"reason": f"bf16 is not available: {problem}"})
                    break
            policy, rows = training_batch(s, data, name, strict, device, ask)
            attempts += rows
            if policy is None:
                last = [r["system"] for r in rows if not r["fits"] and r["batch"] == 1]
                policies.append(entry | {"reason": f"{', '.join(dict.fromkeys(last))} cannot train on a single frame "
                                                   f"in {name}"})
                continue
            full, cost, states_, tried = measure(s, data, policy, device, pool, ask)
            states = states or states_
            policies.append(entry | {
                "policy": vars(full or policy), "usable": full is not None, "cost": cost, "prediction_attempts": tried,
                "reason": None if full else f"no prediction batch passed its checks in {name}"})
        except FailedCheck as err:
            if err.precision == T.FP32:
                failed.append(str(err))
                break
            policies.append(entry | {"reason": str(err)})
        except RuntimeError as err:
            if name == T.FP32 or not out_of_memory(err):
                raise
            policies.append(entry | {"reason": "bf16 ran out of memory while it was measured"})
    _set_rng_state(saved)
    clean(device)
    untrained = {r["system"]: r["untrained"] for r in attempts if r.get("untrained")}
    return out | {"policies": policies, "training_attempts": attempts, "failed": failed,
                  "untrained_parameters": untrained, "seconds": time.time() - began, "host_memory": cgroup_memory()}


__all__ = ["ALLOWANCE", "HEAVY_FIRST", "FailedCheck", "clean", "compare_precisions", "free_limit", "groups",
           "inspected_share", "latency_frames", "measure", "measure_all", "out_of_memory", "precision_evidence",
           "prediction_batch", "probe_step", "restore", "snapshot", "state_sha256", "time_updates", "training_batch",
           "try_updates"]
