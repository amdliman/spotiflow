"""The jobs of Round B: what they consist of, what they cost and how they run.

One GPU job serves all requested stages, so that the environment, the data and the file cache are loaded once. It
first times throwaway models of every requested stage, then compares the forecast with the balance, and only then
trains. Nothing is matched, bootstrapped or plotted on the GPU node except the targets of the head part, which are
computed beside other GPU work. Finished units are skipped from their receipts, so the same command resumes.

.. code-block:: python

    run_prepare(b, 32)
    run_gpu(b, "cuda", grant, ["context"])        # 0 complete, 75 paused, 76 does not fit the balance
    run_post(b, ["context"], 32)
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round2.training import Stop, _rng_state, _set_rng_state
from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.round7 import plan as P7
from bragg_spotiflow.round7 import settings as S7
from bragg_spotiflow.round7.arrays import Part, load_part
from bragg_spotiflow.round7.gpu import INFEASIBLE, PAUSED, GpuJob, Infeasible, Paused
from bragg_spotiflow.round7.predict import proposals_path, write_proposals
from bragg_spotiflow.round7.prepare import verify_protocol
from bragg_spotiflow.round7.settings import fit_name
from bragg_spotiflow.round7.training import Progress
from bragg_spotiflow.roundb import evaluate as E
from bragg_spotiflow.roundb import frozen as F
from bragg_spotiflow.roundb import training as T
from bragg_spotiflow.roundb.arms import SetArm, site_examples
from bragg_spotiflow.roundb.headpart import alphas_of, head_views, load_head_part, prepare_head
from bragg_spotiflow.roundb.infer import write_centers
from bragg_spotiflow.roundb.parents import load_plan
from bragg_spotiflow.roundb.report import report_text, stage_results
from bragg_spotiflow.roundb.settings import RoundB, receipt, write_receipt
from bragg_spotiflow.train import configure_determinism, decode_pool

ORDER = ("ranking", "refine", "bright", "context", "set", "diffusion")        # cheap and dependent-free work first
FROZEN = ("ranking", "refine")
# Assumed cost of an update relative to the plain detector, until the first job has measured it.
ASSUMED = {"context": 1.1, "bright": 1.5, "set": 2.5, "diffusion": 2.5}
# Seconds per head frame and seed. Scorers: 158 s for 5,176 frames in Round 5 (both, eight epochs) and the measurements
# before them. Refiners: an estimate, eight epochs of one frozen forward pass and four small steps.
HEAD_FRAME = {"ranking": 0.035, "refine": 0.045}


# ---------------------------------------------------------------------------------------------------------------------
# Units and forecast
# ---------------------------------------------------------------------------------------------------------------------


def prices(b: RoundB) -> dict[str, Any]:
    """Seconds per update of every stage, per pass end and per inferred frame: measured here, else derived.

    .. code-block:: python

        prices(b)["update"]["context"]
    """
    base, path = P7.timing(b.a), b.root / "timing.json"
    out = {"source": f"{base['source']}, with assumed factors per stage", "frame": base["frame_seconds"],
           "pass": base["pass_seconds"], "setup": P7.PRIOR["setup_seconds"], "finish": P7.PRIOR["finish_seconds"],
           "update": {k: v * base["update_seconds"] for k, v in ASSUMED.items()}}
    if path.is_file():
        seen = read_json(path)
        out["update"] |= {k: v["update_seconds"] for k, v in seen.items()}
        out["source"] = f"measured in this round for {', '.join(seen)}; else {out['source']}"
    return out


def units(b: RoundB, stages: Sequence[str]) -> list[dict[str, Any]]:
    """All GPU units of some stages in their order, with receipt and price.

    .. code-block:: python

        [u["unit"] for u in units(b, ["context"])]
    """
    cost, n, out = prices(b), P7.counts(b.a), []
    for stage in (s for s in ORDER if s in stages):
        if stage in FROZEN:
            done = receipt(b, "head-part")
            frames = done["record"]["frames"] if done else head_frames(b)
            out += [{"unit": f"{stage}-s{k}", "stage": stage, "seed": k, "receipt": f"{stage}-s{k}",
                     "seconds": frames * HEAD_FRAME[stage] + 2 * n["primary"] * cost["frame"]} for k in b.seeds]
            continue
        passes = T.PASSES - (int(b.cfg["bright"]["parent_pass"]) if stage == "bright" else 0)
        for seed in b.seeds:
            for arm in T.stage_arms(b, stage):
                name, updates = fit_name(arm, seed), passes * int(n["updates_per_pass"])
                own = {"stage": stage, "arm": arm, "seed": seed}
                out.append(own | {"unit": f"fit-{name}", "receipt": f"fit-{name}", "updates": updates,
                                  "seconds": updates * cost["update"][stage] + passes * cost["pass"]})
                out.append(own | {"unit": f"proposals-{name}", "receipt": f"proposals-{name}",
                                  "seconds": n["primary"] * cost["frame"] * (2 if stage in ("set", "diffusion")
                                                                             else 1)})
    return out


def closed_stages(b: RoundB, plan: Mapping[str, Any], stages: Sequence[str]) -> list[str]:
    """Why some stages may not run: not in the plan, or without the evidence that they need.

    The approval in the plan is the permission to run a stage. It never replaces evidence: a set detector needs missing
    distinct candidates in the Round A tables, and denoising needs a verified, eligible D1 result.

    .. code-block:: python

        closed_stages(b, plan, ["diffusion"])
    """
    asked = plan["requested"]
    out = [f"{s} is not in the plan" for s in stages if s not in asked]
    out += [f"{s} is closed: {asked[s]['reason']}" for s in stages
            if s in ("set", "diffusion") and s in asked and asked[s]["status"] == "unsupported"]
    if "diffusion" in stages and "diffusion" in asked:
        gate = E.diffusion_gate(b, plan)
        out += [] if gate["open"] else [f"diffusion is closed: {gate['reason']}"]
    return out


def head_frames(b: RoundB) -> int:
    """Upper bound of the frames of the head part from the census: three views, all angles and depths per parent.

    .. code-block:: python

        head_frames(b)
    """
    views = head_views(b)[0]
    return 3 * int(views["parent_uuid"].nunique()) * 3 * int(b.a.v2["data"]["n_depths"])


def forecast(b: RoundB, stages: Sequence[str]) -> dict[str, Any]:
    """Expected seconds of the unfinished units, and the same with margin and exit reserve.

    .. code-block:: python

        forecast(b, ["context"])["with_margin"] / 3600
    """
    r, cost, rows = b.cfg["resources"], prices(b), []
    for u in units(b, stages):
        if receipt(b, u["receipt"]) is not None:
            continue
        state, share = None, 1.0
        if "updates" in u:
            state = b.s.layout.fit_dir(u["arm"], u["seed"]) / "resume.json"
        if state is not None and state.is_file():
            first = T.PASSES * int(P7.counts(b.a)["updates_per_pass"]) - u["updates"]
            share = 1.0 - (read_json(state)["update"] - first) / u["updates"]
        rows.append(u | {"seconds": u["seconds"] * share})
    work = sum(u["seconds"] for u in rows)
    expected = work + cost["setup"] + cost["finish"] if rows else 0.0
    return {"stages": list(stages), "prices": cost["source"], "units": rows, "work": work, "expected": expected,
            "with_margin": expected * float(r["margin"]) + float(r["exit_reserve_seconds"]) if rows else 0.0}


# ---------------------------------------------------------------------------------------------------------------------
# The GPU job
# ---------------------------------------------------------------------------------------------------------------------


class Job(GpuJob):
    """All GPU units of the requested stages in one allocation; time keeping and memory alarm are those of Round 7.

    .. code-block:: python

        Job(b, "cuda", grant, ["context", "ranking"]).run()
    """

    def __init__(self, b: RoundB, device: str, grant: Mapping[str, Any], stages: Sequence[str]) -> None:
        super().__init__(b.s, device, grant, [s for s in ORDER if s in stages])
        self.b, self.r, self.plan = b, b.cfg["resources"], load_plan(b)
        closed = closed_stages(b, self.plan, self.stages)
        if closed:
            raise Infeasible("; ".join(closed))
        self._stage_data: dict[bool, Any] = {}
        self._panels: dict[bool, Progress] = {}
        self.side = ThreadPoolExecutor(2)                           # host work beside the GPU

    # ------------------------------------------------------------------------------------------------------- driver

    def run(self) -> None:
        """Run every unfinished unit; raises ``Paused`` or ``Infeasible`` when it must stop early."""
        Stop.install()
        self.log("job", "start", stages=self.stages, reference=self.plan["reference"]["arm"],
                 limits=self.grant.get("limits"), deadline=self.deadline)
        try:
            with self.monitor, decode_pool(int(self.r["decode_workers"])) as pool:
                self.pool = pool
                self.preflight()
                self.time_stages()
                self.feasible()
                for stage in self.stages:
                    self.run_frozen(stage) if stage in FROZEN else self.run_trained(stage)
        finally:
            self.side.shutdown(wait=True, cancel_futures=True)
            self.log("job", "end", memory_alarm=self.monitor.alarm)

    def preflight(self) -> None:
        """Round A's frozen protocol and deterministic settings; the big arrays are hashed again beside the timing."""
        a = self.b.a
        verify_protocol(a, hashes=True)
        self.hashing = self.side.submit(lambda: [k for k in ("labels", "inputs")
                                                 if S7.receipt(a, k, hashes=True) is None])
        configure_determinism(a.v2)

    def intact(self) -> None:
        """Raise if a label or input array of Round A changed; asked before any result is accepted."""
        if self.hashing.result():
            raise RuntimeError(f"{self.hashing.result()} of Round A differ from their receipts")

    def guard(self, name: str, left: int, pace: float) -> str | None:
        """Reason to pause the running fit, asked every hundred updates."""
        if Stop.flag:
            return "signal"
        if self.monitor.alarm:
            return self.monitor.alarm
        now, ask = time.time(), int(self.r["pace_check_updates"])
        later = sum(u["seconds"] for u in forecast(self.b, self.stages)["units"] if u["receipt"] != f"fit-{name}")
        if now + left * pace + later > self.balance_end():
            return "the remaining work no longer fits the GPU balance"
        return "deadline" if now + min(left, ask) * pace + 20.0 > self.deadline else None

    def feasible(self) -> None:
        """Compare the forecast at measured prices with the balance before anything is trained.

        Raises
        ------
        Infeasible
            If the rest does not fit with its margin. The forecast is saved and no fit is started or shortened.
        """
        f, now = forecast(self.b, self.stages), time.time()
        need = f["work"] * float(self.r["margin"])
        left = self.balance_end() - now
        path = self.s.layout.accounting / "forecast.json"
        write_json(path, f | {"balance_seconds": left, "job_seconds": self.deadline - now, "needed": need})
        if need > left:
            raise Infeasible(f"{', '.join(self.stages)} still need {need / 3600:.2f} GPU-h with margin, but only "
                             f"{left / 3600:.2f} h are left; no fit was started, see {path}")
        self.log("forecast", "fits the balance", expected_seconds=round(f["work"]),
                 finishes_in_this_job=now + f["work"] <= self.deadline)

    # ------------------------------------------------------------------------------------------------- data and panels

    def data_of(self, stage: str) -> Any:
        plain = stage == "context"
        if plain not in self._stage_data:
            self._stage_data[plain] = T.stage_data(self.b, stage)
        return self._stage_data[plain]

    def panel(self, stage: str) -> Progress:
        sets = stage in ("set", "diffusion")
        if sets not in self._panels:
            part = self.part("primary")
            self._panels[sets] = T.SetProgress(self.b, self.device, self.pool, part) if sets else \
                Progress(self.b.a, self.device, self.pool, part)
        return self._panels[sets]

    def part(self, name: str) -> Part:
        if name not in self.parts:
            self.parts[name] = load_head_part(self.b) if name == "head" else load_part(self.b.a, name)
        return self.parts[name]

    # -------------------------------------------------------------------------------------------------------- timing

    def time_stages(self) -> None:
        """Seconds per update of every stage that trains, with throwaway models; also a test of memory and repetition.

        The slowest arm of a stage gives its price. The random state is restored, so nothing reaches a fit.
        """
        path = self.b.root / "timing.json"
        seen = read_json(path) if path.is_file() else {}
        for stage in (s for s in self.stages if s not in FROZEN and s not in seen):
            if all(receipt(self.b, u["receipt"]) is not None for u in units(self.b, [stage]) if "updates" in u):
                continue                                       # nothing left to train, at most to infer
            self.log(f"timing {stage}", "start")
            state = _rng_state()
            seen[stage] = self.measure_stage(stage)
            _set_rng_state(state)
            write_json(path, seen)
            self.log(f"timing {stage}", "complete", **{k: round(v, 4) for k, v in seen[stage].items()
                                                       if isinstance(v, float)})

    def measure_stage(self, stage: str) -> dict[str, Any]:
        """Time and memory of an update of every arm of a stage."""
        a, data, arms = self.b.a, self.data_of(stage), T.stage_arms(self.b, stage)
        size, warm = int(a.v2["train"]["effective_batch"]), int(self.r["warmup_updates"])
        steps, cuda = max(1, int(self.r["timed_updates"]) // len(arms)), self.device.startswith("cuda")
        order = np.resize(data.schedule.positions(self.plan["reference"]["arm"], self.b.seeds[0], 0),
                          size * (steps + warm))
        out: dict[str, Any] = {"arms": {}, "job": self.grant["job"],
                               "device": torch.cuda.get_device_name() if cuda else "cpu"}
        horizon = T.PASSES * (data.schedule.slots // size)
        for name in arms:
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            losses = []
            for updates in (1, warm + steps):                      # the first step twice: it must repeat exactly
                arm = T.build_arm(self.b, self.plan, stage, name, self.b.seeds[0], horizon, self.device)
                batches = iter(loader(a, data.examples, order[:size * updates].tolist(), self.device))
                for k in range(updates):
                    if k == warm:
                        start = self.sync()
                    logs = arm.step([next(batches)], k)
                    if k == 0:
                        losses.append(logs["loss"])
            out["arms"][name] = {
                "update_seconds": (self.sync() - start) / steps,
                "repeated_first_step_identical": losses[0] == losses[1],
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if cuda else None}
            del arm
        return out | {"update_seconds": max(x["update_seconds"] for x in out["arms"].values())}

    # ------------------------------------------------------------------------------------------------- trained stages

    def run_trained(self, stage: str) -> None:
        """Fits and proposals of a stage: both arms of a seed follow each other, so a stop leaves whole pairs."""
        if stage == "bright":
            self.audit()
        for u in units(self.b, [stage]):
            if receipt(self.b, u["receipt"]) is None:
                action = self.train if u["unit"].startswith("fit-") else self.infer
                action(stage, u["arm"], u["seed"], u["seconds"])

    def train(self, stage: str, arm: str, seed: int, _: float) -> None:
        """Train one fit to the end of its schedule."""
        b, name, started = self.b, fit_name(arm, seed), time.time()
        self.check(60.0, f"training {name}")
        self.log(f"fit-{name}", "start")
        r = T.run_arm(b, self.plan, stage, arm, seed, self.data_of(stage), self.device, progress=self.panel(stage),
                      guard=lambda left, pace: self.guard(name, left, pace))
        if r["status"] != "complete":
            self.log(f"fit-{name}", "paused", reason=r["reason"], update=r["update"])
            raise Paused(f"{name} paused at update {r['update']}: {r['reason']}")
        self.intact()
        folder = b.s.layout.fit_dir(arm, seed)
        files = [folder / x for x in (f"pass-{T.PASSES}.pt", "done.json", "history.csv", "trace.parquet")]
        write_receipt(b, f"fit-{name}", T.code_step(stage), files, {
            "stage": stage, "arm": arm, "seed": seed, "updates": r["update"], "train_seconds": r["train_seconds"],
            "checkpoint_sha256": r["checkpoint"]["sha256"], "streams": r["streams"]})
        self.log(f"fit-{name}", "complete", train_seconds=round(r["train_seconds"]),
                 seconds=round(time.time() - started))

    def infer(self, stage: str, arm: str, seed: int, seconds: float) -> None:
        """All candidates of a finished fit on the primary panel; for denoising also the spread over start noises."""
        b, name, started = self.b, fit_name(arm, seed), time.time()
        self.check(seconds, f"proposals of {name}")
        part, path = self.part("primary"), proposals_path(b.s, arm, seed, "primary")
        model = T.load_arm(b, self.plan, stage, arm, seed, self.device)
        outputs, record = [path], {"stage": stage, "arm": arm, "seed": seed}
        if isinstance(model, SetArm):
            record["statistics"] = write_centers(model, part, self.device, self.pool, path)
            if model.denoise:
                draws = []
                for draw in range(int(b.cfg["set"]["diffusion"]["start_draws"])):
                    self.panel(stage).start(model, {"draw": draw}, draw)
                    draws += self.panel(stage).finish()
                outputs.append(path.with_name(f"{name}_start_draws.csv"))
                pd.DataFrame(draws).to_csv(outputs[-1], index=False)
        else:
            record["statistics"] = write_proposals(b.a, model.model, part.windows, alphas_of(part), self.device,
                                                   self.pool, path)
        self.intact()
        write_receipt(b, f"proposals-{name}", "inference", outputs, record, after=[f"fit-{name}"])
        self.log(f"proposals-{name}", "complete", seconds=round(time.time() - started, 1),
                 maxima=record["statistics"]["total"])

    def audit(self) -> None:
        """Eligibility and permutability of bright errors in the parent state, on detector-training frames only.

        Raises
        ------
        Infeasible
            If a declared minimum is missed; then no penalty fit is started.
        """
        path = self.b.root / "bright_audit.json"
        record = {str(k): penalty_audit(self.b, self.plan, k, self.part("train"), self.device) for k in self.b.seeds}
        write_json(path, record)
        failed = [f"seed {k}: {x}" for k, r in record.items() for x in r["failed"]]
        self.log("bright audit", "failed" if failed else "passed", **{f"seed_{k}": r["values"]
                                                                       for k, r in record.items()})
        if failed:
            raise Infeasible(f"the penalty has too little to work on ({'; '.join(failed)}); see {path}")

    # -------------------------------------------------------------------------------------------------- frozen detector

    def run_frozen(self, stage: str) -> None:
        """Scorers or refiners of all seeds on the frozen reference detector."""
        b = self.b
        todo = [u for u in units(b, [stage]) if receipt(b, u["receipt"]) is None]
        ready = {u["seed"]: self.head_table(u["seed"]) for u in todo}          # targets of all seeds start at once
        for u in todo:
            seed, started = u["seed"], time.time()
            self.check(u["seconds"], u["unit"])
            self.log(u["unit"], "start")
            job = (b, self.plan, seed, self.part("head"), self.part("primary"), *ready[seed], self.device)
            outputs = F.ranking_stage(*job, self.side) if stage == "ranking" else F.refine_stage(*job)
            self.intact()
            for arm in T.stage_arms(b, stage):
                write_receipt(b, f"proposals-{fit_name(arm, seed)}", stage,
                              [proposals_path(b.s, arm, seed, "primary")], {"stage": stage, "arm": arm, "seed": seed},
                              after=[f"head-proposals-s{seed}"])
            write_receipt(b, u["receipt"], stage, outputs, {"stage": stage, "seed": seed},
                          after=[f"head-proposals-s{seed}"])
            self.log(u["unit"], "complete", seconds=round(time.time() - started, 1))

    def head_table(self, seed: int) -> tuple[pd.DataFrame, Future]:
        """The proposals of the reference detector on the head part, and their targets from the background."""
        b, unit = self.b, f"head-proposals-s{seed}"
        path = proposals_path(b.s, self.plan["reference"]["arm"], seed, "head")
        if receipt(b, unit) is None:
            part = self.part("head")
            write_proposals(b.a, F.frozen_detector(b, self.plan, seed, self.device), part.windows, alphas_of(part),
                            self.device, self.pool, path)
            write_receipt(b, unit, "inference", [path], after=["head-part"])
        table = pd.read_parquet(path)
        return table, self.side.submit(self.targets, table)

    def targets(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Matched classes and corrections of the head candidates."""
        return F.candidate_targets(self.b, F.head_context(self.b, self.part("head")), table, self.pool)

@torch.no_grad()
def penalty_audit(b: RoundB, plan: Mapping[str, Any], seed: int, part: Part, device: str) -> dict[str, Any]:
    """What the penalty would act on in the parent state: eligible bright errors, families and frames that can shuffle.

    The share of bright errors that are eligible was already judged by Round A's route. New here are the state after
    two passes, in which mining starts, and the frames in which a shuffle changes anything.

    .. code-block:: python

        penalty_audit(b, plan, 0, part, "cuda")["values"]["mixed_frames"]
    """
    positions = pd.read_parquet(b.a.layout.manifest / "training.parquet")["frame"].to_numpy(np.int64)
    arm = T.build_arm(b, plan, "bright", "targeted", seed, T.PASSES, device)
    arm.model.load_state_dict(T.load_reference(b, plan, seed, int(b.cfg["bright"]["parent_pass"]))["model"])
    arm.model.eval()
    examples, bright, mixed, families = site_examples(b, part, positions), 0, 0, set()
    for a in range(0, len(positions), 16):
        batch = collate([examples[i] for i in range(a, min(a + 16, len(positions)))])
        out = arm.forward(arm.to_device(batch))
        for index, found in zip(batch["index"].tolist(), arm.miner.eligible(out["heatmaps"][0][:, 0], out["flow"],
                                                                            batch), strict=True):
            many = int((found["rank_I"] >= float(b.a.r5["measurement"]["bright"])).sum())
            bright, mixed = bright + many, mixed + (len(np.unique(found["extra"])) > 1)
            families |= {part.frames["family_id"].iloc[index]} if many else set()
    values = {"errors_per_frame": bright / len(positions), "families": len(families), "mixed_frames": mixed}
    limits = {k: float(b.cfg["bright"]["audit"][f"min_{k}"]) for k in values}
    return {"seed": seed, "frames": len(positions), "values": values, "limits": limits,
            "failed": [f"{k} {values[k]:.3g} below {limits[k]:g}" for k in values if values[k] < limits[k]]}


def run_gpu(b: RoundB, device: str, grant: Mapping[str, Any], stages: Sequence[str]) -> int:
    """Run the GPU job and translate its outcome into the exit code of the Slurm script.

    .. code-block:: python

        run_gpu(b, "cuda", grant, ["set"])        # 0 complete, 75 paused, 76 not feasible
    """
    try:
        Job(b, device, grant, stages).run()
    except Paused as pause:
        print(f"paused: {pause}. The launch command resumes from here within the remaining balance", flush=True)
        return PAUSED
    except Infeasible as blocked:
        print(f"not feasible: {blocked}", flush=True)
        return INFEASIBLE
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# The CPU jobs
# ---------------------------------------------------------------------------------------------------------------------


def run_prepare(b: RoundB, workers: int) -> dict[str, Any]:
    """The head part for scorers and refiners.

    .. code-block:: python

        run_prepare(b, 32)["families"]
    """
    load_plan(b)
    return prepare_head(b, workers)


def run_post(b: RoundB, stages: Sequence[str], workers: int) -> dict[str, Any]:
    """Score, bootstrap and decide the finished stages, and write ``report.md``.

    .. code-block:: python

        run_post(b, ["context"], 32)["context"]["comparisons"][0]["recommendation"]
    """
    plan = load_plan(b)
    out = {stage: E.evaluate_stage(b, plan, stage, workers) for stage in ORDER if stage in stages}
    results = stage_results(b, plan, ORDER)
    # Asked again instead of read from its file, so that an old eligibility cannot outlive the D1 result behind it.
    gate = E.diffusion_gate(b, plan) if results.get("set", {}).get("state") == "current" else None
    if "set" in out:
        write_json(b.root / "decisions" / "diffusion_gate.json", gate)
    (b.root / "report.md").write_text(report_text(b, plan, results, gate))
    return out


def cpu_workers() -> int:
    """One process per physical core of the allocation.

    .. code-block:: python

        cpu_workers()
    """
    return max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) // 2)


__all__ = ["ASSUMED", "FROZEN", "ORDER", "Job", "closed_stages", "cpu_workers", "forecast", "head_frames",
           "penalty_audit", "prices", "run_gpu", "run_post", "run_prepare", "units"]
