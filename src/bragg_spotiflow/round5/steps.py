"""CPU steps that run beside the GPU, each as a process of its own with a receipt.

``measure`` freezes the measured-image kernels, ``stability`` the two-map audit, ``targets`` the ideal targets,
``gate`` the B decision, ``events`` scores one system on validation, ``matched`` reads it at the common recall and
``labels`` marks the head-fitting candidates.

.. code-block:: bash

    python -m bragg_spotiflow.round5 step events --system B0.R3 --seed 0
"""

from __future__ import annotations

from concurrent.futures import Executor
from pathlib import Path

import numpy as np

from bragg_spotiflow.config import write_json
from bragg_spotiflow.round3.frames import load_labels, take_frames
from bragg_spotiflow.round4 import scoring as R4
from bragg_spotiflow.round5 import audit, decisions
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.evaluate import matched_recall
from bragg_spotiflow.round5.heads import head_targets
from bragg_spotiflow.round5.measure import build_kernels, neighbour_contamination
from bragg_spotiflow.round5.settings import Settings, fit_name, receipt, write_receipt
from bragg_spotiflow.round5.stability import build_stability, panel_triplets
from bragg_spotiflow.train import decode_pool


def step_name(kind: str, system: str | None = None, seed: int | None = None) -> str:
    """Receipt of a step.

    .. code-block:: python

        step_name("events", "B0.R3", 0)        # 'events-B0.R3-s0-validation'
    """
    if system is None:
        return kind
    return f"{kind}-{fit_name(system, int(seed))}" + ("-validation" if kind in ("events", "matched") else "")


def _measure(s: Settings, pool: Executor) -> tuple[list[Path], dict]:
    record = build_kernels(s, pool)
    t = SC.split_context(s, "validation", None, pool)
    table = neighbour_contamination(s, t.ctx.refs.rename(columns={"measured_C": "C"}),
                                    t.ctx.refs["separation_px"].to_numpy(), t.ctx.refs["alpha_mrad"].to_numpy(),
                                    s.r5["evaluation"]["separation_edges_px"])
    path = s.layout.measure / "contrast_by_separation.csv"
    table.to_csv(path, index=False)
    return [s.layout.measure / f for f in ("kernels.npz", "kernels.json", "references_validation.parquet")] + [
        path], {"sha256": record["sha256"]}


def _stability(s: Settings, pool: Executor) -> tuple[list[Path], dict]:
    record = build_stability(s, pool)
    names = [*(f"protected_{k}.npy" for k in ("slice", "offsets", "rc", "label")), "transitions.csv", "families.csv",
             "fixed_scores.csv", "stability.json"]
    return [s.layout.stability / n for n in names], {k: record[k] for k in ("specimens", "triplets")}


def _targets(s: Settings, pool: Executor) -> tuple[list[Path], dict]:
    tables = audit.targets_audit(s, pool)
    return [s.layout.audit / f"{n}.csv" for n in tables], {}


def _gate(s: Settings, pool: Executor) -> tuple[list[Path], dict]:
    record = audit.gate(s, pool)
    audit.bright_search(s, pool)
    coverage = audit.coverage(s, "B0", 0, "train", panel_triplets(s, Assets(s)), pool, name="panel")
    coverage.to_csv(s.layout.audit / "gate_coverage.csv", index=False)
    decisions.record(s, "gate", record)
    return [s.layout.audit / n for n in ("gate.json", "gate_waterfall.csv", "gate_flags.csv", "gate_families.csv",
                                         "gate_fp.parquet", "gate_coverage.csv", "bright_search.csv",
                                         "bright_search.parquet")], {"passed": record["passed"]}


def _events(s: Settings, pool: Executor, system: str, seed: int) -> tuple[list[Path], dict]:
    SC.score_events(s, system, seed, SC.split_context(s, "validation"), pool)
    folder = SC.result_folder(s, system, seed, "validation")
    return [folder / n for n in ("events.parquet", "points.json", "points.csv", "families.csv")], {}


def _matched(s: Settings, pool: Executor, system: str, seed: int) -> tuple[list[Path], dict]:
    target = decisions.recall_target(s)
    matched_recall(s, system, seed, SC.split_context(s, "validation"), target)
    return [SC.result_folder(s, system, seed, "validation") / "matched.json"], {"target": target}


def _labels(s: Settings, pool: Executor, system: str, seed: int) -> tuple[list[Path], dict]:
    assets = Assets(s)
    ctx = R4.build_context(s, "train", None, take_frames(load_labels(s, "train", assets.train_frames), assets.head))
    target, counts = head_targets(s, ctx, SC.load_table(s, system, seed, "head"), pool)
    path = s.layout.heads / f"{fit_name(system, seed)}_targets.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, target)
    write_json(path.with_suffix(".json"), counts)
    return [path, path.with_suffix(".json")], counts


STEPS = {"measure": (_measure, "measure"), "stability": (_stability, "stability"), "targets": (_targets, "audit"),
         "gate": (_gate, "audit"), "events": (_events, "evaluation"), "matched": (_matched, "evaluation"),
         "labels": (_labels, "heads")}


def run_step(s: Settings, kind: str, system: str | None, seed: int | None, workers: int) -> None:
    """Run one step unless its receipt is valid.

    .. code-block:: python

        run_step(s, "gate", None, None, 8)
    """
    name = step_name(kind, system, seed)
    if receipt(s, name) is not None:
        return
    function, code = STEPS[kind]
    with decode_pool(workers) as pool:
        outputs, record = function(s, pool) if system is None else function(s, pool, system, int(seed))
    write_receipt(s, name, code, outputs, record)


__all__ = ["run_step", "step_name"]
