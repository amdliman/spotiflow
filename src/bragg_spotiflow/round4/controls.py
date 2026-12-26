"""Interventions on the fixed validation panel: what happens when an input the model was trained with is wrong.

Only the named model inputs change: the convergence angle, the probe (that of the aligned triplet partner at the wrong
angle), both, or the gate (equal weights). Labels, decoding geometry, preprocessing and the frozen validation cutoff
stay.
Both cyclic permutations 1 -> 2 -> 4 and 1 -> 4 -> 2 are used. A drop shows reliance on an input, possibly because the
mismatched value is out of distribution; it is not evidence of physical understanding.

.. code-block:: python

    conditions_of("M3")[:3]        # ['correct', 'angle+1', 'angle-1']
    rows = run_controls(s, "M5", model, head, panel, ctx, cutoff, "cuda", pool)
"""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.round3.scoring import counted, matched_references
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.predict import predict_table
from bragg_spotiflow.round4.settings import Settings

SHIFTS = (1, -1)


@dataclass
class Panel:
    """Panel inputs with each frame's own angle and probe and those of its triplet partners.

    ``partner_alphas[k]`` and ``partner_probes[k]`` belong to the partner ``SHIFTS[k]`` steps along the angle cycle.

    .. code-block:: python

        panel = Panel(x, alphas, ids, probes, partner_alphas, partner_probes)
    """

    inputs: np.ndarray
    alphas: np.ndarray
    probe_ids: np.ndarray
    probes: torch.Tensor
    partner_alphas: list[np.ndarray]
    partner_probes: list[np.ndarray]


def conditions_of(arm: str) -> list[str]:
    """The interventions of an arm: M2 angle only, M3 and M5 angle, probe and both, M5 also equal gates.

    .. code-block:: python

        conditions_of("M5")[-1]      # 'equal_gates'
    """
    if arm == "M2":
        return ["correct", "angle+1", "angle-1"]
    if arm in ("M3", "M5"):
        out = ["correct"] + [f"{kind}{shift:+d}" for kind in ("angle", "probe", "both") for shift in SHIFTS]
        return out + (["equal_gates"] if arm == "M5" else [])
    return []


def inputs_of(panel: Panel, condition: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """Angles, probe indices and the equal-gate flag of one condition.

    .. code-block:: python

        alphas, probe_ids, equal = inputs_of(panel, "probe+1")
    """
    alphas, probes = panel.alphas, panel.probe_ids
    if condition == "equal_gates":
        return alphas, probes, True
    if condition != "correct":
        kind, shift = condition[:-2], int(condition[-2:])
        k = SHIFTS.index(shift)
        if kind in ("angle", "both"):
            alphas = panel.partner_alphas[k]
        if kind in ("probe", "both"):
            probes = panel.partner_probes[k]
    return alphas, probes, False


def run_controls(s: Settings, arm: str, model: torch.nn.Module, head: torch.nn.Module, panel: Panel, ctx: SC.Context,
                 cutoff: float, device: str, pool: Executor | None) -> pd.DataFrame:
    """Fixed-cutoff and fixed-rate results of every condition of an arm, with support counts.

    .. code-block:: python

        run_controls(s, "M2", model, head, panel, ctx, -0.3, "cuda", pool)[["condition", "weak50"]]
    """
    budget = float(s.r4["evaluation"]["budget"])
    family = ctx.frames["family"].to_numpy()
    # The decoder's geometry belongs to the measurement, not to the model inputs: it keeps the true angles.
    rows: list[dict[str, Any]] = []
    for condition in conditions_of(arm):
        alphas, probes, equal = inputs_of(panel, condition)
        maxima = predict_table(s, model, head, panel.inputs, alphas, probes, panel.probes, device, pool,
                               equal_gates=equal, geometry_alphas=panel.alphas)
        ev = SC.match_events(s, ctx, maxima, pool=pool)
        point = SC.ranking(ctx, ev).point(budget)
        found = np.isfinite(matched_references(ev, len(ctx.refs), cutoff))
        kept = ev[(ev["logit"] >= cutoff)]
        weak = ctx.refs["weak"].to_numpy(bool)
        rows.append({"arm": arm, "condition": condition, "frames": len(ctx.frames), "sites": len(ctx.refs),
                     "weak_sites": int(weak.sum()), "cutoff": float(cutoff),
                     "weak_recall_fixed_cutoff": float(found[weak].mean()), "recall_fixed_cutoff": float(found.mean()),
                     "fp_per_frame_fixed_cutoff": float((kept["status"] == SC.FP).sum() / len(ctx.frames)),
                     "weak50": point["y"], "weak50_supported": point["supported"],
                     "ap": MT.ranked_point(counted(ev, family), ctx.refs, ctx.n_families)["ap"]})
    table = pd.DataFrame(rows)
    base = table.iloc[0]
    for column in ("weak_recall_fixed_cutoff", "recall_fixed_cutoff", "fp_per_frame_fixed_cutoff", "weak50", "ap"):
        table[f"change_{column}"] = table[column] - base[column]
    return table
