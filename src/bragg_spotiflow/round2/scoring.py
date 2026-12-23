"""Operating policies, per-frame score tables, strata and the paired family bootstrap of Round 2.

The ranked matcher, AP, IR-AP, count F1 policy and strength-recall policy are v2's functions unchanged. New here:

- the **weak-recall policy**: among validation cutoffs with at most 50 FP/frame (including the empty prediction), the
  one with the highest weak recall, then fewer FP, then the higher cutoff;
- one row per frame with every additive count and every per-frame metric at each locked cutoff. Totals, strata,
  family means and bootstrap draws all come from this table.

.. code-block:: python

    ev = match_events(candidates, refs, radius=2.0)
    cut = operating_cutoffs(ev, refs, n_frames, n_families, cap=50.0)
    frames = frame_scores(ev, refs, frame_table, cut, scale=s_train, pool=pool)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.matching import set_agreement
from bragg_spotiflow.round2.agreement import strength_agreement
from bragg_spotiflow.round2.munshi import munshi_frame

POLICIES = ("f1", "strength_cap", "weak_cap")
COUNTS = ("tp", "fp", "n_ref", "weak_tp", "weak_n", "strong_tp", "strong_n", "dist_sum", "dist2_sum", "wgain")


def match_events(cand: pd.DataFrame, refs: pd.DataFrame, radius: float, score: str = "logit") -> pd.DataFrame:
    """Candidates sorted by ``score`` within frame (ties: row, column) with their ranked match at ``radius``.

    ``score`` other than ``logit`` (the learned filter) re-ranks and re-matches the same candidates; the column
    ``logit`` of the result then holds that score, so every v2 ranked metric applies unchanged.

    .. code-block:: python

        ev = match_events(cand, refs, 2.0, score="verifier")
    """
    order = np.lexsort((cand["refined_col"], cand["refined_row"], -cand[score].to_numpy(np.float64), cand["frame"]))
    if score == "logit":
        # v2 breaks ties by integer anchor; decoded tables already carry that order in ``rank``.
        order = np.lexsort((cand["rank"], cand["frame"]))
    ev = cand.iloc[order].reset_index(drop=True)
    ev["logit"] = ev[score].to_numpy(np.float64)
    ref, dist = MT.match_split(ev, refs, radius)
    ev["ref"], ev["dist"], ev["tp"] = ref, dist, ref >= 0
    return ev


def cutoff_table(ev: pd.DataFrame, refs: pd.DataFrame, n_frames: int, n_families: int) -> pd.DataFrame:
    """v2's threshold table (one row per distinct cutoff, plus the empty prediction) with weak recall added.

    .. code-block:: python

        table = cutoff_table(ev, refs, n_frames, n_families)
    """
    table = MT.threshold_table(ev, refs, n_frames, n_families)
    s = ev["logit"].to_numpy(np.float64)
    order = np.argsort(-s, kind="stable")
    tp, ref = ev["tp"].to_numpy(bool)[order], ev["ref"].to_numpy(np.int64)[order]
    weak = np.where(tp, refs["weak"].to_numpy(bool)[np.where(tp, ref, 0)], False) if len(refs) else np.zeros(len(tp))
    last = np.flatnonzero(np.r_[s[order][1:] != s[order][:-1], True]) if len(s) else np.empty(0, np.int64)
    n_weak = int(refs["weak"].sum())
    table["weak_recall"] = np.r_[0, np.cumsum(weak)[last]] / n_weak if n_weak else np.nan
    return table


def weak_cap_cutoff(table: pd.DataFrame, cap: float) -> pd.Series:
    """Row of the weak-recall policy (highest weak recall within the cap, then fewer FP, then higher cutoff).

    .. code-block:: python

        weak_cap_cutoff(table, 50.0)["threshold"]
    """
    ok = table[table["fp_per_frame"] <= cap]
    if table["weak_recall"].isna().all():
        raise ValueError("no weak references: the weak-recall policy is undefined")
    order = np.lexsort((-ok["threshold"].to_numpy(), ok["fp"].to_numpy(), -ok["weak_recall"].to_numpy()))
    return ok.iloc[order[0]]


def operating_cutoffs(ev: pd.DataFrame, refs: pd.DataFrame, n_frames: int, n_families: int, cap: float
                      ) -> dict[str, dict[str, float]]:
    """The three validation-selected cutoffs with their validation FP/frame and recalls.

    .. code-block:: python

        operating_cutoffs(ev, refs, len(val.frames), len(val.families), 50.0)["weak_cap"]["cutoff"]
    """
    table = cutoff_table(ev, refs, n_frames, n_families)
    v2 = MT.select_thresholds(table, cap)
    weak = weak_cap_cutoff(table, cap)
    out = {}
    for name, t in (("f1", v2["f1_threshold"]), ("strength_cap", v2["cap_threshold"]), ("weak_cap",
                                                                                       weak["threshold"])):
        row = table[table["threshold"] == t].iloc[0]
        out[name] = {"cutoff": float(t), **{k: float(row[k]) for k in ("f1", "fp_per_frame", "strength_recall",
                                                                         "weak_recall")}}
    return out


def tradeoff_curve(ev: pd.DataFrame, refs: pd.DataFrame, n_frames: int, n_families: int, max_points: int = 1500,
                   max_fp: float = 400.0) -> pd.DataFrame:
    """Thinned cutoff table for plots: precision, recall, strength recall and weak recall against FP/frame.

    .. code-block:: python

        curve = tradeoff_curve(ev, refs, n_frames, n_families)
    """
    t = cutoff_table(ev, refs, n_frames, n_families)
    t["recall"] = t["tp"] / max(1, len(refs))
    t["precision"] = np.divide(t["tp"], t["tp"] + t["fp"], out=np.full(len(t), np.nan), where=(t["tp"] + t["fp"]) > 0)
    t = t[t["fp_per_frame"] <= max_fp]
    grid = np.searchsorted(t["fp_per_frame"].to_numpy(), np.linspace(0, float(t["fp_per_frame"].max()), max_points))
    return t.iloc[np.unique(np.clip(grid, 0, len(t) - 1))].drop(columns=["fn"]).reset_index(drop=True)


def at_achieved_rate(curve: pd.DataFrame, rates: Sequence[float]) -> pd.DataFrame:
    """Last curve point with at most each FP/frame rate (descriptive; not a deployed cutoff).

    .. code-block:: python

        at_achieved_rate(curve, [10, 25, 50, 100])[["rate", "fp_per_frame", "weak_recall"]]
    """
    rows = [curve[curve["fp_per_frame"] <= r].iloc[-1].to_dict() | {"rate": float(r)} for r in rates]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Per-frame table
# ---------------------------------------------------------------------------------------------------------------------


def _agreement_chunk(jobs: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    """S, S_int and the paper-style accuracy of a list of (frame, policy, pred, u, ref, I_G, g, options) jobs."""
    rows = []
    for frame, policy, pred, u, ref, strength, g, o in jobs:
        row: dict[str, Any] = {"frame": frame, "policy": policy, "S": set_agreement(ref, pred, o["scale_px"])[0]}
        if u is not None:
            a = strength_agreement(ref, g, pred, u, o["scale_px"])
            row |= {f"int_{k}" if k != "S_int" else k: v for k, v in a.items()}
            linear = o["scale"] * u ** (1.0 / o["power"])
            m = munshi_frame(pred, linear, ref, strength, o["munshi_px"])
            row |= {f"munshi_{k}": v for k, v in m.items() if k not in ("n_pred", "n_ref")}
            row["munshi_accuracy_2px"] = munshi_frame(pred, linear, ref, strength, o["munshi_2px"])["accuracy"]
        rows.append(row)
    return rows


def frame_counts(ev: pd.DataFrame, refs: pd.DataFrame, frames: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Additive per-frame counts and distance sums of the score prefix ``logit >= cutoff`` (all frames, also empty).

    .. code-block:: python

        frame_counts(ev, refs, frames, 0.07)[["tp", "fp", "weak_tp"]].sum()
    """
    n = len(frames)
    sel = ev["logit"].to_numpy(np.float64) >= cutoff
    tp = sel & ev["tp"].to_numpy(bool)
    dist = np.zeros(len(refs))
    matched = np.zeros(len(refs), bool)
    matched[ev["ref"].to_numpy()[tp]] = True
    dist[ev["ref"].to_numpy()[tp]] = ev["dist"].to_numpy()[tp]
    fe, fr = ev["frame"].to_numpy(), refs["frame"].to_numpy()

    def total(values: np.ndarray, frame: np.ndarray) -> np.ndarray:
        return np.bincount(frame, weights=np.asarray(values, np.float64), minlength=n)

    weak, strong = refs["weak"].to_numpy(bool), refs["strong"].to_numpy(bool)
    out = pd.DataFrame({
        "frame": np.arange(n), "tp": total(tp, fe), "fp": total(sel & ~tp, fe), "n_ref": total(np.ones(len(refs)), fr),
        "weak_tp": total(matched & weak, fr), "weak_n": total(weak, fr), "strong_tp": total(matched & strong, fr),
        "strong_n": total(strong, fr), "dist_sum": total(dist, fr), "dist2_sum": total(dist**2, fr),
        "wgain": total(np.where(matched, refs["weight"].to_numpy(), 0.0), fr)})
    out["fn"] = out["n_ref"] - out["tp"]
    return out.merge(frames[["frame", "frame_id", "family", "alpha_mrad", "thickness_A"]], on="frame")


def frame_scores(ev: pd.DataFrame, refs: pd.DataFrame, frames: pd.DataFrame, cutoffs: Mapping[str, float],
                 options: Mapping[str, float], pool: Executor | None = None) -> pd.DataFrame:
    """One row per frame and policy: counts, distance sums, S and, with a strength prediction, S_int and Munshi terms.

    ``options`` holds ``scale`` (training strength scale), ``power``, ``scale_px`` (2), ``munshi_px`` (2.5) and
    ``munshi_2px``. Predictions without ``u_hat`` (v2) get no intensity columns.

    .. code-block:: python

        table = frame_scores(ev, refs, frames, {"f1": -0.5}, options, pool)
    """
    has_u = "u_hat" in ev and np.isfinite(ev["u_hat"].to_numpy(np.float64)).all()
    rc_p = ev[["refined_row", "refined_col"]].to_numpy(np.float64)
    u = ev["u_hat"].to_numpy(np.float64) if has_u else None
    logit = ev["logit"].to_numpy(np.float64)
    rc_r, strength = refs[["row", "col"]].to_numpy(np.float64), refs["I_G"].to_numpy(np.float64)
    g = (strength / options["scale"]) ** options["power"]
    groups_p, groups_r = ev.groupby("frame").indices, refs.groupby("frame").indices
    none = np.empty(0, np.int64)
    parts = []
    for name, cutoff in cutoffs.items():
        jobs = []
        for f in frames["frame"].tolist():
            p, r = groups_p.get(f, none), groups_r.get(f, none)
            p = p[logit[p] >= cutoff]
            jobs.append((f, name, rc_p[p], None if u is None else u[p], rc_r[r], strength[r], g[r], dict(options)))
        chunks = [jobs[k:k + 200] for k in range(0, len(jobs), 200)]
        rows = [x for c in (pool.map(_agreement_chunk, chunks) if pool else map(_agreement_chunk, chunks)) for x in c]
        parts.append(frame_counts(ev, refs, frames, cutoff).merge(pd.DataFrame(rows), on="frame", validate="1:1"))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Totals, strata and bootstrap
# ---------------------------------------------------------------------------------------------------------------------


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=np.asarray(b) > 0)


FAMILY_MEANS = {"S": "S", "S_int": "S_int", "munshi_accuracy": "munshi_accuracy",
                "munshi_accuracy_missing_zero": "munshi_accuracy_missing_zero",
                "munshi_accuracy_2px": "munshi_accuracy_2px", "munshi_tp_int": "munshi_tp_int",
                "munshi_fp_int": "munshi_fp_int", "munshi_fn_int": "munshi_fn_int"}


def metrics_for_multiplicity(table: pd.DataFrame, n_families: int, multiplicity: np.ndarray,
                             eligible: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Operating metrics for each row of family multiplicities; count metrics pool frames, S-type scores average
    frames within family and then families (undefined frames excluded, families without a defined frame dropped).

    .. code-block:: python

        metrics_for_multiplicity(table, F, np.ones((1, F)))["weak_recall"]
    """
    fam = table["family"].to_numpy(np.int64)
    m = np.atleast_2d(np.asarray(multiplicity, np.float64))
    t = {c: m @ np.bincount(fam, weights=table[c].to_numpy(np.float64), minlength=n_families) for c in COUNTS}
    n = m @ np.bincount(fam, minlength=n_families).astype(np.float64)
    fn = t["n_ref"] - t["tp"]
    out = {"tp": t["tp"], "fp": t["fp"], "fn": fn, "tp_per_frame": _ratio(t["tp"], n), "fp_per_frame":
           _ratio(t["fp"], n), "fn_per_frame": _ratio(fn, n), "precision": _ratio(t["tp"], t["tp"] + t["fp"]),
           "recall": _ratio(t["tp"], t["n_ref"]), "f1": _ratio(2 * t["tp"], 2 * t["tp"] + t["fp"] + fn),
           "weak_recall": _ratio(t["weak_tp"], t["weak_n"]), "strong_recall": _ratio(t["strong_tp"], t["strong_n"]),
           "mae_px": _ratio(t["dist_sum"], t["tp"]), "rmse_px": np.sqrt(_ratio(t["dist2_sum"], t["tp"])),
           "n_ref": t["n_ref"], "weak_n": t["weak_n"], "n_frames": n}
    if eligible is not None:
        out["strength_recall"] = _ratio(t["wgain"], m @ np.asarray(eligible, np.float64))
    for name, col in FAMILY_MEANS.items():
        if col not in table:
            continue
        v = table[col].to_numpy(np.float64)
        ok = np.isfinite(v)
        total = np.bincount(fam[ok], weights=v[ok], minlength=n_families)
        count = np.bincount(fam[ok], minlength=n_families)
        defined = count > 0
        mean = np.where(defined, total / np.maximum(count, 1), 0.0)
        out[name] = _ratio(m @ mean, m @ defined.astype(np.float64))
        out[f"{name}_frame_mean"] = _ratio(m @ total, m @ count.astype(np.float64))
    return out


def undefined_frames(table: pd.DataFrame) -> dict[str, int]:
    """Number of frames without a defined value per intensity metric, and Munshi causes.

    .. code-block:: python

        undefined_frames(table)["munshi:no_reference_strength"]
    """
    out = {c: int((~np.isfinite(table[c].to_numpy(np.float64))).sum()) for c in FAMILY_MEANS.values() if c in table}
    if "munshi_cause" in table:
        out |= {f"munshi:{k}": int(v) for k, v in table["munshi_cause"].value_counts().items() if k}
    return out


def paired_effects(draws_a: Mapping[str, Mapping[str, np.ndarray]], draws_b: Mapping[str, Mapping[str, np.ndarray]],
                   metrics: Sequence[str]) -> list[dict[str, Any]]:
    """Seed-mean paired differences ``A - B`` with 95% whole-family bootstrap intervals (row 0 = point estimate).

    ``draws_x[seed][metric]`` hold the point and the draws under the same family multiplicities. Undefined draws are
    left out of the interval and counted.

    .. code-block:: python

        paired_effects({"0": e2}, {"0": e1}, ["weak_recall", "fp_per_frame"])
    """
    rows = []
    seeds = sorted(set(draws_a) & set(draws_b))
    for k in metrics:
        if any(k not in d[x] for d in (draws_a, draws_b) for x in seeds):
            continue
        diff = np.stack([draws_a[x][k] - draws_b[x][k] for x in seeds])
        mean = diff.mean(axis=0)
        rows.append({"metric": k, "point": float(mean[0]), **MT.summary_interval(mean[1:]),
                     "draws": len(mean) - 1, "a": float(np.mean([draws_a[x][k][0] for x in seeds])),
                     "b": float(np.mean([draws_b[x][k][0] for x in seeds])),
                     **{f"seed{x}": float(d[0]) for x, d in zip(seeds, diff, strict=True)}})
    return rows
