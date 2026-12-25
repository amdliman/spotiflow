"""One evaluation for both systems: ranked three-class matching, cutoffs, close pairs and per-frame counts.

Matching (:func:`bragg_spotiflow.a8.scoring.match_three_classes`): the whole ranked list is matched to the A8 peaks
first, each prediction taking the nearest free peak within the radius. Only then may each remaining prediction claim
one free unresolved site within 2 px; it is ignored, without credit. What remains is a false positive. Both passes
follow the ranking, so the outcome of any score prefix is the prefix of the full outcome, and one pass serves every
cutoff. Equal scores are ordered by integer row, then column.

Ignored predictions are left out of every precision, FP rate and ranking score, and are counted separately.

.. code-block:: python

    ev = match_split(ranked(select(maxima, 2.0), "score"), refs, unresolved, n_frames, 2.0, 2.0, pool)
    table = cutoff_table(ev, refs, n_frames, n_families)
    choice = budget_cutoff(table, 50.0)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow import metrics as MT
from bragg_spotiflow.a8.scoring import FP, IGNORED, TP, match_three_classes
from bragg_spotiflow.evaluate import disk_radii
from bragg_spotiflow.round2 import scoring as SC
from bragg_spotiflow.round3.maxima import near_duplicates

EVENT_COLUMNS = ("frame", "rank", "site", "logit", "row", "col", "status", "ref", "unresolved", "dist", "duplicate",
                 "near_duplicate")


# ---------------------------------------------------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------------------------------------------------


def reference_attributes(references: pd.DataFrame, frames: pd.DataFrame, weak: float, strong: float) -> pd.DataFrame:
    """The shared reference table (weights, ranks, weak and strong flags) plus radius, z and nearest-neighbor distance.

    ``percentile = (rank + 0.5) / n`` by descending ``I_G`` with ties by ordinal: the rank used for training weights.

    .. code-block:: python

        refs = reference_attributes(labels.references, labels.frames, 0.75, 0.10)
        refs.loc[refs.weak, "percentile"].min()      # > 0.75
    """
    out = MT.reference_table(references, frames, weak, strong, disk_radii())
    out["z"] = references["z"].to_numpy(np.float64)
    out["radius_px"] = np.hypot(out["row"] - a7.CENTER[0], out["col"] - a7.CENTER[1])
    rc, separation = out[["row", "col"]].to_numpy(np.float64), np.full(len(out), np.inf)
    for a, b in frame_bounds(out["frame"].to_numpy(), len(frames)):
        if b - a > 1:
            separation[a:b] = cKDTree(rc[a:b]).query(rc[a:b], k=2)[0][:, 1]
    out["separation_px"] = separation
    return out


def frame_bounds(frame: np.ndarray, n: int) -> list[tuple[int, int]]:
    """Row range of every frame in a table sorted by frame.

    .. code-block:: python

        frame_bounds(refs["frame"].to_numpy(), len(frames))[0]   # (0, 512)
    """
    if np.any(np.diff(frame) < 0):
        raise ValueError("table must be sorted by frame")
    edges = np.searchsorted(frame, np.arange(n + 1))
    return list(zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True))


# ---------------------------------------------------------------------------------------------------------------------
# Ranked events
# ---------------------------------------------------------------------------------------------------------------------


def ranked(table: pd.DataFrame, score: str) -> pd.DataFrame:
    """Candidates sorted by frame, then ``score`` descending, then anchor row and column; ``logit`` holds the score.

    The name ``logit`` is what the shared metrics read; for FCU-Net it is one of its three scores.

    .. code-block:: python

        ranked(maxima, "contrast")[["frame", "rank", "logit"]]
    """
    values = table[score].to_numpy(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite ranking score {score}")
    order = np.lexsort((table["anchor_col"], table["anchor_row"], -values, table["frame"]))
    out = table.iloc[order].reset_index(drop=True)
    frame = out["frame"].to_numpy()
    first = np.searchsorted(frame, frame)
    return out.assign(logit=values[order], rank=(np.arange(len(out)) - first).astype(np.int32))


def _match_chunk(jobs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], match: float, ignore: float, near: float
                 ) -> list[dict[str, np.ndarray]]:
    out = []
    for pred, peaks, sites in jobs:
        m = match_three_classes(pred, peaks, sites, match, ignore)
        out.append(m | {"near_duplicate": near_duplicates(pred[:, 0], pred[:, 1], near)})
    return out


def match_split(cand: pd.DataFrame, refs: pd.DataFrame, unresolved: pd.DataFrame, n_frames: int, match: float,
                ignore: float, pool: Executor | None = None, near: float = 1.0) -> pd.DataFrame:
    """Outcome of every ranked candidate of a split: :data:`EVENT_COLUMNS`.

    ``ref`` and ``unresolved`` are row numbers of ``refs`` and ``unresolved`` (-1 = none); ``status`` uses the codes
    of :mod:`bragg_spotiflow.a8.scoring` (0 FP, 1 TP, 2 ignored).

    .. code-block:: python

        ev = match_split(cand, refs, unresolved, len(frames), 2.0, 2.0, pool)
    """
    tables = [(t, frame_bounds(t["frame"].to_numpy(), n_frames), t[["row", "col"]].to_numpy(np.float64))
              for t in (cand, refs, unresolved)]
    jobs = [tuple(rc[slice(*b[f])] for _, b, rc in tables) for f in range(n_frames)]
    chunks = [jobs[k:k + 100] for k in range(0, n_frames, 100)]
    args = ([match] * len(chunks), [ignore] * len(chunks), [near] * len(chunks))
    results = [r for part in (pool.map(_match_chunk, chunks, *args) if pool else map(_match_chunk, chunks, *args))
               for r in part]
    starts = {name: np.repeat([a for a, _ in b], [d - a for a, d in tables[0][1]])
              for name, (_, b, _) in zip(("ref", "unresolved"), tables[1:], strict=True)}
    index = {name: np.concatenate([r[key] for r in results]) if results else np.empty(0, np.int64)
             for name, key in (("ref", "peak"), ("unresolved", "site"))}
    out = cand[["frame", "rank", "site", "logit", "row", "col"]].copy()
    out["status"] = np.concatenate([r["status"] for r in results])
    for name, local in index.items():
        out[name] = np.where(local >= 0, local + starts[name], -1).astype(np.int64)
    out["dist"] = np.concatenate([r["distance"] for r in results])
    out["duplicate"] = np.concatenate([r["duplicate"] for r in results])
    out["near_duplicate"] = np.concatenate([r["near_duplicate"] for r in results])
    return out


def counted(ev: pd.DataFrame, family: np.ndarray) -> pd.DataFrame:
    """Events that count (ignored ones removed) in the shape of the shared ranked metrics.

    .. code-block:: python

        MT.ranked_point(counted(ev, frames.family.to_numpy()), refs, n_families)
    """
    keep = ev[ev["status"].to_numpy() != IGNORED]
    return pd.DataFrame({"frame": keep["frame"].to_numpy(), "family": family[keep["frame"].to_numpy()],
                         "logit": keep["logit"].to_numpy(np.float64), "tp": keep["status"].to_numpy() == TP,
                         "ref": keep["ref"].to_numpy(), "dist": keep["dist"].to_numpy()})


# ---------------------------------------------------------------------------------------------------------------------
# Cutoffs on validation
# ---------------------------------------------------------------------------------------------------------------------


def cutoff_table(ev: pd.DataFrame, refs: pd.DataFrame, family: np.ndarray, n_families: int) -> pd.DataFrame:
    """TP, counted FP, weak recall and strength recall of every distinct cutoff ``score >= t``, plus the empty list.

    .. code-block:: python

        cutoff_table(ev, refs, family, n_families)[["threshold", "fp_per_frame", "weak_recall"]]
    """
    table = SC.cutoff_table(counted(ev, family), refs, len(family), n_families)
    table["recall"] = table["tp"] / max(1, len(refs))
    seen = table["tp"] + table["fp"]
    table["precision"] = np.divide(table["tp"], seen, out=np.full(len(table), np.nan), where=seen > 0)
    return table


def budget_cutoff(table: pd.DataFrame, cap: float) -> dict[str, float]:
    """The operating point: highest weak recall within ``cap`` FP per frame, then fewer FP, then the higher cutoff.

    .. code-block:: python

        budget_cutoff(table, 50.0)["threshold"]
    """
    return {k: float(v) for k, v in SC.weak_cap_cutoff(table, cap).items()}


# ---------------------------------------------------------------------------------------------------------------------
# Per-frame counts at a cutoff
# ---------------------------------------------------------------------------------------------------------------------


def frame_table(ev: pd.DataFrame, refs: pd.DataFrame, unresolved: pd.DataFrame, frames: pd.DataFrame, cutoff: float,
                pairs: pd.DataFrame | None = None, match: float = 2.0) -> pd.DataFrame:
    """Every additive count of one operating point, one row per frame, frames without peaks or detections included.

    Besides the shared counts: ``detections`` (before exclusions), ``ignored`` by reason, ``duplicate`` (FP beside a
    claimed site), ``near_duplicate`` (detection within 1 px of a higher-ranked one) and close-pair counts.

    .. code-block:: python

        frame_table(ev, refs, unresolved, frames, choice["threshold"])[["tp", "fp", "ignored"]].sum()
    """
    n, family = len(frames), frames["family"].to_numpy()
    out = SC.frame_counts(counted(ev, family), refs, frames, cutoff)
    sel = ev[ev["logit"].to_numpy(np.float64) >= cutoff]
    frame, status = sel["frame"].to_numpy(), sel["status"].to_numpy()

    def total(mask: np.ndarray) -> np.ndarray:
        return np.bincount(frame[mask], minlength=n).astype(np.float64)

    reason = np.zeros(len(sel), np.int8)
    hit = status == IGNORED
    reason[hit] = unresolved["reason"].to_numpy()[sel["unresolved"].to_numpy()[hit]]
    out["detections"] = total(np.ones(len(sel), bool))
    out["ignored"] = total(hit)
    out["ignored_score_3_to_5"], out["ignored_shoulder"] = total(reason == 1), total(reason == 2)
    out["duplicate"] = total((status == FP) & sel["duplicate"].to_numpy(bool))
    out["near_duplicate"] = total(sel["near_duplicate"].to_numpy(bool))
    if pairs is not None:
        both = pair_outcomes(pairs, matched_references(ev, len(refs), cutoff), match)["both"].to_numpy()
        where = pairs["frame"].to_numpy()
        out["pair_n"] = np.bincount(where, minlength=n).astype(np.float64)
        out["pair_both"] = np.bincount(where[both], minlength=n).astype(np.float64)
    return out


def matched_references(ev: pd.DataFrame, n_refs: int, cutoff: float) -> np.ndarray:
    """Match distance of every reference at a cutoff, NaN if it was missed.

    .. code-block:: python

        found = np.isfinite(matched_references(ev, len(refs), cutoff))
    """
    out = np.full(n_refs, np.nan)
    hit = (ev["status"].to_numpy() == TP) & (ev["logit"].to_numpy(np.float64) >= cutoff)
    out[ev["ref"].to_numpy()[hit]] = ev["dist"].to_numpy()[hit]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Close pairs
# ---------------------------------------------------------------------------------------------------------------------


def close_pairs(refs: pd.DataFrame, n_frames: int, maximum: float, edges: Sequence[float]) -> pd.DataFrame:
    """Every unordered pair of accepted centers at most ``maximum`` apart, with its separation bin.

    Bins are ``[edge_k, edge_k+1)``; the last one includes its upper end. ``a < b`` are rows of ``refs``.

    .. code-block:: python

        close_pairs(refs, len(frames), 5.0, [0, 2, 2.5, 3, 4, 5])["bin"].value_counts()
    """
    rc = refs[["row", "col"]].to_numpy(np.float64)
    parts = []
    for f, (a, b) in enumerate(frame_bounds(refs["frame"].to_numpy(), n_frames)):
        if b - a > 1:
            found = cKDTree(rc[a:b]).query_pairs(maximum, output_type="ndarray")
            if len(found):
                found = np.sort(found, axis=1)
                found = found[np.lexsort((found[:, 1], found[:, 0]))] + a
                parts.append(np.column_stack([np.full(len(found), f), found]))
    rows = np.vstack(parts) if parts else np.empty((0, 3), np.int64)
    d = np.hypot(*(rc[rows[:, 1]] - rc[rows[:, 2]]).T) if len(rows) else np.empty(0)
    bins = np.minimum(np.searchsorted(np.asarray(edges, np.float64), d, side="right") - 1, len(edges) - 2)
    return pd.DataFrame({"frame": rows[:, 0], "a": rows[:, 1], "b": rows[:, 2], "separation_px": d, "bin": bins})


def pair_outcomes(pairs: pd.DataFrame, distance: np.ndarray, match: float) -> pd.DataFrame:
    """Members found and whether **both** count: each matched, within ``min(match, separation / 2)`` of its center.

    The assignments are the common one-to-one matches, so the two detections are always different ones.

    .. code-block:: python

        pair_outcomes(pairs, matched_references(ev, len(refs), cutoff), 2.0)["both"].mean()
    """
    limit = np.minimum(match, pairs["separation_px"].to_numpy() / 2)
    da, db = distance[pairs["a"].to_numpy()], distance[pairs["b"].to_numpy()]
    with np.errstate(invalid="ignore"):
        good_a, good_b = da <= limit, db <= limit
    return pd.DataFrame({"found_a": np.isfinite(da), "found_b": np.isfinite(db), "both_matched":
                         np.isfinite(da) & np.isfinite(db), "both": good_a & good_b})


# ---------------------------------------------------------------------------------------------------------------------
# Summary of one ranking
# ---------------------------------------------------------------------------------------------------------------------


def summarize(ev: pd.DataFrame, refs: pd.DataFrame, frames: pd.DataFrame, marks: Sequence[float],
              table: pd.DataFrame | None = None) -> dict[str, Any]:
    """Count AP, IR-AP and the operating point of every FP budget of one ranking.

    .. code-block:: python

        summarize(ev, refs, frames, [10, 25, 50, 100])["marks"]["50"]["weak_recall"]
    """
    family = frames["family"].to_numpy()
    n_families = int(family.max()) + 1
    table = cutoff_table(ev, refs, family, n_families) if table is None else table
    return {**MT.ranked_point(counted(ev, family), refs, n_families), "candidates_per_frame": len(ev) / len(frames),
            "marks": {f"{m:g}": budget_cutoff(table, float(m)) for m in marks}}


def recall_curve(table: pd.DataFrame, max_points: int = 400, max_fp: float = 400.0) -> pd.DataFrame:
    """Thinned cutoff table for figures (even steps in FP per frame).

    .. code-block:: python

        recall_curve(table)[["fp_per_frame", "weak_recall"]]
    """
    t = table[table["fp_per_frame"] <= max_fp]
    x = t["fp_per_frame"].to_numpy()
    # Finer steps at low rates, where the curves are steep.
    grid = np.searchsorted(x, float(x.max()) * np.linspace(0, 1, max_points) ** 2)
    return t.iloc[np.unique(np.clip(grid, 0, len(t) - 1))].reset_index(drop=True)


def cutoff_at_rate(table: pd.DataFrame, rate: float) -> Mapping[str, float]:
    """Last cutoff whose FP rate does not exceed ``rate`` (descriptive common-rate comparison only).

    .. code-block:: python

        cutoff_at_rate(test_table, 48.3)["weak_recall"]
    """
    return table[table["fp_per_frame"] <= rate].iloc[-1].to_dict()
