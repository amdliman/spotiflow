"""Scoring of one system on one split: matching, exact ranked points, frozen cutoffs, stages, pairs and error classes.

A system is a detector (``B0``, ``A1``, ``A2+B1``), its eight-view average (``B0.tta``) or a candidate head on its
proposals (``B0.R3``). A head changes only the score of the detector's own candidates, and matching runs again.
Historical Round 4 detectors ``M0`` and ``M7`` are scored on validation with the same code.

``score_events`` gives what decisions need; ``score_details`` adds the rest from the same events in the CPU job.

.. code-block:: python

    tables = split_context(s, "validation")
    score_events(s, "B0.R3", 0, tables, pool)["scopes"]["all"]["budget"]["50"]["weak"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.diagnosis import two_raw_maxima
from bragg_spotiflow.round3.frames import load_labels
from bragg_spotiflow.round3.scoring import frame_bounds, matched_references, pair_outcomes
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.data import split_tables
from bragg_spotiflow.round4.steps import curve_points
from bragg_spotiflow.round5.curves import FP_GROUPS, SITE_GROUPS, Curves
from bragg_spotiflow.round5.measure import Kernels, classes, reference_measures
from bragg_spotiflow.round5.settings import Settings, fit_name

HISTORICAL = ("M0", "M7")
FLAGS = ("bright", "brightest", "bright_C", "visible", "valid_I", "valid_C")
MEASURES = ("I", "C", "valid_I", "valid_C")


def parse(system: str) -> tuple[str, str]:
    """Detector and mode (``""``, ``tta`` or a head) of a system.

    .. code-block:: python

        parse("A2.R3"), parse("B0")        # ('A2', 'R3'), ('B0', '')
    """
    detector, _, mode = system.partition(".")
    return detector, mode


def proposals_path(s: Settings, system: str, seed: int, split: str) -> Path:
    """Proposal table that a system ranks: its detector's own, or that of the eight-view average."""
    detector, mode = parse(system)
    if detector in HISTORICAL:
        return s.layout.round4 / "maxima" / f"{fit_name(detector, seed)}_{split}.parquet"
    name = f"{detector}.tta" if mode == "tta" else detector
    return s.layout.proposals / f"{fit_name(name, seed)}_{split}.parquet"


def scores_path(s: Settings, system: str, seed: int, split: str) -> Path:
    """Revised scores of a head, one per row of its detector's proposals."""
    return s.layout.scores / f"{fit_name(system, seed)}_{split}.npy"


def result_folder(s: Settings, system: str, seed: int, split: str) -> Path:
    """Folder of the scoring results of a system on a split."""
    return s.layout.evaluation / split / fit_name(system, seed)


@dataclass
class SplitTables:
    """References with their classes, close pairs and frames of a split (or of some of its frames).

    .. code-block:: python

        t = split_context(s, "validation")
        t.refs["visible"].mean(), t.ctx.n_families
    """

    ctx: SC.Context
    alphas: np.ndarray
    positions: np.ndarray | None


def split_context(s: Settings, split: str, positions: np.ndarray | None = None, pool: Executor | None = None
                  ) -> SplitTables:
    """Load a split with the measured I and C classes and strength groups of every reference.

    The measures of a whole split are computed once and kept in ``measure/references_<split>.parquet``.

    .. code-block:: python

        split_context(s, "train", panel_triplets(s, assets), pool)
    """
    labels = load_labels(s, split, split_tables(s, split))
    ctx = SC.build_context(s, split, positions, labels)
    path = s.layout.measure / f"references_{split}.parquet"
    if positions is not None:
        measured = reference_measures(s, split, pool, positions)
    elif path.is_file():
        measured = pd.read_parquet(path)
    else:
        measured = reference_measures(s, split, pool)
        atomic_parquet(measured, path)
    if len(measured) != len(ctx.refs):
        raise RuntimeError(f"{split}: measured references and labels differ in number")
    percentile = ctx.refs["percentile"].to_numpy()
    for name in ("I", "C", *FLAGS):
        ctx.refs[f"measured_{name}" if name in ("I", "C") else name] = measured[name].to_numpy()
    ctx.refs["bright_ref"] = ctx.refs["bright"]
    ctx.refs["strong_quarter"], ctx.refs["strong_decile"] = percentile <= 0.25, percentile <= 0.10
    ctx.refs["visible_weak"] = ctx.refs["visible"] & ctx.refs["weak"]
    return SplitTables(ctx, ctx.frames["alpha_mrad"].to_numpy(np.float64), positions)


def load_table(s: Settings, system: str, seed: int, split: str) -> pd.DataFrame:
    """Every candidate of a system with its own score; positions and suppression are the detector's.

    Raises
    ------
    RuntimeError
        If a head's scores do not cover exactly the detector's candidates.

    .. code-block:: python

        load_table(s, "B0.R1", 0, "validation")[["frame", "site", "score"]]
    """
    detector, mode = parse(system)
    table = pd.read_parquet(proposals_path(s, system, seed, split))
    if detector in HISTORICAL:
        return _annotate_historical(s, table.drop(columns="u_hat", errors="ignore"), split)
    if mode in ("", "tta"):
        return table
    score = np.load(scores_path(s, system, seed, split))
    if len(score) != len(table):
        raise RuntimeError(f"{system}-s{seed}: {len(score)} scores for {len(table)} candidates")
    return table.assign(raw_logit=table["score"], score=score.astype(np.float32))


def _annotate_historical(s: Settings, table: pd.DataFrame, split: str) -> pd.DataFrame:
    from bragg_spotiflow.inputs import open_inputs
    from bragg_spotiflow.round5.predict import annotate

    frames = split_tables(s, split)
    inputs, kernels = open_inputs(s.layout, split, frames), Kernels.load(s.layout.measure / "kernels.npz")
    parts = []
    for f, (a, b) in enumerate(frame_bounds(table["frame"].to_numpy(), len(frames))):
        own = {k: v.to_numpy() for k, v in table.iloc[a:b].items()}
        parts.append(pd.DataFrame(annotate(own, inputs[f], int(frames["alpha_mrad"].iloc[f]), kernels,
                                           s.r5["lattice"])))
    return pd.concat(parts, ignore_index=True)


def candidate_rows(table: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    """Row of the candidate table behind every event (``site`` counts a frame's candidates in table order).

    .. code-block:: python

        table["I"].to_numpy()[candidate_rows(table, ev)]
    """
    row = np.searchsorted(table["frame"].to_numpy(), ev["frame"].to_numpy()) + ev["site"].to_numpy()
    if not np.array_equal(table["site"].to_numpy()[row], ev["site"].to_numpy()):
        raise RuntimeError("events and candidates are misaligned")
    return row


def event_table(s: Settings, t: SplitTables, table: pd.DataFrame, radius: float | None = None,
                pool: Executor | None = None, kernels: Kernels | None = None) -> pd.DataFrame:
    """Matched, ranked events with the measured classes of every detection at its anchor.

    .. code-block:: python

        event_table(s, t, load_table(s, "B0", 0, "validation"))["bright"].mean()
    """
    ev = SC.match_events(s, t.ctx, table, radius, pool)
    row = candidate_rows(table, ev)
    kernels = kernels or Kernels.load(s.layout.measure / "kernels.npz")
    value = {k: table[k].to_numpy()[row] for k in MEASURES}
    flags = classes(kernels, t.alphas[ev["frame"].to_numpy()], value)
    return ev.assign(**{k: flags[k] for k in FLAGS}, I=value["I"], C=value["C"],
                     lattice_px=table["lattice_px"].to_numpy()[row],
                     anchor_row=table["anchor_row"].to_numpy()[row], anchor_col=table["anchor_col"].to_numpy()[row])


def curves_of(s: Settings, t: SplitTables, ev: pd.DataFrame, angle: int | np.ndarray | None = None) -> Curves:
    """Curves of the events of a split, pooled, of one angle or of a mask of frames.

    .. code-block:: python

        curves_of(s, t, ev).at_budget(np.ones((1, t.ctx.n_families)), 50)["weak"]
    """
    return Curves.build(ev, t.ctx.refs, t.ctx.pairs, t.ctx.frames, t.ctx.n_families, s.r5["evaluation"], angle)


def scope_points(curves: Curves, marks: Sequence[float]) -> tuple[dict[str, Any], pd.DataFrame]:
    """AP and the value of every group at every FP mark, and a table of the bracketing blocks.

    .. code-block:: python

        scope_points(curves, [10, 25, 50])[0]["budget"]["50"]["weak"]
    """
    one = np.ones((1, len(curves.frames)), np.int64)
    out: dict[str, Any] = {"frames": int(curves.frames.sum()), "ap": float(curves.ap(one)[0]),
                           "totals": {k: int(v.sum()) for k, v in curves.totals.items()}, "budget": {}}
    rows = []
    for mark in marks:
        point = curves.at_budget(one, float(mark))
        ks = {side: point[f"k_{side}"] for side in ("low", "high")}
        ends = {side: curves._values(one, k, curves.names()) for side, k in ks.items()}
        limits = {side: float(curves.scores[k[0] - 1]) if k[0] else np.inf for side, k in ks.items()}
        out["budget"][f"{mark:g}"] = {k: float(point[k][0]) for k in curves.names() if k != "fp"} | {
            "supported": bool(point["supported"][0])}
        rows += [{"fp_per_frame": mark, "group": name, "value": float(point[name][0]) if name != "fp" else float(mark),
                  "supported": bool(point["supported"][0]), "total": int(curves.totals[name].sum()),
                  **{f"value_{side}": float(ends[side][name][0]) for side in ends},
                  "fp_low": float(point["x_low"][0]), "fp_high": float(point["x_high"][0]),
                  "threshold_low": limits["low"], "threshold_high": limits["high"]} for name in curves.names()]
    return out, pd.DataFrame(rows)


def score_events(s: Settings, system: str, seed: int, t: SplitTables, pool: Executor | None = None
                 ) -> dict[str, Any]:
    """Match a system on a split and write its events, ranked points and frozen validation cutoffs.

    Files: ``events.parquet``, ``points.json``, ``points.csv`` and ``families.csv`` in :func:`result_folder`.

    .. code-block:: python

        score_events(s, "B0", 0, split_context(s, "validation"))["cutoffs"]["50"]["threshold"]
    """
    e, split = s.r5["evaluation"], t.ctx.split
    folder = result_folder(s, system, seed, split)
    folder.mkdir(parents=True, exist_ok=True)
    table = load_table(s, system, seed, split)
    ev = event_table(s, t, table, pool=pool)
    scopes, brackets, families = {}, [], []
    for angle in (None, *s.r5["angles"]):
        curves = curves_of(s, t, ev, angle)
        name = "all" if angle is None else str(angle)
        scopes[name], rows = scope_points(curves, e["fp_marks"])
        brackets.append(rows.assign(scope=name))
        families.append(curves.family_counts(float(e["budget"])).assign(scope=name))
        if angle is None:
            cutoffs = curves.thresholds(e["transfer_marks"])
    record = {"system": system, "seed": int(seed), "split": split, "scopes": scopes, "cutoffs": cutoffs,
              "candidates": len(table), "events": len(ev), "frames": len(t.ctx.frames), "sites": len(t.ctx.refs),
              "status_counts": {k: int((ev["status"] == v).sum()) for k, v in (("tp", SC.TP), ("fp", SC.FP),
                                                                              ("ignored", SC.IGNORED))}}
    atomic_parquet(ev, folder / "events.parquet")
    pd.concat(brackets, ignore_index=True).to_csv(folder / "points.csv", index=False)
    pd.concat(families, ignore_index=True).to_csv(folder / "families.csv", index=False)
    write_json(folder / "points.json", record)
    return record


def points(s: Settings, system: str, seed: int, split: str) -> dict[str, Any]:
    """The saved record of :func:`score_events`."""
    return read_json(result_folder(s, system, seed, split) / "points.json")


# ---------------------------------------------------------------------------------------------------------------------
# Details
# ---------------------------------------------------------------------------------------------------------------------


def nearest_site(frame: np.ndarray, points_rc: np.ndarray, sites: pd.DataFrame, n_frames: int) -> np.ndarray:
    """Distance of every point (sorted by frame) to the nearest site of its frame, ``inf`` without one.

    .. code-block:: python

        nearest_site(fp.frame.to_numpy(), fp[["row", "col"]].to_numpy(), refs, n_frames) > 3.035
    """
    out = np.full(len(frame), np.inf)
    rc = sites[["row", "col"]].to_numpy(np.float64)
    for (a, b), (c, d) in zip(frame_bounds(frame, n_frames), frame_bounds(sites["frame"].to_numpy(), n_frames),
                              strict=True):
        if b > a and d > c:
            out[a:b] = cKDTree(rc[c:d]).query(points_rc[a:b])[0]
    return out


def _level(value: np.ndarray, names: Sequence[str], conditions: Sequence[np.ndarray]) -> np.ndarray:
    return np.select(conditions, names[:-1], names[-1]) if len(value) else np.empty(0, object)


def error_classes(s: Settings, t: SplitTables, ev: pd.DataFrame) -> pd.DataFrame:
    """Classes of every event along the axes of the bright-error audit (one column per axis).

    .. code-block:: python

        error_classes(s, t, ev[ev.logit >= cutoff])["brightness"].value_counts()
    """
    n, margin = len(t.ctx.frames), float(np.sqrt(-2 * np.log(s.r5["penalty"]["target_max"])))
    frame, match = ev["frame"].to_numpy(), float(s.r5["evaluation"]["match_radius_px"])
    refined = ev[["row", "col"]].to_numpy(np.float64)
    anchor = ev[["anchor_row", "anchor_col"]].to_numpy(np.float64)
    near = nearest_site(frame, refined, t.ctx.refs, n)
    near_anchor = nearest_site(frame, anchor, t.ctx.refs, n)
    unresolved = nearest_site(frame, refined, t.ctx.labels.unresolved, n)
    moved = np.hypot(*(refined - anchor).T)
    bright, top = ev["bright"].to_numpy(bool), ev["brightest"].to_numpy(bool)
    out = {"brightness": _level(near, ("no valid I", "I >= p99", "p90 <= I < p99", "I < p90"),
                                (~ev["valid_I"].to_numpy(bool), top, bright)),
           "contrast": _level(near, ("no valid C", "C >= p90", "C < p90"),
                              (~ev["valid_C"].to_numpy(bool), ev["bright_C"].to_numpy(bool))),
           "visible": _level(near, ("no valid C", "above background p99", "below background p99"),
                             (~ev["valid_C"].to_numpy(bool), ev["visible"].to_numpy(bool))),
           "duplicate": _level(near, ("beside a claimed site", "within 1 px of a higher detection", "none"),
                               (ev["duplicate"].to_numpy(bool), ev["near_duplicate"].to_numpy(bool))),
           "accepted_distance": _level(near, ("<= 2 px", "2 to 3.035 px", "> 3.035 px"), (near <= match,
                                                                                         near <= margin)),
           "unresolved_distance": _level(near, ("<= 2 px", "> 2 px"), (unresolved <= 2.0,)),
           "flow": _level(near, ("moved away from a site", "moved to a site", "no change of reach"),
                          ((near_anchor <= match) & (near > match), (near <= match) & (near_anchor > match))),
           "displacement": _level(near, ("0 px", "< 0.5 px", "0.5 to 1 px", "> 1 px"),
                                  (moved == 0, moved < 0.5, moved <= 1.0))}
    residual = ev["lattice_px"].to_numpy(np.float64)
    for radius in (s.r5["lattice"]["on_grid_px"], *s.r5["lattice"]["on_grid_sensitivity_px"]):
        out[f"lattice_{radius:g}px"] = _level(near, ("no fit", "on lattice", "off lattice"),
                                              (np.isnan(residual), residual <= radius))
    return pd.DataFrame(out, index=ev.index)


def error_table(s: Settings, t: SplitTables, ev: pd.DataFrame, cutoffs: Mapping[str, float]) -> pd.DataFrame:
    """Detections per class, angle and FP mark: TP, counted FP and measured-bright FP.

    .. code-block:: python

        error_table(s, t, ev, {"50": -0.2}).query("axis == 'lattice_1.5px'")
    """
    loosest = min(cutoffs.values())
    ev = ev[(ev["logit"].to_numpy() >= loosest) & (ev["status"].to_numpy() != SC.IGNORED)]
    kinds = error_classes(s, t, ev)
    status, logit = ev["status"].to_numpy(), ev["logit"].to_numpy(np.float64)
    base = pd.DataFrame({"alpha": t.alphas[ev["frame"].to_numpy()].astype(int), "tp": status == SC.TP,
                         "fp": status == SC.FP, "bright_fp": (status == SC.FP) & ev["bright"].to_numpy(bool)})
    parts = []
    for mark, cutoff in cutoffs.items():
        keep = logit >= cutoff
        for axis in kinds:
            part = base[keep].assign(level=kinds[axis].to_numpy()[keep])
            parts.append(part.groupby(["alpha", "level"], as_index=False).sum().assign(axis=axis, fp_mark=mark))
    return pd.concat(parts, ignore_index=True)


def fine_pairs(s: Settings, t: SplitTables, table: pd.DataFrame, ev: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Every loss stage of close pairs in 0.25 px bins, by angle and number of weak members.

    ``two_raw`` pairs have two distinct raw maxima of their own, ``both_any`` two accurate matches in the whole ranked
    list, ``both_cutoff`` two accurate matches above the cutoff.

    .. code-block:: python

        fine_pairs(s, t, table, ev, cutoff).groupby("bin_from_px")[["pairs", "two_raw", "both_cutoff"]].sum()
    """
    pairs, refs, match = t.ctx.pairs, t.ctx.refs, float(s.r5["evaluation"]["match_radius_px"])
    width = float(s.r5["evaluation"]["fine_pair_bin_px"])
    a, b = pairs["a"].to_numpy(), pairs["b"].to_numpy()
    outcome = {name: pair_outcomes(pairs, matched_references(ev, len(refs), limit), match)
               for name, limit in (("any", -np.inf), ("cutoff", cutoff))}
    weak = refs["weak"].to_numpy(bool)
    top = float(s.r5["evaluation"]["pair_max_px"]) - width
    out = pd.DataFrame({
        "alpha": refs["alpha_mrad"].to_numpy()[a], "weak_members": weak[a].astype(int) + weak[b],
        "bin_from_px": np.minimum(np.floor(pairs["separation_px"].to_numpy() / width) * width, top), "pairs": 1,
        "two_raw": two_raw_maxima(pairs, table, refs, len(t.ctx.frames), match),
        "matched_any": outcome["any"]["both_matched"].to_numpy(), "both_any": outcome["any"]["both"].to_numpy(),
        "matched_cutoff": outcome["cutoff"]["both_matched"].to_numpy(),
        "both_cutoff": outcome["cutoff"]["both"].to_numpy()})
    return out.groupby(["alpha", "bin_from_px", "weak_members"], as_index=False).sum()


def brightness_table(t: SplitTables, ev: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Precision and recall by measured class (I and C of the anchor or of the site's nearest pixel) at a cutoff.

    .. code-block:: python

        brightness_table(t, ev, cutoff).query("measured_class == 'bright'")
    """
    refs = t.ctx.refs
    found = np.isfinite(matched_references(ev, len(refs), cutoff))
    above = ev[ev["logit"].to_numpy(np.float64) >= cutoff]
    status, alpha = above["status"].to_numpy(), t.alphas[above["frame"].to_numpy()]
    rows = []
    masks = {"all": lambda d: np.ones(len(d), bool), "bright": lambda d: d["bright"].to_numpy(bool),
             "not bright": lambda d: d["valid_I"].to_numpy(bool) & ~d["bright"].to_numpy(bool),
             "top 1 %": lambda d: d["brightest"].to_numpy(bool), "bright by C": lambda d: d["bright_C"].to_numpy(bool),
             "visible": lambda d: d["visible"].to_numpy(bool),
             "not visible": lambda d: d["valid_C"].to_numpy(bool) & ~d["visible"].to_numpy(bool),
             "no valid I": lambda d: ~d["valid_I"].to_numpy(bool), "no valid C": lambda d: ~d["valid_C"].to_numpy(bool)}
    for angle in sorted(np.unique(t.alphas)):
        for name, mask in masks.items():
            site, seen = mask(refs) & (refs["alpha_mrad"].to_numpy() == angle), mask(above) & (alpha == angle)
            tp, fp = int((seen & (status == SC.TP)).sum()), int((seen & (status == SC.FP)).sum())
            rows.append({"alpha": int(angle), "measured_class": name, "references": int(site.sum()),
                         "references_found": int((site & found).sum()), "detections_tp": tp, "detections_fp": fp,
                         "weak_references": int((site & refs["weak"].to_numpy(bool)).sum()),
                         "weak_found": int((site & found & refs["weak"].to_numpy(bool)).sum())})
    return pd.DataFrame(rows)


def fitted_frames(s: Settings, seed: int, split: str, n_frames: int) -> np.ndarray:
    """Frames on which the baseline detector of this seed has a lattice fit; the same frames for every system.

    .. code-block:: python

        curves_of(s, t, ev, fitted_frames(s, 0, "validation", len(t.ctx.frames)))       # R2 against R1 where it can act
    """
    base = pd.read_parquet(proposals_path(s, "B0", seed, split), columns=["frame", "lattice_px"])
    frame = base["frame"].to_numpy()[np.isfinite(base["lattice_px"].to_numpy(np.float64))]
    return np.bincount(frame, minlength=n_frames) > 0


def subset_table(s: Settings, t: SplitTables, ev: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Ranked values at the main budget on the frames with and without a lattice fit of the baseline.

    .. code-block:: python

        subset_table(s, t, ev, 0).set_index("subset")["weak_at_50"]
    """
    main = f"{s.r5['evaluation']['budget']:g}"
    fitted = fitted_frames(s, seed, t.ctx.split, len(t.ctx.frames))
    rows = []
    for name, use in (("lattice fit", fitted), ("no lattice fit", ~fitted)):
        p = scope_points(curves_of(s, t, ev, use), [float(main)])[0]
        rows.append({"subset": name, "frames": p["frames"], "sites": p["totals"]["all"],
                     "weak_sites": p["totals"]["weak"], "ap": p["ap"],
                     **{f"{k}_at_{main}": p["budget"][main][k] for k in ("weak", "all", "supported")}})
    return pd.DataFrame(rows)


def position_table(s: Settings, t: SplitTables, ev: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Sites, nearby candidates and errors by distance from the beam and from the edge of the grid.

    An offline check only: whether measured brightness follows position, and whether candidates thin out at the edge.
    No position enters a model. ``*_near`` counts sites with a surviving candidate in reach, whatever its score.

    .. code-block:: python

        position_table(s, t, ev, cutoff).query("axis == 'edge'")[["from_px", "weak_sites", "weak_near"]]
    """
    refs, n, reach = t.ctx.refs, len(t.ctx.frames), float(s.r5["evaluation"]["match_radius_px"])
    origin, last = float(s.r5["tta"]["origin"]), int(s.v2["data"]["shape"][0]) - 1
    weak, frame = refs["weak"].to_numpy(bool), refs["frame"].to_numpy()
    near = nearest_site(frame, refs[["row", "col"]].to_numpy(np.float64), ev, n) <= reach
    found = np.isfinite(matched_references(ev, len(refs), cutoff))
    above = ev["logit"].to_numpy(np.float64) >= cutoff
    fp = above & (ev["status"].to_numpy() == SC.FP)
    site = pd.DataFrame({"sites": 1, "weak_sites": weak, "bright_sites": refs["bright"].to_numpy(bool),
                         "sites_near": near, "weak_near": near & weak, "sites_found": found,
                         "weak_found": found & weak})
    seen = pd.DataFrame({"candidates": 1, "tp": above & (ev["status"].to_numpy() == SC.TP), "fp": fp,
                         "bright_fp": fp & ev["bright"].to_numpy(bool)})
    parts = []
    for axis, edges in (("beam", np.arange(0.0, 192.0, 16.0)), ("edge", np.array([0.0, 8.0, 16.0, 32.0, 64.0]))):
        tables = []
        for counts, own, frames_of, value in ((site, refs, frame, refs["measured_I"]),
                                              (seen, ev, ev["frame"].to_numpy(), ev["I"].where(fp))):
            row, col = (own[k].to_numpy(np.float64) for k in ("row", "col"))
            distance = np.hypot(row - origin, col - origin) if axis == "beam" else np.minimum.reduce(
                [row, col, last - row, last - col])
            bins = edges[np.clip(np.searchsorted(edges, distance, side="right") - 1, 0, None)]
            keys = [pd.Series(t.alphas[frames_of].astype(int), name="alpha"), pd.Series(bins, name="from_px")]
            groups = counts.groupby(keys).sum()
            median = pd.Series(value.to_numpy(np.float64)).groupby(keys).median()
            tables.append(groups.assign(**{"site_median_I" if counts is site else "fp_median_I": median}))
        both = tables[0].join(tables[1], how="outer")
        whole = [c for c in both if not c.endswith("median_I")]
        both[whole] = both[whole].fillna(0).astype(np.int64)
        parts.append(both.reset_index().assign(axis=axis))
    return pd.concat(parts, ignore_index=True)


def rescoring_changes(s: Settings, system: str, seed: int, split: str, ev: pd.DataFrame) -> pd.DataFrame:
    """How the outcome of the same candidates changes when a head replaces the original score.

    .. code-block:: python

        rescoring_changes(s, "B0.R3", 0, "validation", ev)
    """
    keys = ["frame", "site"]
    before = pd.read_parquet(result_folder(s, parse(system)[0], seed, split) / "events.parquet",
                             columns=[*keys, "status", "ref"])
    both = before.merge(ev[[*keys, "status", "ref"]], on=keys, suffixes=("_before", "_after"), validate="1:1")
    if len(both) != len(ev) or len(before) != len(ev):
        raise RuntimeError(f"{system}: the candidates differ from the detector's")
    names = np.array(["fp", "tp", "ignored"], object)
    out = pd.DataFrame({"before": names[both["status_before"]], "after": names[both["status_after"]], "candidates": 1,
                        "other_reference": (both["ref_before"] != both["ref_after"])
                        & (both["status_before"] == SC.TP) & (both["status_after"] == SC.TP)})
    return out.groupby(["before", "after"], as_index=False).sum()


def display_curve(curves: Curves, marks: Sequence[float]) -> pd.DataFrame:
    """Thinned curve for figures with weak recall, recall, precision, primary-pair recovery and bright FP per frame.

    .. code-block:: python

        display_curve(curves, [10, 25, 50, 100, 200])[["x", "y_weak", "pair_primary"]]
    """
    table = curve_points(curves, list(marks))
    one = np.ones((1, len(curves.frames)), np.int64)
    k = np.searchsorted(-curves.scores, -table["threshold"].to_numpy(), side="right")
    for name in ("pair_primary", "strong_quarter", "visible", *FP_GROUPS):
        # Unweighted counts at every kept block: one sorted list of ranks is enough.
        ranks = np.sort(np.concatenate(curves.groups[name]))
        ends = np.r_[0, curves.ends][k]
        total = float((one @ curves.totals[name])[0])
        table[name] = np.searchsorted(ranks, ends) / total if total else np.nan
    return table


def score_details(s: Settings, system: str, seed: int, t: SplitTables, cutoffs: Mapping[str, float],
                  recall_target: float | None, recall_cutoff: float | None = None,
                  pool: Executor | None = None) -> dict[str, Any]:
    """Everything else about a scored system: IR-AP, 1 px sensitivity, frozen cutoffs, stages, strata, pairs, classes.

    ``cutoffs`` are the system's own validation cutoffs; nothing is selected here.

    .. code-block:: python

        score_details(s, "B0", 0, t, {"50": -0.2}, 0.35)["frozen"]["50"]["summary"]["precision"]
    """
    e, split = s.r5["evaluation"], t.ctx.split
    folder = result_folder(s, system, seed, split)
    table, ev = load_table(s, system, seed, split), pd.read_parquet(folder / "events.parquet")
    main = f"{e['budget']:g}"
    record: dict[str, Any] = {"system": system, "seed": int(seed), "split": split,
                              "ranked": SC.ranked_metrics(s, t.ctx, ev)}
    strict = curves_of(s, t, event_table(s, t, table, float(e["sensitivity_match_px"]), pool))
    record["match_1px"] = scope_points(strict, [float(e["budget"])])[0]
    curves = curves_of(s, t, ev)
    one = np.ones((1, t.ctx.n_families), np.int64)
    if recall_target is not None:
        matched = {}
        for angle in (None, *s.r5["angles"]):
            c = curves if angle is None else curves_of(s, t, ev, angle)
            matched["all" if angle is None else str(angle)] = {
                k: float(v[0]) for k, v in c.at_recall(one, recall_target).items() if not k.startswith("k_")}
        record["matched_recall"] = {"target": recall_target, "scopes": matched,
                                    "cutoff": curves.recall_cutoff(recall_target)}
        if recall_cutoff is not None:
            record["matched_recall"]["transferred"] = {"cutoff": recall_cutoff} | {
                k: float(v[0]) for k, v in curves.at_threshold(one, recall_cutoff).items()}
    frozen: dict[str, Any] = {}
    for mark, cutoff in cutoffs.items():
        op = SC.operating_metrics(s, t.ctx, ev, table, float(cutoff), None, pool)
        frozen[mark] = {"cutoff": float(cutoff), "summary": op["summary"], "angles": op["angles"],
                        "groups": {k: float(v[0]) for k, v in curves.at_threshold(one, float(cutoff)).items()}}
        if mark == main:
            atomic_parquet(op["frames"], folder / "frames.parquet")
            np.save(folder / "match_distance.npy", op["distance"])
            for part in ("strata", "stages", "pairs"):
                op[part].to_csv(folder / f"{part}.csv", index=False)
    record["frozen"] = frozen
    low, high = map(float, e["fp_band"])
    rate = frozen[main]["summary"]["fp_per_frame"]
    record["transfer"] = {"fp_per_frame": rate, "band": [low, high], "inside": bool(low <= rate <= high)}
    fine_pairs(s, t, table, ev, float(cutoffs[main])).to_csv(folder / "pairs_fine.csv", index=False)
    brightness_table(t, ev, float(cutoffs[main])).to_csv(folder / "brightness.csv", index=False)
    error_table(s, t, ev, cutoffs).to_csv(folder / "errors.csv", index=False)
    subset_table(s, t, ev, seed).to_csv(folder / "subsets.csv", index=False)
    position_table(s, t, ev, float(cutoffs[main])).to_csv(folder / "positions.csv", index=False)
    pd.concat([display_curve(c, e["fp_marks"]).assign(scope=name) for name, c in (
        ("all", curves), *((str(a), curves_of(s, t, ev, a)) for a in s.r5["angles"]))],
        ignore_index=True).to_csv(folder / "curve.csv", index=False)
    if parse(system)[1] not in ("", "tta"):
        rescoring_changes(s, system, seed, split, ev).to_csv(folder / "rescoring.csv", index=False)
    write_json(folder / "summary.json", record)
    return record


__all__ = ["FP_GROUPS", "SITE_GROUPS", "SplitTables", "score_details", "score_events", "split_context"]
