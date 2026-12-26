"""Scoring of one ranking on one split: matching, ranked metrics, the frozen operating point and error attribution.

Matching is Round 3's three-class rule (A8 sites within 2 px one-to-one in score order, then unresolved sites within
2 px ignored, the rest false positives), so the outcome of any score prefix is the prefix of the full outcome. Weak
sites are the weakest quarter of each frame by A8 strength rank.

.. code-block:: python

    ctx = build_context(s, "validation")
    ev = match_events(s, ctx, maxima, pool=pool)
    ranked = ranked_metrics(s, ctx, ev)                       # AP, IR-AP, FROC points
    op = operating_metrics(s, ctx, ev, maxima, cutoff, scale, pool)
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.round2.munshi import munshi_frame, munshi_from_sums
from bragg_spotiflow.round2.network import strength_from_u
from bragg_spotiflow.round2.scoring import metrics_for_multiplicity
from bragg_spotiflow.round3 import scoring as SC
from bragg_spotiflow.round3.diagnosis import STAGES, loss_stages
from bragg_spotiflow.round3.frames import Labels, load_labels, take_frames
from bragg_spotiflow.round4.data import split_tables
from bragg_spotiflow.round4.froc import FP, IGNORED, TP, Ranking
from bragg_spotiflow.round4.settings import Settings

NMS = 2.0


@dataclass
class Context:
    """References of a split (or of some frames of it) with their attributes and close pairs.

    .. code-block:: python

        ctx = build_context(s, "validation")
        ctx.refs.query("weak").shape, ctx.pairs.shape
    """

    split: str
    labels: Labels
    frames: pd.DataFrame
    refs: pd.DataFrame
    pairs: pd.DataFrame
    n_families: int

    def family_counts(self, frame_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Frames, weak sites and sites per family, of the frames in ``frame_mask`` (all by default).

        .. code-block:: python

            frames, weak, refs = ctx.family_counts(ctx.frames.alpha_mrad.to_numpy() == 4)
        """
        mask = np.ones(len(self.frames), bool) if frame_mask is None else np.asarray(frame_mask, bool)
        family = self.frames["family"].to_numpy()
        of_ref = self.refs["frame"].to_numpy()
        ref_family, weak = self.refs["family"].to_numpy(), self.refs["weak"].to_numpy(bool)
        keep = mask[of_ref]
        return (np.bincount(family[mask], minlength=self.n_families),
                np.bincount(ref_family[keep & weak], minlength=self.n_families),
                np.bincount(ref_family[keep], minlength=self.n_families))


def build_context(s: Settings, split: str, positions: Sequence[int] | None = None,
                  labels: Labels | None = None) -> Context:
    """Labels, reference attributes and close pairs of a split; ``positions`` keeps only those frames.

    .. code-block:: python

        panel = build_context(s, "validation", panel_positions(s, frames))
    """
    if labels is None:
        labels = load_labels(s, split, split_tables(s, split))
    families = int(labels.frames["family"].max()) + 1
    if positions is not None:
        labels = take_frames(labels, positions)
    we, e = s.v2["evaluation"], s.r4["evaluation"]
    refs = SC.reference_attributes(labels.references, labels.frames, we["weak_percentile"], we["strong_percentile"])
    pairs = SC.close_pairs(refs, len(labels.frames), e["pair_max_px"], e["pair_edges_px"])
    return Context(split, labels, labels.frames, refs, pairs, families)


def match_events(s: Settings, ctx: Context, maxima: pd.DataFrame, radius: float | None = None,
                 pool: Executor | None = None) -> pd.DataFrame:
    """Ranked three-class outcomes of the maxima that survive the 2 px anchor suppression.

    .. code-block:: python

        ev = match_events(s, ctx, maxima, radius=1.0)      # the 1 px sensitivity
    """
    e = s.r4["evaluation"]
    candidates = maxima[maxima[f"suppressor_{NMS:g}"].to_numpy() < 0]
    return SC.match_split(SC.ranked(candidates, "score"), ctx.refs, ctx.labels.unresolved, len(ctx.frames),
                          float(radius or e["match_radius_px"]), float(e["ignore_radius_px"]), pool,
                          float(e["near_duplicate_px"]))


def ranking(ctx: Context, ev: pd.DataFrame, angle: int | None = None) -> Ranking:
    """The pooled ranking of all frames, or of the frames of one angle with their own FP denominator.

    .. code-block:: python

        ranking(ctx, ev, angle=4).point(50.0)["y"]
    """
    frame = ev["frame"].to_numpy()
    status = ev["status"].to_numpy()
    ref = ev["ref"].to_numpy()
    weak = np.where(status == TP, ctx.refs["weak"].to_numpy(bool)[np.where(status == TP, ref, 0)], False)
    mask = None
    if angle is not None:
        mask = ctx.frames["alpha_mrad"].to_numpy() == angle
        keep = mask[frame]
        frame, status, weak = frame[keep], status[keep], weak[keep]
        score = ev["logit"].to_numpy(np.float64)[keep]
    else:
        score = ev["logit"].to_numpy(np.float64)
    family = ctx.frames["family"].to_numpy()[frame]
    return Ranking.from_events(score, status, weak, family, *ctx.family_counts(mask))


def ranked_metrics(s: Settings, ctx: Context, ev: pd.DataFrame) -> dict[str, Any]:
    """Count AP, IR-AP and FROC points (all angles and each angle) at every FP mark.

    .. code-block:: python

        ranked_metrics(s, ctx, ev)["froc"]["50"]["y"]
    """
    marks = s.r4["evaluation"]["fp_marks"]
    r = ranking(ctx, ev)
    family = ctx.frames["family"].to_numpy()
    out = {**MT.ranked_point(SC.counted(ev, family), ctx.refs, ctx.n_families),
           "froc": {f"{m:g}": r.point(m) for m in marks},
           "froc_all": {f"{m:g}": r.point(m, "all") for m in marks}, "cutoffs": r.thresholds(marks),
           "events": len(ev), "ignored": int((ev["status"] == IGNORED).sum()),
           "frames": len(ctx.frames), "refs": len(ctx.refs), "weak_refs": int(ctx.refs["weak"].sum()), "angles": {}}
    for angle in sorted(ctx.frames["alpha_mrad"].unique()):
        part = ranking(ctx, ev, int(angle))
        mask = ctx.frames["alpha_mrad"].to_numpy() == angle
        sub = ev[mask[ev["frame"].to_numpy()]]
        sub_refs = ctx.refs[ctx.refs["alpha_mrad"] == angle]
        renumber = np.cumsum(ctx.refs["alpha_mrad"].to_numpy() == angle) - 1
        sub = sub.assign(ref=np.where(sub["ref"] >= 0, renumber[sub["ref"].clip(lower=0)], -1))
        out["angles"][str(int(angle))] = {
            "ap": MT.ranked_point(SC.counted(sub, family), sub_refs.reset_index(drop=True), ctx.n_families)["ap"],
            "froc": {f"{m:g}": part.point(m) for m in marks}}
    return out


def thickness_band(thickness: np.ndarray, bands: Sequence[Sequence[int]]) -> np.ndarray:
    """Offline thickness band of every value (``other`` outside the listed bands).

    .. code-block:: python

        thickness_band(np.array([20, 140]), [[20, 100], [120, 300]])     # ['20-100 A', '120-300 A']
    """
    out = np.full(len(thickness), "other", object)
    for low, high in bands:
        out[(thickness >= low) & (thickness <= high)] = f"{low}-{high} A"
    return out


def _labels_of(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    names = [f"{a:g}-{b:g}" for a, b in itertools.pairwise(edges)] + [f">={edges[-1]:g}"]
    index = np.clip(np.searchsorted(np.asarray(edges, np.float64), values, side="right") - 1, 0, len(names) - 1)
    return np.asarray(names, dtype=object)[index]


def strata_table(s: Settings, ctx: Context, found: np.ndarray) -> pd.DataFrame:
    """Found sites and weak sites per angle and group: strength quarter, z, neighbor separation and thickness.

    .. code-block:: python

        strata_table(s, ctx, found).query("group == 'z'")
    """
    e, refs = s.r4["evaluation"], ctx.refs
    percentile = refs["percentile"].to_numpy()
    quarter = np.minimum(np.ceil(percentile * 4).astype(np.int64), 4) - 1
    groups = {"all": np.full(len(refs), "all", object),
              "strength_quarter": np.asarray(["1 strongest", "2", "3", "4 weakest"], object)[np.clip(quarter, 0, 3)],
              "z": _labels_of(refs["z"].to_numpy(), e["z_edges"]),
              "separation_px": _labels_of(refs["separation_px"].to_numpy(), e["separation_edges_px"]),
              "thickness": thickness_band(refs["thickness_A"].to_numpy(), e["thickness_bands_A"])}
    weak = refs["weak"].to_numpy(bool)
    base = pd.DataFrame({"alpha": refs["alpha_mrad"].to_numpy(), "n": 1, "found": found, "weak_n": weak,
                         "weak_found": found & weak})
    parts = [base.assign(group=name, level=level).groupby(["group", "level", "alpha"], as_index=False).sum()
             for name, level in groups.items()]
    return pd.concat(parts, ignore_index=True)


def pair_table(ctx: Context, found_distance: np.ndarray, match: float) -> pd.DataFrame:
    """Close pairs per angle and separation bin: pairs, both members found and both within their own tolerance.

    .. code-block:: python

        pair_table(ctx, distance, 2.0)
    """
    outcome = SC.pair_outcomes(ctx.pairs, found_distance, match)
    table = ctx.pairs.assign(alpha=ctx.refs["alpha_mrad"].to_numpy()[ctx.pairs["a"].to_numpy()],
                             both_matched=outcome["both_matched"].to_numpy(), both=outcome["both"].to_numpy())
    return table.groupby(["alpha", "bin"], as_index=False).agg(pairs=("both", "size"),
                                                              both_matched=("both_matched", "sum"),
                                                              both=("both", "sum"))


def stage_table(ctx: Context, stage: np.ndarray) -> pd.DataFrame:
    """Loss stages of all and weak sites per angle; the stages of a row sum to its sites (asserted).

    .. code-block:: python

        stage_table(ctx, stage).query("subset == 'weak'")
    """
    rows = []
    alpha, weak = ctx.refs["alpha_mrad"].to_numpy(), ctx.refs["weak"].to_numpy(bool)
    for angle in sorted(ctx.frames["alpha_mrad"].unique()):
        for subset, mask in (("all", alpha == angle), ("weak", (alpha == angle) & weak)):
            counts = np.bincount(stage[mask], minlength=len(STAGES))
            if counts.sum() != mask.sum():
                raise AssertionError("loss stages do not conserve the references")
            missed = int(counts[1:].sum())
            rows.append({"alpha": int(angle), "subset": subset, "references": int(mask.sum()), "missed": missed,
                         **dict(zip(STAGES, counts.tolist(), strict=True))})
    return pd.DataFrame(rows)


def munshi_sums(s: Settings, ctx: Context, ev: pd.DataFrame, maxima: pd.DataFrame, cutoff: float,
                scale: float) -> pd.DataFrame:
    """Per-frame terms of the adapted Munshi metric with native detached strengths (ignored detections excluded).

    .. code-block:: python

        munshi_sums(s, ctx, ev, maxima, cutoff, scale)[["P", "G", "accuracy"]]
    """
    radius, power = float(s.r4["evaluation"]["munshi_radius_px"]), float(s.r3["strength"]["power"])
    kept = ev[(ev["logit"] >= cutoff) & (ev["status"] != IGNORED)]
    index = pd.MultiIndex.from_arrays([maxima["frame"], maxima["site"]])
    u = maxima["u_hat"].to_numpy(np.float64)[index.get_indexer(pd.MultiIndex.from_arrays([kept["frame"],
                                                                                         kept["site"]]))]
    strength = strength_from_u(u, scale, power)
    pred = kept[["row", "col"]].to_numpy(np.float64)
    refs, truth = ctx.refs[["row", "col"]].to_numpy(np.float64), ctx.refs["I_G"].to_numpy(np.float64)
    bounds_p = SC.frame_bounds(kept["frame"].to_numpy(), len(ctx.frames))
    bounds_r = SC.frame_bounds(ctx.refs["frame"].to_numpy(), len(ctx.frames))
    rows = []
    for f, ((a, b), (c, d)) in enumerate(zip(bounds_p, bounds_r, strict=True)):
        rows.append({"frame": f} | munshi_frame(pred[a:b], strength[a:b], refs[c:d], truth[c:d], radius))
    return pd.DataFrame(rows)


def operating_metrics(s: Settings, ctx: Context, ev: pd.DataFrame, maxima: pd.DataFrame, cutoff: float,
                      scale: float | None, pool: Executor | None = None) -> dict[str, Any]:
    """Everything at one frozen cutoff: pooled summary, per angle, per frame, strata, pairs and loss stages.

    ``scale`` (train strength scale) enables the Munshi metric; ``None`` skips it.

    .. code-block:: python

        operating_metrics(s, ctx, ev, maxima, -0.2, 19.56)["summary"]["weak_recall"]
    """
    frames_table = SC.frame_table(ev, ctx.refs, ctx.labels.unresolved, ctx.frames, cutoff, ctx.pairs,
                                  float(s.r4["evaluation"]["match_radius_px"]))
    distance = SC.matched_references(ev, len(ctx.refs), cutoff)
    found = np.isfinite(distance)
    frames_table["found_weak_fraction"] = np.divide(
        frames_table["weak_tp"], frames_table["weak_n"], out=np.full(len(frames_table), np.nan),
        where=frames_table["weak_n"].to_numpy() > 0)
    stage = loss_stages(maxima, ev, ctx.refs, len(ctx.frames), NMS, cutoff, "score",
                        float(s.r4["evaluation"]["match_radius_px"]), pool)
    stages = stage_table(ctx, stage)
    eligible = MT.family_eligible(ctx.refs, ctx.n_families).astype(np.float64)
    one = np.ones((1, ctx.n_families))

    def totals(table: pd.DataFrame, which: np.ndarray) -> dict[str, float]:
        m = {k: float(v[0]) for k, v in metrics_for_multiplicity(table, ctx.n_families, one, which).items()}
        pairs_n, pairs_both = table["pair_n"].sum(), table["pair_both"].sum()
        n = len(table)
        return m | {"pair": float(pairs_both / pairs_n) if pairs_n else float("nan"), "pairs": float(pairs_n),
                    "ignored_per_frame": float(table["ignored"].sum() / n),
                    "duplicates_per_frame": float(table["duplicate"].sum() / n),
                    "near_duplicates_per_frame": float(table["near_duplicate"].sum() / n),
                    "detections_per_frame": float(table["detections"].sum() / n)}

    summary = totals(frames_table, eligible)
    angles = {}
    for angle in sorted(ctx.frames["alpha_mrad"].unique()):
        part = frames_table[frames_table["alpha_mrad"] == angle]
        refs_part = ctx.refs[ctx.refs["alpha_mrad"] == angle]
        angles[str(int(angle))] = totals(part, MT.family_eligible(refs_part, ctx.n_families).astype(np.float64))
        row = stages[(stages["alpha"] == angle) & (stages["subset"] == "weak")].iloc[0]
        angles[str(int(angle))] |= {"noPeak": float(row["no_raw_maximum"] / max(1, row["references"])),
                                    "below": float(row["below_cutoff"] / max(1, row["references"]))}
    out = {"cutoff": float(cutoff), "summary": summary, "angles": angles, "frames": frames_table,
           "strata": strata_table(s, ctx, found), "stages": stages,
           "pairs": pair_table(ctx, distance, float(s.r4["evaluation"]["match_radius_px"])), "distance": distance}
    if scale is not None:
        terms = munshi_sums(s, ctx, ev, maxima, cutoff, scale)
        out["munshi_frames"] = terms
        family = ctx.frames["family"].to_numpy()
        per = terms["accuracy"].to_numpy(np.float64)
        ok = np.isfinite(per)
        means = pd.Series(per[ok]).groupby(family[ok]).mean()
        pooled = munshi_from_sums(**{k: float(terms[k].sum()) for k in ("P", "G", "T", "F", "M")})
        out["munshi"] = {"family_balanced_accuracy": float(means.mean()) if len(means) else float("nan"),
                         "pooled_accuracy": pooled["accuracy"], "pooled_tp_int": pooled["tp_int"],
                         "pooled_fp_int": pooled["fp_int"], "pooled_fn_int": pooled["fn_int"],
                         "undefined_frames": int((~ok).sum()),
                         "radius_px": float(s.r4["evaluation"]["munshi_radius_px"])}
    return out


__all__ = ["FP", "IGNORED", "TP", "Context", "build_context", "match_events", "operating_metrics", "ranked_metrics",
           "ranking"]
