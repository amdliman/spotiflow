"""Scoring of saved candidates against A7 references: AP, frame-balanced IR-AP, thresholds and operating points.

Definitions (fixed before any scored fit):

- **Ranked events.** Each frame's candidates are matched in rank order (logit desc, then row, then column) by
  :func:`bragg_spotiflow.matching.ranked_match` at the match radius. Events are pooled over frames; equal logits form
  one level.
- **AP** (ordinary, count based): ``sum_j P_j (R_j - R_{j-1})`` with ``R`` = matched references / all references.
- **IR-AP** (primary; earlier project's ``frame_balanced__linear``): same sum with count precision ``P_j`` and
  strength-weighted recall. A reference weighs ``(I_G / S_i) / n_f``: ``S_i`` its frame's total ``I_G`` and ``n_f``
  the number of positive-mass frames of its family; every eligible family carries weight 1 in the denominator.
  Zero-mass frames carry no recall weight; their candidates still count in precision.
- **Operating points** use the same matcher on the score prefix ``logit >= t`` (prefix-consistent).

Under a whole-family bootstrap with multiplicities ``m_f`` every count and weight of family ``f`` is multiplied by
``m_f``; peaks are never resampled individually.

.. code-block:: python

    refs = reference_table(references, frames, 0.75, 0.10, {1: 2.54, 2: 5.08, 4: 10.16})
    ev = score_split(candidates, refs, radii=(2.0, 1.0, 4.0))
    point = ranked_point(ev, refs, n_families)   # {'ap': ..., 'irap': ...}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.labels import frame_positions
from bragg_spotiflow.matching import ranked_match, set_agreement

# ---------------------------------------------------------------------------------------------------------------------
# References: weights and strata
# ---------------------------------------------------------------------------------------------------------------------


def reference_table(references: pd.DataFrame, frames: pd.DataFrame, weak_pct: float, strong_pct: float,
                    disk_radius: Mapping[int, float]) -> pd.DataFrame:
    """Per-reference evaluation attributes: frame/family indices, frame-balanced weight, strength rank and overlap.

    ``frames`` must carry ``frame`` (0..n-1), ``frame_id``, ``family`` (0..F-1), ``alpha_mrad``, ``thickness_A``.
    Strength rank: descending ``I_G`` within frame, ties by A7 ordinal; percentile ``(rank + 0.5) / n``.
    Overlap proxy: another reference of the frame closer than twice the geometric disk radius.

    .. code-block:: python

        refs = reference_table(references, frames, 0.75, 0.10, {1: 2.54, 2: 5.08, 4: 10.16})
    """
    out = references[["frame_id", "ordinal", "row", "col", "I_G"]].copy().reset_index(drop=True)
    pos = frame_positions(out["frame_id"], pd.Series(np.arange(len(frames)), index=frames["frame_id"].to_numpy()))
    if (pos < 0).any():
        raise ValueError("references of frames outside the scored set")
    for col in ("frame", "family", "alpha_mrad", "thickness_A"):
        out[col] = frames[col].to_numpy(np.int64)[pos]
    strength = out["I_G"].to_numpy(np.float64)
    if not np.isfinite(strength).all() or (strength < 0).any():
        raise ValueError("reference strengths must be finite and nonnegative")
    n_frames, n_fam = len(frames), int(frames["family"].max()) + 1 if len(frames) else 0
    fr = out["frame"].to_numpy()
    frame_total = np.bincount(fr, weights=strength, minlength=n_frames)
    eligible = frame_total > 0
    fam_of_frame = frames.sort_values("frame")["family"].to_numpy(np.int64)
    n_eligible = np.bincount(fam_of_frame[eligible], minlength=n_fam).astype(np.float64)
    scale = np.zeros(n_frames)
    scale[eligible] = 1.0 / (frame_total[eligible] * n_eligible[fam_of_frame[eligible]])
    out["weight"] = strength * scale[fr]
    order = np.lexsort((out["ordinal"].to_numpy(), -strength, fr))
    counts = np.bincount(fr, minlength=n_frames)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.empty(len(out), np.int64)
    rank[order] = np.arange(len(out)) - starts[fr[order]]
    out["strength_rank"] = rank
    out["percentile"] = (rank + 0.5) / counts[fr]
    out["weak"] = out["percentile"] > weak_pct
    out["strong"] = out["percentile"] <= strong_pct
    overlap = np.zeros(len(out), bool)
    for idx in out.groupby("frame").indices.values():
        if len(idx) < 2:
            continue
        pts = out.loc[idx, ["row", "col"]].to_numpy(np.float64)
        radius = 2.0 * disk_radius[int(out.loc[idx[0], "alpha_mrad"])]
        nn, _ = cKDTree(pts).query(pts, k=2)
        overlap[idx] = nn[:, 1] < radius
    out["overlap"] = overlap
    return out


def family_eligible(refs: pd.DataFrame, n_families: int) -> np.ndarray:
    """Families holding at least one positive-mass frame (the IR-AP recall denominator, one per family).

    .. code-block:: python

        totals = family_eligible(refs, F).astype(float)
    """
    pos = refs.groupby("frame")["I_G"].sum()
    fam = refs.drop_duplicates("frame").set_index("frame")["family"]
    out = np.zeros(n_families, bool)
    out[fam[pos[pos > 0].index].to_numpy()] = True
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Matching every frame
# ---------------------------------------------------------------------------------------------------------------------


def match_split(cand: pd.DataFrame, refs: pd.DataFrame, radius: float, coords: str = "refined"
                ) -> tuple[np.ndarray, np.ndarray]:
    """Global reference index (-1 = FP) and distance of every candidate (rows in rank order within frame).

    .. code-block:: python

        ref_idx, dist = match_split(cand, refs, 2.0)
    """
    rc = [f"{coords}_row", f"{coords}_col"]
    ref_index = np.full(len(cand), -1, np.int64)
    dist = np.full(len(cand), np.nan)
    ref_groups = refs.groupby("frame").indices
    # Convert once: converting inside the loop copies the whole split for every frame.
    cand_rc, ref_rc = cand[rc].to_numpy(np.float64), refs[["row", "col"]].to_numpy(np.float64)
    for frame, idx in cand.groupby("frame", sort=False).indices.items():
        ridx = ref_groups.get(frame)
        if ridx is None:
            continue
        ri, d = ranked_match(cand_rc[idx], ref_rc[ridx], radius)
        hit = ri >= 0
        ref_index[idx[hit]] = ridx[ri[hit]]
        dist[idx[hit]] = d[hit]
    return ref_index, dist


def score_split(cand: pd.DataFrame, refs: pd.DataFrame, radii: Sequence[float]) -> pd.DataFrame:
    """Event table: candidates with family, logit and match results at each radius (refined) and anchor at 2 px.

    ``cand`` must carry ``frame``, ``family``, ``rank`` and the decode fields; ``refs`` from :func:`reference_table`.

    .. code-block:: python

        ev = score_split(cand, refs, (2.0, 1.0, 4.0))
        ev["tp"].mean()
    """
    cand = cand.sort_values(["frame", "rank"], kind="stable").reset_index(drop=True)
    ev = cand[["frame", "family", "rank", "logit", "refined_row", "refined_col", "anchor_row", "anchor_col",
               "status", "near_duplicate"]].copy()
    for k, r in enumerate(radii):
        ri, d = match_split(cand, refs, r)
        suffix = "" if k == 0 else f"_r{r:g}"
        ev["ref" + suffix], ev["dist" + suffix], ev["tp" + suffix] = ri, d, ri >= 0
    ri, d = match_split(cand.assign(anchor_row=cand["anchor_row"].astype(np.float64),
                                    anchor_col=cand["anchor_col"].astype(np.float64)), refs, radii[0], "anchor")
    ev["ref_anchor"], ev["dist_anchor"], ev["tp_anchor"] = ri, d, ri >= 0
    return ev


# ---------------------------------------------------------------------------------------------------------------------
# Ranked metrics (point estimate and family bootstrap)
# ---------------------------------------------------------------------------------------------------------------------


class RankedCurves:
    """Pooled ranked curves over score levels with family multiplicities (AP and IR-AP for many draws at once).

    Only levels holding a TP are kept for the sums (recall changes nowhere else), but precision at a kept level uses
    every event above it.

    .. code-block:: python

        rc = RankedCurves(ev["logit"], ev["tp"], ev["family"], gains={"ap": ..., "irap": ...}, n_families=F)
        rc.evaluate(np.ones((1, F)), totals={"ap": refs_per_family, "irap": eligible})
    """

    def __init__(self, scores: np.ndarray, tp: np.ndarray, family: np.ndarray, gains: Mapping[str, np.ndarray],
                 n_families: int) -> None:
        s = np.asarray(scores, dtype=np.float64)
        order = np.argsort(-s, kind="stable")
        self.s, self.tp, self.fam = s[order], np.asarray(tp, bool)[order], np.asarray(family, np.int64)[order]
        self.gains = {k: np.asarray(g, np.float64)[order] for k, g in gains.items()}
        # Last event of each level, and whether the level holds a TP.
        last = np.r_[self.s[1:] != self.s[:-1], True] if len(s) else np.empty(0, bool)
        level = np.r_[0, np.cumsum(last[:-1])] if len(s) else np.empty(0, np.int64)
        has_tp = np.zeros(int(level[-1]) + 1 if len(s) else 0, bool)
        np.logical_or.at(has_tp, level[self.tp], True)
        self.ends = np.flatnonzero(last)[has_tp]
        self.n_families = n_families

    def evaluate(self, multiplicity: np.ndarray, totals: Mapping[str, np.ndarray], chunk: int = 0,
                 device: str = "cpu") -> dict[str, np.ndarray]:
        """``ap``-style sum for each gain name, per multiplicity row; NaN where the resampled total is 0.

        .. code-block:: python

            out = rc.evaluate(m, {"irap": eligible.astype(float)}, device="cuda")
        """
        import torch

        m = np.atleast_2d(np.asarray(multiplicity, dtype=np.float64))
        out = {k: np.full(len(m), np.nan) for k in self.gains}
        if not len(self.ends):
            for k in self.gains:
                den = m @ np.asarray(totals[k], np.float64)
                out[k][den > 0] = 0.0
            return out
        chunk = chunk or max(1, int(2e8 // max(1, len(self.s))))
        dev = torch.device(device)
        fam = torch.as_tensor(self.fam, device=dev)
        tp = torch.as_tensor(self.tp, device=dev, dtype=torch.float64)
        ends = torch.as_tensor(self.ends, device=dev)
        gains = {k: torch.as_tensor(g, device=dev) for k, g in self.gains.items()}
        for a in range(0, len(m), chunk):
            w_fam = torch.as_tensor(m[a:a + chunk], device=dev)
            w = w_fam[:, fam]                                   # (c, E) per-event multiplicity
            ctp = torch.cumsum(w * tp, dim=1)[:, ends]
            seen = torch.cumsum(w, dim=1)[:, ends]
            prec = torch.where(seen > 0, ctp / seen.clamp_min(1e-300), torch.zeros_like(seen))
            for k, g in gains.items():
                cg = torch.cumsum(w * g, dim=1)[:, ends]
                den = w_fam @ torch.as_tensor(np.asarray(totals[k], np.float64), device=dev)
                step = torch.diff(cg, dim=1, prepend=torch.zeros_like(cg[:, :1]))
                val = (step * prec).sum(dim=1) / den.clamp_min(1e-300)
                out[k][a:a + len(w_fam)] = torch.where(den > 0, val, torch.full_like(val, float("nan"))).cpu().numpy()
        return out


def ranked_inputs(ev: pd.DataFrame, refs: pd.DataFrame, n_families: int, tp_col: str = "tp", ref_col: str = "ref"
                  ) -> tuple[RankedCurves, dict[str, np.ndarray]]:
    """Curves object and per-family totals for ``ap`` (count recall) and ``irap`` (frame-balanced strength recall).

    .. code-block:: python

        rc, totals = ranked_inputs(ev, refs, F)
        rc.evaluate(np.ones((1, F)), totals)
    """
    tp = ev[tp_col].to_numpy(bool)
    ref = ev[ref_col].to_numpy(np.int64)
    gain_irap = np.where(tp, refs["weight"].to_numpy(np.float64)[np.where(tp, ref, 0)], 0.0)
    rc = RankedCurves(ev["logit"].to_numpy(), tp, ev["family"].to_numpy(), {"ap": tp.astype(np.float64),
                                                                           "irap": gain_irap}, n_families)
    totals = {"ap": np.bincount(refs["family"].to_numpy(), minlength=n_families).astype(np.float64),
              "irap": family_eligible(refs, n_families).astype(np.float64)}
    return rc, totals


def ranked_point(ev: pd.DataFrame, refs: pd.DataFrame, n_families: int, tp_col: str = "tp", ref_col: str = "ref"
                 ) -> dict[str, float]:
    """Point estimates of AP and IR-AP (all families weight 1).

    .. code-block:: python

        ranked_point(ev, refs, F)   # {'ap': ..., 'irap': ...}
    """
    rc, totals = ranked_inputs(ev, refs, n_families, tp_col, ref_col)
    res = rc.evaluate(np.ones((1, n_families)), totals)
    return {k: float(v[0]) for k, v in res.items()}


def pr_curves(ev: pd.DataFrame, refs: pd.DataFrame, n_families: int, max_points: int = 2000) -> pd.DataFrame:
    """Precision, count recall and strength recall at descending score levels (thinned for plotting).

    .. code-block:: python

        curve = pr_curves(ev, refs, F)
    """
    s = ev["logit"].to_numpy(np.float64)
    order = np.argsort(-s, kind="stable")
    tp = ev["tp"].to_numpy(bool)[order]
    ref = ev["ref"].to_numpy(np.int64)[order]
    w = np.where(tp, refs["weight"].to_numpy()[np.where(tp, ref, 0)], 0.0)
    last = np.flatnonzero(np.r_[s[order][1:] != s[order][:-1], True])
    ctp, seen, cw = np.cumsum(tp)[last], last + 1, np.cumsum(w)[last]
    total_w = family_eligible(refs, n_families).sum()
    curve = pd.DataFrame({"logit": s[order][last], "precision": ctp / seen, "recall": ctp / max(1, len(refs)),
                          "strength_recall": cw / total_w if total_w else np.nan})
    if len(curve) > max_points:
        curve = curve.iloc[np.unique(np.linspace(0, len(curve) - 1, max_points).astype(int))]
    return curve.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# Thresholds and operating points
# ---------------------------------------------------------------------------------------------------------------------


def threshold_table(ev: pd.DataFrame, refs: pd.DataFrame, n_frames: int, n_families: int) -> pd.DataFrame:
    """TP, FP, F1, FP/frame and strength recall for every distinct logit threshold (``logit >= t``), plus +inf.

    .. code-block:: python

        table = threshold_table(ev_val, refs_val, n_frames, F)
    """
    s = ev["logit"].to_numpy(np.float64)
    order = np.argsort(-s, kind="stable")
    tp = ev["tp"].to_numpy(bool)[order]
    ref = ev["ref"].to_numpy(np.int64)[order]
    w = np.where(tp, refs["weight"].to_numpy()[np.where(tp, ref, 0)], 0.0)
    last = np.flatnonzero(np.r_[s[order][1:] != s[order][:-1], True]) if len(s) else np.empty(0, np.int64)
    ctp = np.r_[0, np.cumsum(tp)[last]].astype(np.float64)
    seen = np.r_[0, last + 1].astype(np.float64)
    cw = np.r_[0.0, np.cumsum(w)[last]]
    n_ref = float(len(refs))
    fp = seen - ctp
    fn = n_ref - ctp
    denom = 2 * ctp + fp + fn
    total_w = float(family_eligible(refs, n_families).sum())
    return pd.DataFrame({
        "threshold": np.r_[np.inf, s[order][last]], "tp": ctp, "fp": fp, "fn": fn,
        "f1": np.divide(2 * ctp, denom, out=np.full_like(ctp, np.nan), where=denom > 0),
        "fp_per_frame": fp / max(1, n_frames),
        "strength_recall": cw / total_w if total_w > 0 else np.full_like(cw, np.nan)})


def select_thresholds(table: pd.DataFrame, fp_cap: float) -> dict[str, float]:
    """Validation thresholds: max count F1 (ties: higher threshold) and max strength recall at FP/frame <= cap.

    .. code-block:: python

        thr = select_thresholds(threshold_table(ev, refs, n, F), 50.0)
    """
    t = table.reset_index(drop=True)
    f1 = t["f1"].fillna(-1.0).to_numpy()
    # Rows run from the highest threshold down, so the first maximum is the higher threshold.
    i = int(np.flatnonzero(f1 == f1.max())[0])
    ok = t[t["fp_per_frame"] <= fp_cap]
    r = ok["strength_recall"].fillna(-1.0).to_numpy()
    j = int(ok.index[np.flatnonzero(r == r.max())[0]])
    return {"f1_threshold": float(t.loc[i, "threshold"]), "f1_validation": float(t.loc[i, "f1"]),
            "cap_threshold": float(t.loc[j, "threshold"]), "cap_strength_recall_validation":
            float(t.loc[j, "strength_recall"]), "cap_fp_per_frame_validation": float(t.loc[j, "fp_per_frame"])}


def frame_family_sums(ev: pd.DataFrame, refs: pd.DataFrame, frames: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per-family additive sums at one operating point (the input of operating metrics and their bootstrap).

    .. code-block:: python

        sums = frame_family_sums(ev, refs, frames, thr["f1_threshold"])
    """
    n_fam = int(frames["family"].max()) + 1
    sel = ev["logit"].to_numpy(np.float64) >= threshold
    tp = sel & ev["tp"].to_numpy(bool)
    fam_ev = ev["family"].to_numpy()
    matched = np.zeros(len(refs), bool)
    matched[ev["ref"].to_numpy()[tp]] = True
    d = np.full(len(refs), np.nan)
    d[ev["ref"].to_numpy()[tp]] = ev["dist"].to_numpy()[tp]
    fam_ref = refs["family"].to_numpy()

    def b(mask_or_w: np.ndarray, fam: np.ndarray) -> np.ndarray:
        return np.bincount(fam, weights=np.asarray(mask_or_w, np.float64), minlength=n_fam)

    weak, strong = refs["weak"].to_numpy(bool), refs["strong"].to_numpy(bool)
    return pd.DataFrame({
        "tp": b(tp, fam_ev), "fp": b(sel & ~tp, fam_ev), "n_ref": b(np.ones(len(refs)), fam_ref),
        "n_frames": np.bincount(frames["family"].to_numpy(), minlength=n_fam).astype(np.float64),
        "wgain": b(np.where(matched, refs["weight"].to_numpy(), 0.0), fam_ref),
        "eligible": family_eligible(refs, n_fam).astype(np.float64),
        "weak_tp": b(matched & weak, fam_ref), "weak_n": b(weak, fam_ref),
        "strong_tp": b(matched & strong, fam_ref), "strong_n": b(strong, fam_ref),
        "dist_sum": b(np.where(matched, d, 0.0), fam_ref), "dist2_sum": b(np.where(matched, d**2, 0.0), fam_ref),
    })


def operating_metrics(sums: pd.DataFrame, multiplicity: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Operating-point metrics from per-family sums for each multiplicity row (point estimate: all ones).

    .. code-block:: python

        op = operating_metrics(sums)            # dict of (1,) arrays
    """
    m = np.ones((1, len(sums))) if multiplicity is None else np.atleast_2d(multiplicity)
    t = {c: m @ sums[c].to_numpy(np.float64) for c in sums.columns}
    fn = t["n_ref"] - t["tp"]

    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    return {"tp": t["tp"], "fp": t["fp"], "fn": fn, "precision": ratio(t["tp"], t["tp"] + t["fp"]),
            "recall": ratio(t["tp"], t["n_ref"]), "f1": ratio(2 * t["tp"], 2 * t["tp"] + t["fp"] + fn),
            "fp_per_frame": ratio(t["fp"], t["n_frames"]), "strength_recall": ratio(t["wgain"], t["eligible"]),
            "weak_recall": ratio(t["weak_tp"], t["weak_n"]), "strong_recall": ratio(t["strong_tp"], t["strong_n"]),
            "mae_px": ratio(t["dist_sum"], t["tp"]), "rmse_px": np.sqrt(ratio(t["dist2_sum"], t["tp"])),
            "n_ref": t["n_ref"], "n_frames": t["n_frames"], "weak_n": t["weak_n"], "strong_n": t["strong_n"]}


def agreement_per_frame(cand: pd.DataFrame, refs: pd.DataFrame, frames: pd.DataFrame, threshold: float,
                        scale: float) -> pd.DataFrame:
    """Set agreement S of every frame at a threshold (refined coordinates), with N, K and both-empty frames NaN.

    .. code-block:: python

        s = agreement_per_frame(cand, refs, frames, thr["f1_threshold"], 2.0)
    """
    sel = cand[cand["logit"].to_numpy(np.float64) >= threshold]
    pg, rg = sel.groupby("frame").indices, refs.groupby("frame").indices
    rows = []
    rc_p = sel[["refined_row", "refined_col"]].to_numpy(np.float64)
    rc_r = refs[["row", "col"]].to_numpy(np.float64)
    for frame in frames["frame"].to_numpy():
        p = rc_p[pg[frame]] if frame in pg else np.empty((0, 2))
        r = rc_r[rg[frame]] if frame in rg else np.empty((0, 2))
        s, _ = set_agreement(r, p, scale)
        rows.append((frame, len(r), len(p), s))
    out = pd.DataFrame(rows, columns=["frame", "n_ref", "n_pred", "S"])
    return out.merge(frames[["frame", "family"]], on="frame")


def agreement_family(per_frame: pd.DataFrame, n_families: int) -> tuple[np.ndarray, np.ndarray]:
    """Family mean S over defined frames and the family-defined flag (both-empty frames excluded).

    .. code-block:: python

        fam_s, defined = agreement_family(per_frame, F)
        s_point = fam_s[defined].mean()
    """
    ok = per_frame["S"].notna()
    total = np.bincount(per_frame.loc[ok, "family"], weights=per_frame.loc[ok, "S"], minlength=n_families)
    count = np.bincount(per_frame.loc[ok, "family"], minlength=n_families)
    fam = np.divide(total, count, out=np.full(n_families, np.nan), where=count > 0)
    return fam, count > 0


def agreement_draws(fam_s: np.ndarray, defined: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Family-balanced S for each multiplicity row.

    .. code-block:: python

        agreement_draws(fam_s, defined, np.ones((1, F)))
    """
    m = np.atleast_2d(multiplicity) * defined
    num = m @ np.where(defined, fam_s, 0.0)
    den = m.sum(axis=1)
    return np.divide(num, den, out=np.full(len(m), np.nan), where=den > 0)


def bootstrap_multiplicity(n_families: int, draws: int, seed: int) -> np.ndarray:
    """Whole-family resample multiplicities ``(draws, F)`` shared by every fit (row order = family index order).

    .. code-block:: python

        m = bootstrap_multiplicity(161, 2000, 0)
        assert (m.sum(axis=1) == 161).all()
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_families, size=(draws, n_families))
    out = np.zeros((draws, n_families), np.float64)
    np.add.at(out, (np.arange(draws)[:, None], idx), 1.0)
    return out


def summary_interval(draws: np.ndarray) -> dict[str, Any]:
    """Percentile 95% interval of the defined draws and how many draws were undefined.

    .. code-block:: python

        summary_interval(np.array([0.1, 0.2, np.nan]))
    """
    d = np.asarray(draws, np.float64)
    ok = d[np.isfinite(d)]
    if not len(ok):
        return {"low": float("nan"), "high": float("nan"), "undefined_draws": len(d)}
    return {"low": float(np.percentile(ok, 2.5)), "high": float(np.percentile(ok, 97.5)),
            "undefined_draws": int(len(d) - len(ok))}
