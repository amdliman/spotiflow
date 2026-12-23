"""Per-reference outcomes (found or why missed), strata tables and the accuracy of the strength head.

Every reference is matched before any stratification; strata only select rows afterwards.

.. code-block:: python

    out = reference_outcomes(ev, refs, n_frames, cutoff, radius=2.0, raw=raw)
    strata_table(refs, out, frames, frame_table, edges)
    strength_accuracy(refs, u_ref, matched_u, scale, 0.25, edges)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bragg_spotiflow.round2.lineage import MISS_REASONS, reasons_from_stages, reference_stages
from bragg_spotiflow.round2.network import strength_from_u

V2_REASON = {"no_raw_maximum": "no_candidate", "suppressed_by_nms": "no_candidate",
             "displaced_by_refinement": "no_candidate", "no_candidate_unresolved": "no_candidate",
             "below_threshold": "below_threshold", "competition": "competition", "matched": "matched"}
OVERLAP_NOTE = ("overlap: another accepted reference lies closer than twice the geometric disk radius "
                "(1, 2, 4 mrad: 2.5, 5.1, 10.2 px); it ignores intensity, disk structure and unlisted neighbours")


def reference_outcomes(ev: pd.DataFrame, refs: pd.DataFrame, n_frames: int, cutoff: float, radius: float,
                       raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per reference: matched, distance, detection stages passed, miss reason, and v2's three-category reason.

    ``ev`` (matched candidates), ``refs`` and ``raw`` must be sorted by frame; ``ev`` needs integer anchors.

    .. code-block:: python

        reference_outcomes(ev, refs, len(frames), 0.0, 2.0, raw)["reason"].value_counts()
    """
    logit = ev["logit"].to_numpy(np.float64)
    above = logit >= cutoff
    sel = above & ev["tp"].to_numpy(bool)
    matched, dist = np.zeros(len(refs), bool), np.full(len(refs), np.nan)
    matched[ev["ref"].to_numpy()[sel]] = True
    dist[ev["ref"].to_numpy()[sel]] = ev["dist"].to_numpy()[sel]
    edges = np.arange(n_frames + 1)
    cb, rb = (np.searchsorted(t["frame"].to_numpy(), edges) for t in (ev, refs))
    cand = ev[["refined_row", "refined_col"]].to_numpy(np.float64)
    anchor = ev[["anchor_row", "anchor_col"]].to_numpy(np.float64)
    rc = refs[["row", "col"]].to_numpy(np.float64)
    if raw is not None:
        wb, raw_rc = np.searchsorted(raw["frame"].to_numpy(), edges), raw[["row", "col"]].to_numpy(np.float64)
    parts = []
    for f in range(n_frames):
        r, c = slice(rb[f], rb[f + 1]), slice(cb[f], cb[f + 1])
        if r.start == r.stop:
            continue
        near_raw = None if raw is None else raw_rc[wb[f]:wb[f + 1]]
        parts.append(reference_stages(rc[r], matched[r], cand[c], anchor[c], above[c], near_raw, radius))
    stages = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {
        k: np.empty(0, bool) for k in ("after_nms", "after_refinement", "above_threshold", "matched")}
    reason = reasons_from_stages(stages)
    out = pd.DataFrame({k: v for k, v in stages.items() if k != "matched"})
    return out.assign(matched=matched, dist=dist, reason=reason, reason_v2=pd.Series(reason).map(V2_REASON))


def strength_bin(strength: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Fixed absolute strength bin (0 = faintest) from the training quantile edges.

    .. code-block:: python

        strength_bin(np.array([0.0, 3.0]), [0, 1, 2, np.inf])   # [0, 2]
    """
    return np.clip(np.searchsorted(np.asarray(edges, float), strength, side="right") - 1, 0, len(edges) - 2)


def strata_table(refs: pd.DataFrame, out: pd.DataFrame, frames: pd.DataFrame, frame_table: pd.DataFrame,
                 edges: Sequence[float]) -> pd.DataFrame:
    """Recall, weak recall, localization error, stage coverage and miss counts per stratum.

    Frame-defined strata (angle, thickness, angle x thickness) also carry TP, FP and FN per frame and precision.

    .. code-block:: python

        strata_table(refs, outcomes, frames, frame_table, scale["bin_edges"]).query("stratum == 'alpha_mrad'")
    """
    r = pd.concat([refs.reset_index(drop=True), out.reset_index(drop=True)], axis=1)
    quartile = np.minimum((r["percentile"].to_numpy() * 4).astype(int), 3)
    absolute = strength_bin(r["I_G"].to_numpy(np.float64), edges)
    angle, thick = r["alpha_mrad"].astype(str), r["thickness_A"].astype(str)
    overlap = np.where(r["overlap"], "overlap", "isolated")
    keys = {"all": np.full(len(r), "all"), "alpha_mrad": angle, "thickness_A": thick,
            "strength_quartile": quartile.astype(str), "strength_absolute": absolute.astype(str), "overlap": overlap,
            "alpha_thickness": angle + "|" + thick, "alpha_overlap": angle + "|" + overlap,
            "alpha_strength": angle + "|" + quartile.astype(str), "alpha_absolute": angle + "|" + absolute.astype(str)}
    f_angle, f_thick = frame_table["alpha_mrad"].astype(str), frame_table["thickness_A"].astype(str)
    f_keys = {"all": np.full(len(frame_table), "all"), "alpha_mrad": f_angle, "thickness_A": f_thick,
              "alpha_thickness": f_angle + "|" + f_thick}
    stages = [c for c in ("raw_maximum", "after_nms", "after_refinement", "above_threshold") if c in r]
    reasons = [x for x in (*MISS_REASONS, "no_candidate_unresolved") if (r["reason"] == x).any()]
    base = r.assign(found_weak=r["matched"] & r["weak"], d2=r["dist"] ** 2, **{
        f"miss_{x}": r["reason"] == x for x in reasons}, **{
        f"weak_miss_{x}": (r["reason"] == x) & r["weak"] for x in reasons}, **{
        f"weak_{c}": r[c] & r["weak"] for c in stages})
    rows = []
    for name, key in keys.items():
        g = base.groupby(np.asarray(key))
        n, weak_n = g.size(), g["weak"].sum()
        t = pd.DataFrame({"n_ref": n, "found": g["matched"].sum(), "recall": g["matched"].mean(), "weak_n": weak_n,
                          "weak_found": g["found_weak"].sum(), "mae_px": g["dist"].mean(),
                          "rmse_px": np.sqrt(g["d2"].mean())})
        t["weak_recall"] = t["weak_found"] / weak_n.where(weak_n > 0)
        for c in stages:
            t[f"coverage_{c}"] = g[c].mean()
            t[f"weak_coverage_{c}"] = g[f"weak_{c}"].sum() / weak_n.where(weak_n > 0)
        for x in reasons:
            t[f"miss_{x}"], t[f"weak_miss_{x}"] = g[f"miss_{x}"].sum(), g[f"weak_miss_{x}"].sum()
        if name in f_keys:
            h = frame_table.groupby(np.asarray(f_keys[name]))
            m = pd.DataFrame({"n_frames": h.size(), "tp_per_frame": h["tp"].mean(), "fp_per_frame": h["fp"].mean(),
                              "fn_per_frame": h["fn"].mean()})
            m["precision"] = h["tp"].sum() / (h["tp"].sum() + h["fp"].sum()).replace(0, np.nan)
            t = t.join(m, how="outer")
        rows.append(t.rename_axis("value").reset_index().assign(stratum=name))
    return pd.concat(rows, ignore_index=True)


def strength_accuracy(refs: pd.DataFrame, u_hat: np.ndarray, scale: float, power: float, edges: Sequence[float]
                      ) -> pd.DataFrame:
    """Error of the strength head on the references with a finite ``u_hat``, in transformed and in linear units.

    ``u_hat`` is per reference: the map sampled at the reference itself, or the value of the prediction matched to
    it (NaN elsewhere). Rows: all, angles, within-frame quartiles, absolute bins and angle x absolute bin.

    .. code-block:: python

        strength_accuracy(refs, u_at_references, scale, 0.25, edges)[["value", "bias_u", "mae_u", "spearman"]]
    """
    ok = np.isfinite(u_hat)
    r, u = refs[ok], np.asarray(u_hat, np.float64)[ok]
    truth = r["I_G"].to_numpy(np.float64)
    g, linear = (truth / scale) ** power, strength_from_u(u, scale, power)
    quartile = np.minimum((r["percentile"].to_numpy() * 4).astype(int), 3).astype(str)
    absolute = strength_bin(truth, edges).astype(str)
    angle = r["alpha_mrad"].astype(str).to_numpy()
    keys = {"all": np.full(len(r), "all"), "alpha_mrad": angle, "strength_quartile": quartile,
            "strength_absolute": absolute, "alpha_absolute": np.char.add(np.char.add(angle.astype(str), "|"), absolute)}
    rows: list[dict[str, Any]] = []
    for name, key in keys.items():
        for value in np.unique(key):
            m = key == value
            constant = np.ptp(u[m]) == 0 or np.ptp(g[m]) == 0
            rows.append({"stratum": name, "value": value, "n": int(m.sum()), "bias_u": float((u - g)[m].mean()),
                         "mae_u": float(np.abs(u - g)[m].mean()), "mean_u_reference": float(g[m].mean()),
                         "mean_u_predicted": float(u[m].mean()),
                         "bias_I_G": float((linear - truth)[m].mean()), "mae_I_G": float(
                             np.abs(linear - truth)[m].mean()), "mean_I_G": float(truth[m].mean()),
                         "spearman": float("nan") if m.sum() < 3 or constant else float(
                             spearmanr(u[m], g[m]).statistic)})
    return pd.DataFrame(rows)


def strength_calibration_bins(refs: pd.DataFrame, u_hat: np.ndarray, scale: float, power: float, bins: int = 20
                              ) -> pd.DataFrame:
    """Reference strength against predicted strength in equal-count bins of the prediction (transformed units).

    .. code-block:: python

        strength_calibration_bins(refs, u_hat, scale, 0.25)[["predicted", "reference_median"]]
    """
    ok = np.isfinite(u_hat)
    u, g = np.asarray(u_hat, np.float64)[ok], (refs["I_G"].to_numpy(np.float64)[ok] / scale) ** power
    if len(u) < bins:
        return pd.DataFrame(columns=["n", "predicted", "reference_median", "reference_q10", "reference_q90"])
    rank = np.argsort(np.argsort(u, kind="stable"), kind="stable")
    d = pd.DataFrame({"u": u, "g": g}).groupby(rank * bins // len(u))
    return pd.DataFrame({"n": d.size(), "predicted": d["u"].mean(), "reference_median": d["g"].median(),
                         "reference_q10": d["g"].quantile(0.1), "reference_q90": d["g"].quantile(0.9)})


def shared_localization(refs: pd.DataFrame, a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray],
                        n_families: int, multiplicity: np.ndarray) -> dict[str, float]:
    """Mean distance of both models on the references found by both, and the paired difference ``a - b``.

    .. code-block:: python

        shared_localization(refs, out_e2, out_e1, F, draws)["difference"]
    """
    from bragg_spotiflow.metrics import summary_interval

    both = np.asarray(a["matched"], bool) & np.asarray(b["matched"], bool)
    fam = refs["family"].to_numpy()[both]
    m = np.vstack([np.ones(n_families), multiplicity])
    n = m @ np.bincount(fam, minlength=n_families)
    da, db = (m @ np.bincount(fam, weights=np.asarray(x["dist"])[both], minlength=n_families) for x in (a, b))
    diff = np.divide(da - db, n, out=np.full(len(n), np.nan), where=n > 0)
    return {"shared_references": int(both.sum()), "a_px": float(da[0] / n[0]) if n[0] else np.nan,
            "b_px": float(db[0] / n[0]) if n[0] else np.nan, "difference": float(diff[0]),
            **summary_interval(diff[1:])}
