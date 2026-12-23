"""Intensity-weighted accuracy after Munshi et al. (2022), npj Comput. Mater. 8, 254, Eqs. 1-4 (adapted).

The paper matches predicted and ground-truth peaks within 0.05 1/Å "in order of peak pair distance" and defines

``TP_int = sum true peak intensity / sum predicted intensity``, ``FP_int = sum false-positive / sum predicted``,
``FN_int = sum false-negative / sum ground truth``, ``accuracy = TP_int / (TP_int + FP_int + FN_int)``.

Adaptation used here:

- The numerator of Eq. 2 is the **matched part of the predicted total**, so ``TP_int + FP_int = 1`` for every frame
  with predicted strength.
- Reference strengths are A7's linear ``I_G``; predicted strengths are the linear output of this project's strength
  head. The values are not comparable with the paper's detector, intensity extraction or benchmark.
- 0.05 1/Å is 2.5 px here (0.02 1/Å per pixel); the boundary is inclusive. This matching is separate from the project's
  ranked 2 px matcher.

.. code-block:: python

    m = munshi_frame(pred_rc, pred_strength, ref_rc, ref_strength, radius_px=2.5)
    m["accuracy"], m["cause"]
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

SUMS = ("P", "G", "T", "F", "M")
RATIOS = ("tp_int", "fp_int", "fn_int", "accuracy")


def distance_order_match(pred: np.ndarray, ref: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one pairs taken by increasing distance (ties: prediction index, then reference index), inclusive radius.

    .. code-block:: python

        i, j, d = distance_order_match(np.array([[0., 0.]]), np.array([[0., 2.25]]), 2.5)
    """
    pred, ref = np.asarray(pred, np.float64).reshape(-1, 2), np.asarray(ref, np.float64).reshape(-1, 2)
    none = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    if not len(pred) or not len(ref):
        return none
    e = cKDTree(pred).sparse_distance_matrix(cKDTree(ref), math.nextafter(radius, math.inf), output_type="coo_matrix")
    d = np.hypot(*(pred[e.row] - ref[e.col]).T)
    keep = d <= radius
    p, r, d = e.row[keep], e.col[keep], d[keep]
    order = np.lexsort((r, p, d))
    p_free, r_free, chosen = np.ones(len(pred), bool), np.ones(len(ref), bool), []
    for k, i, j in zip(order.tolist(), p[order].tolist(), r[order].tolist(), strict=True):
        if p_free[i] and r_free[j]:
            p_free[i] = r_free[j] = False
            chosen.append(k)
    c = np.asarray(chosen, np.int64)
    return p[c].astype(np.int64), r[c].astype(np.int64), d[c]


def munshi_from_sums(P: float, G: float, T: float, F: float, M: float) -> dict[str, float | str]:
    """The four ratios from the five sums; an undefined ratio is NaN and ``cause`` names the zero denominator.

    .. code-block:: python

        munshi_from_sums(P=200, G=250, T=160, F=40, M=50)["accuracy"]   # 2/3
    """
    nan = float("nan")
    tp, fp = (T / P, F / P) if P > 0 else (nan, nan)
    fn = M / G if G > 0 else nan
    cause = {(True, True): "", (False, True): "no_predicted_strength", (True, False): "no_reference_strength",
             (False, False): "no_strength_on_either_side"}[(P > 0, G > 0)]
    # TP_int + FP_int = 1 whenever P > 0, so the denominator of Eq. 1 is then at least 1.
    accuracy = tp / (tp + fp + fn) if not cause else nan
    return {"tp_int": tp, "fp_int": fp, "fn_int": fn, "accuracy": accuracy, "cause": cause}


def munshi_frame(pred: np.ndarray, pred_strength: np.ndarray, ref: np.ndarray, ref_strength: np.ndarray,
                 radius_px: float) -> dict[str, float | str]:
    """Counts, sums, ratios and undefined cause of one frame. Strengths are linear (never fourth roots or confidence).

    ``accuracy_missing_zero`` is the separately labelled sensitivity in which a frame without predictions but with
    reference strength scores 0.

    .. code-block:: python

        munshi_frame(pred_rc, i_g_hat, ref_rc, i_g, 2.5)
    """
    p, g = np.asarray(pred_strength, np.float64), np.asarray(ref_strength, np.float64)
    if (p < 0).any() or (g < 0).any() or not (np.isfinite(p).all() and np.isfinite(g).all()):
        raise ValueError("strengths must be finite and nonnegative")
    i, j, _ = distance_order_match(pred, ref, radius_px)
    hit_p, hit_g = np.zeros(len(p), bool), np.zeros(len(g), bool)
    hit_p[i], hit_g[j] = True, True
    sums = {"P": float(p.sum()), "G": float(g.sum()), "T": float(p[hit_p].sum()), "F": float(p[~hit_p].sum()),
            "M": float(g[~hit_g].sum())}
    out = sums | munshi_from_sums(**sums) | {"matched": len(i), "n_pred": len(p), "n_ref": len(g)}
    zero = out["cause"] == "no_predicted_strength" and len(p) == 0
    return out | {"accuracy_missing_zero": 0.0 if zero else out["accuracy"]}
