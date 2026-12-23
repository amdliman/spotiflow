"""Intensity-aware set agreement ``S_int``, inspired by the phase-matching cost of Diebold, Ophus et al. (2025).

Evaluation only; it scores two peak lists and cannot decide whether A7 is right.

Sources and differences. The paper (Microsc. Microanal. 31, ozaf019) pairs each experimental peak with the **nearest**
simulated one, fits a scale ``w`` by least squares, costs a pair ``|I_m - w I_n| (1 - d/δ) + w I_n d/δ`` and charges
0.5 I for unpaired peaks, with intensities raised to 0.25 and δ = 0.04 1/Å. py4DSTEM's
``CrystalPhase.quantify_single_pattern`` instead puts distance-weighted library intensities into a basis, adds rows for
unmatched peaks and solves nonnegative least squares. Here both sides already share calibrated units (same training
scale ``s``), so ``w = 1``; pairing is strictly one-to-one and optimal; δ = 2 px = 0.04 1/Å.

With ``p = (I_hat / s)^0.25``, ``g = (I_G / s)^0.25`` and ``r = d / 2 px < 1``:

``C_pair = |p - g| (1 - r) + g r``, ``C_extra = p / 2``, ``C_missing = g / 2``, ``C0 = (sum p + sum g) / 2``,
``saving = C_extra + C_missing - C_pair``, ``C_min = C0 - max total positive saving``, ``S_int = 1 - C_min / C0``.

With unit strengths ``saving = 1 - r`` and ``S_int`` equals the count agreement ``S``.

.. code-block:: python

    a = strength_agreement(ref_rc, g, pred_rc, p, scale_px=2.0)
    a["S_int"], a["pair_cost"], a["extra_cost"], a["missing_cost"]
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def best_assignment(i: np.ndarray, j: np.ndarray, value: np.ndarray, n: int, k: int) -> np.ndarray:
    """Indices of the edges of the partial one-to-one assignment with the largest total positive ``value``.

    Edges with nonpositive value are never used. Connected components are solved separately; a component of one edge
    needs no solver.

    .. code-block:: python

        best_assignment(np.array([0, 0]), np.array([0, 1]), np.array([0.3, 0.6]), 1, 2)   # [1]
    """
    use = np.flatnonzero(value > 0)
    if not len(use):
        return use
    i, j, value = i[use], j[use], value[use]
    graph = coo_matrix((np.ones(len(i)), (i, n + j)), shape=(n + k, n + k))
    _, comp = connected_components(graph, directed=False)
    edge_comp = comp[i]
    size = np.bincount(edge_comp)
    chosen = [np.flatnonzero(size[edge_comp] == 1)]
    many = np.flatnonzero(size[edge_comp] > 1)
    order = many[np.argsort(edge_comp[many], kind="stable")]
    for e in np.split(order, np.flatnonzero(np.diff(edge_comp[order])) + 1) if len(order) else ():
        rows, a = np.unique(i[e], return_inverse=True)
        cols, b = np.unique(j[e], return_inverse=True)
        gain, edge = np.zeros((len(rows), len(cols))), np.full((len(rows), len(cols)), -1)
        gain[a, b], edge[a, b] = value[e], e
        r, c = linear_sum_assignment(gain, maximize=True)
        chosen.append(edge[r, c][gain[r, c] > 0])
    return use[np.concatenate(chosen)]


def strength_agreement(ref: np.ndarray, g: np.ndarray, pred: np.ndarray, p: np.ndarray, scale_px: float
                       ) -> dict[str, float]:
    """``S_int`` and its cost terms for one frame; ``g`` and ``p`` are transformed strengths ``(I / s)^0.25``.

    One side without strength scores 0; no strength on either side is undefined (NaN).

    .. code-block:: python

        strength_agreement(ref, np.ones(2), pred, np.ones(3), 2.0)["S_int"]   # 0.8 for two exact pairs + one extra
    """
    ref, pred = np.asarray(ref, np.float64).reshape(-1, 2), np.asarray(pred, np.float64).reshape(-1, 2)
    g, p = np.asarray(g, np.float64), np.asarray(p, np.float64)
    if (g < 0).any() or (p < 0).any() or not (np.isfinite(g).all() and np.isfinite(p).all()):
        raise ValueError("transformed strengths must be finite and nonnegative")
    c0 = 0.5 * float(p.sum() + g.sum())
    out = {"C0": c0, "pair_cost": 0.0, "extra_cost": 0.5 * float(p.sum()), "missing_cost": 0.5 * float(g.sum()),
           "pairs": 0}
    if len(ref) and len(pred) and g.sum() > 0 and p.sum() > 0:
        e = cKDTree(ref).sparse_distance_matrix(cKDTree(pred), scale_px, output_type="coo_matrix")
        i, j = e.row.astype(np.int64), e.col.astype(np.int64)
        r = np.hypot(*(ref[i] - pred[j]).T) / scale_px
        i, j, r = i[r < 1], j[r < 1], r[r < 1]
        pair = np.abs(p[j] - g[i]) * (1 - r) + g[i] * r
        best = best_assignment(i, j, 0.5 * p[j] + 0.5 * g[i] - pair, len(ref), len(pred))
        out |= {"pair_cost": float(pair[best].sum()), "pairs": len(best),
                "extra_cost": out["extra_cost"] - 0.5 * float(p[j[best]].sum()),
                "missing_cost": out["missing_cost"] - 0.5 * float(g[i[best]].sum())}
    cost = out["pair_cost"] + out["extra_cost"] + out["missing_cost"]
    if c0 <= 0:
        score = float("nan")
    elif p.sum() <= 0 or g.sum() <= 0:
        score = 0.0
    else:
        score = 1.0 - cost / c0
    return out | {"cost": cost, "S_int": score}
