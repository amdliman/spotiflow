"""Greedy ranked matcher (AP, IR-AP, operating points) and the exact set-agreement assignment (S).

Ranked matcher (the earlier projects' ``ranked_matches``): candidates in rank order each take the nearest unmatched
reference within the inclusive radius; equal distances go to the earlier reference (A7 order). Because the visit is in
rank order, the matches of any score prefix are the prefix of the full matching, so one pass serves every threshold.

Set agreement (unit-strength adaptation of the earlier project's proposal, project-specific metric):
``S = 2 / (N + K) * max_M sum_{(i,j) in M} max(0, 1 - d_ij / s)`` with ``s = 2`` px, over one-to-one partial
assignments. Solved exactly per connected component of the radius graph with ``linear_sum_assignment``.

.. code-block:: python

    ref_index, dist = ranked_match(pred_rc, ref_rc, 2.0)
    s, pairs = set_agreement(ref_rc, pred_rc, 2.0)
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _points(value: np.ndarray) -> np.ndarray:
    pts = np.asarray(value, dtype=np.float64)
    return pts.reshape(0, 2) if pts.size == 0 else pts.reshape(-1, 2)


def ranked_match(pred: np.ndarray, ref: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """For each prediction (in rank order): matched reference index (-1 = FP) and distance (NaN if none).

    .. code-block:: python

        ri, d = ranked_match(np.array([[10., 10.]]), np.array([[10., 11.]]), 2.0)   # [0], [1.]
    """
    pred, ref = _points(pred), _points(ref)
    ref_index = np.full(len(pred), -1, np.int64)
    distance = np.full(len(pred), np.nan)
    if not len(pred) or not len(ref):
        return ref_index, distance
    edges = cKDTree(pred).sparse_distance_matrix(cKDTree(ref), math.nextafter(radius, math.inf),
                                                 output_type="coo_matrix")
    d = np.hypot(*(pred[edges.row] - ref[edges.col]).T)
    keep = d <= radius
    p, r, d = edges.row[keep], edges.col[keep], d[keep]
    order = np.lexsort((r, d, p))
    taken = np.zeros(len(ref), bool)
    # Pairs visited prediction by prediction (rank order), nearest then earliest reference first.
    for pi, ri, di in zip(p[order].tolist(), r[order].tolist(), d[order].tolist(), strict=True):
        if ref_index[pi] < 0 and not taken[ri]:
            ref_index[pi], distance[pi] = ri, di
            taken[ri] = True
    return ref_index, distance


def set_agreement(ref: np.ndarray, pred: np.ndarray, scale: float) -> tuple[float, np.ndarray]:
    """Unit-strength set agreement ``S`` and its optimal pairs ``(ref_i, pred_j, d)``; NaN when both sets are empty.

    .. code-block:: python

        s, _ = set_agreement(np.array([[0., 0.], [5., 5.]]), np.array([[0., 0.], [5., 5.], [9., 9.]]), 2.0)  # 0.8
    """
    ref, pred = _points(ref), _points(pred)
    n, k = len(ref), len(pred)
    if n + k == 0:
        return float("nan"), np.empty((0, 3))
    if n == 0 or k == 0:
        return 0.0, np.empty((0, 3))
    edges = cKDTree(ref).sparse_distance_matrix(cKDTree(pred), scale, output_type="coo_matrix")
    d = np.hypot(*(ref[edges.row] - pred[edges.col]).T)
    w = 1.0 - d / scale
    keep = w > 0
    ri, pj, d, w = edges.row[keep], edges.col[keep], d[keep], w[keep]
    if not len(w):
        return 0.0, np.empty((0, 3))
    # Components of the bipartite graph (references 0..n-1, predictions n..n+k-1) are solved independently.
    graph = coo_matrix((np.ones(len(ri)), (ri, n + pj)), shape=(n + k, n + k))
    _, comp = connected_components(graph, directed=False)
    edge_comp = comp[ri]
    total, pairs = 0.0, []
    order = np.argsort(edge_comp, kind="stable")
    bounds = np.flatnonzero(np.r_[True, edge_comp[order][1:] != edge_comp[order][:-1], True])
    for a, b in itertools.pairwise(bounds):
        e = order[a:b]
        ur, ir = np.unique(ri[e], return_inverse=True)
        up, ip = np.unique(pj[e], return_inverse=True)
        m = np.zeros((len(ur), len(up)))
        m[ir, ip] = w[e]
        rr, cc = linear_sum_assignment(m, maximize=True)
        good = m[rr, cc] > 0
        total += float(m[rr, cc][good].sum())
        dd = scale * (1.0 - m[rr, cc][good])
        pairs.append(np.column_stack([ur[rr[good]], up[cc[good]], dd]))
    return 2.0 * total / (n + k), (np.vstack(pairs) if pairs else np.empty((0, 3)))


def greedy_agreement(ref: np.ndarray, pred: np.ndarray, scale: float) -> float:
    """The same credit with a greedy shortest-distance assignment (test witness that greedy can be suboptimal).

    .. code-block:: python

        greedy_agreement(ref, pred, 2.0) <= set_agreement(ref, pred, 2.0)[0]
    """
    ref, pred = _points(ref), _points(pred)
    n, k = len(ref), len(pred)
    if n + k == 0:
        return float("nan")
    if not n or not k:
        return 0.0
    edges = cKDTree(ref).sparse_distance_matrix(cKDTree(pred), scale, output_type="coo_matrix")
    d = np.hypot(*(ref[edges.row] - pred[edges.col]).T)
    used_r, used_p, total = set(), set(), 0.0
    for idx in np.lexsort((edges.col, edges.row, d)):
        r, p = int(edges.row[idx]), int(edges.col[idx])
        if r not in used_r and p not in used_p and d[idx] < scale:
            used_r.add(r)
            used_p.add(p)
            total += 1.0 - d[idx] / scale
    return 2.0 * total / (n + k)
