"""Associations between label lists and three-class matching of ranked predictions.

Two different questions, never mixed:

- :func:`associate`: is an A7 center the same site as an A8 candidate? One-to-one within 0.75 px, shortest distance
  first.
- :func:`match_three_classes`: what does a ranked prediction list score? Within 2 px, peaks first over the whole list,
  then unresolved sites absorb (ignore) at most one of the remaining predictions each.

.. code-block:: python

    out = match_three_classes(pred_rc, peak_rc, unresolved_rc, 2.0, 2.0)
    (out["status"] == TP).sum()
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.spatial import cKDTree

from bragg_spotiflow.matching import ranked_match

FP, TP, IGNORED = 0, 1, 2
STATUS = {FP: "FP", TP: "TP", IGNORED: "ignored"}


def _points(value: np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1, 2)


def associate(left: np.ndarray, right: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one association of two point lists within an inclusive radius, shortest distance first.

    Equal distances are resolved by the order of ``left``, then ``right``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Per point of ``left``: index in ``right`` (-1 = none), displacement in pixels (NaN if none), and whether the
        association is ambiguous (the point or its partner has another possible partner within the radius).

    .. code-block:: python

        partner, displacement, ambiguous = associate(a7_rc, a8_rc, 0.75)
    """
    left, right = _points(left), _points(right)
    partner = np.full(len(left), -1, np.int64)
    displacement = np.full(len(left), np.nan)
    ambiguous = np.zeros(len(left), bool)
    if not len(left) or not len(right):
        return partner, displacement, ambiguous
    edges = cKDTree(left).sparse_distance_matrix(cKDTree(right), math.nextafter(radius, math.inf),
                                                 output_type="coo_matrix")
    i, j = edges.row, edges.col
    d = np.hypot(*(left[i] - right[j]).T)
    keep = d <= radius
    i, j, d = i[keep], j[keep], d[keep]
    n_left, n_right = np.bincount(i, minlength=len(left)), np.bincount(j, minlength=len(right))
    used = np.zeros(len(right), bool)
    for k in np.lexsort((j, i, d)):
        a, b = i[k], j[k]
        if partner[a] < 0 and not used[b]:
            partner[a], displacement[a] = b, d[k]
            used[b] = True
    contested = np.zeros(len(left), bool)
    contested[i[n_right[j] > 1]] = True
    ambiguous = (n_left > 1) | contested
    return partner, displacement, ambiguous


def match_three_classes(pred: np.ndarray, peaks: np.ndarray, unresolved: np.ndarray, match_radius: float,
                        ignore_radius: float) -> dict[str, np.ndarray]:
    """Outcome of every ranked prediction of one frame against peaks and unresolved sites.

    The whole list is matched to the peaks first (nearest unclaimed peak, inclusive radius, ties to the earlier label).
    The rest, in the same order, takes the nearest unclaimed unresolved site and is ignored. What remains is a false
    positive, flagged ``duplicate`` when a peak or an unresolved site claimed earlier lies within the radius.

    Parameters
    ----------
    pred : np.ndarray
        ``(n, 2)`` positions in rank order.
    peaks, unresolved : np.ndarray
        Sites eligible for the frame, in label order.

    Returns
    -------
    dict[str, np.ndarray]
        ``status`` (:data:`STATUS`), ``peak`` and ``site`` (indices, -1 = none), ``distance``, ``duplicate`` and
        ``ignored_beside_claimed_peak``.

    .. code-block:: python

        match_three_classes([[100, 101]], [], [[100, 100]], 2.0, 2.0)["status"]   # [IGNORED]
    """
    pred, peaks, unresolved = _points(pred), _points(peaks), _points(unresolved)
    peak, distance = ranked_match(pred, peaks, match_radius)
    rest = np.flatnonzero(peak < 0)
    site = np.full(len(pred), -1, np.int64)
    site[rest], distance[rest] = ranked_match(pred[rest], unresolved, ignore_radius)
    status = np.where(peak >= 0, TP, np.where(site >= 0, IGNORED, FP)).astype(np.int8)

    def beside(sites: np.ndarray, radius: float) -> np.ndarray:
        if not len(pred) or not len(sites):
            return np.zeros(len(pred), bool)
        return cKDTree(sites).query(pred)[0] <= radius

    near_peak = beside(peaks, match_radius)
    return {"status": status, "peak": peak, "site": site, "distance": distance,
            "duplicate": (status == FP) & (near_peak | beside(unresolved, ignore_radius)),
            "ignored_beside_claimed_peak": (status == IGNORED) & near_peak}


def band_index(radius_px: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Half-open radial band ``[edge_k, edge_k+1)`` of every radius; the last band is open and holds the corners.

    .. code-block:: python

        band_index(np.array([31.9, 32.0, 181.0]), [0, 32, 64, 96, 128])   # [0, 1, 4]
    """
    return np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(radius_px, dtype=np.float64),
                           side="right") - 1


def band_counts(radius_px: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Number of radii in each band.

    .. code-block:: python

        band_counts(sites.radius_px, [0, 32, 64, 96, 128])   # five counts
    """
    return np.bincount(band_index(radius_px, edges), minlength=len(edges))
