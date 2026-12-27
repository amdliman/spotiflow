"""A label-free 2D lattice from the strongest detections of one frame (diagnostic only).

Up to 40 confident anchors are split by rank into two halves. Short difference vectors that recur in the first half
propose bases. A basis is scored by a binomial likelihood ratio: how many points of that half lie within 1.5 px of its
nodes, against the fraction expected by chance (disk area over cell area). The winner must then explain the held-out
half. Dense cells, narrow angles, poor support and a second well-supported domain give no fit, with the reason recorded.

.. code-block:: python

    fit = fit_lattice(points, scores, s.r5["lattice"])
    fit["reason"], node_distance(fit, points)
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import xlogy

NEIGHBOURS = np.array(list(itertools.product((-1, 0, 1), repeat=2)), np.float64)


def _anchors(points: np.ndarray, scores: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
    """Rows of the strongest anchors at least ``anchor_spacing_px`` apart (input in rank order)."""
    chosen: list[int] = []
    for i in np.flatnonzero(scores >= float(cfg["min_logit"])):
        if all(math.dist(points[i], points[j]) >= float(cfg["anchor_spacing_px"]) for j in chosen):
            chosen.append(int(i))
            if len(chosen) == int(cfg["max_anchors"]):
                break
    return np.asarray(chosen, np.int64)


def _vectors(points: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
    """Short recurring difference vectors, one per direction, shortest first."""
    i, j = np.triu_indices(len(points), 1)
    d = points[j] - points[i]
    d[(d[:, 0] < 0) | ((d[:, 0] == 0) & (d[:, 1] < 0))] *= -1.0
    length = np.hypot(*d.T)
    d = d[(length >= float(cfg["min_vector_px"])) & (length <= float(cfg["max_vector_px"]))]
    if not len(d):
        return d
    near = (cdist(d, d) <= float(cfg["vector_tolerance_px"])).astype(np.float64)
    count = near.sum(axis=1)
    d = (near @ d / count[:, None])[count >= int(cfg["min_vector_support"])].round(9)
    out: list[list[float]] = []
    for v in d[np.lexsort((d[:, 1], d[:, 0], np.hypot(*d.T).round(6)))].tolist():
        if all(math.dist(v, w) > 1.5 * float(cfg["vector_tolerance_px"]) for w in out):
            out.append(v)
            if len(out) == int(cfg["max_vectors"]):
                break
    return np.asarray(out).reshape(-1, 2)


def _reduced(bases: np.ndarray) -> np.ndarray:
    """Gauss-reduced bases ``(k, 2, 2)`` (rows), so rounding gives the nearest node up to one step."""
    a, b = bases[:, 0].copy(), bases[:, 1].copy()
    active = np.ones(len(a), bool)
    for _ in range(50):
        swap = active & ((a * a).sum(axis=1) > (b * b).sum(axis=1))
        a[swap], b[swap] = b[swap], a[swap].copy()
        size = (a * a).sum(axis=1)
        # Dependent vectors shrink to zero: the basis is degenerate and its zero area rejects it.
        steps = np.rint((a * b).sum(axis=1) / np.maximum(size, 1e-12)) * (size >= 1e-12)
        active &= steps != 0
        if not active.any():
            break
        b[active] -= steps[active, None] * a[active]
    return np.stack([a, b], axis=1)


def _proposals(points: np.ndarray, cfg: Mapping[str, Any]) -> np.ndarray:
    """Reduced bases from pairs of recurring vectors without dense, narrow or degenerate cells: ``(k, 2, 2)``."""
    v = _vectors(points, cfg)
    i, j = np.triu_indices(len(v), 1)
    bases = _reduced(np.stack([v[i], v[j]], axis=1))
    lengths, area = np.hypot(bases[..., 0], bases[..., 1]), np.abs(np.linalg.det(bases))
    chance = math.pi * float(cfg["on_grid_px"]) ** 2 / np.maximum(area, 1e-9)
    good = (lengths.min(axis=1) >= float(cfg["min_vector_px"])) & (chance <= float(cfg["max_chance"]))
    return bases[good & (area >= math.sin(math.radians(float(cfg["min_angle_deg"]))) * lengths.prod(axis=1))]


def _distance(points: np.ndarray, origin: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest node and its integer index."""
    fraction = (points - origin) @ np.linalg.inv(basis)
    base = np.rint(fraction)
    nodes = base[:, None] + NEIGHBOURS
    d = np.hypot(*(nodes @ basis + origin - points[:, None]).transpose(2, 0, 1))
    best = d.argmin(axis=1)
    rows = np.arange(len(points))
    return d[rows, best], nodes[rows, best]


def _refit(points: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Least-squares origin and basis of points with known node indices, ``None`` if they are degenerate."""
    design = np.column_stack([np.ones(len(index)), index])
    if len(index) < 4 or np.linalg.matrix_rank(design) < 3:
        return None
    solution = np.linalg.lstsq(design, points, rcond=None)[0]
    return solution[0], solution[1:]


def _support(inside: Any, n: int, chance: Any) -> np.ndarray:
    """Signed root of the binomial deviance of ``inside`` hits among ``n`` points against the chance fraction.

    A plain z score would overrate huge cells, where a handful of hits is already far above a tiny chance.
    """
    f, chance = np.asarray(inside, np.float64) / n, np.asarray(chance, np.float64)
    deviance = 2 * n * (xlogy(f, f / chance) + xlogy(1 - f, (1 - f) / (1 - chance)))
    return np.sign(f - chance) * np.sqrt(np.maximum(deviance, 0.0))


def _strongest(points: np.ndarray, bases: np.ndarray, cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    """Origin, basis and support of the best proposal; ties prefer the larger cell, then the first proposal."""
    radius, origins = float(cfg["on_grid_px"]), points[:int(cfg["origins"])]
    x, y = (points[None] - origins[:, None]).reshape(-1, 2).T
    inverse = np.linalg.inv(bases)
    f, g = (x * inverse[:, 0, c, None] + y * inverse[:, 1, c, None] for c in (0, 1))
    f, g = f - np.rint(f), g - np.rint(g)
    u, w = (f * bases[:, 0, c, None] + g * bases[:, 1, c, None] for c in (0, 1))
    inside = (u * u + w * w <= radius**2).reshape(len(bases), len(origins), len(points)).sum(axis=2)
    area = np.abs(np.linalg.det(bases))
    z = _support(inside, len(points), (math.pi * radius**2 / area)[:, None])
    k, o = np.unravel_index(np.lexsort((np.arange(z.size), -np.repeat(area, len(origins)).round(6),
                                        -z.ravel().round(9)))[0], z.shape)
    return origins[o], bases[k], float(z[k, o])


def _best(points: np.ndarray, cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Best-supported translated lattice of some points, refined by least squares; ``None`` without one."""
    bases = _proposals(points, cfg)
    if not len(bases):
        return None
    origin, basis, z = _strongest(points, bases, cfg)
    area = abs(np.linalg.det(basis))
    for _ in range(3):
        d, index = _distance(points, origin, basis)
        on = d <= float(cfg["on_grid_px"])
        solved = _refit(points[on], index[on])
        if solved is None or abs(np.linalg.det(solved[1])) < 0.8 * area:
            return None
        origin, basis = solved
    return origin, basis, z


def fit_lattice(points: np.ndarray, scores: np.ndarray, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fit of one frame from its detections in rank order; ``reason`` is ``ok`` or why there is none.

    ``anchors`` are the rows used, ``cross`` their distance to a lattice refitted without their half.

    .. code-block:: python

        fit_lattice(np.random.default_rng(0).uniform(10, 240, (60, 2)), np.ones(60), cfg)["reason"]    # no fit
    """
    points, scores = np.asarray(points, np.float64).reshape(-1, 2), np.asarray(scores, np.float64)
    rows = _anchors(points, scores, cfg)
    out: dict[str, Any] = {"reason": "ok", "anchors": rows, "n_anchors": len(rows)}
    if len(rows) < int(cfg["min_anchors"]):
        return out | {"reason": "too_few_anchors"}
    p, radius = points[rows], float(cfg["on_grid_px"])
    fitted, held = p[::2], p[1::2]
    best = _best(fitted, cfg)
    if best is None:
        return out | {"reason": "no_admissible_basis"}
    origin, basis, z = best
    chance = math.pi * radius**2 / abs(np.linalg.det(basis))
    inside = int((_distance(held, origin, basis)[0] <= radius).sum())
    out |= {"support_z": z, "heldout_fraction": inside / len(held), "chance": chance,
            "heldout_z": float(_support(inside, len(held), chance))}
    if z < float(cfg["min_support_z"]):
        return out | {"reason": "weak_support"}
    if out["heldout_fraction"] < float(cfg["min_heldout_fraction"]) or out["heldout_z"] < float(cfg["min_support_z"]):
        return out | {"reason": "heldout_not_predicted"}
    distance, index = _distance(p, origin, basis)
    on = distance <= radius
    # A second domain: the points this lattice misses follow another lattice of their own.
    if (~on).sum() >= int(cfg["second_domain_points"]):
        other = _best(p[~on], cfg)
        if other is not None and other[2] >= float(cfg["min_support_z"]):
            share = (_distance(p[~on], other[0], other[1])[0] <= radius).mean()
            if share >= float(cfg["second_domain_fraction"]):
                return out | {"reason": "second_domain"}
    solved = _refit(p[on], index[on])
    if solved is None:
        return out | {"reason": "degenerate"}
    origin, basis = solved[0], _reduced(solved[1][None])[0]
    distance, index = _distance(p, origin, basis)
    rms = float(np.sqrt((distance[on] ** 2).mean()))
    if rms > float(cfg["max_rms_px"]):
        return out | {"reason": "large_residual", "rms": rms}
    cross = distance.copy()
    half = np.arange(len(p)) % 2
    for side in (0, 1):
        solved = _refit(p[on & (half != side)], index[on & (half != side)])
        if solved is not None:
            cross[half == side] = _distance(p[half == side], *solved)[0]
    return out | {"origin": origin, "basis": basis, "rms": rms, "cross": cross,
                  "chance": math.pi * radius**2 / abs(np.linalg.det(basis))}


def node_distance(fit: Mapping[str, Any], points: np.ndarray) -> np.ndarray:
    """Distance of every detection to its nearest node; cross-fitted for the anchors, NaN without a fit.

    .. code-block:: python

        node_distance(fit, points) <= 1.5
    """
    points = np.asarray(points, np.float64).reshape(-1, 2)
    if fit["reason"] != "ok":
        return np.full(len(points), np.nan)
    out = _distance(points, fit["origin"], fit["basis"])[0]
    out[fit["anchors"]] = fit["cross"]
    return out
