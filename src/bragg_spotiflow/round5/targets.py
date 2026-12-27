"""Finest heatmap targets with a width per site (A1, A2).

The value at pixel ``x`` is ``max_i exp(-|x - p_i|^2 / (2 sigma_i^2))`` over all accepted centers at their subpixel
positions. Each site is evaluated in a 13 x 13 window around its nearest pixel; the largest value left out is below
``exp(-5.5^2 / 2) = 2.7e-7`` for the widest site (sigma 1).

.. code-block:: python

    fine_target(points, site_widths(points, {"width": 0.75}))
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from bragg_spotiflow.targets import SHAPE

REACH = 6


def site_widths(points: np.ndarray, spec: Mapping[str, Any]) -> np.ndarray:
    """Width of every site in pixels: fixed, or ``clip(d / divisor, minimum, maximum)`` from the nearest other site.

    .. code-block:: python

        site_widths(np.array([[10., 10.], [10., 13.]]), {"width": "adaptive", "divisor": 4, "minimum": 0.6,
                                                         "maximum": 1.0})      # [0.75, 0.75]
    """
    n = len(points)
    if spec["width"] != "adaptive":
        return np.full(n, float(spec["width"]))
    if n < 2:
        return np.full(n, float(spec["maximum"]))
    nearest = cKDTree(points).query(points, k=2)[0][:, 1]
    return np.clip(nearest / float(spec["divisor"]), float(spec["minimum"]), float(spec["maximum"]))


def fine_target(points: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``(256, 256)`` float32 target of the finest level.

    .. code-block:: python

        fine_target(np.array([[60.5, 70.0]]), np.array([0.75]))[60, 70]       # exp(-0.25 / 1.125) = 0.80
    """
    if not len(points):
        return np.zeros(SHAPE, np.float32)
    pts, two = np.asarray(points, np.float64), 2.0 * np.asarray(sigma, np.float64)[:, None] ** 2
    offsets = np.arange(-REACH, REACH + 1)
    rows = np.rint(pts[:, 0]).astype(np.int64)[:, None] + offsets
    cols = np.rint(pts[:, 1]).astype(np.int64)[:, None] + offsets
    down = np.exp(-(rows - pts[:, :1]) ** 2 / two)
    across = np.exp(-(cols - pts[:, 1:]) ** 2 / two)
    # A margin around the frame takes the parts of the windows that lie outside it.
    out = np.zeros((SHAPE[0] + 2 * REACH + 2, SHAPE[1] + 2 * REACH + 2))
    np.maximum.at(out, (rows[:, :, None] + REACH, cols[:, None, :] + REACH), down[:, :, None] * across[:, None, :])
    return out[REACH:REACH + SHAPE[0], REACH:REACH + SHAPE[1]].astype(np.float32)
