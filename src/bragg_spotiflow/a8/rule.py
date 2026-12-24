"""The A8 labeling rule on the mean of three native ``dataPots`` planes (no other image is ever an input).

One specimen and thickness has one map at each of 1, 2 and 4 mrad. The rule, with the values of ``configs/a8.yaml``:

1. Mean of the three planes in float64, stored as float32.
2. A7's candidate finder (py4DSTEM maxima, Gaussian σ = 0.5 px, polynomial refinement, 2 px border) at 1 px spacing.
3. Discovery region: refined center strictly outside the 1 mrad beam exclusion and at least 2 px from the edge.
4. A7's score ``z`` (3-7 px ring) and strength ``I_G`` on the smoothed mean.
5. The nearest strictly brighter candidate with ``z >= 5`` (brightness = smoothed value at the nearest pixel). Within
   5 px, the dip is the fall from the candidate to the lowest interior pixel of the straight pixel path between both,
   in units of the candidate's ring spread; a path without interior pixels has dip 0.
6. Peak: ``z >= 5`` and no such neighbor within 5 px, or dip > 2. Unresolved: ``3 <= z < 5`` (score) or ``z >= 5`` with
   dip <= 2 (prominence). Background: ``z < 3``.

Eligibility for one file (its own beam exclusion) is applied afterwards by :func:`eligible_sites`, so the three files of
a specimen share one coordinate list. A7 itself (:mod:`bragg_spotiflow.a7`) is used read-only.

.. code-block:: python

    sites = label_mean(mean_plane([p1, p2, p4]), rule)
    peaks = sites[(sites.label == PEAK) & eligible_sites(sites.row, sites.col, 4)]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from py4DSTEM.preprocess.utils import get_maxima_2D
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow.labels import geometric_mask

ANGLES = (1, 2, 4)
BACKGROUND, UNRESOLVED, PEAK = 0, 1, 2
LABELS = {BACKGROUND: "background", UNRESOLVED: "unresolved", PEAK: "peak"}
REASONS = {0: "score_below_3", 1: "score_3_to_5", 2: "shoulder_dip_at_most_2", 3: "no_brighter_neighbor_within_5px",
           4: "dip_above_2"}
# The study replaces an infinite score (flat ring) by this finite value; kept so that tables hold plain numbers.
FLAT_RING_SCORE = 1e6
SITE_COLUMNS = ["row", "col", "pixel_row", "pixel_col", "radius_px", "z", "I_G", "height", "ring_median",
                "ring_spread", "neighbor", "separation_px", "dip", "label", "reason"]


def mean_plane(planes: Sequence[np.ndarray]) -> np.ndarray:
    """Mean of the 1, 2 and 4 mrad planes: float64 sum in that order, divided by three, then float32.

    .. code-block:: python

        mean = mean_plane([pots_1mrad, pots_2mrad, pots_4mrad])
    """
    if len(planes) != len(ANGLES):
        raise ValueError("the mean needs exactly one plane per angle")
    first, second, third = planes
    return np.ascontiguousarray(((first.astype(np.float64) + second + third) / 3).astype(np.float32))


def smooth(plane: np.ndarray) -> np.ndarray:
    """A7's smoothed copy (Gaussian σ = 0.5 px) of an unsmoothed float32 plane.

    .. code-block:: python

        blur = smooth(mean)
    """
    return gaussian_filter(plane, sigma=a7.MAXIMA_OPTIONS["sigma"])


def nearest_pixels(rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integer pixels of refined centers with A7's rounding (``np.rint``: exact halves go to the even pixel).

    .. code-block:: python

        nearest_pixels(np.array([10.5]), np.array([11.5]))   # (array([10]), array([12]))
    """
    return np.rint(rows).astype(np.int64), np.rint(cols).astype(np.int64)


def eligible_sites(rows: np.ndarray, cols: np.ndarray, alpha_mrad: float) -> np.ndarray:
    """A7's geometry for one file: radius strictly above its beam exclusion and refined edge distance >= 2 px.

    .. code-block:: python

        keep = eligible_sites(sites.row, sites.col, 4)
    """
    rows, cols = np.asarray(rows, dtype=np.float64), np.asarray(cols, dtype=np.float64)
    return a7.accepted_sites(rows, cols, np.full(len(rows), a7.Z_MIN), a7.direct_beam_radius_px(float(alpha_mrad)))


def brighter_neighbor(points: np.ndarray, height: np.ndarray, qualifies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every site the nearest qualifying site with a strictly larger height (-1, inf if none).

    Equal distances go to the earlier site. Equal heights never qualify, so neither of two equal sites demotes the
    other.

    .. code-block:: python

        neighbor, separation = brighter_neighbor(points, height, z >= 5)
    """
    pool = np.flatnonzero(qualifies)
    if not len(points) or not len(pool):
        return np.full(len(points), -1, np.int64), np.full(len(points), np.inf)
    d = np.hypot(points[:, None, 0] - points[None, pool, 0], points[:, None, 1] - points[None, pool, 1])
    d[height[:, None] >= height[None, pool]] = np.inf
    j = d.argmin(axis=1)
    separation = d[np.arange(len(points)), j]
    return np.where(np.isfinite(separation), pool[j], -1), separation


def interior_path(start: tuple[int, int], end: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixels strictly between two pixels on the straight line, one per step of the longer axis, rounded.

    .. code-block:: python

        interior_path((0, 0), (0, 3))   # (array([0, 0]), array([1, 2]))
    """
    dr, dc = end[0] - start[0], end[1] - start[1]
    n = max(abs(dr), abs(dc))
    t = np.arange(1, n)
    return nearest_pixels(start[0] + dr * t / max(n, 1), start[1] + dc * t / max(n, 1))


def path_dip(blur: np.ndarray, start: tuple[int, int], end: tuple[int, int], spread: float) -> float:
    """Fall from ``start`` to the lowest interior pixel of the path to ``end``, in units of ``spread``.

    A path without interior pixels gives 0 and a zero spread gives infinity (both as in the study).

    .. code-block:: python

        path_dip(blur, (60, 60), (60, 64), spread=0.4)
    """
    rows, cols = interior_path(start, end)
    if not len(rows):
        return 0.0
    fall = float(blur[start]) - float(blur[rows, cols].min())
    return fall / spread if spread > 0 else math.inf


def classify(z: np.ndarray, separation: np.ndarray, dip: np.ndarray, rule: Mapping[str, Any]
             ) -> tuple[np.ndarray, np.ndarray]:
    """Label (:data:`LABELS`) and reason (:data:`REASONS`) of every candidate.

    .. code-block:: python

        label, reason = classify(np.array([5.0]), np.array([4.0]), np.array([2.0]), rule)   # unresolved, shoulder
    """
    near = separation <= rule["prominence_within_px"]
    shoulder = near & ~(dip > rule["min_dip"])
    strong = z >= rule["peak_z"]
    reason = np.select([strong & shoulder, strong & near, strong, z >= rule["unresolved_z"]], [2, 4, 3, 1], 0)
    label = np.array([BACKGROUND, UNRESOLVED, UNRESOLVED, PEAK, PEAK])[reason]
    return label.astype(np.int8), reason.astype(np.int8)


def label_mean(mean: np.ndarray, rule: Mapping[str, Any]) -> pd.DataFrame:
    """Every candidate of the discovery region with its measurements and class, in py4DSTEM order (brightest first).

    Parameters
    ----------
    mean : np.ndarray
        Unsmoothed float32 mean plane (:func:`mean_plane`); not modified.
    rule : Mapping[str, Any]
        The ``rule`` block of ``configs/a8.yaml``.

    Returns
    -------
    pd.DataFrame
        :data:`SITE_COLUMNS`. ``neighbor`` is a row index of this table (-1 = none); ``dip`` is NaN where no brighter
        qualifying neighbor lies within ``prominence_within_px``. ``neighbor``, ``separation_px`` and ``dip`` are
        measured for every candidate but only decide candidates with ``z >= peak_z``.

    .. code-block:: python

        sites = label_mean(mean, rule)
        sites.label.value_counts()
    """
    if mean.dtype != np.float32 or mean.shape != a7.SHAPE:
        raise ValueError("A8 needs a 256 × 256 float32 mean plane")
    # A7's options with the closer spacing, passed as a copy: the module-level dictionary keeps its 3 px.
    found = get_maxima_2D(mean, **(a7.MAXIMA_OPTIONS | {"minSpacing": rule["min_spacing_px"]}))
    if len(found) >= a7.MAXIMA_OPTIONS["maxNumPeaks"]:
        raise ValueError("candidate cap reached")
    rows, cols = found["x"].astype(np.float64), found["y"].astype(np.float64)
    keep = eligible_sites(rows, cols, min(ANGLES))
    rows, cols = rows[keep], cols[keep]
    blur = smooth(mean)
    z, strength = a7.significance(blur, rows, cols)
    z = np.where(np.isinf(z), FLAT_RING_SCORE, z)
    pr, pc = nearest_pixels(rows, cols)
    median, spread = a7.ring_statistics(blur, pr, pc)
    height = blur[pr, pc].astype(np.float64)
    neighbor, separation = brighter_neighbor(np.column_stack([rows, cols]), height, z >= rule["peak_z"])
    dip = np.full(len(rows), np.nan)
    for i in np.flatnonzero(separation <= rule["prominence_within_px"]):
        j = neighbor[i]
        dip[i] = path_dip(blur, (pr[i], pc[i]), (pr[j], pc[j]), spread[i])
    label, reason = classify(z, separation, dip, rule)
    if len(np.unique(pr * a7.SHAPE[1] + pc)) != len(pr):
        raise ValueError("two candidates share one pixel, so pixel-based site IDs would collide")
    return pd.DataFrame({"row": rows, "col": cols, "pixel_row": pr, "pixel_col": pc,
                         "radius_px": np.hypot(rows - a7.CENTER[0], cols - a7.CENTER[1]), "z": z, "I_G": strength,
                         "height": height, "ring_median": median, "ring_spread": spread, "neighbor": neighbor,
                         "separation_px": separation, "dip": dip, "label": label, "reason": reason})


def score_at(plane: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """A7's score of one single-angle map at fixed positions (nearest pixel, no search for a maximum).

    .. code-block:: python

        z_1mrad = score_at(pots_1mrad, sites.row, sites.col)
    """
    z, _ = a7.significance(smooth(plane), rows, cols)
    return np.where(np.isinf(z), FLAT_RING_SCORE, z)


@lru_cache(maxsize=8)
def study_geometry(alpha_mrad: float) -> np.ndarray:
    """The study's pixel geometry, kept only to quantify the difference: beam radius reduced by √0.5 px.

    It keeps every pixel that could be the nearest pixel of an eligible refined center. This project's
    :func:`bragg_spotiflow.labels.geometric_mask` applies the strict radius to the pixel center instead.

    .. code-block:: python

        extra = study_geometry(4) & ~geometric_mask(4)
    """
    rows, cols = np.indices(a7.SHAPE)
    edge = np.minimum.reduce([rows, cols, a7.SHAPE[0] - 1 - rows, a7.SHAPE[1] - 1 - cols])
    radius = np.hypot(rows - a7.CENTER[0], cols - a7.CENTER[1])
    return ((radius > a7.direct_beam_radius_px(float(alpha_mrad)) - math.sqrt(0.5))
            & (edge >= a7.MAXIMA_OPTIONS["edgeBoundary"]))


def ignore_mask(peaks: np.ndarray, unresolved: np.ndarray, geometry: np.ndarray, radius_px: float) -> np.ndarray:
    """Pixels left out of the loss: nearest unresolved site within ``radius_px`` and strictly closer than any peak.

    Parameters
    ----------
    peaks, unresolved : np.ndarray
        ``(n, 2)`` refined centers eligible for the file.
    geometry : np.ndarray
        Boolean pixel eligibility; pixels outside it are never part of this mask.

    .. code-block:: python

        mask = ignore_mask(peaks, unresolved, geometric_mask(2), 2.0)
    """
    mask = np.zeros(a7.SHAPE, bool)
    if not len(unresolved):
        return mask
    # Only pixels in a small box around an unresolved site can qualify, so distances are computed for those alone.
    reach = math.ceil(radius_px) + 1
    offsets = np.mgrid[-reach:reach + 1, -reach:reach + 1].reshape(2, -1)
    pr, pc = nearest_pixels(unresolved[:, 0], unresolved[:, 1])
    rr, cc = (pr[:, None] + offsets[0]).ravel(), (pc[:, None] + offsets[1]).ravel()
    inside = (rr >= 0) & (rr < a7.SHAPE[0]) & (cc >= 0) & (cc < a7.SHAPE[1])
    box = np.zeros(a7.SHAPE, bool)
    box[rr[inside], cc[inside]] = True
    pixels = np.argwhere(box & geometry)
    if not len(pixels):
        return mask
    to_unresolved = cKDTree(unresolved).query(pixels)[0]
    to_peak = cKDTree(peaks).query(pixels)[0] if len(peaks) else np.full(len(pixels), np.inf)
    chosen = pixels[(to_unresolved <= radius_px) & (to_unresolved < to_peak)]
    mask[chosen[:, 0], chosen[:, 1]] = True
    return mask


def frame_masks(sites: pd.DataFrame, alpha_mrad: int, radius_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Ignore masks of one file under this project's strict geometry and under the study's geometry.

    .. code-block:: python

        strict, study = frame_masks(sites, 4, 2.0)
    """
    keep = eligible_sites(sites["row"], sites["col"], alpha_mrad)
    label, points = sites["label"].to_numpy(), sites[["row", "col"]].to_numpy(np.float64)
    peaks, unresolved = points[keep & (label == PEAK)], points[keep & (label == UNRESOLVED)]
    # The study's region contains the strict one, so one computation serves both.
    study = ignore_mask(peaks, unresolved, study_geometry(alpha_mrad), radius_px)
    return study & geometric_mask(alpha_mrad), study
