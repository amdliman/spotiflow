"""Every raw local maximum of a predicted map, with refined position, strength and suppressor for both NMS settings.

One table per system and frame, so that decoder settings and ranking scores are compared later without new inference.
Nothing is thresholded, capped or dropped here.

- Spotiflow: maxima of the finest logit map, refined with the predicted flow; ``score`` is the logit.
- FCU-Net: maxima of the averaged predicted map under the same beam and border geometry; positions are refined with
  py4DSTEM's native ``multicorr`` method (parabola, then a 16-fold upsampled DFT around the half-pixel position).

``suppressor_<r>`` is the row (within the frame) of the strongest survivor strictly closer than ``r`` px, -1 for a
survivor. Two maxima of the eight-neighbor finder are never adjacent, so ``r = 2`` removes nothing.

.. code-block:: python

    table = spotiflow_maxima(logit, flow, u, geometric_mask(2.0), radii=(2.0, 3.0), sigma=1.0, max_offset=2**0.5)
    kept = select(table, 3.0)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow.decode import flow_offsets, local_maxima_sites, nms
from bragg_spotiflow.round2.lineage import bilinear

UPSAMPLED_REGION = 1.5            # px, the window py4DSTEM's upsampled DFT evaluates


def suppressors(rows: np.ndarray, cols: np.ndarray, radius: float) -> np.ndarray:
    """Index of the strongest survivor that removes each site (sites in rank order); -1 for survivors.

    .. code-block:: python

        suppressors(np.array([10, 12]), np.array([10, 11]), 3.0)   # [-1, 0]
    """
    keep = nms(rows, cols, a7.SHAPE, radius)
    out = np.full(len(rows), -1, np.int32)
    gone = np.setdiff1d(np.arange(len(rows)), keep, assume_unique=True)
    if len(gone):
        points = np.column_stack([rows, cols]).astype(np.float64)
        near = cKDTree(points[keep]).query_ball_point(points[gone], np.nextafter(radius, 0))
        out[gone] = [keep[min(n)] for n in near]
    return out


def _table(rows: np.ndarray, cols: np.ndarray, refined: np.ndarray, status: np.ndarray, radii: Sequence[float],
           **columns: np.ndarray) -> dict[str, np.ndarray]:
    return {"anchor_row": rows.astype(np.int16), "anchor_col": cols.astype(np.int16),
            "row": refined[:, 0].astype(np.float32), "col": refined[:, 1].astype(np.float32),
            "status": status.astype(np.int8), **columns,
            **{f"suppressor_{r:g}": suppressors(rows, cols, r) for r in radii}}


def spotiflow_maxima(logit: np.ndarray, flow: np.ndarray, u: np.ndarray, geometry: np.ndarray,
                     radii: Sequence[float], sigma: float, max_offset: float) -> dict[str, np.ndarray]:
    """All raw maxima of one frame in rank order (logit descending, then row, then column).

    Survivors at 3 px equal :func:`bragg_spotiflow.decode.decode_frame` exactly (tested). ``status`` uses the codes of
    :data:`bragg_spotiflow.decode.STATUS`.

    .. code-block:: python

        table = spotiflow_maxima(logit, flow, u, geometric_mask(1.0), (2.0, 3.0), 1.0, 2**0.5)
    """
    rows, cols, score = local_maxima_sites(logit, geometry)
    offset, status = flow_offsets(flow, rows, cols, sigma, max_offset)
    anchor = np.column_stack([rows, cols]).astype(np.float64)
    refined = anchor + offset
    outside = ((refined < 0) | (refined > np.array(logit.shape) - 1)).any(axis=1)
    refined[outside] = anchor[outside]
    status[outside & (status == 0)] = 3
    table = _table(rows, cols, refined, status, radii, score=score.astype(np.float32))
    table["u_hat"] = bilinear(u, table["row"], table["col"]).astype(np.float32)
    return table


def native_refinement(image: np.ndarray, rows: np.ndarray, cols: np.ndarray, factor: int = 16
                      ) -> tuple[np.ndarray, np.ndarray]:
    """py4DSTEM's ``get_maxima_2D(subpixel="multicorr")`` positions and intensities for many sites at once.

    Same arithmetic as ``py4DSTEM.process.utils.multicorr.upsampled_correlation`` (tested against it), but the row
    transform is computed once per image instead of once per peak.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(n, 2)`` refined positions and the native intensity (bilinear value at the parabolic position).

    .. code-block:: python

        points, amplitude = native_refinement(mean_map, rows, cols)
    """
    n = len(rows)
    if not n:
        return np.empty((0, 2)), np.empty(0)
    a = np.asarray(image, dtype=np.float64)
    here = a[rows, cols]
    points = np.empty((n, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, (before, after) in enumerate(((a[rows - 1, cols], a[rows + 1, cols]),
                                             (a[rows, cols - 1], a[rows, cols + 1]))):
            shift = (after - before) / (4 * here - 2 * after - 2 * before)
            # Flat neighborhoods give 0/0; the site then stays at its pixel.
            points[:, k] = (rows, cols)[k] + np.where(np.isfinite(shift), shift, 0.0)
    amplitude = bilinear(a, points[:, 0], points[:, 1])

    size = a.shape[0]
    span = int(np.ceil(UPSAMPLED_REGION * factor))
    middle = np.trunc(span / 2)
    frequency = np.fft.ifftshift(np.arange(size)) - size // 2
    half = np.round(points * 2) / 2
    # Positions on the upsampled grid at which the window of each peak starts.
    start = np.round(half * factor).astype(np.int64) - int(middle)
    spectrum = np.fft.fft2(a)
    needed, place = np.unique(start[:, :1] + np.arange(span), return_inverse=True)
    phase = 2j * np.pi / (size * factor)
    partial = np.exp(phase * np.outer(needed, frequency)) @ spectrum          # (distinct rows, size)
    place = place.reshape(n, span)
    out = np.empty((n, 2))
    for k in range(0, n, 256):
        part = slice(k, k + 256)
        columns = np.exp(phase * (start[part, 1][:, None, None] + np.arange(span)[None, None])
                         * frequency[None, :, None])                          # (m, size, span)
        window = np.real(partial[place[part]] @ columns)                      # (m, span, span)
        m = len(window)
        top = window.reshape(m, -1).argmax(axis=1)
        i, j = np.unravel_index(top, (span, span))
        inside = (i > 0) & (i < span - 1) & (j > 0) & (j < span - 1)
        ii, jj, idx = np.clip(i, 1, span - 2), np.clip(j, 1, span - 2), np.arange(m)
        peak = window[idx, ii, jj]
        with np.errstate(divide="ignore", invalid="ignore"):
            up, down = window[idx, ii - 1, jj], window[idx, ii + 1, jj]
            left, right = window[idx, ii, jj - 1], window[idx, ii, jj + 1]
            di = (down - up) / (4 * peak - 2 * down - 2 * up)
            dj = (right - left) / (4 * peak - 2 * right - 2 * left)
        usable = inside & np.isfinite(di) & np.isfinite(dj)
        sub = np.column_stack([i - middle + np.where(usable, di, 0.0), j - middle + np.where(usable, dj, 0.0)])
        out[part] = np.round(half[part] * factor) / factor + sub / factor
    return out, amplitude


def fcunet_scores(image: np.ndarray, rows: np.ndarray, cols: np.ndarray, geometry: np.ndarray,
                  floor_fraction: float) -> dict[str, np.ndarray]:
    """The three ranking scores of each maximum, from the predicted map alone.

    - ``height``: value of the averaged map at the maximum.
    - ``relative``: height over the largest value inside the frame's geometry; 0 if that is not positive.
    - ``contrast``: (height - ring median) / (scaled ring MAD + ``floor_fraction`` x frame maximum), with the ring
      3 to 7 px around the maximum; 0 if the denominator is not positive.

    .. code-block:: python

        fcunet_scores(mean_map, rows, cols, geometric_mask(4.0), 1e-3)["contrast"]
    """
    height = image[rows, cols].astype(np.float64)
    top = float(image[geometry].max())
    median, spread = a7.ring_statistics(image, rows, cols) if len(rows) else (np.empty(0), np.empty(0))
    denominator = spread + floor_fraction * max(top, 0.0)
    contrast = np.divide(height - median, denominator, out=np.zeros(len(rows)), where=denominator > 0)
    return {"height": height, "relative": height / top if top > 0 else np.zeros(len(rows)), "contrast": contrast}


def fcunet_maxima(image: np.ndarray, geometry: np.ndarray, radii: Sequence[float], contrast: Mapping[str, float],
                  factor: int = 16) -> dict[str, np.ndarray]:
    """All local maxima of an averaged FCU-Net map in order of height, with scores and native refinement.

    There is no cap, border, spacing or intensity limit. ``status`` is 1 for a site on the edge of the beam mask that is
    no maximum of the unmasked map; it is kept at its pixel. Suppression always follows peak height, the order of the
    released pipeline, whichever score ranks the survivors.

    .. code-block:: python

        fcunet_maxima(mean_map, geometric_mask(2.0), (2.0, 3.0), s.r3["fcunet"]["contrast"])
    """
    if (contrast["inner_px"], contrast["outer_px"]) != (3, 7):
        raise ValueError("the contrast ring is fixed at 3 to 7 px")
    rows, cols, height = local_maxima_sites(image, geometry)
    refined, amplitude = native_refinement(image, rows, cols, factor)
    # Next to the beam mask a site can have a higher masked neighbor. No peak shape is defined there, so it stays at
    # its pixel; the same sites exist for Spotiflow, because both systems use the same geometry.
    slope = np.array([image[r - 1:r + 2, c - 1:c + 2].max() for r, c in zip(rows, cols, strict=True)]) > height
    refined[slope], amplitude[slope] = np.column_stack([rows, cols])[slope], height[slope]
    status = slope.astype(np.int8)
    scores = fcunet_scores(image, rows, cols, geometry, float(contrast["floor_fraction"]))
    return _table(rows, cols, refined, status, radii, amplitude=amplitude.astype(np.float32),
                  **{k: v.astype(np.float32) for k, v in scores.items()})


def near_duplicates(row: np.ndarray, col: np.ndarray, radius: float) -> np.ndarray:
    """Whether a detection lies within ``radius`` (inclusive) of a higher-ranked one; input in rank order.

    .. code-block:: python

        near_duplicates(np.array([5.0, 5.4]), np.array([5.0, 5.0]), 1.0)   # [False, True]
    """
    out = np.zeros(len(row), bool)
    if len(row) > 1:
        pairs = cKDTree(np.column_stack([row, col])).query_pairs(radius, output_type="ndarray")
        out[pairs.max(axis=1)] = True
    return out


def concat_frames(tables: Sequence[dict[str, np.ndarray]], frames: Sequence[int]) -> pd.DataFrame:
    """One table from per-frame columns with the ``frame`` number and the row within the frame (``site``).

    .. code-block:: python

        concat_frames([t0, t1], [0, 1])
    """
    if not tables:
        return pd.DataFrame()
    n = [len(t["anchor_row"]) for t in tables]
    out: dict[str, Any] = {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}
    return pd.DataFrame({"frame": np.repeat(np.asarray(frames, np.int32), n),
                         "site": np.concatenate([np.arange(k, dtype=np.int32) for k in n]), **out})


def select(table: pd.DataFrame, radius: float) -> pd.DataFrame:
    """Survivors of one NMS setting.

    .. code-block:: python

        select(maxima, 2.0)
    """
    return table[table[f"suppressor_{radius:g}"].to_numpy() < 0].reset_index(drop=True)
