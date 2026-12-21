"""Decode once: every eligible local maximum of the finest logit map, 3-px NMS, stereographic-flow refinement.

Rules (identical for every arm):

1. The acquisition-only geometric mask (beam and border, :func:`bragg_spotiflow.labels.geometric_mask`) is applied
   first: ineligible pixels are set to ``-inf`` so they can neither be candidates nor suppress one.
2. Local maxima: 8-connected maxima of the masked logit map; one representative per plateau (its first pixel in
   row-major order). No probability cutoff, no top-K cap.
3. NMS at the anchor stage, replicating the earlier deterministic rule: visit maxima by descending logit, then row,
   then column; a maximum survives unless it lies strictly within 3 px of an earlier survivor.
4. Refinement with the upstream inverse ``offset = sigma * (y', x') / (1 + z')`` at the anchor pixel (upstream
   ``subpixel_offset`` with radius 0). Offsets longer than sqrt(2) are zeroed (upstream rule); non-finite offsets and
   refined points outside the grid fall back to the anchor. The reason is recorded, the candidate is kept.

Ranking uses the float32 logit; ``confidence = sigmoid(logit)`` is computed in float64 so strong candidates do not
saturate into ties.

.. code-block:: python

    cand = decode_frame(logit, flow, geometric_mask(2.0), nms_radius=3.0, sigma=1.0)
    cand["refined_row"], cand["logit"]
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from skimage.morphology import local_maxima

STATUS = {0: "ok", 1: "offset_longer_than_sqrt2", 2: "nonfinite_offset", 3: "refined_outside_grid"}
CANDIDATE_FIELDS = ("anchor_row", "anchor_col", "logit", "refined_row", "refined_col", "status", "near_duplicate")


def local_maxima_sites(score: np.ndarray, geometry: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plateau-representative local maxima of ``score`` inside ``geometry``, sorted by score desc, row, col.

    .. code-block:: python

        rows, cols, s = local_maxima_sites(logit, geometric_mask(1.0))
    """
    score = np.asarray(score)
    if score.ndim != 2 or geometry.shape != score.shape or geometry.dtype != np.bool_:
        raise ValueError("expected a 2-D score map and a matching Boolean geometry")
    field = np.pad(np.where(geometry, score.astype(np.float64), -np.inf), 1, constant_values=-np.inf)
    maxima = local_maxima(field, connectivity=2, allow_borders=True)[1:-1, 1:-1] & geometry
    if not maxima.any():
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, score.dtype)
    components, _ = label(maxima, structure=np.ones((3, 3), bool))
    sites = np.flatnonzero(maxima)
    _, first = np.unique(components.ravel()[sites], return_index=True)
    rows, cols = np.unravel_index(sites[first], score.shape)
    s = score[rows, cols]
    order = np.lexsort((cols, rows, -s.astype(np.float64)))
    return rows[order].astype(np.int64), cols[order].astype(np.int64), s[order]


def nms(rows: np.ndarray, cols: np.ndarray, shape: tuple[int, int], radius: float) -> np.ndarray:
    """Indices (in the given priority order) of sites not strictly within ``radius`` of an earlier survivor.

    .. code-block:: python

        keep = nms(rows, cols, (256, 256), 3.0)
    """
    h, w = shape
    d = math.ceil(radius)
    yy, xx = np.ogrid[-d:d + 1, -d:d + 1]
    disk = np.hypot(yy, xx) < radius
    blocked = np.zeros((h + 2 * d, w + 2 * d), bool)
    kept = []
    for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist(), strict=True)):
        if not blocked[r + d, c + d]:
            kept.append(i)
            blocked[r:r + 2 * d + 1, c:c + 2 * d + 1] |= disk
    return np.asarray(kept, dtype=np.int64)


def flow_offsets(flow: np.ndarray, rows: np.ndarray, cols: np.ndarray, sigma: float, max_offset: float
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Upstream inverse stereographic offsets ``(dy, dx)`` at anchor pixels, and a status code per site.

    ``flow`` is ``(3, H, W)`` as the model outputs it (``z', y', x'``).

    .. code-block:: python

        off, status = flow_offsets(flow, rows, cols, 1.0, np.sqrt(2))
    """
    z, y, x = (flow[k, rows, cols].astype(np.float64) for k in range(3))
    # Same expression and epsilon as spotiflow.utils.flow_to_vector_2d (computed in float64 here).
    s = sigma / (1.0 + z + 1e-20)
    off = np.stack([y * s, x * s], axis=1)
    status = np.zeros(len(rows), np.int8)
    finite = np.isfinite(off).all(axis=1)
    status[~finite] = 2
    too_long = finite & (np.linalg.norm(np.where(finite[:, None], off, 0), axis=1) > max_offset)
    status[too_long] = 1
    off[~finite | too_long] = 0.0
    return off, status


def decode_frame(logit: np.ndarray, flow: np.ndarray, geometry: np.ndarray, nms_radius: float, sigma: float,
                 max_offset: float = math.sqrt(2.0), near_duplicate_px: float = 1.0) -> dict[str, np.ndarray]:
    """All eligible ranked candidates of one frame (rank order = array order).

    Returns
    -------
    dict[str, np.ndarray]
        :data:`CANDIDATE_FIELDS`: integer anchors, float32 logit, float32 refined coordinates, int8 status
        (:data:`STATUS`) and a near-duplicate flag (refined point within ``near_duplicate_px`` of a higher-ranked one).

    .. code-block:: python

        cand = decode_frame(logit, flow, geometric_mask(4.0), 3.0, 1.0)
    """
    rows, cols, s = local_maxima_sites(logit, geometry)
    keep = nms(rows, cols, logit.shape, nms_radius)
    rows, cols, s = rows[keep], cols[keep], s[keep]
    off, status = flow_offsets(flow, rows, cols, sigma, max_offset)
    ref = np.stack([rows, cols], axis=1).astype(np.float64) + off
    h, w = logit.shape
    outside = (ref[:, 0] < 0) | (ref[:, 0] > h - 1) | (ref[:, 1] < 0) | (ref[:, 1] > w - 1)
    ref[outside] = np.stack([rows, cols], axis=1)[outside]
    status[outside & (status == 0)] = 3
    dup = np.zeros(len(rows), bool)
    if len(rows) > 1:
        pairs = cKDTree(ref).query_pairs(near_duplicate_px, output_type="ndarray")
        if len(pairs):
            dup[pairs.max(axis=1)] = True
    return {"anchor_row": rows.astype(np.int16), "anchor_col": cols.astype(np.int16),
            "logit": s.astype(np.float32), "refined_row": ref[:, 0].astype(np.float32),
            "refined_col": ref[:, 1].astype(np.float32), "status": status, "near_duplicate": dup}


def sigmoid(logit: np.ndarray) -> np.ndarray:
    """Float64 sigmoid used for reported confidences and thresholds.

    .. code-block:: python

        sigmoid(np.array([0.0]))   # [0.5]
    """
    x = np.asarray(logit, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * x))
