"""Decoding with candidate lineage and the mutually exclusive reasons why a reference was missed.

Decoding is v2's :func:`bragg_spotiflow.decode.decode_frame` unchanged. In addition, every raw local maximum is kept
with the survivor that suppressed it, and the strength map is sampled at the refined positions.

Miss categories at a cutoff, for an unmatched reference and the match radius (first that applies):

1. ``competition``: a refined candidate at or above the cutoff lies within the radius (it matched another reference);
2. ``below_threshold``: refined candidates lie within the radius, all below the cutoff;
3. ``displaced_by_refinement``: a surviving anchor lies within the radius, but its refined position does not;
4. ``suppressed_by_nms``: only maxima removed by the 3 px suppression lie within the radius;
5. ``no_raw_maximum``: the logit map has no local maximum within the radius.

.. code-block:: python

    cand, raw = decode_lineage(logit, flow, u, geometric_mask(2.0), opts)
    reasons = miss_reasons(ref_rc, matched, cand_rc, cand_logit, raw_rc, raw_kept, cutoff=0.0, radius=2.0)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.decode import decode_frame, local_maxima_sites
from bragg_spotiflow.labels import geometric_mask

MISS_REASONS = ("no_raw_maximum", "suppressed_by_nms", "displaced_by_refinement", "below_threshold", "competition")
STAGES = ("raw_maximum", "after_nms", "after_refinement", "above_threshold", "matched")
RAW_COLUMNS = ("row", "col", "logit", "kept", "suppressor")


def bilinear(image: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear values of one image at ``(row, col)`` points, clamped to the grid (same convention as training).

    .. code-block:: python

        bilinear(np.arange(4.0).reshape(2, 2), np.array([0.5]), np.array([0.5]))   # [1.5]
    """
    h, w = image.shape
    r, c = np.clip(np.asarray(rows, np.float64), 0, h - 1), np.clip(np.asarray(cols, np.float64), 0, w - 1)
    r0, c0 = np.minimum(np.floor(r), h - 2).astype(int), np.minimum(np.floor(c), w - 2).astype(int)
    fr, fc = r - r0, c - c0
    a = image.astype(np.float64, copy=False)
    return (a[r0, c0] * (1 - fr) * (1 - fc) + a[r0 + 1, c0] * fr * (1 - fc) + a[r0, c0 + 1] * (1 - fr) * fc
            + a[r0 + 1, c0 + 1] * fr * fc)


def decode_lineage(logit: np.ndarray, flow: np.ndarray, u: np.ndarray | None, geometry: np.ndarray,
                   opts: Mapping[str, float], lineage: bool = True) -> tuple[dict[str, np.ndarray], dict]:
    """v2 candidates (plus ``u_hat``) and, with ``lineage``, every raw maximum with its suppressor's rank (-1: kept).

    .. code-block:: python

        cand, raw = decode_lineage(logit, flow, None, geometric_mask(1.0), {"nms": 3.0, "sigma": 1.0, ...})
    """
    cand = decode_frame(logit, flow, geometry, opts["nms"], opts["sigma"], opts["max_offset"], opts["dup"])
    cand["u_hat"] = (np.full(len(cand["logit"]), np.nan, np.float32) if u is None else
                     bilinear(u, cand["refined_row"], cand["refined_col"]).astype(np.float32))
    if not lineage:
        return cand, {}
    rows, cols, s = local_maxima_sites(logit, geometry)
    kept_id = np.full(logit.shape, -1, np.int32)
    kept_id[cand["anchor_row"], cand["anchor_col"]] = np.arange(len(cand["logit"]))
    kept = kept_id[rows, cols] >= 0
    suppressor = np.full(len(rows), -1, np.int32)
    if (~kept).any():
        anchors = np.column_stack([cand["anchor_row"], cand["anchor_col"]]).astype(np.float64)
        gone = np.column_stack([rows[~kept], cols[~kept]]).astype(np.float64)
        # Survivors are in rank order, so the smallest index within the radius is the strongest suppressor.
        near = cKDTree(anchors).query_ball_point(gone, np.nextafter(opts["nms"], 0))
        suppressor[~kept] = [min(n) for n in near]
    return cand, {"row": rows.astype(np.int16), "col": cols.astype(np.int16), "logit": s.astype(np.float32),
                  "kept": kept, "suppressor": suppressor}


def decode_chunk(args: tuple[Any, ...]) -> list[tuple[dict, dict, np.ndarray]]:
    """Decode a batch of frames (worker): candidates, raw maxima, and ``u`` at the given reference points.

    .. code-block:: python

        decode_chunk((frames, alphas, logits, flows, u_maps, ref_points, opts, True))
    """
    frames, alphas, logits, flows, u_maps, ref_points, opts, lineage = args
    out = []
    for k, f in enumerate(frames):
        u = None if u_maps is None else u_maps[k]
        cand, raw = decode_lineage(logits[k], flows[k], u, geometric_mask(float(alphas[k])), opts, lineage)
        for table in (cand, raw):
            if table:
                table["frame"] = np.full(len(table["logit"]), int(f), np.int32)
        cand["rank"] = np.arange(len(cand["logit"]), dtype=np.int32)
        pts = None if ref_points is None else ref_points[k]
        at_ref = np.empty(0, np.float32) if pts is None or u is None else bilinear(u, pts[:, 0], pts[:, 1])
        out.append((cand, raw, at_ref.astype(np.float32)))
    return out


def concat(parts: list[dict[str, np.ndarray]]) -> pd.DataFrame:
    """One table from per-frame column dictionaries.

    .. code-block:: python

        candidates = concat([c for c, _, _ in results])
    """
    return pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}) if parts else pd.DataFrame()


def _any_within(points: np.ndarray, targets: np.ndarray, radius: float, flag: np.ndarray | None = None) -> np.ndarray:
    """For each target: is any (flagged) point within ``radius`` (inclusive)?"""
    if flag is not None:
        points = points[flag]
    if not len(points) or not len(targets):
        return np.zeros(len(targets), bool)
    return cKDTree(points).query(targets, distance_upper_bound=np.nextafter(radius, np.inf))[0] <= radius


def reference_stages(ref: np.ndarray, matched: np.ndarray, cand: np.ndarray, anchors: np.ndarray, above: np.ndarray,
                     raw: np.ndarray | None, radius: float) -> dict[str, np.ndarray]:
    """Per reference: is it covered by a raw maximum, a surviving anchor, a refined candidate, one above the cutoff,
    and is it matched. ``raw`` may be ``None`` (saved v2 tables hold survivors only); then ``raw_maximum`` is absent.

    .. code-block:: python

        reference_stages(ref, matched, cand_rc, anchor_rc, logit >= t, raw_rc, 2.0)["after_nms"]
    """
    out = {} if raw is None else {"raw_maximum": _any_within(raw, ref, radius)}
    return out | {"after_nms": _any_within(anchors, ref, radius), "after_refinement": _any_within(cand, ref, radius),
                  "above_threshold": _any_within(cand, ref, radius, above), "matched": np.asarray(matched, bool)}


def reasons_from_stages(stages: Mapping[str, np.ndarray]) -> np.ndarray:
    """Exactly one reason per reference (``matched`` or one of :data:`MISS_REASONS`).

    Without raw maxima (v2 tables), references with neither a refined candidate nor a surviving anchor nearby are
    ``no_candidate_unresolved``.

    .. code-block:: python

        reasons_from_stages(reference_stages(...))
    """
    has_raw = "raw_maximum" in stages
    last = np.where(stages["raw_maximum"], "suppressed_by_nms", "no_raw_maximum") if has_raw else np.full(
        len(stages["matched"]), "no_candidate_unresolved")
    return np.select([stages["matched"], stages["above_threshold"], stages["after_refinement"], stages["after_nms"]],
                     ["matched", "competition", "below_threshold", "displaced_by_refinement"], default=last)
