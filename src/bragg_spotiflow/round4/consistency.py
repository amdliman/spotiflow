"""Cross-angle agreement on reliable common centers: a sparse teacher cache and the location loss it feeds.

The A8 sites of a specimen slice come from one mean map, so a site shared by two angles has the same coordinates in
both.
For a destination frame and one of its sites, a source view is another angle of the same slice in which the site is also
accepted, neither view has an unresolved site near it, and exactly one detection of the frozen parent (above the
parent's
validation cutoff) lies within ``unique_px`` of it while no other accepted site lies within ``unique_px`` of that
detection. The source with the highest heatmap score wins (ties: smaller angle, then the earlier site). Only the
source's sub-pixel position is used, never its brightness or confidence.

The student's location is the softmax-weighted mean of the pixels of a 5 x 5 window around the shared reference: valid
pixels of the destination (geometry, not unresolved) that are strictly nearest to this reference. This is consistency
between views of the training set, not independent supervision.

.. code-block:: python

    cache, record = build_teacher(train_labels, triplets, maxima, threshold, cfg)
    loss = consistency_loss(out["heatmaps"][0], batch, n_supported, beta=0.5, temperature=1.0)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.targets import SHAPE

WINDOW = 5
REASONS = ("supported", "no_source_site", "unresolved_near_site", "no_unique_detection", "anchor_invalid",
           "window_too_small")


def window_offsets(window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Row and column offsets of the window pixels in row-major order.

    .. code-block:: python

        dr, dc = window_offsets()       # 25 offsets from (-2, -2) to (2, 2)
    """
    half = window // 2
    dr, dc = np.mgrid[-half:half + 1, -half:half + 1]
    return dr.ravel(), dc.ravel()


def window_mask(centers: np.ndarray, chosen: np.ndarray, valid: np.ndarray, window: int = WINDOW
                ) -> tuple[np.ndarray, np.ndarray]:
    """Anchor pixel and bit mask of the usable window pixels of the chosen centers of one frame.

    A pixel is usable if it is in the image, ``valid`` and strictly nearer to its center than to any other center of the
    frame (ties are excluded). Bit ``k`` belongs to offset ``k`` of :func:`window_offsets`.

    .. code-block:: python

        anchors, mask = window_mask(centers, np.array([0, 3]), valid)
    """
    anchors = np.floor(centers[chosen] + 0.5).astype(np.int64)
    dr, dc = window_offsets(window)
    rows, cols = anchors[:, :1] + dr, anchors[:, 1:] + dc
    inside = (rows >= 0) & (rows < SHAPE[0]) & (cols >= 0) & (cols < SHAPE[1])
    usable = inside & valid[np.clip(rows, 0, SHAPE[0] - 1), np.clip(cols, 0, SHAPE[1] - 1)]
    pixels = np.stack([rows, cols], axis=-1).reshape(-1, 2).astype(np.float64)
    if len(centers) > 1:
        distance, nearest = cKDTree(centers).query(pixels, k=2)
        own = nearest[:, 0].reshape(rows.shape) == chosen[:, None]
        own &= (distance[:, 1] - distance[:, 0]).reshape(rows.shape) > 1e-9
        usable &= own
    bits = (usable.astype(np.int64) << np.arange(window**2)).sum(axis=1)
    return anchors, bits


def _near(points: np.ndarray, sites: np.ndarray, radius: float) -> np.ndarray:
    """Whether each point has a site within ``radius`` (inclusive)."""
    if not len(points) or not len(sites):
        return np.zeros(len(points), bool)
    return np.isfinite(cKDTree(sites).query(points, k=1, distance_upper_bound=np.nextafter(radius, np.inf))[0])


def unique_detections(refs: np.ndarray, detections: np.ndarray, radius: float) -> np.ndarray:
    """Per reference the index of its only detection within ``radius``, if that detection has no other reference there;
    -1 otherwise.

    .. code-block:: python

        unique_detections(np.array([[5.0, 5.0]]), np.array([[5.4, 5.0]]), 1.0)      # [0]
    """
    out = np.full(len(refs), -1, np.int64)
    if not len(refs) or not len(detections):
        return out
    pairs = cKDTree(refs).query_ball_tree(cKDTree(detections), np.nextafter(radius, np.inf))
    per_detection = np.bincount([j for hits in pairs for j in hits], minlength=len(detections))
    for i, hits in enumerate(pairs):
        if len(hits) == 1 and per_detection[hits[0]] == 1:
            out[i] = hits[0]
    return out


def teacher_frame(views: Mapping[int, Mapping[str, np.ndarray]], destination: int, geometry: np.ndarray,
                  ignored: np.ndarray, cfg: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Consistency targets of one destination view of a triplet and the outcome code of every destination site.

    ``views[angle]`` holds ``refs`` (n, 2), ``unresolved`` (k, 2), ``det`` (m, 2) and ``score`` (m) of that angle;
    ``geometry`` and ``ignored`` are the masks of the destination.

    .. code-block:: python

        targets, reason = teacher_frame(views, 2, geometric_mask(2.0), ignored, s.r4["consistency"])
    """
    here = views[destination]
    refs = np.asarray(here["refs"], np.float64).reshape(-1, 2)
    n = len(refs)
    reason = np.full(n, REASONS.index("no_source_site"), np.int8)
    best_score = np.full(n, -np.inf)
    target = np.zeros((n, 2))
    source = np.zeros(n, np.int8)
    ambiguous_here = _near(refs, here["unresolved"], float(cfg["ignore_radius_px"]))
    reason[ambiguous_here] = REASONS.index("unresolved_near_site")
    keys = {(float(r), float(c)): i for i, (r, c) in enumerate(refs)}
    # Smaller source angle first: a later equal score never replaces an earlier one.
    for angle in sorted(a for a in views if a != destination):
        view = views[angle]
        theirs = np.asarray(view["refs"], np.float64).reshape(-1, 2)
        mine = np.array([keys.get((float(r), float(c)), -1) for r, c in theirs], np.int64)
        shared = mine >= 0
        if not shared.any():
            continue
        ambiguous_there = _near(theirs, view["unresolved"], float(cfg["ignore_radius_px"]))
        match = unique_detections(theirs, view["det"], float(cfg["unique_px"]))
        for j in np.flatnonzero(shared):
            i = mine[j]
            if ambiguous_here[i]:
                continue
            if ambiguous_there[j]:
                if reason[i] == REASONS.index("no_source_site"):
                    reason[i] = REASONS.index("unresolved_near_site")
                continue
            if match[j] < 0:
                if reason[i] != REASONS.index("supported"):
                    reason[i] = REASONS.index("no_unique_detection")
                continue
            score = float(view["score"][match[j]])
            if score > best_score[i]:
                best_score[i], target[i], source[i] = score, view["det"][match[j]], angle
                reason[i] = REASONS.index("supported")
    chosen = np.flatnonzero(reason == REASONS.index("supported"))
    anchors, bits = window_mask(refs, chosen, geometry & ~ignored, int(cfg["window"]))
    centre = (int(cfg["window"]) ** 2) // 2
    anchor_ok = (bits >> centre) & 1 == 1
    count = sum((bits >> k) & 1 for k in range(int(cfg["window"]) ** 2))
    reason[chosen[~anchor_ok]] = REASONS.index("anchor_invalid")
    reason[chosen[anchor_ok & (count < 2)]] = REASONS.index("window_too_small")
    keep = anchor_ok & (count >= 2)
    ids = chosen[keep]
    return {"ref": anchors[keep].astype(np.int16), "target": target[ids].astype(np.float32), "mask": bits[keep],
            "source": source[ids], "score": best_score[ids].astype(np.float32), "ordinal": ids.astype(np.int32),
            "error": (target[ids] - refs[ids]).astype(np.float32)}, reason


def _teacher_chunk(job: tuple[Any, ...]) -> list[tuple[int, dict[str, np.ndarray], np.ndarray]]:
    triplets, views, alphas, ignored, cfg = job
    out = []
    for row, per_view, masks in zip(triplets, views, ignored, strict=True):
        named = dict(zip(alphas, per_view, strict=True))
        for k, angle in enumerate(alphas):
            bits = np.unpackbits(masks[k], axis=1).astype(bool)
            out.append((int(row[k]), *teacher_frame(named, angle, geometric_mask(float(angle)), bits, cfg)))
    return out


def build_teacher(labels: Any, triplets: np.ndarray, maxima: pd.DataFrame, threshold: float, cfg: Mapping[str, Any],
                  pool: Executor | None = None, angles: Sequence[int] = (1, 2, 4), chunk: int = 200
                  ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The sparse cache of a split: per frame (in split order) its consistency targets, plus support counts.

    ``maxima`` are the parent's maxima on the split (``frame`` = split position). Only detections with a score at or
    above ``threshold`` act as sources.

    .. code-block:: python

        cache, record = build_teacher(train_labels, triplet_positions(frames), maxima, cutoff, s.r4["consistency"])
    """
    n = len(labels.frames)
    if (triplets < 0).any():
        raise ValueError("consistency needs complete triplets")
    kept = maxima[(maxima["score"] >= threshold)]
    kept = kept.sort_values(["frame", "site"], kind="stable")
    bounds = np.searchsorted(kept["frame"].to_numpy(), np.arange(n + 1))
    position = kept[["row", "col"]].to_numpy(np.float64)
    score = kept["score"].to_numpy(np.float64)
    offsets = {k: np.asarray(labels.cache.array(f"{k}_offsets")) for k in ("peak", "unresolved")}
    rc = {k: np.asarray(labels.cache.array(f"{k}_rc"), np.float64) for k in ("peak", "unresolved")}
    ignore_bits = labels.cache.array("ignore_bits")

    def view(i: int) -> dict[str, np.ndarray]:
        out = {name: rc[kind][offsets[kind][i]:offsets[kind][i + 1]]
               for name, kind in (("refs", "peak"), ("unresolved", "unresolved"))}
        return out | {"det": position[bounds[i]:bounds[i + 1]], "score": score[bounds[i]:bounds[i + 1]]}

    def job(a: int) -> tuple[Any, ...]:
        rows = triplets[a:a + chunk]
        return (rows, [[view(int(i)) for i in row] for row in rows], tuple(angles),
                [np.stack([np.asarray(ignore_bits[int(i)]) for i in row]) for row in rows], dict(cfg))

    jobs = (job(a) for a in range(0, len(triplets), chunk))
    per: list[dict[str, np.ndarray] | None] = [None] * n
    reasons: list[np.ndarray] = []
    for part in (pool.map(_teacher_chunk, jobs) if pool else map(_teacher_chunk, jobs)):
        for i, targets, reason in part:
            per[i] = targets
            reasons.append(reason)
    count = np.array([0 if p is None else len(p["ref"]) for p in per])
    cache = {"offsets": np.r_[0, np.cumsum(count)].astype(np.int64)}
    for key in ("ref", "target", "mask", "source", "score", "ordinal", "error"):
        cache[key] = np.concatenate([p[key] for p in per if p is not None])
    return cache, teacher_record(labels, cache, np.concatenate(reasons), threshold)


def teacher_record(labels: Any, cache: Mapping[str, np.ndarray], codes: np.ndarray, threshold: float
                   ) -> dict[str, Any]:
    """Support by angle and strength quarter, chosen source angles, skip reasons and center errors against A8.

    .. code-block:: python

        record["support"]["supported_fraction"], record["center_error_px"]["median"]
    """
    n = len(labels.frames)
    offsets = np.asarray(labels.cache.array("peak_offsets"))
    strength = np.asarray(labels.cache.array("peak_strength"), np.float64)
    frame = np.repeat(np.arange(n), np.diff(cache["offsets"]))
    supported = np.zeros(len(strength), bool)
    supported[offsets[frame] + cache["ordinal"]] = True
    # Strength rank within each frame with the project's rounding and tie rules.
    of_ref = np.repeat(np.arange(n), np.diff(offsets))
    ordinal = np.arange(len(strength)) - offsets[of_ref]
    order = np.lexsort((ordinal, -strength, of_ref))
    rank = np.empty(len(strength), np.int64)
    rank[order] = np.arange(len(strength)) - offsets[of_ref[order]]
    percentile = (rank + 0.5) / np.maximum(np.diff(offsets)[of_ref], 1)
    quarter = np.clip(np.ceil(percentile * 4).astype(np.int64), 1, 4)
    alpha = labels.frames["alpha_mrad"].to_numpy()[of_ref]
    by_angle = {str(int(a)): {"sites": int((alpha == a).sum()), "supported": int(supported[alpha == a].sum())}
                for a in np.unique(alpha)}
    by_quarter = {str(q): {"sites": int((quarter == q).sum()), "supported": int(supported[quarter == q].sum())}
                  for q in range(1, 5)}
    error = np.hypot(*cache["error"].T) if len(cache["error"]) else np.zeros(0)
    return {"threshold": float(threshold), "targets": int(cache["offsets"][-1]), "frames": n,
            "frames_with_targets": int((np.diff(cache["offsets"]) > 0).sum()),
            "support": {"supported_fraction": float(supported.mean()) if len(supported) else 0.0,
                        "by_angle": by_angle, "by_strength_quarter": by_quarter},
            "source_angle": {str(int(a)): int(k) for a, k in zip(*np.unique(cache["source"], return_counts=True),
                                                                   strict=True)},
            "reasons": {name: int((codes == i).sum()) for i, name in enumerate(REASONS)},
            "center_error_px": {"mean": float(error.mean()) if len(error) else None,
                                "median": float(np.median(error)) if len(error) else None,
                                "p95": float(np.percentile(error, 95)) if len(error) else None},
            "note": "consistency between training views of the same simulated slice; not independent supervision"}


def consistency_loss(logits: torch.Tensor, batch: Mapping[str, torch.Tensor], n: float, beta: float,
                     temperature: float, window: int = WINDOW) -> torch.Tensor:
    """Smooth L1 between the windowed soft-argmax location and the frozen source location, mean over coordinates,
    summed over centers and divided by ``n`` (the supported centers of the effective batch).

    ``logits`` are the finest heatmap logits ``(B, 1, H, W)``. Zero support gives zero.

    .. code-block:: python

        consistency_loss(out["heatmaps"][0], batch, float(len(batch["cons_ref"])), 0.5, 1.0)
    """
    ref = batch.get("cons_ref")
    if ref is None or not len(ref) or n <= 0:
        return logits.sum() * 0.0
    height, width = logits.shape[-2:]
    half = window // 2
    offsets = torch.arange(-half, half + 1, device=ref.device)
    dr = offsets.repeat_interleave(window)
    dc = offsets.repeat(window)
    rows, cols = ref[:, :1] + dr, ref[:, 1:] + dc
    valid = ((batch["cons_mask"][:, None] >> torch.arange(window**2, device=ref.device)) & 1).bool()
    flat = (batch["cons_batch"][:, None] * height + rows.clamp(0, height - 1)) * width + cols.clamp(0, width - 1)
    z = logits[:, 0].float().reshape(-1)[flat] / temperature
    p = torch.softmax(z.masked_fill(~valid, float("-inf")), dim=1)
    location = torch.stack([(p * rows).sum(1), (p * cols).sum(1)], dim=1)
    per = F.smooth_l1_loss(location, batch["cons_target"].to(location.dtype), beta=beta, reduction="none")
    return per.mean(dim=1).sum() / n
