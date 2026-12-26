"""Probe-derived geometric coverage: how many direct-beam footprints overlap each pixel (classes 0, 1, 2, >= 3).

The footprint of a vacuum probe is the connected component holding its maximum at ``>= fraction`` of the peak, taken
about its intensity centroid. No circle is fitted and no radius is used. A footprint is placed with its centroid on
every
accepted A8 center: the center minus the sub-pixel part of the centroid is splatted bilinearly and convolved with the
footprint (zero padding, no wrap-around), and the summed coverage ``x`` becomes class ``min(floor(x + 0.5), 3)``. Pixels
touched by the footprint of an unresolved site, and pixels outside the frame's evaluation geometry, are ignored
(:data:`IGNORE`). This is a label-derived description of crowding, not a measured intensity or an interference model.

.. code-block:: python

    print_ = footprint(probe, 0.5)
    classes = coverage_classes(centers, unresolved, print_, geometric_mask(2.0))
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from bragg_spotiflow.config import sha256_file, write_json
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.targets import SHAPE

IGNORE = 255
CLASSES = 4


@dataclass(frozen=True)
class Footprint:
    """Binary kernel around the rounded centroid, the sub-pixel part of the centroid and the pixel count.

    .. code-block:: python

        fp = footprint(probe, 0.5)
        fp.kernel.shape, fp.delta, fp.pixels
    """

    kernel: np.ndarray
    delta: tuple[float, float]
    centroid: tuple[float, float]
    pixels: int


def footprint(probe: np.ndarray, fraction: float) -> Footprint:
    """The direct-beam footprint of a measured vacuum probe.

    Raises
    ------
    ValueError
        If the signal is unusable or the component touches the border.

    .. code-block:: python

        footprint(probe, 0.5).pixels      # 69 for the 2 mrad probe
    """
    p = np.asarray(probe, np.float64)
    if not np.isfinite(p).all() or p.min() < 0 or not p.max() > 0:
        raise ValueError("footprint needs a finite, nonnegative probe with a positive maximum")
    labelled, _ = ndimage.label(p >= fraction * p.max(), structure=np.ones((3, 3)))
    component = labelled == labelled[np.unravel_index(int(p.argmax()), p.shape)]
    rows, cols = np.nonzero(component)
    if rows.min() == 0 or cols.min() == 0 or rows.max() == p.shape[0] - 1 or cols.max() == p.shape[1] - 1:
        raise ValueError("the probe footprint touches the border")
    weight = p[rows, cols]
    centre = float((rows * weight).sum() / weight.sum()), float((cols * weight).sum() / weight.sum())
    anchor = int(np.floor(centre[0] + 0.5)), int(np.floor(centre[1] + 0.5))
    half = int(max(np.abs(rows - anchor[0]).max(), np.abs(cols - anchor[1]).max()))
    kernel = np.zeros((2 * half + 1, 2 * half + 1), np.float64)
    kernel[rows - anchor[0] + half, cols - anchor[1] + half] = 1.0
    return Footprint(kernel, (centre[0] - anchor[0], centre[1] - anchor[1]), centre, len(rows))


def coverage_sum(points: np.ndarray, fp: Footprint, shape: tuple[int, int] = SHAPE) -> np.ndarray:
    """Summed coverage of the footprint placed with its centroid on every point (float, before classing).

    The value at pixel ``x`` is ``sum_points sum_corners w * kernel[x - corner]``: a convolution, so an asymmetric
    footprint keeps its orientation.

    .. code-block:: python

        coverage_sum(np.array([[40.0, 50.0]]), fp)[40, 50]       # 1.0
    """
    half = fp.kernel.shape[0] // 2
    pad = half + 2
    height, width = shape[0] + 2 * pad, shape[1] + 2 * pad
    pts = np.asarray(points, np.float64).reshape(-1, 2) - np.asarray(fp.delta) + pad
    out = np.zeros(height * width)
    if len(pts):
        base = np.floor(pts).astype(np.int64)
        frac = pts - base
        dr, dc = np.nonzero(fp.kernel)
        offsets = (dr - half) * width + (dc - half)
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            weight = np.abs(1 - i - frac[:, 0]) * np.abs(1 - j - frac[:, 1])
            row, col = base[:, 0] + i, base[:, 1] + j
            # Points outside the padded canvas cannot reach the image.
            inside = (row >= half) & (row < height - half) & (col >= half) & (col < width - half) & (weight > 0)
            flat = (row[inside] * width + col[inside])[:, None] + offsets[None]
            out += np.bincount(flat.ravel(), np.repeat(weight[inside], len(offsets)), height * width)
    return out.reshape(height, width)[pad:pad + shape[0], pad:pad + shape[1]]


def coverage_classes(points: np.ndarray, unresolved: np.ndarray, fp: Footprint, geometry: np.ndarray) -> np.ndarray:
    """uint8 class map ``min(floor(sum + 0.5), 3)`` with :data:`IGNORE` outside the geometry and near unresolved sites.

    .. code-block:: python

        coverage_classes(centers, sites, fp, geometric_mask(4.0))
    """
    out = np.minimum(np.floor(coverage_sum(points, fp, geometry.shape) + 0.5), CLASSES - 1).astype(np.uint8)
    if len(unresolved):
        out[coverage_sum(unresolved, fp, geometry.shape) > 1e-6] = IGNORE
    out[~geometry] = IGNORE
    return out


def _chunk(job: tuple[str, Sequence[int], Sequence[np.ndarray], Sequence[np.ndarray], Sequence[int], np.ndarray,
                      Sequence[Footprint]]) -> np.ndarray:
    path, frames, points, unresolved, alphas, probe, prints = job
    out = np.load(path, mmap_mode="r+")
    count = np.zeros(CLASSES + 1, np.int64)
    for i, p, u, a, k in zip(frames, points, unresolved, alphas, probe, strict=True):
        classes = coverage_classes(p, u, prints[k], geometric_mask(float(a)))
        out[i] = classes
        count += np.bincount(np.minimum(classes.ravel(), CLASSES), minlength=CLASSES + 1)
    out.flush()
    return count


def build_coverage(folder: Path, split: str, labels: Any, bank: Any, fraction: float, pool: Executor | None,
                   chunk: int = 256) -> dict[str, Any]:
    """Write the class maps of a split to ``<folder>/<split>.npy`` with a JSON record; an existing cache is kept.

    .. code-block:: python

        record = build_coverage(s.layout.cache / "coverage", "train", labels, bank, 0.5, pool)
    """
    path, record = folder / f"{split}.npy", folder / f"{split}.json"
    frames = labels.frames
    prints = [footprint(p, fraction) for p in bank.probes]
    identity = {"split": split, "frames": len(frames), "fraction": fraction, "probes": bank.ids,
                "frame_order_sha256": frame_order_sha256(frames), "label_sha256": labels.cache.record["label_sha256"]}
    if path.is_file() and record.is_file():
        old = json.loads(record.read_text())
        if all(old.get(k) == v for k, v in identity.items()):
            return old
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{split}.tmp.npy"
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(frames), *SHAPE)).flush()
    offsets = {k: np.asarray(labels.cache.array(f"{k}_offsets")) for k in ("peak", "unresolved")}
    rc = {k: np.asarray(labels.cache.array(f"{k}_rc"), np.float64) for k in ("peak", "unresolved")}
    alphas = frames["alpha_mrad"].to_numpy()

    def job(a: int) -> tuple[Any, ...]:
        rows = range(a, min(a + chunk, len(frames)))
        per = {k: [rc[k][offsets[k][i]:offsets[k][i + 1]] for i in rows] for k in rc}
        return (str(tmp), list(rows), per["peak"], per["unresolved"], alphas[rows.start:rows.stop],
                bank.index[rows.start:rows.stop], prints)

    jobs = (job(a) for a in range(0, len(frames), chunk))
    count = np.zeros(CLASSES + 1, np.int64)
    for part in (pool.map(_chunk, jobs) if pool else map(_chunk, jobs)):
        count += part
    tmp.replace(path)
    valid = int(count[:CLASSES].sum())
    out = identity | {
        "pixels_per_class": count[:CLASSES].tolist(), "ignored_pixels": int(count[CLASSES]), "valid_pixels": valid,
        "valid_fraction": valid / max(1, int(count.sum())), "occupancy": (count[:CLASSES] / max(1, valid)).tolist(),
        "footprints": [{"probe": k, "pixels": f.pixels, "centroid": list(f.centroid), "delta": list(f.delta)}
                       for k, f in zip(bank.ids, prints, strict=True)], "sha256": sha256_file(path)}
    write_json(record, out)
    return out


def class_weights(pixels: Sequence[int], max_ratio: float) -> np.ndarray:
    """Inverse square-root frequency, ratio clipped, mean one over the valid train pixels; absent classes get 0.

    .. code-block:: python

        class_weights([9000, 900, 90, 0], 5.0)       # classes 0..2 weighted, class 3 ignored
    """
    n = np.asarray(pixels, np.float64)
    present = n > 0
    if not present.any():
        raise ValueError("no valid coverage pixels")
    w = np.zeros(len(n))
    w[present] = 1.0 / np.sqrt(n[present] / n.sum())
    w[present] = np.minimum(w[present], max_ratio * w[present].min())
    return w / ((n / n.sum()) * w).sum()


def coverage_loss(logits: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, n_valid: float) -> torch.Tensor:
    """Class-weighted cross-entropy over valid pixels, divided by the valid count of the effective batch.

    .. code-block:: python

        coverage_loss(head(features), batch["coverage"], weights, float((batch["coverage"] != 255).sum()))
    """
    if n_valid <= 0:
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="none")
    w = weights[target.clamp(max=CLASSES - 1)] * (target != IGNORE)
    return (ce * w).sum() / n_valid


def confusion(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``(4, 4)`` counts ``[target, prediction]`` over valid pixels.

    .. code-block:: python

        confusion(logits.argmax(1), batch["coverage"])
    """
    keep = target != IGNORE
    return torch.bincount(target[keep] * CLASSES + prediction[keep], minlength=CLASSES**2).reshape(CLASSES, CLASSES)
