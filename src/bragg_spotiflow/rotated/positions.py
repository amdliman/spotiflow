"""Both positions of every candidate of a learned system: where it was found, and where the flow moves it.

A raw position ``q`` is the integer maximum of the heatmap (Spotiflow) or the last continuous estimate of a query (the
center detectors). The flow is read once, at the nearest pixel ``a = rint(q)``, and the refined position is ``a + d``
with the offset ``d = sigma (y', x') / (1 + z')`` of Spotiflow. Adding ``d`` to ``q`` would count the fraction of ``q``
twice. A candidate keeps ``q`` if its flow cannot be used, and ``status`` says why.

Rank, suppression below 2 px and brightness belong to the raw list. Refinement removes, reorders and merges nothing, so
both views hold the same candidates with the same scores.

.. code-block:: python

    table = pd.read_parquet(proposals_path(s, "ordinary", 0, "primary"))
    view(table, "raw")[["row", "col"]], view(table, "refined")[["row", "col"]]
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import a7
from bragg_spotiflow.decode import flow_offsets
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round7.predict import decode_frame
from bragg_spotiflow.roundb.arms import suppress_points

RAW, REFINED = "raw", "refined"
VIEWS = (RAW, REFINED)
STATUS = {0: "refined", 1: "offset_too_long", 2: "flow_not_finite", 3: "outside_grid", 4: "beam_or_border"}
FLOW = ("flow_z", "flow_y", "flow_x")


@functools.lru_cache(maxsize=None)
def _mask(alpha: float) -> np.ndarray:
    return geometric_mask(alpha)


def refine(raw: np.ndarray, anchor: np.ndarray, vectors: np.ndarray, alpha: float, sigma: float, limit: float
           ) -> tuple[np.ndarray, np.ndarray]:
    """Refined positions ``(n, 2)`` and a status of :data:`STATUS` for the candidates of one semiangle.

    ``vectors`` holds the flow ``(z', y', x')`` at each anchor. The arithmetic is that of
    :func:`bragg_spotiflow.decode.flow_offsets`.

    .. code-block:: python

        refine(np.array([[20.3, 40.2]]), np.array([[20, 40]]), vectors, 2.0, 1.0, 2**0.5)[0]
    """
    n = len(raw)
    if not n:
        return np.empty((0, 2)), np.empty(0, np.int8)
    # Seen as a map of n rows and one column, the vectors go through the shared function unchanged.
    offset, status = flow_offsets(np.asarray(vectors).T[:, :, None], np.arange(n), np.zeros(n, np.int64), sigma, limit)
    moved = np.asarray(anchor, np.float64) + offset
    outside = ((moved < 0) | (moved > np.array(a7.SHAPE) - 1)).any(axis=1)
    status[outside & (status == 0)] = 3
    pixel = np.rint(np.where(outside[:, None], 0, moved)).astype(np.int64)
    status[~_mask(float(alpha))[pixel[:, 0], pixel[:, 1]] & (status == 0)] = 4
    return np.where((status == 0)[:, None], moved, np.asarray(raw, np.float64)), status


def _both(table: dict[str, np.ndarray], raw: np.ndarray, vectors: np.ndarray, alpha: float, sigma: float,
          limit: float) -> dict[str, np.ndarray]:
    """The table with both positions; ``row`` and ``col`` are the refined ones."""
    anchor = np.column_stack([table["anchor_row"], table["anchor_col"]])
    moved, status = refine(raw, anchor, vectors, alpha, sigma, limit)
    return table | {"raw_row": raw[:, 0].astype(np.float32), "raw_col": raw[:, 1].astype(np.float32),
                    "row": moved[:, 0].astype(np.float32), "col": moved[:, 1].astype(np.float32), "status": status,
                    **{k: vectors[:, i].astype(np.float32) for i, k in enumerate(FLOW)}}


def map_table(maps: np.ndarray, alpha: float, sigma: float, limit: float) -> dict[str, np.ndarray]:
    """All heatmap maxima of a frame in rank order from its maps ``(logit, z', y', x')``.

    .. code-block:: python

        map_table(np.concatenate([logit[None], flow]), 2.0, 1.0, 2**0.5)["raw_row"]
    """
    table = decode_frame(maps, alpha, sigma, limit)
    raw = np.column_stack([table["anchor_row"], table["anchor_col"]]).astype(np.float64)
    return _both(table, raw, np.column_stack([table[k] for k in FLOW]), alpha, sigma, limit)


def query_table(logit: np.ndarray, center: np.ndarray, vectors: np.ndarray, alpha: float, sigma: float, limit: float
                ) -> dict[str, np.ndarray]:
    """All eligible queries of a frame in rank order; ``vectors`` ``(Q, 3)`` is the flow at the pixel of each query.

    Queries outside the detector, in the beam or in the border are left out, and one less than 2 px from a better one
    is marked, both by the raw positions as in :func:`bragg_spotiflow.roundb.arms.center_table`. ``query`` is the slot
    of the decoder: a name of the candidate that no ranking changes.

    .. code-block:: python

        query_table(logit[0], center[0], vectors[0], 2.0, 1.0, 2**0.5)["row"]
    """
    inside = np.isfinite(center).all(axis=1) & ((center >= 0) & (center <= np.array(a7.SHAPE) - 1)).all(axis=1)
    pixel = np.rint(np.where(inside[:, None], center, 0)).astype(np.int64)
    keep = np.flatnonzero(inside & np.isfinite(logit) & _mask(float(alpha))[pixel[:, 0], pixel[:, 1]])
    order = keep[np.lexsort((center[keep, 1], center[keep, 0], -logit[keep]))]
    raw, at = center[order].astype(np.float64), pixel[order].astype(np.int16)
    table = {"anchor_row": at[:, 0], "anchor_col": at[:, 1], "query": order.astype(np.int32),
             "score": logit[order].astype(np.float32), "suppressor_2": suppress_points(raw[:, 0], raw[:, 1], 2.0)}
    return _both(table, raw, vectors[order], alpha, sigma, limit)


def map_tables(job: tuple[np.ndarray, np.ndarray, float, float]) -> list[dict[str, np.ndarray]]:
    """:func:`map_table` for a batch ``(maps, alphas, sigma, limit)`` (a pool task).

    .. code-block:: python

        map_tables((maps, np.array([1.0, 4.0]), 1.0, 2**0.5))[1]["row"]
    """
    maps, alphas, sigma, limit = job
    return [map_table(m, float(a), sigma, limit) for m, a in zip(maps, alphas, strict=True)]


def query_tables(job: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]
                 ) -> list[dict[str, np.ndarray]]:
    """:func:`query_table` for a batch ``(logits, centers, vectors, alphas, sigma, limit)`` (a pool task).

    .. code-block:: python

        query_tables((logits, centers, vectors, np.array([1.0, 4.0]), 1.0, 2**0.5))[1]["row"]
    """
    *arrays, sigma, limit = job
    return [query_table(z, c, v, float(a), sigma, limit) for z, c, v, a in zip(*arrays, strict=True)]


def complete(table: pd.DataFrame, alphas: np.ndarray, sigma: float, limit: float) -> pd.DataFrame:
    """A proposal table of Round 7 (refined maxima with their flow vectors) in the form of this module.

    .. code-block:: python

        complete(pd.read_parquet(path), alphas, 1.0, 2**0.5)["raw_row"]
    """
    vectors, raw = table[list(FLOW)].to_numpy(), table[["anchor_row", "anchor_col"]].to_numpy(np.float64)
    moved, status = np.empty((len(table), 2)), np.empty(len(table), np.int8)
    own = np.asarray(alphas)[table["frame"].to_numpy()]
    for a in np.unique(own):
        here = own == a
        moved[here], status[here] = refine(raw[here], raw[here], vectors[here], float(a), sigma, limit)
    return table.assign(raw_row=raw[:, 0].astype(np.float32), raw_col=raw[:, 1].astype(np.float32),
                        row=moved[:, 0].astype(np.float32), col=moved[:, 1].astype(np.float32), status=status)


def at_queries(flow: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """The flow ``(B, Q, 3)`` at the nearest pixel of every query; NaN where a query has no pixel.

    Only these values leave the GPU, not the dense field ``(B, 3, H, W)``.

    .. code-block:: python

        at_queries(flow, center).shape
    """
    last = center.new_tensor(flow.shape[-2:]) - 1
    inside = (torch.isfinite(center) & (center >= 0) & (center <= last)).all(dim=-1, keepdim=True)
    row, col = torch.where(inside, center, torch.zeros_like(center)).round().long().unbind(-1)
    index = (row * flow.shape[-1] + col)[:, None].expand(-1, 3, -1)
    found = flow.flatten(2).gather(2, index).transpose(1, 2)
    return torch.where(inside, found, torch.full_like(found, torch.nan))


def view(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """The same candidates with ``row`` and ``col`` of one view; everything else is untouched.

    .. code-block:: python

        view(table, "raw")["row"]
    """
    if name not in VIEWS:
        raise ValueError(f"unknown view {name!r}")
    return table if name == REFINED else table.assign(row=table["raw_row"], col=table["raw_col"])


def statistics(table: pd.DataFrame) -> dict[str, Any]:
    """How often the flow was used, why not, how far it moved a candidate, and candidates that share a pixel.

    ``survivors`` counts the candidates that no better one within 2 px removed. Two of them can never share a pixel.

    .. code-block:: python

        statistics(table)["survivors"]["refined"]
    """
    out: dict[str, Any] = {}
    for name, part in (("all", table), ("survivors", table[table["suppressor_2"] < 0])):
        used = part["status"].to_numpy() == 0
        # From the pixel of the flow: the offset itself, not the way from a continuous query.
        length = np.hypot(part["row"] - part["anchor_row"], part["col"] - part["anchor_col"]).to_numpy()[used]
        out[name] = {"candidates": len(part), **{v: int((part["status"] == k).sum()) for k, v in STATUS.items()},
                     "same_anchor": int(part.duplicated(["frame", "anchor_row", "anchor_col"]).sum()),
                     "median_offset_px": float(np.median(length)) if len(length) else None,
                     "p90_offset_px": float(np.quantile(length, 0.9)) if len(length) else None}
    return out


__all__ = ["FLOW", "RAW", "REFINED", "STATUS", "VIEWS", "at_queries", "complete", "map_table", "map_tables",
           "query_table", "query_tables", "refine", "statistics", "view"]
