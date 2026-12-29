"""How often the false positives of a Round 7 fit line up with the image rows and columns; nothing is written.

For every false positive at 50 counted false positives per frame, take the direction to its nearest other false
positive within 20 px. The printed share lies within 5 degrees of a row or column. Random directions give 10/90 = 11%.
The same share for the A8 sites shows how the true pattern is oriented. Not declared before the Round 7 decision.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-roundb/evidence/false_positive_axes.py Original 0
"""

import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow.round4.froc import FP
from bragg_spotiflow.round7 import scoring as S
from bragg_spotiflow.round7.diagnostics import by_frame, prefix_cutoffs
from bragg_spotiflow.round7.predict import proposals_path
from bragg_spotiflow.round7.settings import KINDS
from bragg_spotiflow.roundb.settings import load_roundb

REACH_PX, WITHIN_DEG, MIN_POINTS = 20.0, 5.0, 5


def aligned_share(points: np.ndarray, frame: np.ndarray, frames: int) -> float:
    """Share of points whose nearest neighbor of the same frame lies along a row or a column.

    .. code-block:: python

        aligned_share(np.array([[0, 0], [0, 7], [0, 14], [0, 21], [0, 28]]), np.zeros(5, int), 1)        # 1.0
    """
    order = np.argsort(frame, kind="stable")
    good = total = 0
    for (own,) in by_frame([points[order]], frame[order], frames):
        if len(own) < MIN_POINTS:
            continue
        distance, nearest = cKDTree(own).query(own, 2)
        step = (own[nearest[:, 1]] - own)[distance[:, 1] < REACH_PX]
        angle = np.degrees(np.arctan2(step[:, 0], step[:, 1])) % 90.0
        good, total = good + int((np.minimum(angle, 90.0 - angle) <= WITHIN_DEG).sum()), total + len(step)
    return good / total


def report(arm: str, seed: int) -> None:
    """Print the shares of false positives and of A8 sites for every kind of view.

    .. code-block:: python

        report("Mixed", 1)
    """
    a = load_roundb().a
    e, t = a.r5["evaluation"], S.load_context(a, "primary")
    kind, refs, paths = t.ctx.frames["kind"].to_numpy(), t.ctx.refs, S.result_paths(a, arm, seed, "primary")
    events = pd.read_parquet(paths["events"])
    table = pd.read_parquet(proposals_path(a, arm, seed, "primary"), columns=["frame", "site", "row", "col"])
    cutoff = prefix_cutoffs(pd.read_parquet(paths["points"]), float(e["budget"]), float(e["match_radius_px"]))
    frame, site_frame = events["frame"].to_numpy(), refs["frame"].to_numpy()
    listed = events["logit"].to_numpy(np.float64) >= np.array([cutoff[k] for k in kind])[frame]
    wrong = listed & (events["status"].to_numpy() == FP)
    at = np.searchsorted(table["frame"].to_numpy(), frame) + events["site"].to_numpy()
    if not np.array_equal(table["site"].to_numpy()[at], events["site"].to_numpy()):
        raise RuntimeError("events and proposals do not belong together")
    centers, sites = table[["row", "col"]].to_numpy(np.float64)[at], refs[["row", "col"]].to_numpy(np.float64)
    for k in KINDS:
        here, there = wrong & (kind[frame] == k), kind[site_frame] == k
        print(f"{arm}-s{seed} {k}: {here.sum() / (kind == k).sum():.1f} false positives per frame; along the axes: "
              f"false positives {aligned_share(centers[here], frame[here], len(kind)):.3f}, "
              f"A8 sites {aligned_share(sites[there], site_frame[there], len(kind)):.3f}")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
