"""What changed in the heatmaps: fixed validation frames, final weights, only outputs a system was trained on.

Probabilities are used for all map statistics; ranking elsewhere uses raw logits.

.. code-block:: python

    heatmap_study(s, fits, pool).query("side == 256")
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from bragg_spotiflow.round3.frames import take_frames
from bragg_spotiflow.round3.scoring import frame_bounds
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round5.data import Assets, collate
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round6 import diagnostics as D
from bragg_spotiflow.round6.gpu import heatmap_positions
from bragg_spotiflow.round6.grids import Grids, coefficients, project
from bragg_spotiflow.round6.predict import checkpoint
from bragg_spotiflow.round6.settings import Settings, fit_name
from bragg_spotiflow.round6.training import GridArm, GridExamples
from bragg_spotiflow.train import epoch_order

RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]) / 8.0


def map_row(z: np.ndarray, y: np.ndarray, valid: np.ndarray, points: np.ndarray, unresolved: np.ndarray,
            pairs: np.ndarray, side: int, cfg: dict[str, Any]) -> dict[str, float]:
    """Summable statistics of one predicted map against its own target.

    A maximum is *false* if neither an accepted nor an unresolved site claims it within the association radius of the
    grid; a site is *missed* if it owns no maximum of at least the peak height.

    .. code-block:: python

        map_row(z, y, valid, points, unresolved, pairs, 256, s.r6["diagnostics"])["sites_missed"]
    """
    z = np.asarray(z, np.float64)
    p = 1.0 / (1.0 + np.exp(-z))
    height, radius = float(cfg["peak_height"]), float(cfg["match_grid_px"])
    # Maxima come from the logits, where saturated probabilities do not form artificial plateaus.
    top = (z == ndi.maximum_filter(z, size=3, mode="constant", cval=-np.inf)) & (p >= height) & valid
    label, count = ndi.label(top, structure=np.ones((3, 3)))
    maxima = np.asarray(ndi.center_of_mass(top, label, range(1, count + 1)), np.float64).reshape(-1, 2)
    owner = D.assign_nearest(project(points, side).reshape(-1, 2), maxima, radius)
    free = np.setdiff1d(np.arange(count), owner[owner >= 0])
    claimed = D.assign_nearest(project(unresolved, side).reshape(-1, 2), maxima[free], radius)
    at = np.clip(np.rint(project(points, side)), 0, side - 1).astype(np.int64)
    peak = p[at[:, 0], at[:, 1]]
    background = valid & (y < 0.01)
    around = ndi.convolve(p, RING, mode="nearest")
    spot = np.rint(maxima[owner[owner >= 0]]).astype(np.int64)
    depth = D.valley_depth(p, points, pairs, side)
    both = (owner[pairs] >= 0).all(axis=1) if len(pairs) else np.empty(0, bool)
    bce = np.logaddexp(0.0, z) - y * z
    return {"frames": 1, "valid_pixels": int(valid.sum()), "at_least_0.5": int((p[valid] >= 0.5).sum()),
            "at_least_0.99": int((p[valid] >= 0.99).sum()), "loss_sum": float(bce[valid].sum()),
            "sites": len(points), "maxima": count, "sites_missed": int((owner < 0).sum()),
            "false_maxima": len(free) - int((claimed >= 0).sum()), "site_probability_sum": float(peak.sum()),
            "background_pixels": int(background.sum()), "background_sum": float(p[background].sum()),
            "matched_maxima": len(spot), "sharpness_sum": float((p - around)[spot[:, 0], spot[:, 1]].sum()),
            "pairs": len(pairs), "pairs_retained": int(both.sum()), "pairs_with_valley": int((depth > 0.01).sum()),
            "valley_sum": float(depth.sum())}


def _study_job(job: tuple[Any, ...]) -> list[dict[str, Any]]:
    s, name, path, frames = job
    torch.set_num_threads(1)
    grids, cfg = {s.r6["grids"]["smoothing"]: Grids.build(s.r6["grids"], "cpu")}, s.r6["diagnostics"]
    rows = []
    with np.load(path) as maps:
        sides = [int(k.removeprefix("map_")) for k in maps.files if k.startswith("map_")]
        stacks = {k: maps[f"map_{k}"] for k in sides}
    for f, alpha, points, unresolved, ignored, pairs in frames:
        made = {side: v for (_, side), v in D.frame_targets(points, alpha, ignored, grids).items()}
        rows += [{**name, "alpha": int(alpha), "side": side,
                  **map_row(stacks[side][f], *made[side], points, unresolved, pairs, side, cfg)} for side in sides]
    return rows


def heatmap_study(s: Settings, fits: Sequence[tuple[str, int]], pool: Executor | None) -> pd.DataFrame:
    """Statistics of every trained output of every fit on the fixed validation frames, pooled and per angle.

    .. code-block:: python

        heatmap_study(s, [("MS4", 0), ("MS16", 0)], pool)[["system", "side", "pair_retention"]]
    """
    assets = Assets(s)
    positions = heatmap_positions(s, assets)
    everything = assets.labels("validation")
    labels = take_frames(everything, positions)
    ctx = SC4.build_context(s, "validation", None, labels)
    n = len(positions)
    low, high = s.r5["evaluation"]["pair_primary_px"]
    d = ctx.pairs["separation_px"].to_numpy()
    primary = ctx.pairs[(d >= low) & (d < high)]
    bounds = [frame_bounds(v["frame"].to_numpy(), n) for v in (ctx.refs, labels.unresolved, primary)]
    rc, un = (v[["row", "col"]].to_numpy(np.float64) for v in (ctx.refs, labels.unresolved))
    members = primary[["a", "b"]].to_numpy(np.int64)
    alphas = labels.frames["alpha_mrad"].to_numpy(np.float64)
    frames = [(f, alphas[f], rc[a:b], un[c:e], everything.cache.frame(int(positions[f]))[2], members[g:h] - a)
              for f, ((a, b), (c, e), (g, h)) in enumerate(zip(*bounds, strict=True))]
    jobs = [(s, {"system": name, "seed": k}, s.layout.diagnostics / f"maps-{fit_name(name, k)}.npz", frames[i:i + 8])
            for name, k in fits for i in range(0, n, 8)]
    rows = pd.DataFrame([r for part in (pool.map(_study_job, jobs) if pool else map(_study_job, jobs)) for r in part])
    pooled = rows.drop(columns="alpha").groupby(["system", "seed", "side"], as_index=False).sum().assign(scope="all")
    angle = rows.groupby(["system", "seed", "side", "alpha"], as_index=False).sum()
    t = pd.concat([pooled, angle.assign(scope=angle["alpha"].astype(str)).drop(columns="alpha")], ignore_index=True)

    def ratio(a: str, b: str) -> pd.Series:
        return t[a] / t[b].where(t[b] > 0)

    contrast = ratio("site_probability_sum", "sites") - ratio("background_sum", "background_pixels")
    return t.assign(
        fraction_at_least_half=ratio("at_least_0.5", "valid_pixels"),
        fraction_saturated=ratio("at_least_0.99", "valid_pixels"), mean_loss=ratio("loss_sum", "valid_pixels"),
        missed_fraction=ratio("sites_missed", "sites"), false_maxima_per_frame=ratio("false_maxima", "frames"),
        mean_site_probability=ratio("site_probability_sum", "sites"),
        mean_background=ratio("background_sum", "background_pixels"), peak_to_background=contrast,
        sharpness=ratio("sharpness_sum", "matched_maxima"), pair_retention=ratio("pairs_retained", "pairs"),
        mean_valley_depth=ratio("valley_sum", "pairs"))


def final_gradients(s: Settings, seeds: Sequence[int], epochs: int) -> pd.DataFrame:
    """The gradient diagnostic at the final weights of both systems on a few fixed training frames, on the CPU.

    .. code-block:: python

        final_gradients(s, [0], 4).query("term == 'change'")
    """
    assets = Assets(s)
    data = GridExamples(s, assets.inputs("train"), assets.labels("train"), detector_spec(s, "B0"), assets.detector)
    order = epoch_order(s.v2, 0, 0, len(data))[:int(s.r6["diagnostics"]["final_gradient_frames"])]
    batch = collate([data[int(k)] for k in order])
    weights = {k: coefficients(s.r6, k) for k in ("MS4", "MS16")}
    parts = []
    for seed in seeds:
        for system in weights:
            arm = GridArm(s, "MS16", seed, 1, "cpu")
            arm.model.load_state_dict(torch.load(checkpoint(s, system, seed, epochs), map_location="cpu",
                                                 weights_only=False)["model"])
            parts.append(pd.DataFrame(D.gradient_table(arm, [batch], weights)).assign(
                weights=f"final {system}", seed=seed, epoch=epochs))
    return pd.concat(parts, ignore_index=True)


__all__ = ["final_gradients", "heatmap_study", "map_row"]
