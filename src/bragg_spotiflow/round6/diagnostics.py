"""Checks made before the first fit: what each grid can represent, the ideal native decode, resizing and gradients.

Nothing here tunes a target, a grid or a coefficient; the tables are saved and shown before training starts.

.. code-block:: python

    target_study(s, assets, pool)["targets"].query("side == 223")
    gradient_table(arm, [batch])
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.loss import denominators
from bragg_spotiflow.round3.diagnosis import _members_found, fixed_frames
from bragg_spotiflow.round3.frames import Labels, load_labels, take_frames
from bragg_spotiflow.round3.maxima import concat_frames, spotiflow_maxima
from bragg_spotiflow.round3.scoring import frame_bounds
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round6.grids import FINE, Grids, anchor_bitmap, project
from bragg_spotiflow.round6.network import LEVELS, source_modules
from bragg_spotiflow.round6.scoring import density_level
from bragg_spotiflow.round6.settings import Settings
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.targets import build_targets

RULES = ("octave", "native")
NONE = np.empty((0, 2))
EIGHT = np.ones((3, 3), bool)


# ---------------------------------------------------------------------------------------------------------------------
# Maxima of a target
# ---------------------------------------------------------------------------------------------------------------------


def target_maxima(y: np.ndarray, height: float) -> np.ndarray:
    """Centers of the distinct maxima of a target: plateaus without a higher neighbor, at least ``height`` high.

    Values are compared after rounding to 1e-4, so rounding errors of the smoothing do not split a plateau.

    .. code-block:: python

        target_maxima(y, 0.5).shape        # (maxima, 2)
    """
    q = np.rint(np.asarray(y, np.float64) * 1e4).astype(np.int64)
    top = (q == ndi.maximum_filter(q, footprint=EIGHT, mode="constant", cval=-1)) & (q >= round(height * 1e4))
    label, count = ndi.label(top, structure=EIGHT)
    if not count:
        return np.empty((0, 2))
    # A plateau touching a higher pixel has fewer top pixels than equal-valued ones, so its value region reaches out.
    inside = np.flatnonzero(top)
    grown = np.zeros(count + 1, bool)
    r, c = np.unravel_index(inside, q.shape)
    for dr, dc in itertools.product((-1, 0, 1), repeat=2):
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < q.shape[0]) & (cc >= 0) & (cc < q.shape[1])
        same = q[rr[ok], cc[ok]] == q[r[ok], c[ok]]
        grown[label[r[ok], c[ok]][same & ~top[rr[ok], cc[ok]]]] = True
    keep = np.flatnonzero(~grown[1:]) + 1
    return np.asarray(ndi.center_of_mass(top, label, keep), np.float64).reshape(-1, 2)


def assign_nearest(sites: np.ndarray, maxima: np.ndarray, radius: float) -> np.ndarray:
    """Index of the maximum that each site owns (-1 without one): one-to-one, closest combination first.

    .. code-block:: python

        assign_nearest(np.array([[0., 0.], [0., 1.]]), np.array([[0., 0.4]]), 1.5)       # [0, -1]
    """
    out = np.full(len(sites), -1, np.int64)
    if not len(sites) or not len(maxima):
        return out
    near = cKDTree(sites).sparse_distance_matrix(cKDTree(maxima), radius, output_type="ndarray")
    taken = np.zeros(len(maxima), bool)
    for i, j, _ in near[np.lexsort((near["j"], near["i"], near["v"]))]:
        if out[i] < 0 and not taken[j]:
            out[i], taken[j] = j, True
    return out


def target_sites(y: np.ndarray, points: np.ndarray, side: int, height: float, radius: float) -> dict[str, Any]:
    """Distinct maxima of a target and which sites own one, in the pixels of its grid.

    A site counts once however many bins its anchor touches.

    .. code-block:: python

        target_sites(y, points, 223, 0.5, 1.5)["matched"].mean()
    """
    maxima = target_maxima(y, height)
    owner = assign_nearest(project(points, side).reshape(-1, 2), maxima, radius)
    return {"maxima": len(maxima), "matched": owner >= 0, "owner": owner}


def valley_depth(y: np.ndarray, points: np.ndarray, pairs: np.ndarray, side: int) -> np.ndarray:
    """Drop of a target between the two sites of each pair, below the lower of the two (0 without a valley).

    .. code-block:: python

        valley_depth(y, points, np.array([[0, 1]]), 223)
    """
    if not len(pairs):
        return np.empty(0)
    a, b = (project(points[pairs[:, k]], side) for k in (0, 1))
    share = np.linspace(0, 1, 17)[:, None, None]
    line = a + share * (b - a)
    value = ndi.map_coordinates(np.asarray(y, np.float64), [line[..., 0], line[..., 1]], order=1, mode="nearest")
    return np.maximum(np.minimum(value[0], value[-1]) - value[1:-1].min(axis=0), 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Targets of real and synthetic constellations
# ---------------------------------------------------------------------------------------------------------------------


def frame_targets(points: np.ndarray, alpha: float, ignore: np.ndarray, grids: Mapping[str, Grids]
                  ) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """Target and mask of a frame on all sixteen grids, the extra ones under every smoothing rule.

    .. code-block:: python

        frame_targets(points, 2.0, ignore, {"octave": g})["octave", 223][0].shape        # (223, 223)
    """
    native = build_targets(points, alpha, ignore, LEVELS, 1.0)
    out = {("native", FINE >> k): (native[f"heatmap_lv{k}"][0], native[f"valid_lv{k}"][0]) for k in range(LEVELS)}
    y, v = (torch.from_numpy(native[k])[None] for k in ("heatmap_lv0", "valid_lv0"))
    a = torch.from_numpy(anchor_bitmap(np.asarray(points, np.float32)))[None, None]
    for rule, g in grids.items():
        out |= {(rule, k): (t[0, 0].numpy(), m[0, 0].numpy()) for k, (t, m) in g.targets(y, v, a).items()}
    return out


def grid_row(y: np.ndarray, valid: np.ndarray, points: np.ndarray, pairs: np.ndarray, side: int, cfg: Mapping[str, Any]
             ) -> dict[str, float]:
    """Counts of one target that can be added over frames.

    .. code-block:: python

        grid_row(y, valid, points, pairs, 223, s.r6["diagnostics"])["pairs_retained"]
    """
    high = y >= 0.99
    label, _ = ndi.label(high & valid, structure=EIGHT)
    size = np.bincount(label.ravel())[1:]
    found = target_sites(y, points, side, float(cfg["peak_height"]), float(cfg["match_grid_px"]))
    depth = valley_depth(y, points, pairs, side)
    bins = np.clip(np.floor((points + 0.5) * side / FINE), 0, side - 1).astype(np.int64)
    bins = bins[:, 0] * side + bins[:, 1] if len(points) else np.empty(0, np.int64)
    _, inverse, sharing = np.unique(bins, return_inverse=True, return_counts=True)
    both = found["matched"][pairs].all(axis=1) if len(pairs) else np.empty(0, bool)
    return {"frames": 1, "pixels": side * side, "valid_pixels": int(valid.sum()), "target_sum": float(y[valid].sum()),
            "at_least_0.5": int((y[valid] >= 0.5).sum()), "at_least_0.99": int(high[valid].sum()),
            "plateaus": int((size > 1).sum()), "plateau_pixels": int(size[size > 1].sum()),
            "largest_plateau": int(size.max()) if len(size) else 0, "maxima": found["maxima"], "sites": len(points),
            "sites_retained": int(found["matched"].sum()), "sites_sharing_a_bin": int((sharing[inverse] > 1).sum()),
            "pairs": len(pairs), "pairs_retained": int(both.sum()), "pairs_with_valley": int((depth > 0.01).sum()),
            "valley_sum": float(depth.sum())}


def _frame_job(job: tuple[Settings, list[tuple[Any, ...]]]) -> tuple[list[dict[str, Any]], list[dict[str, np.ndarray]]]:
    s, frames = job
    torch.set_num_threads(1)
    cfg = s.r6["diagnostics"]
    grids = {rule: Grids.build(s.r6["grids"], "cpu", rule) for rule in RULES}
    rows, tables = [], []
    for keys, points, ignore, pairs in frames:
        made = frame_targets(points, keys["alpha"], ignore, grids)
        rows += [{**keys, "rule": rule, "side": side, **grid_row(y, v, points, pairs, side, cfg)}
                 for (rule, side), (y, v) in made.items()]
        tables.append(ideal_maxima(s, points, keys["alpha"], ignore))
    return rows, tables


def ideal_maxima(s: Settings, points: np.ndarray, alpha: float, ignore: np.ndarray = NONE) -> dict[str, np.ndarray]:
    """The production decoder on the perfect prediction: the finest target as score map, the reference flow.

    .. code-block:: python

        ideal_maxima(s, points, 1.0)["suppressor_2"]
    """
    y = build_targets(points, alpha, ignore, 1, 1.0)
    heat = y["heatmap_lv0"][0]
    return spotiflow_maxima(heat, y["flow"], np.zeros_like(heat), geometric_mask(alpha) & (heat > 0), (2.0,), 1.0,
                            float(s.v2["decode"]["max_offset_px"]))


def shares(table: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Fractions and means from summed counts of :func:`grid_row`.

    .. code-block:: python

        shares(rows, ["rule", "side"])
    """
    out = table.groupby(list(keys), as_index=False, sort=False).agg(
        {c: "max" if c == "largest_plateau" else "sum" for c in table.columns if c not in (*KEYS, *keys)})

    def ratio(a: str, b: str) -> pd.Series:
        return out[a] / out[b].where(out[b] > 0)

    return out.assign(
        valid_fraction=ratio("valid_pixels", "pixels"), mean_target=ratio("target_sum", "valid_pixels"),
        fraction_at_least_half=ratio("at_least_0.5", "valid_pixels"),
        fraction_saturated=ratio("at_least_0.99", "valid_pixels"), mean_plateau_pixels=ratio("plateau_pixels",
                                                                                             "plateaus"),
        maxima_per_site=ratio("maxima", "sites"), site_retention=ratio("sites_retained", "sites"),
        site_ambiguity=ratio("sites_sharing_a_bin", "sites"), pair_retention=ratio("pairs_retained", "pairs"),
        pair_valley_fraction=ratio("pairs_with_valley", "pairs"), mean_valley_depth=ratio("valley_sum", "pairs"))


KEYS = ("frame", "alpha", "density", "thickness", "rule", "side")


def synthetic_cases(cfg: Mapping[str, Any]) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Isolated, border, crowded and equal-pair constellations at regular subpixel phases.

    .. code-block:: python

        len(synthetic_cases(s.r6["diagnostics"]))
    """
    n = int(cfg["phases_per_side"])
    phases = (np.arange(n) + 0.5) / n - 0.5
    middle = np.array([60.0, 90.0])
    out = []
    for pr, pc in itertools.product(phases, phases):
        shift = np.array([pr, pc])
        out.append(({"kind": "isolated"}, (middle + shift)[None]))
        out.append(({"kind": "border"}, np.array([[2.5 + pr, 128.0 + pc], [253.0 + pr / 2, 253.0 + pc / 2]])))
        turn = np.radians(np.arange(6) * 60.0)
        ring = np.vstack([np.zeros(2), 3.0 * np.column_stack([np.sin(turn), np.cos(turn)])])
        out.append(({"kind": "crowded", "separation_px": 3.0}, middle + shift + ring))
        for angle, d in itertools.product(cfg["directions_deg"], cfg["separations_px"]):
            step = d * np.array([math.sin(math.radians(angle)), math.cos(math.radians(angle))])
            out.append(({"kind": "pair", "separation_px": float(d), "direction_deg": float(angle)},
                        np.stack([middle + shift, middle + shift + step])))
    return out


def synthetic_study(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every synthetic case on every grid, and the production decode of the ideal native map for the pairs.

    .. code-block:: python

        grids, decode = synthetic_study(s)
    """
    cfg = s.r6["diagnostics"]
    built = {rule: Grids.build(s.r6["grids"], "cpu", rule) for rule in RULES}
    rows, decoded = [], []
    for keys, points in synthetic_cases(cfg):
        pairs = np.array([[0, 1]]) if keys["kind"] == "pair" else np.empty((0, 2), np.int64)
        for (rule, side), (y, v) in frame_targets(points, 1.0, NONE, built).items():
            at = np.clip(np.rint(project(points, side)), 0, side - 1).astype(np.int64)
            rows.append({**keys, "rule": rule, "side": side, **grid_row(y, v, points, pairs, side, cfg),
                         "peak": float(y[at[:, 0], at[:, 1]].min())})
        if keys["kind"] == "pair":
            table, d = ideal_maxima(s, points, 1.0), keys["separation_px"]
            raw = np.column_stack([table["anchor_row"], table["anchor_col"]]).astype(np.float64)
            kept = table["suppressor_2"] < 0
            refined = np.column_stack([table["row"], table["col"]]).astype(np.float64)[kept]
            matched, close = _members_found(points, refined, min(2.0, d / 2))
            decoded.append({**keys, "cases": 1, "two_raw_maxima": len(raw) >= 2 and _members_found(points, raw, 2.0)[0],
                            "two_survivors": len(refined) >= 2 and matched, "both_within_tolerance": close})
    table = pd.DataFrame(rows)
    names = ["kind", "separation_px", "rule", "side"]
    grids = table.drop(columns="direction_deg").groupby(names, as_index=False, dropna=False).agg(
        cases=("frames", "sum"), sites=("sites", "sum"), sites_retained=("sites_retained", "sum"),
        maxima=("maxima", "sum"), pairs=("pairs", "sum"), pairs_retained=("pairs_retained", "sum"),
        pairs_with_valley=("pairs_with_valley", "sum"), valley_sum=("valley_sum", "sum"), lowest_peak=("peak", "min"),
        largest_plateau=("largest_plateau", "max"))
    grids["separation_grid_px"] = grids["separation_px"] * grids["side"] / FINE       # 3 px become 3 R / 256
    decode = pd.DataFrame(decoded).groupby("separation_px", as_index=False)[
        ["cases", "two_raw_maxima", "two_survivors", "both_within_tolerance"]].sum()
    return grids, decode


def study_frames(s: Settings, assets: Assets) -> tuple[Labels, np.ndarray]:
    """Labels of the fixed detector-training frames of the study, and their positions in the training split.

    .. code-block:: python

        len(study_frames(s, assets)[1])        # 180
    """
    d = s.r6["diagnostics"]
    train = load_labels(s, "train", assets.train_frames)
    own = take_frames(train, assets.detector)
    positions = assets.detector[fixed_frames(own, int(d["frames_per_angle"]), d["text"])]
    return take_frames(train, positions), positions


def target_study(s: Settings, assets: Assets, pool: Executor | None) -> dict[str, pd.DataFrame]:
    """All target tables: real frames by angle, density and thickness, synthetic cases, and the ideal native decode.

    Returns ``targets`` (per rule and grid), ``targets_by_stratum``, ``synthetic``, ``ideal_synthetic`` and
    ``ideal_real`` (close pairs of the same frames through the production decoder).

    .. code-block:: python

        target_study(s, assets, pool)["targets"][["rule", "side", "pair_retention"]]
    """
    labels, positions = study_frames(s, assets)
    ctx = SC4.build_context(s, "train", None, labels)
    n, e = len(labels.frames), s.r6["evaluation"]
    rc = ctx.refs[["row", "col"]].to_numpy(np.float64)
    bounds = frame_bounds(ctx.refs["frame"].to_numpy(), n)
    density = density_level(np.array([b - a for a, b in bounds]), e["density_edges"])
    band = SC4.thickness_band(labels.frames["thickness_A"].to_numpy(), s.r4["evaluation"]["thickness_bands_A"])
    low, high = s.r5["evaluation"]["pair_primary_px"]
    d = ctx.pairs["separation_px"].to_numpy()
    primary = ctx.pairs[(d >= low) & (d < high)]
    pair_bounds = frame_bounds(primary["frame"].to_numpy(), n)
    members = primary[["a", "b"]].to_numpy(np.int64)
    frames = []
    for f, ((a, b), (c, e_)) in enumerate(zip(bounds, pair_bounds, strict=True)):
        keys = {"frame": f, "alpha": int(labels.frames["alpha_mrad"].iloc[f]), "density": density[f],
                "thickness": band[f]}
        frames.append((keys, rc[a:b], labels.cache.frame(int(positions[f]))[2], members[c:e_] - a))
    jobs = [(s, frames[k:k + 12]) for k in range(0, n, 12)]
    parts = list(pool.map(_frame_job, jobs) if pool else map(_frame_job, jobs))
    rows = pd.DataFrame([r for p in parts for r in p[0]])
    maxima = concat_frames([t for p in parts for t in p[1]], range(n))
    t = SC.SplitTables(ctx, labels.frames["alpha_mrad"].to_numpy(np.float64), None)
    ev = SC4.match_events(s, ctx, maxima, pool=pool)
    synthetic, ideal = synthetic_study(s)
    return {"targets": shares(rows, ["rule", "side"]),
            "targets_by_stratum": pd.concat([shares(rows, ["rule", "side", k]).rename(columns={k: "level"}).assign(
                axis=k) for k in ("alpha", "density", "thickness")], ignore_index=True),
            "synthetic": synthetic, "ideal_synthetic": ideal,
            "ideal_real": SC.fine_pairs(s, t, maxima, ev, -np.inf)}


# ---------------------------------------------------------------------------------------------------------------------
# Gradients on the shared decoder
# ---------------------------------------------------------------------------------------------------------------------


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    """Cosine of two gradients, ``None`` if one of them is zero."""
    product = float(a.norm()) * float(b.norm())
    return float(a @ b) / product if product > 0 else None


def gradient_table(arm: GridArm, batches: Sequence[Mapping[str, torch.Tensor]], weights: Mapping[str, Any]
                   ) -> list[dict[str, Any]]:
    """Gradients of every loss term on the decoder parameters that all outputs share, at the weights of ``arm``.

    ``arm`` is an MS16 arm, so one forward pass gives all sixteen terms; the gradients of both systems are weighted
    sums of them. The pass uses batch statistics as in training; nothing is updated and the running statistics are
    restored. ``weights`` maps the system names to their coefficients.

    Rows: ``term`` = ``grid_<side>`` (raw loss), ``flow``, ``auxiliary``, ``total`` or ``change`` (MS16 minus MS4),
    with ``norm``, ``cosine_fine`` (against the finest heatmap term), ``ratio_fine`` and, for ``change``, the size
    relative to the MS4 gradient and the cosine between both totals. A cosine with a zero gradient is ``None``.

    .. code-block:: python

        gradient_table(arm, [batch], {k: coefficients(s.r6, k) for k in ("MS4", "MS16")})
    """
    saved = {k: v.clone() for k, v in arm.model.named_buffers()}
    was = arm.model.training
    arm.model.train()
    modules = source_modules(arm.model)
    params = [(f"{name}.{k}", p) for name, m in modules.items() for k, p in m.named_parameters()]
    first, second = weights
    rows = []
    for number, batch in enumerate(batches):
        b = arm.to_device(batch)
        terms = arm.losses(arm.forward(b), b, denominators(batch, LEVELS))
        grads: dict[str, torch.Tensor] = {}
        for name in ("flow", *(k for k in terms if k.startswith("raw_"))):
            parts = torch.autograd.grad(terms[name], [p for _, p in params], retain_graph=True, allow_unused=True)
            grads[name.replace("raw_", "grid_")] = torch.cat([
                (torch.zeros_like(p) if g is None else g).flatten().double()
                for g, (_, p) in zip(parts, params, strict=True)])
        fine = grads[f"grid_{FINE}"]
        auxiliary = {k: sum(grads[f"grid_{side}"] * c for side, c in w.items() if side != FINE)
                     for k, w in weights.items()}
        total = {k: fine + v + grads["flow"] for k, v in auxiliary.items()}

        def row(term: str, system: str | None, g: torch.Tensor, reference: torch.Tensor = fine, number: int = number,
                **more: Any) -> dict[str, Any]:
            size = float(reference.norm())
            return {"batch": number, "term": term, "system": system, "norm": float(g.norm()),
                    "cosine_fine": _cosine(g, reference), "ratio_fine": float(g.norm()) / size if size > 0 else None,
                    "loss": None, **more}

        for name, g in grads.items():
            loss = float(terms[name.replace("grid_", "raw_")].detach())
            side = int(name.removeprefix("grid_")) if name != "flow" else None
            rows.append(row(name, None, g, loss=loss, side=side, **{
                f"weight_{k}": w.get(side, 0.0) if side else 1.0 for k, w in weights.items()}))
        for k in weights:
            rows += [row("auxiliary", k, auxiliary[k]), row("total", k, total[k])]
        change, base = total[second] - total[first], float(total[first].norm())
        rows.append(row("change", f"{second} - {first}", change, relative_change=float(change.norm()) / base
                        if base > 0 else None, cosine_totals=_cosine(total[first], total[second])))
    arm.model.load_state_dict(saved, strict=False)
    arm.model.train(was)
    if not all(math.isfinite(r["norm"]) for r in rows):
        raise FloatingPointError("non-finite gradient in the diagnostics")
    missing = [r["term"] for r in rows if r["term"].startswith("grid_") and r["norm"] == 0]
    if missing:
        raise RuntimeError(f"no gradient reaches the shared decoder from {sorted(set(missing))}")
    return rows


__all__ = ["assign_nearest", "gradient_table", "ideal_maxima", "study_frames", "synthetic_study",
           "target_maxima", "target_sites", "target_study", "valley_depth"]
