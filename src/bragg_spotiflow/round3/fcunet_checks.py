"""Technical acceptance of the released FCU-Net on a fixed validation panel, before anything is scored.

Three groups, with tolerances from ``fcunet.accept`` in the configuration (written before any output existed):

- release: archive digest, all weights present and unchanged by inference, dropout active, layer parity of the CPU
  adapter;
- input contract, on the released TensorFlow model: probe centering, detector origin, axis direction, registration of
  strong peaks, matched against mismatched probe, and an uncapped extraction test with hundreds of peaks;
- GPU port against the release: dropout-free parity in float32, then stochastic five-pass averages compared with the
  release's own repeat-to-repeat variation.

Two definitions were corrected before scoring, with unchanged limits and a new panel (``fcunet.amendments``).

A failed input contract blocks the benchmark. A failed port check blocks the GPU route only; the released model then
runs on the CPU (:func:`bragg_spotiflow.round3.fcunet.cpu_maps`).

.. code-block:: python

    record = acceptance(s, panel, reference, port, labels, tf_records)
    record["contract_passed"], record["gpu_passed"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow import metrics as MT
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3 import scoring as SC
from bragg_spotiflow.round3.frames import Labels
from bragg_spotiflow.round3.maxima import fcunet_maxima, select
from bragg_spotiflow.round3.predict import maxima_of_maps
from bragg_spotiflow.round3.settings import Settings


def _norm(x: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(x, np.float64) ** 2).sum(axis=(-2, -1)))


def relative_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``|a - b| / |b|`` over the last two axes.

    .. code-block:: python

        relative_l2(port, rebuild).max()
    """
    return _norm(np.asarray(a, np.float64) - b) / _norm(b)


def correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Pearson correlation of two planes inside a mask.

    .. code-block:: python

        correlation(prediction, pots, geometric_mask(2.0))
    """
    return float(np.corrcoef(a[mask].astype(np.float64), b[mask].astype(np.float64))[0, 1])


def _mirror(plane: np.ndarray, axis: int) -> np.ndarray:
    # Reflection about the detector center (pixel 128), not about the middle of the array.
    return np.roll(np.flip(plane, axis=axis), 1, axis=axis)


IMAGES = {"transpose": np.transpose, "flip_rows": lambda x: _mirror(x, 0), "flip_cols": lambda x: _mirror(x, 1)}


def orientation(table: pd.DataFrame, limit: float) -> tuple[float, int]:
    """Fraction of informative comparisons won by the correct axis direction, and their number.

    .. code-block:: python

        orientation(input_contract(...), 0.9)   # (1.0, 50)
    """
    wins = np.concatenate([(table["correlation"] > table[f"correlation_{k}"])[
        table[f"truth_self_correlation_{k}"] <= limit].to_numpy() for k in IMAGES])
    return float(wins.mean()) if len(wins) else float("nan"), len(wins)


def input_contract(panel: Mapping[str, np.ndarray], mean: np.ndarray, wrong_mean: np.ndarray, frames: pd.DataFrame
                   ) -> pd.DataFrame:
    """Per-frame evidence that inputs are oriented, centered and paired with their probe as the model expects.

    ``mean`` is the prediction averaged over all repeats. Correlations are with the frame's ``dataPots`` plane inside
    the shared geometry; it is a target of the parent simulations and never an input.

    .. code-block:: python

        input_contract(panel, reference_mean, wrong_mean, frames)["probe_gain"].groupby("alpha_mrad").median()
    """
    rows = []
    grid = np.arange(256.0)
    for i, frame in enumerate(frames.itertuples()):
        mask, pots, m = geometric_mask(float(frame.alpha_mrad)), panel["pots"][i], mean[i]
        probe = panel["probe"][i].astype(np.float64)
        center = (probe.sum(axis=1) @ grid / probe.sum(), probe.sum(axis=0) @ grid / probe.sum())
        identity, values = correlation(m, pots, mask), {}
        for name, image in IMAGES.items():
            values[f"correlation_{name}"] = correlation(image(m), pots, mask)
            # A crystal that is its own mirror image says nothing about the axis direction.
            values[f"truth_self_correlation_{name}"] = correlation(image(pots), pots, mask)
        shifts = {(r, c): correlation(np.roll(m, (r, c), axis=(0, 1)), pots, mask)
                  for r in range(-2, 3) for c in range(-2, 3)}
        best = max(shifts, key=lambda k: shifts[k])
        wrong = correlation(wrong_mean[i], pots, mask)
        rows.append({"frame_id": frame.frame_id, "alpha_mrad": frame.alpha_mrad, "thickness_A": frame.thickness_A,
                     "probe_offset_px": float(np.hypot(center[0] - 128, center[1] - 128)),
                     "correlation": identity, **values, "best_shift_row": best[0], "best_shift_col": best[1],
                     "correlation_wrong_probe": wrong, "probe_gain": identity - wrong,
                     "map_min": float(m.min()), "map_max": float(m.max()), "finite": bool(np.isfinite(m).all())})
    return pd.DataFrame(rows)


def synthetic_extraction(s: Settings) -> dict[str, float]:
    """Peaks of a synthetic map with hundreds of Gaussians that survive the uncapped extraction (by anchor).

    Heights span four decades, so hidden caps, spacings, borders or intensity cutoffs would all show.

    .. code-block:: python

        synthetic_extraction(s)   # {'placed': 400, 'recovered': 400, ...}
    """
    f = s.r3["fcunet"]
    n, rng = int(f["accept"]["synthetic_peaks"]), np.random.default_rng(0)
    mask = geometric_mask(1.0)
    grid = np.argwhere(mask)
    grid = grid[rng.permutation(len(grid))]
    points: list[np.ndarray] = []
    for p in grid:
        if len(points) == n:
            break
        if not points or np.min(np.hypot(*(np.array(points) - p).T)) >= 7.0:
            points.append(p.astype(np.float64))
    sites = np.array(points) + rng.uniform(-0.4, 0.4, (len(points), 2))
    height = np.sort(10.0 ** rng.uniform(-3, 1, len(sites)))[::-1]
    rows, cols = np.indices(a7.SHAPE)
    plane = np.zeros(a7.SHAPE)
    for (r, c), h in zip(sites, height, strict=True):
        plane += h * np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / 2)
    # Outside the peaks the plane is exactly flat in float32 beyond their tails; plateaus are not peaks.
    found = fcunet_maxima(plane.astype(np.float32), mask, (2.0, 3.0), f["contrast"], int(f["upsample_factor"]))
    anchor, refined = (np.hypot(sites[:, :1] - found[r], sites[:, 1:] - found[c]).min(axis=1)
                       for r, c in (("anchor_row", "anchor_col"), ("row", "col")))
    return {"placed": len(sites), "recovered": int((anchor <= 1.0).sum()),
            "refined_within_0.6_px": int((refined <= 0.6).sum()), "largest_refined_error_px": float(refined.max()),
            "closest_to_border_px": int(min(sites.min(), 255 - sites.max()))}


def panel_ap(s: Settings, maps: np.ndarray, labels: Labels, refs: pd.DataFrame, pool: Executor | None = None) -> float:
    """Count AP of peak height on the panel at the controlled NMS (technical parity only).

    .. code-block:: python

        panel_ap(s, reference["mean"][:, 0], labels, refs)
    """
    e, n = s.r3["evaluation"], len(labels.frames)
    table = maxima_of_maps(s, maps, labels.frames["alpha_mrad"].to_numpy(), pool, chunk=4)
    ev = SC.match_split(SC.ranked(select(table, float(s.r3["decode"]["controlled_nms_px"])), "height"), refs,
                        labels.unresolved, n, e["match_radius_px"], e["ignore_radius_px"])
    family = labels.frames["family"].to_numpy()
    return MT.ranked_point(SC.counted(ev, family), refs, int(family.max()) + 1)["ap"]


def registration(s: Settings, maps: np.ndarray, labels: Labels, refs: pd.DataFrame, pool: Executor | None = None
                 ) -> dict[str, float]:
    """Median signed offset of predicted peaks from the strongest tenth of the A8 centers they match.

    .. code-block:: python

        registration(s, mean, labels, refs)["row"]
    """
    n = len(labels.frames)
    table = SC.ranked(maxima_of_maps(s, maps, labels.frames["alpha_mrad"].to_numpy(), pool, chunk=4), "height")
    ev = SC.match_split(table, refs[refs["strong"]].reset_index(drop=True), labels.unresolved[:0], n, 2.0, 2.0)
    hit = ev[ev["status"] == 1]
    strong = refs[refs["strong"]].reset_index(drop=True).iloc[hit["ref"].to_numpy()]
    dr, dc = hit["row"].to_numpy() - strong["row"].to_numpy(), hit["col"].to_numpy() - strong["col"].to_numpy()
    return {"row": float(np.median(dr)), "col": float(np.median(dc)), "matched": len(hit),
            "strong_references": int(refs["strong"].sum()), "median_distance": float(np.median(np.hypot(dr, dc)))}


def port_parity(s: Settings, reference: Mapping[str, np.ndarray], port: Mapping[str, np.ndarray], labels: Labels,
                refs: pd.DataFrame, pool: Executor | None = None) -> dict[str, Any]:
    """Port against release: dropout-free error, stochastic distance, spread, map statistics and panel AP.

    .. code-block:: python

        port_parity(s, reference, port, labels, refs)["repeat_distance_ratio"]
    """
    r, p = (np.asarray(x["mean"], np.float64) for x in (reference, port))
    k = min(r.shape[1], p.shape[1])
    # Distance between two independent five-pass averages: within the release, and from port to release.
    own = np.mean([relative_l2(r[:, i], r[:, j]) for i in range(k) for j in range(k) if i != j], axis=0)
    cross = np.mean([relative_l2(p[:, i], r[:, j]) for i in range(k) for j in range(k)], axis=0)

    def rms(x: np.ndarray) -> np.ndarray:
        return np.sqrt((np.asarray(x, np.float64) ** 2).mean(axis=(-2, -1))).mean(axis=1)

    out: dict[str, Any] = {
        "dropout_free_relative_l2": float(max(relative_l2(port["plain"], reference["plain"]).max(),
                                              relative_l2(port["wrong_plain"], reference["wrong_plain"]).max())),
        "release_repeat_distance_median": float(np.median(own)),
        "repeat_distance_ratio": float(np.median(cross / own)),
        "spread_ratio": float(np.median(rms(port["std"][:, :k]) / rms(reference["std"][:, :k])))}
    for name, f in (("mean", lambda x: x.mean(axis=(-2, -1))), ("max", lambda x: x.max(axis=(-2, -1)))):
        base = f(r).mean(axis=1)
        d = (f(p[:, :k]).mean(axis=1) - base) / base
        out |= {f"map_{name}_difference": float(d.mean()),
                f"map_{name}_z": float(abs(d.mean()) / (d.std(ddof=1) / np.sqrt(len(d))))}
    ap = {n: [panel_ap(s, x[:, i].astype(np.float32), labels, refs, pool) for i in range(k)]
          for n, x in (("release", r), ("port", p))}
    return out | {"panel_ap": ap, "panel_ap_difference": float(abs(np.mean(ap["port"]) - np.mean(ap["release"]))),
                  "panel_ap_release_sd": float(np.std(ap["release"], ddof=1))}


def acceptance(s: Settings, panel: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray],
               port: Mapping[str, np.ndarray] | None, labels: Labels, tf_records: Sequence[Mapping[str, Any]],
               pool: Executor | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
    """Every check with its value, limit and outcome, and the per-frame contract table.

    Without ``port`` only the release and the input contract are judged.

    .. code-block:: python

        record, table = acceptance(s, panel, reference, port, labels, records)
    """
    a, e = s.r3["fcunet"]["accept"], s.v2["evaluation"]
    refs = SC.reference_attributes(labels.references, labels.frames, e["weak_percentile"], e["strong_percentile"])
    mean = np.asarray(reference["mean"], np.float64).mean(axis=1)
    table = input_contract(panel, mean, reference["wrong_mean"], labels.frames)
    offset, synthetic = registration(s, mean.astype(np.float32), labels, refs, pool), synthetic_extraction(s)
    by_angle = table.groupby("alpha_mrad")["probe_gain"]
    better = by_angle.agg(lambda g: (g > 0).mean())
    checks: dict[str, tuple[Any, Any, bool]] = {}

    def check(name: str, value: Any, limit: Any, passed: Any) -> None:
        checks[name] = (value, limit, bool(passed))

    done = [r["checks"] for r in tf_records]
    for name, value in (("release_layer_parity", all(c["layer_parity"]["passed"] for c in done)),
                        ("release_input_layer_parity", all(c["lambda_parity"]["passed"] for c in done)),
                        ("release_dropout_active", all(c["dropout_active"] for c in done)),
                        ("release_weights_unchanged", all(c["weights_unchanged"] for c in done)),
                        ("output_finite", bool(table["finite"].all()))):
        check(name, value, True, value)
    v = float(table["probe_offset_px"].max())
    check("probe_center_px", v, a["probe_center_px"], v <= a["probe_center_px"])
    v = max(abs(offset["row"]), abs(offset["col"]))
    check("registration_px", v, a["registration_px"], v <= a["registration_px"])
    v, n = orientation(table, a["orientation_self_correlation"])
    check("orientation_fraction", v, a["orientation_fraction"],
          v >= a["orientation_fraction"] and n >= a["orientation_comparisons"])
    v = float(((table["best_shift_row"] == 0) & (table["best_shift_col"] == 0)).mean())
    check("origin_fraction", v, a["origin_fraction"], v >= a["origin_fraction"])
    v = float((table["probe_gain"] > 0).mean())
    check("correct_probe_fraction", v, a["correct_probe_fraction"], v >= a["correct_probe_fraction"])
    check("correct_probe_each_angle", {str(k): float(x) for k, x in better.items()}, a["correct_probe_each_angle"],
          (better > a["correct_probe_each_angle"]).all() and (by_angle.median() > 0).all())
    check("synthetic_peaks", synthetic["recovered"], a["synthetic_peaks"],
          synthetic["recovered"] >= a["synthetic_peaks"])
    contract = all(p for _, _, p in checks.values())
    record: dict[str, Any] = {"contract_passed": contract, "orientation_comparisons": n, "registration": offset,
                              "synthetic": synthetic}
    if port is not None:
        q = port_parity(s, reference, port, labels, refs, pool)
        port_checks = {
            "port_relative_l2": (q["dropout_free_relative_l2"], a["port_relative_l2"],
                                 q["dropout_free_relative_l2"] <= a["port_relative_l2"]),
            "repeat_distance_ratio": (q["repeat_distance_ratio"], a["repeat_distance_ratio"],
                                      q["repeat_distance_ratio"] <= a["repeat_distance_ratio"]),
            "spread_ratio": (q["spread_ratio"], a["spread_ratio"],
                             a["spread_ratio"][0] <= q["spread_ratio"] <= a["spread_ratio"][1]),
            "map_mean_z": (q["map_mean_z"], a["map_statistic_z"], q["map_mean_z"] <= a["map_statistic_z"]),
            "map_max_z": (q["map_max_z"], a["map_statistic_z"], q["map_max_z"] <= a["map_statistic_z"]),
            "peak_ap_difference": (q["panel_ap_difference"], (limit := max(a["peak_ap_difference"],
                                                                           2 * q["panel_ap_release_sd"])),
                                   q["panel_ap_difference"] <= limit)}
        checks |= {k: (x, y, bool(z)) for k, (x, y, z) in port_checks.items()}
        record |= {"port": q, "gpu_passed": contract and all(bool(z) for _, _, z in port_checks.values())}
    record["checks"] = {k: {"value": x, "limit": y, "passed": z} for k, (x, y, z) in checks.items()}
    return record, table
