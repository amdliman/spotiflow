"""The archived E1 detections of the six test frames, scored again against A8 labels.

Only the saved ``spots.csv`` is used: predicted positions, logits and rank order stay as they are, no model runs and
nothing is decoded again. The change is a change of reference labels for the same predictions.

.. code-block:: python

    pred, refs = archived_case(spots, "04")
    table, missed = rescore(pred, refs, sites, alpha=1, scoring=s.a8["scoring"])
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import LABELS, PEAK, REASONS, UNRESOLVED, eligible_sites
from bragg_spotiflow.a8.scoring import STATUS, band_index, match_three_classes
from bragg_spotiflow.matching import ranked_match

OLD, NEW = ("TP", "FP"), ("TP", "ignored", "FP")


def read_spots(path: Path) -> pd.DataFrame:
    """The archived prediction and miss ledger with exact float values.

    .. code-block:: python

        spots = read_spots(s.review_dir / "spots.csv")
    """
    return pd.read_csv(path, dtype={"case": str})


def archived_case(spots: pd.DataFrame, case_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predictions (TP and FP rows, in rank order) and A7 references (TP and FN rows, in label order) of one case.

    Raises
    ------
    ValueError
        If ranks repeat, logits increase with rank, reference ordinals have gaps, or matching the predictions to the
        archived references does not give the archived statuses, partners and distances.

    .. code-block:: python

        pred, refs = archived_case(spots, "04")
        len(pred), len(refs)   # (817, 564)
    """
    rows = spots[spots["case"] == case_id]
    pred = rows[rows["classification"] != "FN"].sort_values("prediction_id").reset_index(drop=True)
    refs = rows[rows["classification"] != "FP"].sort_values("reference_id").reset_index(drop=True)
    if pred["prediction_id"].duplicated().any() or (np.diff(pred["logit"]) > 0).any():
        raise ValueError(f"case {case_id}: archived ranks are not a descending ranking")
    if refs["reference_id"].tolist() != list(range(len(refs))):
        raise ValueError(f"case {case_id}: archived A7 references are incomplete")
    index, distance = ranked_match(pred[["pred_row", "pred_col"]].to_numpy(), refs[["ref_row", "ref_col"]].to_numpy(),
                                   2.0)
    archived = pred["reference_id"].fillna(-1).to_numpy(np.int64)
    if not np.array_equal(index, archived) or not np.allclose(distance, pred["distance_px"], rtol=0, atol=1e-9,
                                                              equal_nan=True):
        raise ValueError(f"case {case_id}: archived matches are not reproduced")
    return pred, refs


def rescore(pred: pd.DataFrame, refs: pd.DataFrame, sites: pd.DataFrame, alpha: int, scoring: Mapping[str, float],
            edges: Sequence[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Old and new status of every archived prediction, and every unmatched reference of both label sets.

    ``sites`` holds all A8 candidates of the triplet with ``site_id``; only peaks and unresolved sites eligible at
    ``alpha`` take part in matching. The nearest candidate of any class is reported for orientation only.

    .. code-block:: python

        predictions, missed = rescore(pred, refs, sites, 1, s.a8["scoring"], s.a8["radial_edges_px"])
    """
    keep = eligible_sites(sites["row"], sites["col"], alpha)
    label = sites["label"].to_numpy()
    peaks = sites[keep & (label == PEAK)].reset_index(drop=True)
    unresolved = sites[keep & (label == UNRESOLVED)].reset_index(drop=True)
    points = pred[["pred_row", "pred_col"]].to_numpy(np.float64)
    out = match_three_classes(points, peaks[["row", "col"]].to_numpy(), unresolved[["row", "col"]].to_numpy(),
                              scoring["match_radius_px"], scoring["ignore_radius_px"])

    def pick(table: pd.DataFrame, column: str, index: np.ndarray) -> pd.Series:
        return table[column].reindex(index).reset_index(drop=True).where(index >= 0)

    radius = np.hypot(points[:, 0] - a7.CENTER[0], points[:, 1] - a7.CENTER[1])
    near_distance, near = cKDTree(sites[["row", "col"]].to_numpy()).query(points) if len(points) else ([], [])
    new = pd.Series(out["status"]).map(STATUS)
    predictions = pd.DataFrame({
        "prediction_id": pred["prediction_id"], "rank": np.arange(len(pred)), "logit": pred["logit"],
        "confidence_sigmoid": pred["confidence_sigmoid"], "row": points[:, 0], "col": points[:, 1],
        "radius_px": radius, "q_inv_A": radius * a7.DQ, "radial_band": band_index(radius, edges),
        "old_status": pred["classification"], "old_a7_id": pred["reference_id"].map(
            lambda v: f"a7_{alpha}mrad_{int(v):04d}", na_action="ignore"),
        "old_distance_px": pred["distance_px"], "new_status": new,
        "transition": pred["classification"] + "_to_" + new,
        "new_site_id": pick(peaks, "site_id", out["peak"]).fillna(pick(unresolved, "site_id", out["site"])),
        "new_distance_px": out["distance"],
        "ignored_reason": pick(unresolved, "reason", out["site"]).map(REASONS),
        "duplicate": out["duplicate"], "ignored_beside_claimed_peak": out["ignored_beside_claimed_peak"],
        "nearest_candidate_id": sites["site_id"].to_numpy()[near] if len(points) else [],
        "nearest_candidate_label": sites["label"].map(LABELS).to_numpy()[near] if len(points) else [],
        "nearest_candidate_z": sites["z"].to_numpy()[near] if len(points) else [],
        "nearest_candidate_distance_px": near_distance})
    old_missed = refs[refs["classification"] == "FN"]
    new_missed = peaks[~np.isin(np.arange(len(peaks)), out["peak"])]
    unclaimed = unresolved[~np.isin(np.arange(len(unresolved)), out["site"])]
    parts = [
        pd.DataFrame({"reference_set": "A7", "reference_id": old_missed["reference_id"].map(
            lambda v: f"a7_{alpha}mrad_{int(v):04d}"), "status": "false_negative", "row": old_missed["ref_row"],
            "col": old_missed["ref_col"], "z": old_missed["z"], "I_G": old_missed["I_G"],
            "archived_miss_reason": old_missed["miss_reason"]}),
        *(pd.DataFrame({"reference_set": "A8", "reference_id": t["site_id"], "status": status, "row": t["row"],
                        "col": t["col"], "z": t["z"], "I_G": t["I_G"], "archived_miss_reason": None})
          for t, status in ((new_missed, "false_negative"), (unclaimed, "unclaimed_unresolved")))]
    missed = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
    missed["radius_px"] = np.hypot(missed["row"] - a7.CENTER[0], missed["col"] - a7.CENTER[1])
    missed["q_inv_A"] = missed["radius_px"] * a7.DQ
    missed["radial_band"] = band_index(missed["radius_px"].to_numpy(), edges)
    return predictions, missed


def transition_counts(predictions: pd.DataFrame, missed: pd.DataFrame) -> dict[str, int]:
    """All old-to-new status counts of one case, with misses, duplicates and totals.

    .. code-block:: python

        transition_counts(predictions, missed)["FP_to_ignored"]
    """
    out = {f"old_{a}": int((predictions["old_status"] == a).sum()) for a in OLD}
    out["old_FN"] = int(((missed["reference_set"] == "A7") & (missed["status"] == "false_negative")).sum())
    out |= {f"{a}_to_{b}": int((predictions["transition"] == f"{a}_to_{b}").sum()) for a in OLD for b in NEW}
    out |= {f"new_{b}": int((predictions["new_status"] == b).sum()) for b in NEW}
    out["new_FN"] = int(((missed["reference_set"] == "A8") & (missed["status"] == "false_negative")).sum())
    out["new_duplicate_FP"] = int(predictions["duplicate"].sum())
    out["new_unclaimed_unresolved"] = int((missed["status"] == "unclaimed_unresolved").sum())
    return out


def radial_transitions(predictions: pd.DataFrame, edges: Sequence[float], outer: float) -> list[dict[str, Any]]:
    """Fate of the original false positives per prediction-radius band, with the outer subtotal and the total.

    .. code-block:: python

        radial_transitions(predictions, [0, 32, 64, 96, 128], 96)[-1]["old_FP"]
    """
    false = predictions[predictions["old_status"] == "FP"]
    rows = []
    bounds = [*zip(edges, [*edges[1:], None], strict=True), (outer, None), (0, None)]
    names = [*(f"band_{k}" for k in range(len(edges))), "outer_subtotal", "all"]
    for name, (low, high) in zip(names, bounds, strict=True):
        part = false[(false["radius_px"] >= low) & (false["radius_px"] < (np.inf if high is None else high))]
        rows.append({"region": name, "r_min_px": low, "r_max_px_exclusive": high, "q_min_inv_A": low * a7.DQ,
                     "q_max_inv_A_exclusive": None if high is None else high * a7.DQ, "old_FP": len(part),
                     **{f"FP_to_{b}": int((part["new_status"] == b).sum()) for b in NEW}})
    return rows
