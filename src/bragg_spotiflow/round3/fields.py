"""Field dictionary of the Round 3 report folder: every table, every column, its meaning and unit.

.. code-block:: python

    describe("weak_recall")        # ('recall of the weakest quarter ...', 'fraction')
"""

from __future__ import annotations

import re

TABLES = {
    "training_curves": "validation panel and training losses per epoch of the six fits (epoch 0 = before training)",
    "gradients": "calibration: gradient of the shared parameters on identical batches for the three arms",
    "gradient_regions": "calibration: weights and logit gradients by strength quarter of the nearest peak",
    "diagnosis_synthetic": "ideal two-peak targets decoded by the unchanged decoder, one row per geometry and phase",
    "diagnosis_stages": "where A8 peaks are lost: ideal targets of real frames, and the E1 replay (descriptive)",
    "diagnosis_pairs": "close pairs of the same sources by separation bin",
    "validation_settings": "all validated settings at every FP mark; the choice was made at mark 50",
    "validation_operating": "all metrics of every validated setting at its mark-50 threshold, 2 px and 1 px matching",
    "validation_curves": "recall and precision against counted FP per frame on validation (thinned)",
    "selection_spotiflow": "ranked Spotiflow settings (seed means); the first row was chosen",
    "selection_fcunet": "ranked FCU-Net settings; the first row was chosen",
    "test_metrics": "locked pipelines on test: every metric with its own 95% family-bootstrap interval",
    "test_operating_points": "all frozen validation thresholds applied to test",
    "test_curves": "recall and precision against counted FP per frame on test (thinned, descriptive)",
    "test_missed_by_stage": "where A8 peaks of the test split are lost at the primary threshold",
    "test_frames": "counts per test frame and pipeline at the primary threshold (parts in manifest order)",
    "contrasts": "paired differences A - B (seed mean) with 95% intervals from shared family resamples",
    "strata": "both sides and paired differences in every analysis group; alpha 0 = all angles",
    "recovered_and_missed": "A8 peaks found by both, one or neither side of a contrast, per seed",
    "common_rate": "descriptive: both systems at each other's realized FP rate, cutoffs read from test",
    "seed_sensitivity": "single-seed values and their range (not a confidence interval)",
    "without_inspected_families": "primary contrast without the families of the six previously inspected frames",
    "fcunet_checks": "technical acceptance checks of the FCU-Net benchmark with their limits",
    "fcunet_contract_panel": "input-contract measurements per panel frame",
    "fcunet_overlap": "overlap of our splits with the parent simulation library",
    "timing": "warm inference time from raw planes in memory to the final peak list",
    "compute": "GPU time per stage and inference time per split",
}

METRICS = {
    "weak_recall": (("recall of the peaks in the weakest strength quarter of their frame, all frames pooled; primary "
                     "metric"), "fraction"),
    "recall": ("found A8 peaks / all A8 peaks", "fraction"),
    "precision": ("TP / (TP + counted FP); ignored detections are left out", "fraction"),
    "f1": ("harmonic mean of precision and recall", "fraction"),
    "ap": ("count AP: area under precision-recall over the whole ranking", "fraction"),
    "irap": ("strength-weighted AP (IR-AP): the gain of a peak is its share of the strength, families weigh the same",
             "fraction"),
    "strength_recall": ("found share of the A8 strength, families weigh the same", "fraction"),
    "strong_recall": ("recall of the strongest tenth of each frame", "fraction"),
    "mae_px": ("mean distance of matched detections", "px"), "rmse_px": ("root mean square distance of matches", "px"),
    "fp_per_frame": ("counted false positives per frame, empty frames included", "per frame"),
    "tp_per_frame": ("true positives per frame", "per frame"), "fn_per_frame": ("missed peaks per frame", "per frame"),
    "detections_per_frame": ("detections before exclusions", "per frame"),
    "ignored_per_frame": ("detections that claimed an unresolved A8 site", "per frame"),
    "ignored_score_3_to_5_per_frame": ("ignored because the site has 3 <= z < 5", "per frame"),
    "ignored_shoulder_per_frame": ("ignored because the site is a shoulder without a dip", "per frame"),
    "duplicate_per_frame": ("FP within the match radius of an already claimed peak", "per frame"),
    "duplicate_rate": ("duplicates / detections", "fraction"),
    "near_duplicate_rate": ("detections within 1 px of a higher-ranked one / detections", "fraction"),
    "munshi_tp_int": ("matched share of the predicted strength, family mean", "fraction"),
    "munshi_fp_int": ("unmatched share of the predicted strength, family mean", "fraction"),
    "munshi_fn_int": ("missed share of the A8 strength, family mean", "fraction"),
    "matched_fraction_before_exclusions": ("TP / all detections, ignored ones included", "fraction"),
    "pair_recall": ("close pairs (<= 5 px) with both members matched within min(2 px, half the separation)",
                    "fraction"),
    "munshi_accuracy": (("adapted Munshi score TP / (TP + FP + FN): TP and FP are shares of the predicted strength in "
                         "the system's own units, FN the missed share of the A8 strength; own matching by distance "
                         "within 2.5 px; undefined frames left out; family mean"), "fraction"),
    "munshi_accuracy_missing_zero": ("the same, frames without any detection count as zero", "fraction"),
}

COUNTS = {"tp": "true positives", "fp": "counted false positives", "fn": "missed A8 peaks",
          "ignored": "detections on unresolved sites", "n_ref": "A8 peaks", "weak_tp": "found weak-quarter peaks",
          "weak_n": "weak-quarter peaks", "pair_n": "close pairs", "pair_both": "close pairs with both members found",
          "n_frames": "frames"}

COLUMNS = {
    "fit": ("arm and seed", ""),
    "arm": ("E4 no weights, E5 more weight on strong peaks, E6 more weight on the weakest quarter", ""),
    "seed": ("training seed", ""), "epoch": ("epoch", ""), "update": ("optimizer updates", ""),
    "lr": ("learning rate", ""), "batch": ("calibration batch, or frames per batch in timing", ""),
    "pipeline": ("system, seed or score, and NMS radius: <system>@nms<px>", ""),
    "system": ("system, or crystal system", ""),
    "score": ("ranking score", ""), "nms_px": ("anchor NMS radius", "px"),
    "fp_mark": ("FP budget per frame that fixed the threshold on validation", "per frame"),
    "threshold": ("score cutoff: detections with score >= threshold", "score"),
    "selected": ("chosen on validation", ""), "eligible": ("within 0.01 count AP of the system's best", ""),
    "order": ("fixed configuration order, last tie-break", ""), "metric": ("metric, see this dictionary", ""),
    "value": ("point value", "as the metric"), "low": ("2.5% bootstrap percentile", "as the metric"),
    "high": ("97.5% bootstrap percentile", "as the metric"), "draws": ("bootstrap draws", ""),
    "undefined_draws": ("draws in which the metric is undefined; the bounds then leave them out", "count"),
    "matching_px": ("match radius for A8 peaks; the ignore radius is always 2 px", "px"),
    "contrast": ("A - B; primary = selected Spotiflow - selected FCU-Net", ""),
    "a": ("value or pipeline A (seed mean)", "as the metric"), "b": ("value or pipeline B", "as the metric"),
    "difference": ("A - B, seed mean", "as the metric"), "group": ("analysis group", ""),
    "level": ("level of the group; ranges are half-open", ""), "alpha": ("angle, 0 = all", "mrad"),
    "alpha_mrad": ("convergence semiangle, 0 = all", "mrad"), "thickness_A": ("specimen thickness", "angstrom"),
    "frame_id": ("frame identifier <uuid>/<sim>/t<depth>", ""), "crystal_system": ("crystal system", ""),
    "family": ("crystal family index within the split (bootstrap unit)", ""), "frames": ("frames", "count"),
    "families": ("crystal families that contribute", "count"),
    "references": ("A8 peaks (pairs in pair groups)", "count"),
    "weak_references": ("weak-quarter A8 peaks", "count"), "found": ("found peaks (pairs in pair groups)", "count"),
    "subset": ("all peaks or the weakest quarter", ""), "source": ("frames and maxima the row describes", ""),
    "both": ("both sides, or both pair members, found", "count"), "only_a": ("found by A only", "count"),
    "only_b": ("found by B only", "count"), "neither": ("found by neither", "count"),
    "recovered_per_frame": ("found by A only", "per frame"), "missed_per_frame": ("found by B only", "per frame"),
    "below_cutoff": ("lost: the best maximum lies below the threshold", "count"),
    "suppressed_by_nms": ("lost: removed by a stronger neighbor", "count"),
    "matched_elsewhere": ("lost: the detection matched another peak", "count"),
    "moved_by_refinement": ("lost: refinement moved it out of the radius", "count"),
    "no_raw_maximum": ("lost: no raw maximum near the peak", "count"),
    "bin": ("separation bin index of evaluation.pair_edges_px", ""), "pairs": ("close pairs", "count"),
    "two_raw_maxima": ("pair keeps two distinct raw maxima", "count or flag"),
    "both_matched": ("both members matched", "count"), "direction_deg": ("pair direction", "degree"),
    "separation_px": ("center separation", "px"), "phase_row": ("subpixel phase of the first center", "px"),
    "phase_col": ("subpixel phase of the first center", "px"), "raw_maxima": ("maxima before NMS", "count"),
    "rate": ("which FP rate both systems were set to", ""), "range": ("largest - smallest seed value", "as the metric"),
    "pipelines": ("group of seeds", ""), "check": ("acceptance check", ""), "limit": ("limit fixed beforehand", ""),
    "passed": ("whether the check passed", ""), "stage": ("job stage", ""), "gpu_hours": ("charged GPU time", "h"),
    "split": ("data split", ""), "seconds": ("wall time", "s"), "item": ("quantity", ""),
    "candidates_per_frame": ("maxima that survive NMS", "per frame"),
    "seconds_per_frame": ("time per frame at this batch size", "s"), "latency_seconds": ("time per batch", "s"),
    "network_seconds_per_frame": ("preprocessing, network (five passes for FCU-Net) and transfer", "s"),
    "decode_seconds_per_frame": ("peak extraction in one process", "s"),
    "gpu_peak_bytes": ("peak allocated GPU memory", "byte"), "device": ("device", ""),
    "region": ("strength quarter of the nearest peak, or background", ""), "pixels": ("finest pixels", "count"),
    "target_mass": ("sum of the target", ""), "weight_base": ("summed pixel weight without the arm's multipliers", ""),
    "weight_new": ("summed pixel weight with them", ""), "logit_gradient_base": ("summed |dL/dlogit| before", ""),
    "logit_gradient_new": ("summed |dL/dlogit| after", ""),
    "weight_redistributed": ("share of the summed weight that moved between pixels", "fraction"),
    "largest_frame_weight_error": ("largest relative change of a frame's summed weight", "fraction"),
    "cosine_change_heatmap": ("cosine between the change and the heatmap gradient", ""),
    "train_seconds_cumulative": ("training time so far", "s"), "val_seconds": ("validation time", "s"),
}

PATTERNS = [
    (r"(val|train)_(.+)", "{0} panel or training value of `{1}` (losses are unitless)"),
    (r"grad_(.+)", "gradient norm: {0}"), (r"change_over_(.+)", "gradient change relative to the {0} gradient"),
    (r"(both|survivors|both_close)_nms_([23])", "ideal pair after {1} px NMS: {0}"),
    (r"(difference|ap|weak_recall)_s(?:eed)?(\d)", "`{0}` of seed {1}"), (r"seed(\d)", "value of seed {0}"),
    (r"(.+)_(a|b|difference|low|high)", "`{0}`: side {1} (a, b), their difference, or its 95% bounds"),
    (r"(.+)\|(.+)", "`{1}` of pipeline {0} in this frame"),
]


def describe(column: str) -> tuple[str, str]:
    """Meaning and unit of a column of any exported table.

    Raises
    ------
    KeyError
        If the dictionary does not cover the column.

    .. code-block:: python

        describe("recall_difference")
    """
    if column in METRICS:
        return METRICS[column]
    if column in COLUMNS:
        return COLUMNS[column]
    if column in COUNTS:
        return COUNTS[column], "count"
    for pattern, text in PATTERNS:
        if m := re.fullmatch(pattern, column):
            inner = m.group(1) if m.group(1) in METRICS else m.group(m.lastindex or 1)
            return text.format(*m.groups()), METRICS[inner][1] if inner in METRICS else ""
    raise KeyError(f"no description for column {column!r}")
