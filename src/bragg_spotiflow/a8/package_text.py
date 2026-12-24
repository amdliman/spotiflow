"""Fixed text of the portable package: data dictionary, units and README.

.. code-block:: python

    COLUMNS["dip"]
"""

from __future__ import annotations

UNITS = {
    "row, col": "detector pixels, zero-based, subpixel; row increases downward",
    "*_px": "detector pixels, or number of pixels for eligible_px and ignored_px",
    "q_*": "1/A (0.02 1/A per pixel, zero at pixel 128)",
    "thickness_A": "A",
    "alpha_mrad": "mrad (convergence semiangle)",
    "dataPots, mean, mean_smoothed, *height*, ring_median, ring_spread, interior_min, I_G":
        "native linear dataPots values; the source files name no unit",
    "z, z_*": "dimensionless: (smoothed value - ring median) / (1.4826 x ring MAD)",
    "dip": "dimensionless: fall in units of the site's ring spread",
    "logit": "raw model output",
}

_BANDS = {f"{series}_band{k}": f"{text} with {low} <= radius < {high} px"
          for series, text in (("a7", "A7 centers"), ("a7_retained", "retained A7 centers"), ("peaks", "A8 peaks"),
                               ("added", "added A8 peaks"), ("unresolved", "unresolved sites"))
          for k, (low, high) in enumerate(((0, 32), (32, 64), (64, 96), (96, 128), (128, "corner")))}

COLUMNS = {
    # identification
    "case_id": "01-06: archived test frames in their original order; D01 onward: development frames",
    "selection": "historical_test, follow_up_example, ordinary or targeted",
    "category": "what the case was selected to show",
    "selection_reason": "exact selection rule and value",
    "split": "train, validation or test in the project's family split",
    "uuid": "specimen", "material_id": "Materials Project ID", "formula": "reduced formula",
    "crystal_system": "parent structure, see crystallography_source",
    "space_group_number": "parent structure", "space_group_symbol": "parent structure",
    "crystallography_source": "origin of the crystallographic columns",
    "selected_alpha_mrad": "angle of the frame under review", "selected_frame_id": "frame under review",
    **{f"frame_id_{a}mrad": f"source frame at {a} mrad (specimen/simulation/depth)" for a in (1, 2, 4)},
    "frame_id": "specimen/simulation/depth", "alpha_mrad": "angle of this row", "selected": "row of the reviewed angle",
    "thickness_A": "specimen thickness", "depth_index": "zero-based index in the thickness list",
    "rows": "image rows", "cols": "image columns", "center_row": "zero of q", "center_col": "zero of q",
    "dq_inv_A": "reciprocal pixel size", "energy_kV": "beam energy",
    **{f"beam_radius_px_{a}mrad": f"direct-beam exclusion at {a} mrad; sites must lie strictly outside"
       for a in (1, 2, 4)},
    "axis_convention": "array orientation",
    **{f"pots_digest_{a}mrad": f"BLAKE2b-64 of the {a} mrad source plane (float32, C order)" for a in (1, 2, 4)},
    "mean_sha256": "SHA-256 of the float32 mean plane (C order)",
    "index": "pixel index", "q_row_inv_A": "q of this row index (qx)", "q_col_inv_A": "q of this column index (qy)",
    # sites
    "site_id": "A8 candidate, stable within its case: nearest pixel r<row>c<col>",
    "order": "candidate order of the finder (brightest first); decides ties",
    "row": "refined row", "col": "refined column", "pixel_row": "nearest pixel (np.rint)",
    "pixel_col": "nearest pixel (np.rint)", "radius_px": "distance from pixel (128, 128)",
    "q_inv_A": "radius x 0.02", "radial_band": "0: [0, 32), 1: [32, 64), 2: [64, 96), 3: [96, 128), 4: >= 128 px",
    "z": "score; on the mean plane for A8, on the single map for A7",
    **{f"z_{a}mrad": f"score at the same pixel of the {a} mrad map alone (no search)" for a in (1, 2, 4)},
    "ring_median": "median of the 3-7 px ring on the smoothed mean",
    "ring_spread": "1.4826 x MAD of that ring", "smoothed_height": "smoothed mean at the nearest pixel",
    "I_G": "background-subtracted strength (bilinear at the refined center, minus ring median)",
    "label": "peak, unresolved or background", "reason": "rule that decided the label",
    "neighbor_id": "nearest strictly brighter candidate with z >= 5 (any distance)",
    "separation_px": "distance to that neighbor; empty if there is none",
    "dip": "empty if that neighbor is farther than 5 px; decides the label only for z >= 5",
    **{f"eligible_{a}mrad": f"site may be used with the {a} mrad file" for a in (1, 2, 4)},
    **{f"a7_id_{a}mrad": f"A7 center of the {a} mrad map associated within 0.75 px" for a in (1, 2, 4)},
    "a7_id": "A7 center: a7_<angle>_<ordinal>", "ordinal": "A7 label order in its frame",
    "fate": "what became of the A7 center in the A8 list of the same file",
    "a8_site_id": "associated A8 candidate of any label",
    "displacement_px": "distance between the associated A7 and A8 positions",
    "ambiguous": "another partner was possible within 0.75 px",
    "kind": "example group", "why": "selection rule of the example",
    # close pairs and profiles
    "start_pixel_row": "tested site", "start_pixel_col": "tested site", "end_pixel_row": "brighter neighbor",
    "end_pixel_col": "brighter neighbor", "start_height": "smoothed mean at the start pixel",
    "end_height": "smoothed mean at the end pixel", "interior_pixels": "pixels strictly between both (0 gives dip 0)",
    "interior_min": "lowest interior value", "interior_min_row": "its pixel", "interior_min_col": "its pixel",
    "passes": "dip > 2, so the site stays a peak", "step": "position along the path, 0 = tested site",
    "height": "smoothed mean at this pixel", "role": "start, interior or end",
    # archived detections
    "prediction_id": "archived rank ID of the detection", "rank": "position in the list above the archived cutoff",
    "logit": "archived ranking value", "confidence_sigmoid": "sigmoid of the logit",
    "old_status": "archived status against A7", "old_a7_id": "archived matched A7 center",
    "old_distance_px": "archived matching distance", "new_status": "status against A8: TP, ignored or FP",
    "transition": "<old>_to_<new>", "new_site_id": "peak matched (TP) or unresolved site that absorbed it (ignored)",
    "new_distance_px": "distance to new_site_id", "ignored_reason": "reason of the absorbing unresolved site",
    "duplicate": "FP within 2 px of a peak or unresolved site that an earlier detection claimed",
    "ignored_beside_claimed_peak": "ignored detection within 2 px of a peak claimed by another detection",
    "nearest_candidate_id": "nearest A8 candidate of any label or eligibility, for orientation only",
    "nearest_candidate_label": "its label", "nearest_candidate_z": "its score",
    "nearest_candidate_distance_px": "its distance",
    "reference_set": "A7 (archived) or A8", "reference_id": "a7_id or site_id",
    "status": "false_negative or unclaimed_unresolved; in tables of checks: pass, fail or unavailable",
    "archived_miss_reason": "archived decoding stage at which the A7 center was missed",
    **{f"old_{k}": f"{k} against A7" for k in ("TP", "FP", "FN")},
    **{f"{a}_to_{b}": f"old {a} that is now {b}" for a in ("TP", "FP") for b in ("TP", "ignored", "FP")},
    "new_TP": "detections matched to an A8 peak", "new_ignored": "detections absorbed by an unresolved site",
    "new_FP": "remaining detections", "new_FN": "A8 peaks without a detection",
    "new_duplicate_FP": "new_FP flagged as duplicate", "new_unclaimed_unresolved": "unresolved sites without detection",
    "region": "band_<k>, outer_subtotal (radius >= 96 px) or all", "r_min_px": "inclusive",
    "r_max_px_exclusive": "exclusive; empty = up to the corners", "q_min_inv_A": "inclusive",
    "q_max_inv_A_exclusive": "exclusive; empty = up to the corners",
    # counts
    "frames": "number of files (denominator)", "specimens": "number of specimens",
    "candidates": "candidates of the triplet in the discovery region", "background": "of these, z < 3",
    "a7": "A7 centers", "a7_retained": "A7 centers that are A8 peaks", "peaks": "eligible A8 peaks",
    "unresolved": "eligible unresolved sites", "unresolved_score": "of these, 3 <= z < 5",
    "unresolved_shoulder": "of these, z >= 5 and dip <= 2",
    "close_peaks": "peaks with a brighter neighbor within 5 px and dip > 2", "added": "A8 peaks without an A7 center",
    "added_outer": "added peaks at radius >= 96 px",
    "near_threshold": "eligible sites with |z - 5|, |z - 3| or (for z >= 5) |dip - 2| <= 0.25",
    "ambiguous_associations": "A7 centers with an ambiguous association",
    "a7_to_unresolved_score": "A7 centers now unresolved by score",
    "a7_to_unresolved_shoulder": "A7 centers now unresolved by prominence",
    "a7_to_background": "A7 centers whose A8 candidate has z < 3",
    "a7_a8_ineligible": "A7 centers whose A8 candidate falls inside the beam or border exclusion",
    "a7_no_a8_candidate": "A7 centers without any A8 candidate within 0.75 px",
    "a7_moved_to_unresolved": "sum of both unresolved fates",
    "a7_unsupported": "a7_to_background + a7_no_a8_candidate",
    "eligible_px": "pixels outside beam and border exclusion", "ignored_px": "pixels in the A8 ignore mask",
    "ignored_px_study_geometry": "the same with the label study's beam radius (0.71 px smaller)",
    "a7_ignored_px": "eligible pixels that A7 leaves out today (one per rejected candidate)",
    "ignored_px_fraction": "ignored_px / eligible_px",
    "ignored_px_study_geometry_fraction": "ignored_px_study_geometry / eligible_px",
    "a7_ignored_px_fraction": "a7_ignored_px / eligible_px",
    "eligible_px_per_frame": "eligible pixels in this region of one file",
    "beam_radius_px": "direct-beam exclusion", "eligible_px_study_geometry": "eligible pixels in the study's geometry",
    "frames_with_different_ignore_mask": "files whose ignored area differs between both geometries",
    **_BANDS,
    # checks
    "stage": "stage of the run", "check": "name", "detail": "what was compared", "affected_count": "number affected",
    "affected": "up to 50 affected items, separated by |", "test": "automated test", "seconds": "duration",
    "set": "sample of the label study",
    **{f"difference_{k}": f"{k}: this run minus the label study"
       for k in ("a7", "peaks", "unresolved", "unresolved_shoulder", "background", "ignored_px_study_geometry")},
}

README = """# A8 labels: numerical data for visual review

Plain CSV and JSON. No figures, viewer or interpretation. `manifest.json` lists every file (`assets`), describes every
column (`columns`) and holds units and settings. Trust the package only if `COMPLETE.json` exists; it is written after
every file was read back and recomputed from a clean copy. `SHA256SUMS` covers all files except itself
(`sha256sum -c SHA256SUMS`).

## The rule

A8 labels one specimen and thickness from the mean of its three `dataPots` maps (1, 2, 4 mrad). A7 labels each map
alone (z >= 7, candidates at least 3 px apart).

| Condition on the smoothed mean | Label | `reason` |
|---|---|---|
| z >= 5, no strictly brighter candidate with z >= 5 within 5 px | peak | `no_brighter_neighbor_within_5px` |
| z >= 5, such a neighbor within 5 px, dip > 2 | peak | `dip_above_2` |
| z >= 5, such a neighbor within 5 px, dip <= 2 | unresolved | `shoulder_dip_at_most_2` |
| 3 <= z < 5 | unresolved | `score_3_to_5` |
| z < 3 | background | `score_below_3` |

One site list serves all three files. `eligible_<a>mrad` says whether a site lies outside that file's beam exclusion.
More labels alone do not show better detection.

## Conventions

- Positions are zero-based (row, column), row downward. Array element [row, col] is line `row`, field `col` of a plane
  file. Row follows qx, column follows qy, q = 0 at pixel 128, 0.02 1/A per pixel.
- Planes have no header and hold float32 values as the shortest text that restores them: read as float64, cast to
  float32. Nothing is clipped, scaled, log-transformed or rendered. Masks hold 0 and 1.
- Empty cells mean "not available" or "does not apply"; JSON uses null.
- A case can be empty. Where a simulated slice holds no atoms, all three planes are zero, there are no sites or masks,
  and its site tables hold only their header.
- Radial bands: 0, 32, 64, 96, 128 px, half-open; the last includes the corners. The outer subtotal is >= 96 px.

## Files

| Path | Content |
|---|---|
| `cases.csv` | one row per case: provenance, geometry, source digests, counts of the selected angle |
| `cases/<id>/dataPots_<a>mrad.csv` | the three original planes |
| `cases/<id>/mean.csv`, `mean_smoothed.csv` | their float32 mean; its Gaussian copy (0.5 px), used for z and dip |
| `cases/<id>/eligible_<a>mrad.csv`, `ignore_<a>mrad.csv` | pixel geometry; 2 px ignore mask |
| `cases/<id>/axes.csv` | reciprocal axes |
| `cases/<id>/a8_sites.csv`, `a8_background_<n>.csv` | peaks and unresolved sites; rejected candidates (in parts) |
| `cases/<id>/a7_sites.csv` | A7 centers of all three maps and their fate |
| `cases/<id>/close_pairs.csv`, `profiles.csv` | every tested pair and its ordered pixel path |
| `cases/<id>/example_sites.csv` | representative sites with the rule that picked them |
| `cases/<id>/e1_predictions.csv`, `e1_unmatched_references.csv` | cases 01-06: archived detections, both scorings |
| `summaries/e1_transitions.csv`, `e1_radial_transitions.csv` | counts of those changes, by prediction radius |
| `summaries/case_angles.csv`, `case_label_radial.csv` | label counts of every case and angle, by reference radius |
| `summaries/cohort_*.csv`, `cohort_frames/` | training and validation labels: totals and one row per file |
| `summaries/geometry_difference.csv` | strict beam radius (ours) against the label study's pixel geometry |
| `summaries/study_comparison.csv` | differences from the label study per shared file (if it was available) |
| `summaries/failures.csv`, `checks.csv`, `tests.csv`, `runtime_profile.json` | rejected triplets, checks, timing |

## Rebuild a dip

For a `site_id` in `close_pairs.csv`, take its rows of `profiles.csv` in `step` order. The dip is (`height` of the start
minus the lowest interior `height`) / `ring_spread`; without interior pixels it is 0. A dip of exactly 2 fails.

## Two different associations

- **Label lists** (A7 against A8): one-to-one within 0.75 px, shortest distance first, any A8 label. An A7 center can be
  retained, unresolved, background, ineligible or without a nearby candidate (`fate`).
- **Archived detections** (E1 against labels): within 2 px, in rank order. All detections are matched to peaks first.
  The rest is absorbed by unresolved sites, at most one each, and ignored without credit. What remains is a false
  positive. Model, cutoff, positions and order are the archived ones. Only the reference labels changed.
"""
