# A8 labels: numerical data for visual review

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
