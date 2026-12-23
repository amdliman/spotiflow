# E1 | Recover the six CBED examples and identify their crystals

## Assignment for the coding agent on NERSC Perlmutter

Implement and run a small, read-only analysis of the existing six E1 test examples. Save the actual numerical planes, verified crystallographic information, a full-frame error table and an offline HTML comparison. The PI wants to inspect weak and distant spots and decide how much the outer-region errors matter. Complete the extraction and report in this pass. Do not stop at an implementation plan.

Prioritize the original six `dataMeas` images and the crystal table. Save them as soon as the source identities are verified, even if prediction files or viewer dependencies are missing. A failure in downstream analysis must never block this primary deliverable.

Use the existing `spotiflow` environment. This is a CPU task. Reuse the saved predictions and labels. No training, new inference, new simulations, threshold tuning, split changes or access to withheld families. Keep the original results, source datasets and unrelated working files unchanged.

## 1. Identify the exact six frames

Use this order from the previous E1 viewer. These are whole-frame checks at epoch 7, seed 0, validation-selected F1 cutoff. Preserve the IDs, even if chemical formulas repeat.

| Case | mrad | Å | A7 centers | TP | FP | FN | Exact frame_id |
|---|---:|---:|---:|---:|---:|---:|---|
| 01 | 1 | 60 | 526 | 327 | 274 | 199 | `1a3e904f-1530-4acd-b5f2-c7e0669eeb69/229aced2-1551-4987-9480-f6e01fe7d7f9/t02` |
| 02 | 2 | 80 | 587 | 289 | 125 | 298 | `0853fce4-8ea1-4738-870d-0359b275db55/3ec19ab3-5f6d-44ee-87f5-0c2650d3a3e1/t03` |
| 03 | 4 | 380 | 160 | 147 | 19 | 13 | `1e57c765-36bb-4e94-b251-d65ffe6bd697/a390ab41-6adb-4ff5-b425-d3e13d01bfd2/t18` |
| 04 | 1 | 320 | 564 | 440 | 377 | 124 | `999c4d1a-269c-4149-bbcc-53b6093d9e5b/502cd13c-b490-41f3-a0e7-7d5aa84cdff2/t15` |
| 05 | 2 | 420 | 516 | 233 | 234 | 283 | `1a3e904f-1530-4acd-b5f2-c7e0669eeb69/10321242-1664-41ee-9f13-36f15c8ef69f/t20` |
| 06 | 4 | 60 | 472 | 402 | 73 | 70 | `7cd61186-a414-49e3-98c4-4fad3fc9cffe/a2f1f88f-934a-4ec4-827c-f2e964d714bd/t02` |

- Baseline revision `0fa7e7a5fe7b37c76a2fd7379599e132c0a33196`. Compare the table with `reports/sf-bragg-round2/tables/overlay_counts.csv` filtered by test, E1, seed 0, f1, and the lock's `test_figure_frames`. The original panel is `reports/sf-bragg-round2/figures/overlays_test.png`. Match by full ID, never by picture order or nominal angle alone.
- Expect six unique frames and five specimen UUIDs. Cases 01 and 05 share the same specimen UUID. Verify the shared crystal metadata, preserve both images and identify their distinct simulation IDs. Both thickness and semiangle change, so this pair cannot isolate an angle effect.
- Load settings via `src/bragg_spotiflow/round2/settings.py` and the existing YAML files. Respect configured path overrides. Expected locations are below.

| Resource | Expected location |
|---|---|
| Project | `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow` |
| Data root | `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/unrotated_data/ml-ai-4dstem-main-unrotated` |
| Runs root | `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs` |
| Source manifest | `sf-bragg-v2/manifest/frames.parquet` under the runs root |
| Round 2 lock | `sf-bragg-round2/lock/lock.json` under the runs root |
| Predictions | `sf-bragg-round2/evaluation/predictions/E1-s0-e007_test.parquet` under the runs root |

Resolve each frame to exactly one test manifest row. For prediction column `frame`, use the zero-based position in the manifest filtered to test and reset in its saved order, as in `train.load_split`. Do this before selecting the six. Verify the frame-ID order against the prediction sidecar, checkpoint identity and lock. Read only relevant rows/columns where possible.

## 2. Recover the crystal information first

Use `bragg_spotiflow.data.read_catalog(cfg)` on the original local `master_simulation.pkl`. Join the six manifest rows to catalog rows on both `uuid` and `sim_id`. Verify `rel_path`, angle, material ID, formula, crystal system and `recipe_ok`. Use `catalog_row` to inspect additional original fields. Follow `structure_rel` or `structure_save_name` using `round2/evidence.py::structure_paths` and inspect the original atom file using `round2/lattice.py::read_xyz` where applicable.

For each case, provide the following in a human-readable table and machine-readable records.

- **Identity** — case, full frame ID, parent specimen UUID, simulation ID, family, Materials Project ID or exact source ID, relative structure and stack paths, depth index, thickness in Å and nm, semiangle, beam energy, reciprocal pixel size, rotation type and any recorded orientation or zone axis.
- **Chemical composition** — original formula, reduced formula, element symbols, stoichiometric ratios and atomic percentages, with a clear basis for the percentages. Recover elemental counts from the catalog's `atomic_numbers` and independently check the actual simulation structure. Report simulation-cell counts separately where a finite box, surfaces or partial occupancies affect composition. Keep the source formula and explain disagreements.
- **Crystal structure** — crystal system, space-group international number and Hermann–Mauguin symbol, lattice centering or Bravais lattice, and structure type/prototype when supported. Give lattice constants a, b, c in Å and angles α, β, γ in degrees when a reliable crystallographic cell is available. Identify whether it is primitive, conventional or another setting. Include a source-linked structure file or a verified CIF for each distinct specimen if available.
- **Provenance and confidence** — record the source field/file or derivation for each key value. The catalog supplies `space_group_system` and `space_group_number`. Prefer the stored symbol where available, otherwise map the number with an established crystallography library and state the setting. Distinguish catalog-reported, derived, independently verified and unavailable values. Cross-check the space group using a periodic parent structure if available, recording tolerances and software. Keep discrepancies visible.

Do not infer space group from a CBED image, assume a prototype from formula alone, report a simulation-box size as a unit cell, or infer [001] solely from “unrotated”. A finite XYZ slab with thermal displacements can have misleading symmetry. Do not silently replace a missing parent structure with a different polymorph. Use local records first. If an external lookup is available and authorized, use the exact material ID, document it as a separate source, and never expose credentials. Missing optional fields must not prevent saving verified results.

## 3. Export original planes and exact detector decisions

1. Open each original `<uuid>/<sim_id>_training.h5` read-only, using the manifest relative path. Read `dataMeas[:, :, depth_index]` and `dataPots[:, :, depth_index]` at native 256 × 256 resolution. Keep source dtype, precision, axes and units. Check the plane digests against the manifest using `data._plane_digest` when available. Record min, max, sum, nonfinite count and key percentiles. Save `dataProbe` once per case if available, with its shape and indexing documented. No reconstructed values from screenshots or inversions of clipped PNGs.
2. Use the cached A7 labels in original ordinal order and the locked E1-s0-e007 F1 logit cutoff (expected 0.0532100573182106). Reuse `round2/scoring.py::match_events` or `matching.py::ranked_match` in saved candidate rank order, inclusive 2 px one-to-one matching. Keep all full-frame decisions before spatial binning. Verify every row of the table above, including TP + FN = A7 centers and TP + FP = selected predictions. Treat rejected candidates with 4 ≤ z < 7 as an optional separate overlay, never as official references.
3. Save a spot-level table with one row per matched pair, extra prediction or missed reference. Include case, classification, prediction and reference IDs, both row/column positions when present, confidence/logit, match distance, A7 strength I_G and z, weak flag, and reason for a miss if reliably available. Preserve nulls. Distinguish confidence, reference strength and observed CBED intensity. Include the native location and radius of both endpoints of a match.

## 4. Produce a self-contained visual comparison

Make `E1_CBED_Crystal_Review.html` usable offline in a desktop browser, without a server, external resources or access to NERSC. Use real arrays, include all six frames, and show the material name/formula, crystal system, space-group symbol and number, composition, acquisition details and whole-frame TP/FP/FN beside each example. The existing HTML is not needed to rebuild the viewer.

- Start with the **unmarked original linear CBED** visible. Show synchronized views for linear intensity, the exact fixed logarithmic network input, and the earlier adaptive display. Use one shared black/white scale for the linear panels across all six frames, initially zero to the global maximum for nonnegative intensities. Provide a shared manual white-level/exposure control, numeric limits and reset. Report clipping and keep the underlying raw values unchanged.
- Compute the fixed view using `inputs.log_window` with offset 7.55e-5 and ceiling 2.02, displayed on [0, 1]. For the adaptive view, apply the original 1st and 99.8th percentiles on the log input outside the direct-beam exclusion as in `round2/figures.py::frame_view`. Label per-frame scaling clearly. Compare against the cached network input.
- Provide full-frame `dataPots` with A7 references, a clean on/off toggle for all markers, independent TP/FP/FN controls, optional rejected A7 sites, and a synchronized zoom or movable crop. Use green circles for TP, red crosses for FP, blue squares for FN and gold rings for rejected sites. Match the existing coordinate orientation. Show original pixel intensity, row, column, radius and reciprocal distance under the cursor. Allow jumping back to the original 72 × 72 weak-rich region via `crop_box`. A user must be able to inspect **any** portion of the full field.
- Add a movable radius ring centered on detector pixel (128, 128). For a selected radius show inner and outer TP, FP, FN, precision, recall, fraction of A7 strength and fraction of recorded CBED intensity. Report the latter outside the direct-beam exclusion and state the denominator. The radius is a diagnostic control only. It must never change the official labels, thresholds or assignments.

## 5. Quantify whether distant errors matter

Use r = hypot(row − 128, col − 128) in pixels and |q| = 0.02 r in inverse Å. Use radial bands [0,32), [32,64), [64,96), [96,128), [128,∞) px including detector corners. Bin TP and FN by reference position and FP by predicted position. State this convention and handle zero denominators as undefined. Preserve whole-frame matches across ring boundaries.

For each frame and the six combined, report counts, precision, recall, FP per 1,000 eligible pixels, share of all FP and FN, share of total I_G and fraction of total I_G missed in each band. Also show measured intensity share separately. Report how much reference strength and how many correctly detected peaks would fall outside a trial radius. Summed bands must recover whole-frame counts. Never equate low intensity with low scientific value. High-angle spots can matter for lattice measurements. Give a brief interpretation of count versus strength tradeoffs without recommending a universal cutoff from six examples. Avoid inferring dynamical or forbidden reflections from A7 disagreements alone. Keep this assignment focused on the six requested patterns.

## 6. Where to save the results

- **Portable handoff for Iman** — create `reports/sf-bragg-round2/e1_six_frame_review/` in the project, containing `README.md`, `crystals.csv`, `crystals.json`, `spots.csv`, `radial_metrics.csv`, `checks.json` and the self-contained HTML. Keep this separate from the existing report files. Use relative paths in portable outputs. Put a six-row crystal comparison at the top of the README, followed by missing fields, evidence sources, radial findings and reproduction instructions.
- **Numerical archive** — create `<runs_root>/sf-bragg-round2/e1_six_frame_review/` with an `images/` folder with six individual native float32 `dataMeas` TIFFs named by case and simulation ID (round-trip check pixel values), plus one lossless NPZ per case containing the original arrays, matched coordinates and metadata, verified source structures or source pointers, checksums and the portable outputs. Bundle this small review as `E1_six_frame_review.zip` alongside the directory so a single download is sufficient. Do not bundle whole simulation stacks, large prediction tables, checkpoints or credentials.
- **Reproducibility** — save the extraction/HTML-generation script as `scripts/export_e1_six_frame_review.py` or an equivalent clearly named entry point, with focused tests. Record the source revision, run IDs, cutoff and input hashes. Leave files ready for review. Do not push generated data or change repository tracking rules.

## 7. Verification and handoff

Run the extraction on the six real cases. Reopen the numerical archive and verify the original arrays, dimensions, digests, frame identities, catalog joins, composition checks and error totals. Check agreement of one known pixel and one known spot in each view. Test switching frames, contrast, overlays, zoom and radius controls in an offline browser if available. Record exactly what was tested. If a source is missing or a check fails, identify the precise file, case and problem. Save verified cases and mark incomplete results explicitly. Never silently substitute another frame.

Return the six-row material/space-group/composition table, exact paths to the HTML, CSVs and ZIP, a single reproduction command, verification status and a short scientific assessment of distant errors. Highlight which values came directly from the simulation catalog and which were independently verified.
