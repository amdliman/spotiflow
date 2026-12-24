# Implement A8 and export the data for visual review

## Assignment for the VS Code agent on NERSC Perlmutter

Implement the final A8 Bragg peak labeling rule alongside A7 in this Spotiflow checkout. Prepare a CPU-only Slurm job that generates and verifies the results on our unrotated data and exports a portable numerical package for a later visual review.

**I will submit the job myself. Your implementation handoff must include exactly one copy-pasteable shell line that submits the complete job. Do not submit it for me.** I will also decide what to commit and push after the run. Leave your changes and outputs local and unstaged. Preserve any edits or staged changes that are already present.

**Do not generate HTML, a viewer, a notebook, figures, a PDF or a narrative report.** Another agent will build the interactive comparison from the files that I push to GitHub. Export the original numerical arrays, coordinates, diagnostic measurements and metadata needed to do that without access to this machine. A short technical README describing the data format is useful.

The central question is whether A8 recovers distinct weak peaks that A7 missed, particularly far from the beam center, while moving shoulders of stronger peaks to the unresolved class. The main historical example is case 04, SO₅. More positive labels alone do not demonstrate better detection.

## Reference and local setup

- Use the private study repository supplied with this assignment, at the reviewed revision. Fetch it with existing authenticated access into a separate reference checkout, or use a verified local copy. Review `followup_v2/REPORT.md` sections 7–8 and the files in `followup_v2/code/`, especially `settings.json`, `common.py`, `01_measure.py`, `01b_prominence.py`, `03_masks.py` and `scoring_a8.py`. The top-level report predates the final prominence rule.
- Reuse our `spotiflow` environment, `configs/experiment.yaml`, existing manifest and split assignments, and utilities in `src/bragg_spotiflow/`. Resolve input, environment and scratch paths from this checkout and site configuration. Implement the method locally. Do not copy private source, private result files, credentials, absolute machine paths or private remote URLs into the public export. Keep reference checkout details in the local run log.
- If private access fails, check for an existing copy and continue with the specification below. Identify any source comparisons that could not be made. Never claim reference parity based only on matching averages.
- CPU only. No training, inference, GPU allocation, new simulations or structure-factor recalculation. Preserve A7, the existing datasets, splits, checkpoints, predictions, reports and production defaults. Use a new versioned directory under the configured scratch runs root. Avoid any general-purpose preparation command that reads unrelated image channels or changes the existing caches.

## 1. Generate versioned labels from dataPots alone

Use the native linear `dataPots` values and acquisition metadata. Never use `dataMeas`, probe images, model output or display-normalized arrays to select, reject or adjust labels. The historical E1 comparison is a separate read-only step after the labels are frozen.

1. Group by crystal UUID and physical thickness, with exactly one corresponding map at each of 1, 2 and 4 mrad. Validate the simulation identities, unrotated orientation, shape, reciprocal axes, beam energy, thickness vectors and split membership. Reject and log missing or inconsistent triplets. Never substitute another crystal, depth or angle.
2. Average the three planes in float64, then convert to float32. Use the existing A7 py4DSTEM candidate finder with `minSpacing=1`, Gaussian σ = 0.5 px, polynomial subpixel refinement and 2 px border. Avoid double smoothing and mutation of A7's global settings. Keep the original A7 score and background-subtracted strength `I_G` on the mean.
3. Use the reference discovery region before finding stronger neighbors. Refined centers must be at least 2 px from the edge and strictly outside the smallest direct-beam exclusion. Compute z at the nearest pixel of the smoothed mean using the 3–7 px ring median and 1.4826 × MAD. Preserve the reference rounding, border and zero-spread behavior.
4. For a candidate with z ≥ 5, find the nearest **strictly brighter** candidate with z ≥ 5, using refined distances and smoothed pixel values for brightness. Use the full eligible candidate pool before any prominence decisions. If the neighbor is within 5 px, measure the intensity drop from the weaker site to the minimum **interior** pixel along the reference straight path, divided by the weaker site's ring spread. Use the reference's rounded pixel path. With no interior pixel the dip is zero. A dip of exactly 2 fails.
5. Assign classes using the following table. Apply the angle-specific beam exclusion afterward, using our exact radius function. Keep one shared coordinate list with separate per-file eligibility. Ineligible regions are excluded from supervision and scoring.

| Condition | Class |
|---|---|
| z ≥ 5, with no brighter qualifying neighbor within 5 px, or with dip > 2 | Peak |
| 3 ≤ z < 5 | Unresolved by score |
| z ≥ 5 with a qualifying neighbor within 5 px and dip ≤ 2 | Unresolved by prominence |
| z < 3 | Background |

Preserve the two unresolved reasons for review. Implement the proposed 2 px ignore mask as a separate output. Within eligible geometry, ignore a pixel only if its nearest unresolved site is within 2 px and strictly closer than its nearest peak. Peaks win ties. Check the pixel geometry carefully. The external mask code subtracts √0.5 from the beam radius for integer pixels, whereas our existing geometry helper uses a strict radius. Keep refined-site eligibility separate from pixel masking. Document and quantify any difference without changing A7.

Store reusable tables with stable IDs, row, column, radius, z, strength, class, reason, stronger neighbor, distance, dip and per-angle eligibility. Track the three source frames, input digests, settings and implementation version, including a digest of the actual source files since the working tree may be uncommitted. Keep full caches in a separate run directory and make reruns resumable.

## 2. Run the checks and generate labels in the batch job

- Start with a small numerical check, then process all eligible training and validation triplets across available thicknesses. Preserve existing exclusions and withheld families. Freeze the rule before examining the six known test examples. Limit test access to those previously reviewed depths and the two companion angle planes needed for each mean. No other test scoring or tuning.
- Compare against the reference functions on matching local inputs when accessible. Join the study's `results/masks_files_confirmation.csv` and `results/masks_files_thickness.csv` by UUID, thickness and angle. Check A7 counts, A8 peaks, unresolved counts and prominence failures per frame, then investigate discrepancies. Check coordinates and classes directly on a subset. The reference `prominence_*.npz` arrays depend on an omitted coordinate table. Never align them by row number without independently verifying site order. Check float32 storage before prominence, half-pixel rounding and beam boundaries.
- Test z and dip boundaries, empty frames, close pairs, equal heights, mask ties, one-to-one matching, angle grouping and unchanged A7 outputs. Save machine-readable pass, fail and unavailable statuses. Report the affected frames and reasons for failed or skipped triplets. Keep partial results clearly marked.

## 3. Choose the cases for detailed numerical export

Preserve cases 01–06 in their existing order using `reports/sf-bragg-round2/e1_six_frame_review/crystals.csv`. Verify frame IDs and depth indices. Cases 01 and 05 share a crystal at different depths and angles. Case 04 is SO₅, `mp-1209240`, 1 mrad, 320 Å, zero-based depth 15, with 564 A7 reference centers.

Add a small reproducible development selection covering the same crystal thin and thick, a surviving close pair, a failed shoulder, a sparse or difficult background and an ordinary example. Use the follow-up's example identities when locally eligible. Preserve the local split policy. Give the exact selection reason and coordinates of useful example sites. Include outer additions and near-threshold cases. Do not select development examples using model predictions.

## 4. Revisit the historical E1 detections separately

After label generation, use the existing `spots.csv` from the six-frame review. Reuse the archived E1 prediction IDs, coordinates and ranking from both TP and FP rows. Exclude FN rows from the prediction list. Preserve the original validation-selected threshold, ordering and decoded positions. Do not rerun the model or change the archived 3 px suppression. The proposed 2 px decoder suppression is a future experiment, distinct from the matching tolerance here.

Match the **entire ranked prediction list** to eligible A8 peaks first. Each prediction takes the nearest unclaimed positive within 2 px inclusive. In the same rank order, let each remaining prediction take the nearest unclaimed unresolved site within 2 px inclusive. An unresolved site absorbs at most one prediction. Mark these predictions ignored. The remaining predictions are false positives. Flag duplicates, keep unmatched positives as false negatives and preserve the reference tie rules. Match across the full image before any radial binning.

Verify the original case 04 totals of 440 TP, 377 FP and 124 FN. For those **377 original FPs**, count how many now match an A8 peak, how many are ignored and how many remain FP. Verify the sum is 377 and preserve the site IDs and distances for every transition. Repeat the accounting for all six frames. Ignored predictions receive no TP credit. Label this as a change in reference labels for the same predictions.

## 5. Export a portable, Git-ready data package

Write the compact package to `reports/sf-bragg-a8/visual_review_data/` in this checkout. Keep full-cohort label caches, large intermediates, raw HDF5 files and logs in scratch. Use relative paths inside the package. Its contents must be sufficient to reconstruct the later visual analysis on a different computer. No external file references, LFS pointers, symlinks to scratch or browser code.

| Output | Required contents |
|---|---|
| `README.md` and `manifest.json` | Short data dictionary, schema version, code and parameter digests, scientific settings, scope, run status, coverage, exclusions, list of assets and units. Use standard JSON with null for unavailable values. |
| `cases.csv` | Case IDs, split, selection reason, UUID, material ID, formula, crystal system and space group when known, all three source frame IDs, selected angle, thickness, depth index, shape, center, beam radii, axis convention and source digests. Preserve provenance for crystallographic metadata. |
| `cases/<id>/` | Full-resolution original linear `dataPots` planes at 1, 2 and 4 mrad, their exact mean and the smoothed mean used for prominence. Include reciprocal axes, per-angle eligibility and ignore masks. Save actual numbers without clipping, logarithms, normalization or rendering. |
| Candidate and correspondence CSVs | Per-angle A7 positions, scores and strengths. All A8 review candidates with stable IDs, subpixel and sampled pixel coordinates, z on the mean and at that location in each single map, ring median and spread, smoothed height, strength, class, reason, neighbor ID, separation, dip, radius and angle eligibility. Preserve rejected candidates for these review cases. |
| Profiles and example sites | For tested close pairs include the ordered pixel path, endpoints, sampled heights, interior minimum and spread so the dip can be independently reconstructed. Provide coordinates of representative retained, added, lost and unresolved sites and mark any ambiguous associations. |
| E1 CSVs | Per-prediction old and new status, rank, confidence or logit, coordinates, old and new matched IDs, distances, duplicate flags, ignored reason, unmatched references, and the per-case transition counts. |
| Numerical summaries and checks | Per-frame and per-thickness cohort totals, mask fractions, radial counts, numerical reference comparisons, failure log, test results, file sizes and SHA-256 checksums. Include denominators and units. |

For the historical comparison between **label lists**, use a deterministic one-to-one association within 0.75 px and record displacements. Distinguish A7 sites demoted to unresolved from sites with no nearby A8 candidate. Keep this separate from 2 px prediction matching. Use radial edges 0, 32, 64, 96 and 128 px and include all corners beyond 128. Use prediction radii for the original FP transitions and reference radii for label counts. Include the subtotal at radius ≥ 96 px. Record both pixels and reciprocal units.

Prefer one numeric CSV per plane, with enough precision to round-trip float32 exactly, and tidy CSV tables split by case when useful. Use zero-based (row, column), row increasing downwards, and preserve axis mapping. The repository ignores NPZ, NPY, Parquet, ZIP and several other formats. Do not make the portable data depend on ignored files or change global ignore rules. Keep individual files small enough for direct GitHub retrieval. Provide a deterministic file index so the reporting agent can load the entire package by relative path.

**Verify the export in the job.** Read back the portable files without consulting scratch data, check array values against source digests where applicable, recompute the mean, sample profiles and counts, check that all IDs resolve and every case has its required assets. Reconcile summaries against the detailed tables. Use a clean temporary copy to catch hidden path dependencies. Exclude the checksum file itself from its own digest list. Write an explicit completion status only after validation. Check that the intended files are visible to Git. Write a local list of paths for me to commit. Do not stage, commit or push anything.

## 6. Give me one submission command

Prepare a dedicated CPU launcher and batch script using the conventions in `slurm/launch_round2.sh`, `slurm/round2_cpu.sbatch` and the existing local site settings. Do not invoke the Round 2 training pipeline. The launcher should resolve the project directory and environment, request CPU resources only, create log directories, submit the full workflow with `sbatch`, and print the job ID and output paths. All verification and export steps must run automatically in that workflow.

Before handing it to me, check shell syntax and imports, run lightweight local tests allowed by the site, and validate the exact resource request with `sbatch --test-only` where available. Do not run the full workload on a login node. Do not launch a real job.

**Start your final reply with the one exact, ready-to-paste submission command in a single-line shell code block.** Use the actual resolved checkout path, with no placeholders, manual edits, separate activation or preliminary commands. A one-line call to your launcher that issues `sbatch` is appropriate. Then briefly give the preflight results, expected log location, completion marker and folder I should commit after success. Clearly distinguish preflight checks from work awaiting my submission.
