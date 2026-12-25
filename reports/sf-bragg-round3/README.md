# Spotiflow Round 3: data for the final report

Tables, figures and aligned examples of `sf-bragg-round3`. This folder is data, not the report. Brief:
`prompts/Spotiflow_Round_3_A8_and_FCU_Net.md`. Reference labels: A8 only.

- `headline.json`: selection, verdict and the main numbers. Every number also occurs in `tables/`.
- `tables/`: tidy CSV. `FIELDS.csv` explains every table and column with its unit. Names with `__000` are parts.
- `figures/`: PNG drawn from these tables only. `fcunet_input_check.png` shows frames of the acceptance panel.
- `examples/`: one folder per frame, listed in `examples/index.csv`. `frame.json` holds geometry, crystal, display
  windows, thresholds and counts. `*.f32.gz` are exact linear planes (gzip, little-endian float32, 256 x 256, row
  order). `*.png` lie on the same pixel grid; `overlay_*.png` are transparent at 4 x that grid; `heatmaps_*.png` show
  the epochs of `frame.json` from left to right. `spots.csv` lists all detections down to the loosest frozen
  threshold, `a8_sites.csv` all peaks and unresolved sites with strength, z and reason.
- `metadata/`: configuration, plan, lock, FCU-Net acceptance and provenance, timing, software, source digests.
- `SHA256SUMS`: check with `sha256sum -c SHA256SUMS`.

## Reading the numbers

- Thresholds, NMS, scores and arms were chosen on validation and frozen before any test frame was opened. Curves and
  common-rate values on test are descriptive.
- Intervals resample whole crystal families (paired, 2000 draws). They do not cover seeds: with two seeds, look at
  `seed_sensitivity`.
- Detections on unresolved A8 sites count neither as right nor as wrong; their number is always given.
- This test split and its labels were inspected in earlier rounds, so all conclusions are exploratory
  (`without_inspected_families`).
- Both systems see the same measured frames. FCU-Net also receives the vacuum probe of the frame, Spotiflow does not.
- All test and validation materials occur, in other orientations too, in the library that FCU-Net was probably trained
  on. Whether these patterns were used is not published. The result holds for this dataset, not for unseen crystals.
- A missed win criterion does not show that the two systems are equivalent.
- FCU-Net acceptance: three check definitions were corrected before any scoring; see `metadata/fcunet_acceptance.json`.
