# Rotated study, Run 1: guide and run records (2026-12-30)

For the reviewer who interprets Run 1 of `sf-bragg-rotated-r4-seed0`. **Run 1 is complete: the independent recount passed, the manifest is frozen and the
official report is written.** Run 2, the confirmation on test families, has not started and stays closed until the PI decides.

**Start with the [official report](../sf-bragg-rotated-r4-seed0/report.md).** The brief is `prompts/Rotated_Bragg_Detector_Study.md`, amended by
`prompts/Rotated_Bragg_Revision_4_Single_Seed.md`.

## Result by the fixed rules

**Keep Spotiflow.** All three center detectors find fewer sites than the continued Spotiflow. The table shows the recall of all accepted sites within
2 px at 50 counted false positives per frame, as the mean of zone and free views. Differences are in points, with 95% intervals over 37 validation
families.

| System | Recall, % | Against Spotiflow | Verdict |
|---|---|---|---|
| Spotiflow (continued) | 23.4 | | selected |
| DiffuDETR-inspired | 20.9 | -2.5 [-3.2, -1.8] | worse |
| DiffuDINO-inspired | 20.8 | -2.6 [-3.4, -1.9] | worse |
| Ordinary DETR | 19.1 | -4.3 [-5.3, -3.3] | worse |
| FCU-Net (released) | 19.4 | -4.1 [-7.3, -0.8] | worse |

- **Diffusion** against ordinary DETR: +1.8 [+0.9, +2.8], a gain below the useful size of 2 points.
- **Contrastive training** added to diffusion: -0.1 [-0.6, +0.3], so a useful gain is excluded.
- **Spotiflow against FCU-Net** counts as a trade-off, not as a useful gain: the interval of bright true-site recall reaches down to -3.3 points, and
  the rule allows -1.
- **The mean over angles hides a reversal against FCU-Net.** At 1 mrad in free views FCU-Net finds more of all sites: Spotiflow minus FCU-Net is -8.3 [-12.2, -4.4].
  At 4 mrad Spotiflow leads by 12.8 [8.9, 16.5] in zone and 7.5 [5.9, 9.1] in free views. For visible sites Spotiflow leads by 18.1 [14.3, 22.7] at
  1 mrad in free views. These are secondary cells without a correction for their number (`effects.csv.gz`, scopes `F_1`, `Z_4`, `F_4`).
- **Limits.** Every system was trained once, with seed 0, and scored on validation families that earlier rounds had seen. The intervals do not cover
  the chance of another training run.

## Checks after the run

| Check | Outcome |
|---|---|
| Independent recount, job 64226113 | no difference in nine lists, three radii, all detailed tables, 2,001 bootstrap rows, intervals, verdicts and the selection (`records/recount.json`) |
| Manifest | written after the recount; it agrees with the files of the run (`records/frozen.json`) |
| Hashes | all 29 files of the official package match the receipt of the report; none of the 37 receipts of the run is stale |
| Recall at the cutoffs | counted again from the saved outcome of every site, without the scoring code: equal to the scorecard for all five systems |

**The run stopped once before.** The first CPU step (job 64224094) ended at a check of the recount that was itself wrong. It compared saved site intensities with
the raw patterns and rounded a site at column 226.5 up, while the measurement rounds halves to the even pixel. With the right rule none of the 3,184,116
sites differs (`checks/site_rounding.txt`). Commit `2b772eb` corrects the check. No result changed: tables, figures and decisions are the same as before the
correction.

**Code versions.** The report names `5c3dda7`, the commit of data preparation, training, inference and scoring. The recount, the manifest and the report ran at `c48e2f9`,
which differs in the check and its test only, apart from documents.

## Files

| Path | Content |
|---|---|
| `../sf-bragg-rotated-r4-seed0/` | official package exactly as the run wrote it: report, decisions, figures, tables |
| `effects.csv.gz`, `points.csv.gz` | the two Parquet tables of the package as CSV: every difference with its interval, and the recalls of all groups, cells and radii |
| `records/` | manifest, recount, protocol with source hashes, choices, calibration, measured prices, schedule and step times |
| `logs/` | output of the five Slurm jobs |
| `checks/` | script and output of the rounding check |

Sites, detections, maps and checkpoints (58 GB) stay on NERSC scratch, in `sf-bragg-rotated-r4-seed0` of the runs directory.
