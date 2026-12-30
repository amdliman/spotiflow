# Rotated study, Run 1: provisional results (2026-12-30)

For the reviewer who interprets Run 1 of `sf-bragg-rotated-r4-seed0`, and for the PI. All training, inference and scoring finished. The last CPU
step stopped at one check of the independent recount, before it wrote the manifest and the official report. **The numbers here are final unless the
repeated recount finds something new. The status is not: Run 1 is not frozen, and Run 2 stays closed.**

Start with [report.md](report.md). The brief is `prompts/Rotated_Bragg_Detector_Study.md`, amended by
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
- **Limits.** Every system was trained once, with seed 0, and scored on validation families that earlier rounds had seen. The intervals do not cover
  the chance of another training run.

## The failed check

| | |
|---|---|
| What agreed | All nine lists at three radii: matches, recalls, areas, cutoffs, all detailed tables, 2,001 bootstrap rows, intervals, verdicts and the selection (`records/recount.json`) |
| What failed | The comparison of saved site intensities with the raw patterns, in 1 of 12 sampled frames: a difference of 2.7e-4 of the frame maximum, where 1e-5 is allowed |
| Cause | A site at column 226.5 exactly. The measurement rounds halves to the even pixel (226), as the A8 labels do. The recount rounded them up (227) and read the neighboring pixel |
| Evidence | With the rule of the measurement, none of the 3,184,116 sites differs (largest difference 2.0e-7). With the other rule 10 sites do, all on an exact half pixel (`checks/site_rounding.txt`) |
| Effect on the results | None. The saved intensities are right; only the check read another pixel |
| Correction | One line in `src/bragg_spotiflow/rotated/recount.py` and a regression test. The frozen protocol does not cover this file and still accepts the run |

## What is still missing

1. The repeated recount with the corrected check, the manifest of Run 1 and the official package `reports/sf-bragg-rotated-r4-seed0/`. This needs one
   CPU job of about 12 minutes and no GPU. The official package then replaces this folder.
2. The PI's decision about Run 2.

## Files

| Path | Content |
|---|---|
| `report.md`, `figures/` | made by the code of the official report from the saved results; only the title, the note at the top and the sentence on the recount were changed |
| `tables/` | all published tables; `effects.csv.gz` holds every difference with its interval, `points.csv.gz` the recalls of all groups, cells and radii |
| `records/` | decisions, choices, protocol with source hashes, recount, calibration, measured prices, schedule and step times |
| `logs/` | output of the four Slurm jobs |
| `checks/` | script and output behind the table above |

Sites, detections, maps and checkpoints (58 GB) stay on NERSC scratch, in `sf-bragg-rotated-r4-seed0` of the runs directory.
