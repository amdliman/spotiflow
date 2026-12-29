# Round B, `context`: does global attention find more weak Bragg disks?

Status: verified by an independent recount (2026-12-29). Exploratory: Mixed became the reference after its validation results
were known, and earlier rounds have used the same 37 validation families.

**No. Keep Mixed unchanged.** On zone and free views, the detector with an attention block finds 5.2% of the weak sites, as
many as the detector with an equally large convolution block (5.2%). The difference is -0.02 points (95% interval -0.28 to
+0.23); a useful gain was set at +3 points beforehand and is excluded.

![Differences in weak-site recall](figures/weak_recall_effects.png)

Dots: mean of two seeds. Lines: 95% intervals over material families. Short ticks: the single seeds. All values at 50 false
positives per frame.

## The three comparisons (zone and free views)

| Comparison | Weak-site recall, points | Seeds 0 / 1 | Weak sites with a candidate, points | Rule |
|---|---|---|---|---|
| Attention against convolution (declared) | -0.02 [-0.28, +0.23] | +0.06 / -0.10 | +0.02 [-0.38, +0.40] | keep the convolution |
| Attention against unchanged Mixed | +0.18 [-0.11, +0.46] | +0.34 / +0.02 | +0.57 [+0.24, +0.91] | keep Mixed |
| Convolution against unchanged Mixed | +0.20 [+0.07, +0.36] | +0.28 / +0.12 | +0.56 [+0.34, +0.80] | keep Mixed |

The fourth column compares candidate lists of equal length. Leaving out any single family changes none of the decisions.

## Operating points (means of two seeds)

| Views | Quantity | Mixed | Attention | Convolution |
|---|---|---|---|---|
| Zone and free | Weak sites found | 5.0% | 5.2% | 5.2% |
| | Weak sites above the visibility cutoff found | 84.4% | 84.1% | 84.3% |
| | Weak sites below the cutoff found | 4.9% | 5.1% | 5.1% |
| | Visible sites found | 84.3% | 84.4% | 84.3% |
| | Bright errors per frame, at 50 false positives per frame | 7.50 | 7.72 | 7.39 |
| | Bright errors per frame, at the common recall | 3.09 | 3.09 | 2.88 |
| Original | Weak sites found | 19.0% | 20.3% | 21.5% |
| | Visible sites found | 92.5% | 92.2% | 92.2% |
| | Bright errors per frame, at 50 false positives per frame | 7.47 | 7.27 | 6.77 |
| | Bright errors per frame, at the common recall | 13.49 | 14.47 | 10.70 |

All views, angles and site groups: [report.md](report.md).

## What this means

- **Reach was not the limit at this place in the network.** Both blocks are in use: without them the output changes by 33 to
  35% (attention) and 22 to 24% (convolution) of its size. So the null result does not come from a block that stayed switched
  off. 97 to 99% of the attention weight lies outside the 5 x 5 tokens that the convolution sees. Even weights would give 98%,
  so this shows the reach, not that the attention picks useful places.
- **The missing weak sites are still missing.** 56% of the weak sites on zone and free views have no candidate within 2 px in
  any of the three detectors (55.8 to 56.4%). Weak sites above the visibility cutoff are mostly found, those below it are not.
- **Side result, not part of the decision:** on original views the convolution finds 2.5 points more weak sites than Mixed
  [+1.6, +3.7] and makes 21% fewer bright errors at the common recall [16, 27], in both seeds. Visible sites lose 0.4 points
  [-0.7, -0.03]. This is one of many descriptive numbers without a correction for their count.

## Limits

- One attention block at 32 x 32, trained from random weights for four passes. The result excludes this block, not global
  context in general.
- Two seeds. The intervals describe the choice of families, not of training seeds.
- Simulated patterns of cubic, orthorhombic and tetragonal crystals only.

## How it was checked

| Check | Outcome |
|---|---|
| All 97,675,969 detections of the six fits matched again with separate code ([script](../evidence/context_recount.py), [output](../evidence/context_recount.txt)) | none has another outcome |
| Effects, intervals, seeds, coverage, operating points and the three decisions recounted from there | all agree within 1e-9 |
| Pairing | same frames in the same order, same labels, optimizer and starting U-Net as Mixed of the same seed; 4,008 finite updates per fit |
| Leakage | no family is in both training and validation; no test or withheld family is in the validation panel |
| Blocks in use ([script](../evidence/context_block_check.py), [output](../evidence/context_block_check.txt)) | yes, both arms, both seeds |
| Round 7 | none of its 2,743 files changed since the launch |

The recount takes the measured intensities, which only define bright errors, from the saved tables. Training and inference
were not repeated.

## Cost

| Job | Resources | Waited | Ran |
|---|---|---|---|
| 64157938, training and inference | 1 A100 (`shared`) | 1.5 min | 38 min, 0.64 GPU-hours (forecast 0.67) |
| 64163465, scores and decision | 1 CPU node (`debug`) | 5 s | 9 min |

3.36 of the 4 GPU-hours of the round are left. Attention made a fit 16% slower than Mixed, the convolution 1 to 2%; 10% was
assumed. Job 64163465 replaced the pending CPU job 64157940, which was cancelled before it started. It ran commit `023ec8a` with
one launcher change that was committed afterwards: CPU jobs of at most 30 minutes go to `debug`.

## Files

[effects](tables/effects.csv.gz), [views and angles](tables/views.csv.gz), [training history](tables/history.csv),
[decision](metadata/context.json), [plan](metadata/plan.json). Weights, detections and matches stay on scratch in
`<runs>/sf-bragg-roundb-mixed`.
