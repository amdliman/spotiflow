# Spotiflow Round 2: weak Bragg reflections and false detections

## Main answers

Differences are `b → a, difference a - b [95% interval]`. *Weak* is the weakest quarter of each frame's references by `I_G`; *extra* detections have no unclaimed A7 reference within 2 px.

**1. Longer C2 training.** Within E1's own schedule (validation), from the v2 update count to the common epoch: IR-AP 0.743 → 0.800, difference +0.057 [+0.044, +0.071]; weak recall at the ≤ 50 FP/frame cutoff 12.4% → 20.2%, difference +7.8 points [+4.7 points, +10.8 points]. Panel IR-AP no longer rose by the 0.001 criterion at the end of E1 (change of the best value in the last two epochs: -0.0010). E2: -0.0088. The v2 model used a shorter schedule, so E1 against v2 C2 on test (IR-AP 0.710 → 0.798, difference +0.088 [+0.078, +0.098]) is descriptive.

**2. E2 against E1 (primary; test, common epoch, ≤ 50 validation FP/frame).** Not established. Weak recall 20.6% → 21.1%, difference +0.5 points [-0.0 points, +1.1 points]; realized FP/frame 58.2 → 58.1, difference -0.1 [-1.7, +1.7]. At 4 mrad: weak recall 15.9% → 14.9%, difference -0.9 points [-1.4 points, -0.5 points], FP/frame 49.9 → 43.9, difference -6.1 [-8.7, -3.8]; a gain there is not supported by the interval and the realized FP rate. Strongest-10% recall 86.6% → 86.4%, difference -0.2 points [-0.9 points, +0.4 points]; mean position error 0.320 → 0.318, difference -0.003 [-0.007, +0.002] px; IR-AP 0.798 → 0.798, difference +0.001 [-0.002, +0.004]. At the F1 cutoffs, extra detections are not clearly different and missed references are not clearly different: FP/frame 157.0 → 157.3, difference +0.3 [-3.0, +3.5], FN/frame 142.6 → 143.1, difference +0.5 [-2.0, +3.2].

**3. Learned filter (E2, cutoffs of both from the same half of validation).** At the F1 cutoffs, extra detections are lower and missed references are higher: FP/frame 179.6 → 163.2, difference -16.5 [-21.4, -11.8], FN/frame 132.7 → 140.2, difference +7.5 [+4.7, +10.1]. AP 0.652 → 0.653, difference +0.000 [-0.001, +0.002]: the filter does not clearly improve the ranking, so it mainly moves the operating point. Weak recall at the F1 cutoff 45.7% → 40.4%, difference -5.3 points [-6.2 points, -4.4 points], at the ≤ 50 cutoff 23.2% → 22.0%, difference -1.2 points [-1.5 points, -0.9 points].

**4. Label problems (validation).** E2-s0-e007: 25.0% [21.1%, 28.9%] of 917,328 extra detections sit on a lattice reflection of reference strength with a rejected potential maximum, against 4.1% of matched random sites, so roughly 20.8% exceed chance; 4.9% of the extra detections stay unresolved. Of 951,004 missed references, 2.1% lack lattice support, 25.1% show no disk in dataMeas although the test works at that angle, 8.2% are supported and visible, and 64.5% stay unresolved. E1-s0-e007: 25.6% [21.5%, 29.6%] of 929,698 extra detections sit on a lattice reflection of reference strength with a rejected potential maximum, against 4.3% of matched random sites, so roughly 21.3% exceed chance; 4.8% of the extra detections stay unresolved. Of 945,925 missed references, 2.2% lack lattice support, 25.5% show no disk in dataMeas although the test works at that angle, 8.5% are supported and visible, and 63.9% stay unresolved. These shares follow fixed rules (`diagnose`); they are evidence about the reference rule, not corrected labels.

**5. Do the scores agree?** They do not all point the same way, E2 against E1: AP (counts) 0.652 → 0.652 (not clearly different); IR-AP (strength-weighted) 0.798 → 0.798 (not clearly different); F1 0.650 → 0.649 (not clearly different); count agreement S 0.510 → 0.508 (not clearly different); strength agreement S_int 0.417 → 0.458 (higher); FCU-Net-style accuracy 0.704 → 0.713 (higher). At the F1 cutoff of E2, extra detections are 36.1% of all detections but carry only 21.2% of the predicted strength (family mean): strength-weighted scores barely see faint false alarms, so they must be read next to the counts.

**Recommendation.** Do not extend E2. First settle with the blind review panels how many weak references are visible in dataMeas at all; that bounds what any detector can recover from a single frame.

## 100 weak reference spots (test, ≤ 50 FP/frame cutoff)

| model | angle | found | no local maximum | suppressed by a neighbor | moved away by refinement | below the cutoff | taken by another reference | no candidate (stage unknown) | extra spots per pattern |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 s0 | all | 20.6 | 25.7 | 0.4 | 0.7 | 52.6 | 0.0 | – | 58.2 |
| E1 s0 | 4 mrad | 15.9 | 32.0 | 0.5 | 0.7 | 51.0 | 0.0 | – | 49.9 |
| E2 s0 | all | 21.1 | 25.4 | 0.4 | 0.5 | 52.6 | 0.0 | – | 58.1 |
| E2 s0 | 4 mrad | 14.9 | 31.7 | 0.5 | 0.5 | 52.4 | 0.0 | – | 43.9 |
| C2 s0 | all | 11.1 | – | – | 0.3 | 35.7 | 0.0 | 52.8 | 54.9 |
| C2 s0 | 4 mrad | 4.4 | – | – | 0.1 | 37.0 | 0.0 | 58.4 | 32.9 |
| C2 s1 | all | 11.4 | – | – | 0.3 | 36.4 | 0.0 | 51.9 | 55.8 |
| C2 s1 | 4 mrad | 4.8 | – | – | 0.2 | 37.2 | 0.0 | 57.8 | 36.8 |

## Locked operating points (test)

| cutoff rule (validation) | model | logit cutoff | found / frame | extra / frame | missed / frame | precision | recall | F1 | weak recall | strongest-10% recall | strength recall | MAE px | RMSE px | S | S_int | FCU-Net-style acc. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ≤ 50 FP/frame, max weak recall | E1 s0 (`E1-s0-e007`) | 0.952 | 200.1 | 58.2 | 221.0 | 77.5% | 47.5% | 0.589 | 20.6% | 86.6% | 74.6% | 0.320 | 0.463 | 0.487 | 0.404 | 0.708 |
| ≤ 50 FP/frame, max weak recall | E2 s0 (`E2-s0-e007`) | 1.021 | 199.6 | 58.1 | 221.5 | 77.4% | 47.4% | 0.588 | 21.1% | 86.4% | 74.5% | 0.318 | 0.459 | 0.486 | 0.444 | 0.712 |
| ≤ 50 FP/frame, max weak recall | C2 s0 (`C2-s0`) | 0.070 | 153.8 | 54.9 | 267.3 | 73.7% | 36.5% | 0.489 | 11.1% | 84.2% | 67.6% | 0.473 | 0.640 | 0.363 | – | – |
| ≤ 50 FP/frame, max weak recall | C2 s1 (`C2-s1`) | 0.106 | 156.6 | 55.8 | 264.5 | 73.7% | 37.2% | 0.494 | 11.4% | 84.8% | 68.3% | 0.464 | 0.629 | 0.371 | – | – |
| ≤ 50 FP/frame, max strength recall | E1 s0 (`E1-s0-e007`) | 0.952 | 200.1 | 58.2 | 221.0 | 77.5% | 47.5% | 0.589 | 20.6% | 86.6% | 74.6% | 0.320 | 0.463 | 0.487 | 0.404 | 0.708 |
| ≤ 50 FP/frame, max strength recall | E2 s0 (`E2-s0-e007`) | 1.021 | 199.6 | 58.1 | 221.5 | 77.4% | 47.4% | 0.588 | 21.1% | 86.4% | 74.5% | 0.318 | 0.459 | 0.486 | 0.444 | 0.712 |
| ≤ 50 FP/frame, max strength recall | C2 s0 (`C2-s0`) | 0.070 | 153.8 | 54.9 | 267.3 | 73.7% | 36.5% | 0.489 | 11.1% | 84.2% | 67.6% | 0.473 | 0.640 | 0.363 | – | – |
| ≤ 50 FP/frame, max strength recall | C2 s1 (`C2-s1`) | 0.106 | 156.6 | 55.8 | 264.5 | 73.7% | 37.2% | 0.494 | 11.4% | 84.8% | 68.3% | 0.464 | 0.629 | 0.371 | – | – |
| max F1 | E1 s0 (`E1-s0-e007`) | 0.053 | 278.5 | 157.0 | 142.6 | 64.0% | 66.1% | 0.650 | 41.0% | 93.9% | 85.0% | 0.441 | 0.621 | 0.510 | 0.417 | 0.704 |
| max F1 | E2 s0 (`E2-s0-e007`) | 0.078 | 278.0 | 157.3 | 143.1 | 63.9% | 66.0% | 0.649 | 41.7% | 93.8% | 84.8% | 0.438 | 0.616 | 0.508 | 0.458 | 0.713 |
| max F1 | C2 s0 (`C2-s0`) | -0.517 | 199.6 | 136.2 | 221.5 | 59.4% | 47.4% | 0.527 | 19.6% | 90.1% | 75.3% | 0.597 | 0.783 | 0.362 | – | – |
| max F1 | C2 s1 (`C2-s1`) | -0.460 | 203.9 | 139.4 | 217.2 | 59.4% | 48.4% | 0.533 | 20.6% | 90.4% | 76.0% | 0.592 | 0.777 | 0.368 | – | – |

## Paired differences (test)

| contrast | role | seeds | weak recall | weak recall, 4 mrad | extra / frame (≤ 50 rule) | strongest-10% recall | IR-AP | AP | extra / frame (F1) | missed / frame (F1) | MAE px (F1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2 - E1, common epoch | primary | 1 | +0.5 [-0.0, +1.1] | -0.9 [-1.4, -0.5] | -0.1 [-1.7, +1.7] | -0.2 [-0.9, +0.4] | +0.001 [-0.002, +0.004] | +0.001 [-0.003, +0.005] | +0.3 [-3.0, +3.5] | +0.5 [-2.0, +3.2] | -0.003 [-0.008, +0.002] |
| E2 - E1, best epoch in window | secondary | 1 | +0.2 [-0.1, +0.6] | -0.3 [-0.7, +0.2] | -0.1 [-1.8, +1.6] | -0.9 [-1.5, -0.4] | +0.000 [-0.002, +0.003] | +0.000 [-0.003, +0.004] | +7.4 [+4.0, +11.0] | -2.3 [-4.0, -0.7] | +0.001 [-0.004, +0.005] |
| E2 extended - E2 common | extended training of E2 only | 1 | -0.7 [-1.6, +0.2] | -2.2 [-3.1, -1.4] | +0.2 [-3.0, +3.5] | -0.6 [-1.3, +0.1] | +0.002 [-0.002, +0.005] | -0.004 [-0.009, +0.001] | +7.4 [+1.5, +13.6] | +1.0 [-2.4, +4.4] | +0.008 [+0.002, +0.014] |
| E1 common - v2 C2 | descriptive: v2 used another schedule | 1 | +9.5 [+7.4, +11.8] | +11.5 [+9.1, +14.0] | +3.4 [-2.6, +9.6] | +2.5 [+1.0, +3.9] | +0.088 [+0.078, +0.098] | +0.176 [+0.158, +0.193] | +20.8 [+7.6, +34.8] | -78.9 [-90.9, -67.4] | -0.156 [-0.173, -0.138] |
| E2 common - v2 C2 | descriptive: v2 used another schedule | 1 | +9.9 [+7.8, +12.3] | +10.5 [+8.3, +13.0] | +3.3 [-2.5, +9.2] | +2.2 [+0.8, +3.6] | +0.089 [+0.079, +0.098] | +0.177 [+0.160, +0.194] | +21.0 [+8.2, +34.5] | -78.4 [-90.8, -66.4] | -0.159 [-0.177, -0.142] |
| learned filter - confidence (E2 common) | secondary | 1 | -1.2 [-1.5, -0.9] | -0.7 [-1.0, -0.4] | -0.7 [-1.6, +0.1] | +1.5 [+1.0, +2.0] | +0.005 [+0.004, +0.007] | +0.000 [-0.001, +0.002] | -16.5 [-21.4, -11.8] | +7.5 [+4.7, +10.1] | -0.009 [-0.013, -0.005] |

## Weak recall at the same achieved rate (descriptive)

| model | angle | ≤ 10 FP/frame | ≤ 25 FP/frame | ≤ 50 FP/frame | ≤ 100 FP/frame |
| --- | --- | --- | --- | --- | --- |
| E1 s0 | all | 5.7% | 11.5% | 18.5% | 29.8% |
| E1 s0 | 4 mrad | 4.3% | 9.4% | 15.8% | 26.0% |
| E2 s0 | all | 5.5% | 11.6% | 19.0% | 30.7% |
| E2 s0 | 4 mrad | 4.6% | 9.7% | 16.4% | 26.9% |
| C2 s0 | all | 3.3% | 6.7% | 10.5% | 16.4% |
| C2 s0 | 4 mrad | 1.9% | 3.7% | 5.7% | 8.6% |
| C2 s1 | all | 3.3% | 6.7% | 10.6% | 16.7% |
| C2 s1 | 4 mrad | 1.9% | 3.7% | 5.9% | 9.4% |

## Frames where count and strength agreement differ most (E2, F1 cutoff)

| frame | mrad | Å | TP / FP / FN | precision | S | S_int | FCU-Net-style acc. | FP share of predicted strength |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `d4631d6c-a0dd-40f9-a442-67331410e44a/8d55183c-e30a-4e8e-99c4-07a1342eaafc/t00` | 1 | 20 | 448 / 128 / 16 | 77.8% | 0.755 | 0.365 | 0.911 | 7.8% |
| `d4631d6c-a0dd-40f9-a442-67331410e44a/c042ea54-5432-449a-9e22-e919bdce4e26/t00` | 2 | 20 | 466 / 129 / 30 | 78.3% | 0.722 | 0.346 | 0.936 | 5.7% |
| `d4631d6c-a0dd-40f9-a442-67331410e44a/c042ea54-5432-449a-9e22-e919bdce4e26/t01` | 2 | 40 | 515 / 88 / 36 | 85.4% | 0.748 | 0.410 | 0.958 | 3.0% |
| `aefc4d24-134c-4419-b208-56abfabedc5b/58cb7979-9263-4b62-90a7-1f28b0216595/t23` | 4 | 480 | 10 / 6 / 70 | 62.5% | 0.155 | 0.205 | 0.657 | 3.5% |
| `aefc4d24-134c-4419-b208-56abfabedc5b/58cb7979-9263-4b62-90a7-1f28b0216595/t00` | 4 | 20 | 29 / 21 / 97 | 58.0% | 0.281 | 0.333 | 0.496 | 29.4% |
| `adbfac48-5d20-4d7d-8b63-11600515f57d/821ec4e0-062c-4ca5-975d-f84363e57253/t06` | 4 | 140 | 113 / 6 / 163 | 95.0% | 0.450 | 0.504 | 0.841 | 0.8% |

A high S_int with a low S and a small FP share of strength means that faint false alarms are hidden by the strength weighting.

## Matching radius (test)

Ranked metrics when the 2 px radius is replaced; 2 px is official.

| model | IR-AP 1 px | IR-AP 2 px | IR-AP 4 px | AP 1 px | AP 2 px | AP 4 px |
| --- | --- | --- | --- | --- | --- | --- |
| E1 s0 | 0.729 | 0.798 | 0.850 | 0.525 | 0.652 | 0.754 |
| E2 s0 | 0.730 | 0.798 | 0.850 | 0.525 | 0.652 | 0.753 |
| C2 s0 | 0.608 | 0.710 | 0.810 | 0.328 | 0.476 | 0.658 |
| C2 s1 | 0.619 | 0.718 | 0.815 | 0.338 | 0.484 | 0.665 |

## Position error on references found by both models (test, F1 cutoffs)

| contrast a - b | seed | shared references | b px | a px | a - b [95%] |
| --- | --- | --- | --- | --- | --- |
| E2 - E1, common epoch | 0 | 3,222,530 | 0.388 | 0.387 | -0.001 [-0.005, +0.003] |
| E2 - E1, best epoch in window | 0 | 3,233,701 | 0.399 | 0.394 | -0.005 [-0.009, +0.000] |
| E2 extended - E2 common | 0 | 3,294,258 | 0.390 | 0.409 | +0.020 [+0.014, +0.025] |
| E1 common - v2 C2 | 0 | 2,320,010 | 0.559 | 0.304 | -0.255 [-0.269, -0.240] |
| E2 common - v2 C2 | 0 | 2,325,036 | 0.558 | 0.306 | -0.252 [-0.266, -0.238] |
| learned filter - confidence (E2 common) | 0 | 3,556,061 | 0.436 | 0.436 | +0.000 [-0.000, +0.000] |

## Strength head (test)

Errors of `u = (I_G / s)^0.25`. The reference centers separate regression from position error.

| model | sampled | references | n | bias of u | MAE of u | rank correlation |
| --- | --- | --- | --- | --- | --- | --- |
| E1 s0 | at the reference centers | all | 5,431,926 | -0.048 | 0.241 | 0.560 |
| E1 s0 | at the reference centers | weakest quarter | 1,360,010 | 0.073 | 0.170 | 0.282 |
| E1 s0 | at the reference centers | 4 mrad | 1,807,524 | -0.019 | 0.235 | 0.581 |
| E1 s0 | at matched predictions | all | 3,592,837 | -0.037 | 0.258 | 0.567 |
| E1 s0 | at matched predictions | weakest quarter | 557,904 | 0.132 | 0.193 | 0.355 |
| E1 s0 | at matched predictions | 4 mrad | 1,101,718 | -0.010 | 0.256 | 0.592 |
| E2 s0 | at the reference centers | all | 5,431,926 | -0.037 | 0.174 | 0.805 |
| E2 s0 | at the reference centers | weakest quarter | 1,360,010 | 0.047 | 0.122 | 0.731 |
| E2 s0 | at the reference centers | 4 mrad | 1,807,524 | -0.013 | 0.168 | 0.820 |
| E2 s0 | at matched predictions | all | 3,586,308 | -0.017 | 0.185 | 0.814 |
| E2 s0 | at matched predictions | weakest quarter | 567,267 | 0.103 | 0.141 | 0.792 |
| E2 s0 | at matched predictions | 4 mrad | 1,077,243 | 0.003 | 0.188 | 0.813 |

## Frames without a defined score (test, F1 cutoff)

Left out of the averages; they stay in every count. S needs a spot on either side, S_int strength on either side, the FCU-Net-style accuracy strength on both.

| model | frames | S undefined | S_int undefined | FCU-Net-style undefined | FCU-Net-style acc. | … if no prediction counts as 0 | … with 2 px matching |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 s0 | 12,900 | 0 | 0 | 0 | 0.704 | 0.704 | 0.687 |
| E2 s0 | 12,900 | 0 | 0 | 0 | 0.713 | 0.713 | 0.698 |
| C2 s0 | 12,900 | 0 | – | – | – | – | – |
| C2 s1 | 12,900 | 0 | – | – | – | – | – |

## Runs

| fit | epochs (stop) | common epoch / updates | checkpoints | common checkpoint SHA-256 |
| --- | --- | --- | --- | --- |
| E1 s0 | 7 (planned epochs) | 7 / 22,897 | best: `e005`, common: `e007`, early: `u004973` | `bea8c438e45c` |
| E2 s0 | 10 (early stop) | 7 / 22,897 | best: `e005`, common: `e007`, early: `u004973`, extended: `e005` | `60c6f214e254` |

GPU: 1.88 h used of 3 h authorized. Plan fixed before training: seeds [0], epochs {'E1': 7, 'E2': 15}, one cosine schedule over 15 epochs. Limitation: one paired seed: seed-to-seed variation is not measured in this round.

Norm of each weighted loss term's gradient on the shared features, from the calibration on training batches:

| arm | heatmap | flow | 0.5 Dice | weak reweighting | hard negatives | 0.1 strength |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 0.0010 | 0.0084 | 0.0000 | – | – | – |
| E2 | 0.0010 | 0.0087 | 0.0000 | 0.0001 | 0.0001 | 0.0000 |

Hard negatives used, of those eligible, per training frame in the last epoch: E2-s0: 12.5 of 54.9.

Lock `2ccdf5d38543` of 2026-12-23T01:46:03Z fixed cutoffs, filter, checkpoints and 12,900 test frame IDs before any Round 2 use of the test split. Code: commit `6b122b1d516c`, uncommitted changes yes.

## Reference audit (validation; official labels unchanged)

| model | sites | n | detector failure | possible reference omission | possible spurious reference | low observability | unresolved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C2-s0` | FP | 865,962 | 74.5% [69.6%, 79.5%] | 19.1% [15.4%, 23.1%] | 0 | 0 | 6.3% [2.9%, 10.7%] |
| `C2-s0` | control_FP | 860,771 | 91.4% [87.4%, 94.7%] | 4.2% [2.7%, 5.9%] | 0 | 0 | 4.5% [1.8%, 8.2%] |
| `C2-s0` | FN | 1,447,833 | 7.2% [6.0%, 9.1%] | 0 | 1.0% [0.3%, 2.2%] | 52.4% [49.7%, 54.5%] | 39.3% [37.8%, 41.1%] |
| `C2-s0` | weak_FN | 551,183 | 8.0% [7.0%, 9.4%] | 0 | 1.3% [0.1%, 3.2%] | 55.5% [52.4%, 57.8%] | 35.1% [33.8%, 36.9%] |
| `C2-s1` | FP | 879,331 | 74.1% [69.1%, 79.1%] | 19.3% [15.5%, 23.2%] | 0 | 0 | 6.6% [2.9%, 11.2%] |
| `C2-s1` | control_FP | 874,005 | 91.4% [87.2%, 94.8%] | 4.0% [2.6%, 5.6%] | 0 | 0 | 4.7% [1.8%, 8.8%] |
| `C2-s1` | FN | 1,419,771 | 7.1% [5.9%, 8.9%] | 0 | 0.9% [0.3%, 1.9%] | 52.8% [50.2%, 54.8%] | 39.2% [37.7%, 40.9%] |
| `C2-s1` | weak_FN | 542,860 | 8.0% [6.9%, 9.4%] | 0 | 1.1% [0.1%, 2.8%] | 55.8% [52.8%, 57.9%] | 35.1% [33.8%, 36.7%] |
| `E1-s0-e007` | FP | 929,698 | 69.6% [65.1%, 74.2%] | 25.6% [21.5%, 29.6%] | 0 | 0 | 4.8% [2.3%, 8.4%] |
| `E1-s0-e007` | control_FP | 921,638 | 92.8% [89.9%, 95.3%] | 4.3% [2.8%, 6.0%] | 0 | 0 | 2.9% [1.4%, 5.1%] |
| `E1-s0-e007` | FN | 945,925 | 8.5% [7.0%, 10.5%] | 0 | 2.2% [0.5%, 4.9%] | 25.5% [23.2%, 27.1%] | 63.9% [62.5%, 65.2%] |
| `E1-s0-e007` | weak_FN | 408,830 | 8.7% [7.3%, 10.3%] | 0 | 2.0% [0.2%, 4.9%] | 26.6% [24.3%, 28.3%] | 62.7% [61.5%, 63.9%] |
| `E2-s0-e007` | FP | 917,328 | 70.1% [65.7%, 74.5%] | 25.0% [21.1%, 28.9%] | 0 | 0 | 4.9% [2.3%, 8.4%] |
| `E2-s0-e007` | control_FP | 908,563 | 93.1% [90.4%, 95.4%] | 4.1% [2.7%, 5.8%] | 0 | 0 | 2.8% [1.4%, 4.8%] |
| `E2-s0-e007` | FN | 951,004 | 8.2% [6.8%, 10.2%] | 0 | 2.1% [0.5%, 4.8%] | 25.1% [22.9%, 26.7%] | 64.5% [63.1%, 65.9%] |
| `E2-s0-e007` | weak_FN | 404,211 | 8.5% [7.2%, 10.1%] | 0 | 2.1% [0.2%, 5.1%] | 26.5% [24.1%, 28.1%] | 62.9% [61.7%, 64.1%] |

`control_FP` is one random site per extra detection, matched on frame, distance from the beam and local peak density and free of an unclaimed reference: its shares are the chance level of the rules. The rules are in `round2/evidence.py` (`diagnose`).

Extra detections against their matched random sites:

| model | feature | extra detections | share (with control) | random sites | difference, points | control coverage |
| --- | --- | --- | --- | --- | --- | --- |
| `C2-s0` | on a pixel ignored in training | 121,442 of 865,962 | 13.9% | 4.3% | +9.6 [+8.2, +11.1] | 99.4% |
| `C2-s0` | rejected A7 candidate within 2 px | 528,967 of 865,962 | 61.0% | 48.5% | +12.5 [+9.5, +15.4] | 99.4% |
| `C2-s0` | … with z between 6 and 7 | 54,530 of 865,962 | 6.2% | 1.0% | +5.3 [+4.6, +6.0] | 99.4% |
| `C2-s0` | lattice support | 199,553 of 865,962 | 22.9% | 6.2% | +16.7 [+13.2, +20.3] | 99.4% |
| `C2-s1` | on a pixel ignored in training | 126,476 of 879,331 | 14.2% | 4.3% | +9.9 [+8.5, +11.4] | 99.4% |
| `C2-s1` | rejected A7 candidate within 2 px | 545,091 of 879,331 | 61.9% | 48.8% | +13.1 [+10.0, +16.0] | 99.4% |
| `C2-s1` | … with z between 6 and 7 | 56,602 of 879,331 | 6.4% | 1.0% | +5.4 [+4.7, +6.2] | 99.4% |
| `C2-s1` | lattice support | 203,992 of 879,331 | 23.1% | 5.9% | +17.1 [+13.6, +20.8] | 99.4% |
| `E1-s0-e007` | on a pixel ignored in training | 241,079 of 929,698 | 25.7% | 4.4% | +21.3 [+18.4, +24.3] | 99.1% |
| `E1-s0-e007` | rejected A7 candidate within 2 px | 695,195 of 929,698 | 74.6% | 49.8% | +24.8 [+20.9, +28.5] | 99.1% |
| `E1-s0-e007` | … with z between 6 and 7 | 90,954 of 929,698 | 9.7% | 1.2% | +8.5 [+7.5, +9.7] | 99.1% |
| `E1-s0-e007` | lattice support | 271,754 of 929,698 | 29.0% | 6.1% | +22.9 [+19.2, +26.7] | 99.1% |
| `E2-s0-e007` | on a pixel ignored in training | 240,525 of 917,328 | 25.9% | 4.4% | +21.5 [+18.6, +24.5] | 99.0% |
| `E2-s0-e007` | rejected A7 candidate within 2 px | 684,087 of 917,328 | 74.4% | 50.2% | +24.2 [+20.4, +27.9] | 99.0% |
| `E2-s0-e007` | … with z between 6 and 7 | 89,712 of 917,328 | 9.7% | 1.1% | +8.5 [+7.5, +9.7] | 99.0% |
| `E2-s0-e007` | lattice support | 263,782 of 917,328 | 28.5% | 5.8% | +22.7 [+18.9, +26.6] | 99.0% |

Minimum spacing. `C2-s0`: 350 centers removed only by the 3 px spacing rule in 90 frames (35,760 accepted); 126 of 11,527 extra detections lie next to one; `C2-s1`: 350 centers removed only by the 3 px spacing rule in 90 frames (35,760 accepted); 118 of 12,068 extra detections lie next to one; `E1-s0-e007`: 350 centers removed only by the 3 px spacing rule in 90 frames (35,760 accepted); 138 of 13,306 extra detections lie next to one; `E2-s0-e007`: 350 centers removed only by the 3 px spacing rule in 90 frames (35,760 accepted); 122 of 13,057 extra detections lie next to one.

Reflections expected at reference strength that neither A7 nor the model lists: `C2-s0`: 596,726, `C2-s1`: 592,057, `E1-s0-e007`: 520,880, `E2-s0-e007`: 526,138.

Views of one specimen at two angles: 0.0% identical potentials in 240 pairs, median correlation 0.9918. They are near-copies with different thermal displacements, so recurrence at another angle is not independent evidence.

Same predictions and cutoffs under other A7 limits (z = 7 is official and stays so):

| model | z minimum | references | extra → found | found → extra | precision | recall | weak recall, original weak set | weak recall, re-ranked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C2-s0` | 4 | 3,755,339 | 171,673 | 0 | 67.8% | 38.9% | 19.4% | 14.2% |
| `C2-s0` | 5 | 3,335,698 | 112,694 | 0 | 65.1% | 42.1% | 19.4% | 16.3% |
| `C2-s0` | 6 | 3,006,663 | 54,858 | 0 | 62.4% | 44.8% | 19.4% | 18.0% |
| `C2-s0` | 7 | 2,738,484 | 0 | 0 | 59.8% | 47.1% | 19.4% | 19.4% |
| `C2-s0` | 8 | 2,515,524 | 0 | 52,545 | 57.4% | 49.2% | 19.9% | 20.7% |
| `C2-s0` | 9 | 2,324,683 | 0 | 102,619 | 55.1% | 51.1% | 20.5% | 21.8% |
| `C2-s0` | 10 | 2,158,459 | 0 | 149,582 | 52.9% | 52.9% | 21.2% | 22.9% |
| `C2-s1` | 4 | 3,755,339 | 177,712 | 0 | 68.1% | 39.8% | 20.6% | 15.0% |
| `C2-s1` | 5 | 3,335,698 | 116,977 | 0 | 65.3% | 43.0% | 20.6% | 17.3% |
| `C2-s1` | 6 | 3,006,663 | 56,945 | 0 | 62.6% | 45.8% | 20.6% | 19.1% |
| `C2-s1` | 7 | 2,738,484 | 0 | 0 | 60.0% | 48.2% | 20.6% | 20.6% |
| `C2-s1` | 8 | 2,515,524 | 0 | 54,410 | 57.5% | 50.3% | 21.2% | 21.9% |
| `C2-s1` | 9 | 2,324,683 | 0 | 106,352 | 55.2% | 52.2% | 21.8% | 23.0% |
| `C2-s1` | 10 | 2,158,459 | 0 | 155,085 | 52.9% | 53.9% | 22.7% | 24.1% |
| `E1-s0-e007` | 4 | 3,755,339 | 280,276 | 0 | 76.1% | 55.2% | 40.2% | 29.0% |
| `E1-s0-e007` | 5 | 3,335,698 | 185,591 | 0 | 72.7% | 59.3% | 40.2% | 33.6% |
| `E1-s0-e007` | 6 | 3,006,663 | 91,552 | 0 | 69.2% | 62.7% | 40.2% | 37.3% |
| `E1-s0-e007` | 7 | 2,738,484 | 0 | 0 | 65.8% | 65.5% | 40.2% | 40.2% |
| `E1-s0-e007` | 8 | 2,515,524 | 0 | 85,740 | 62.7% | 67.9% | 41.8% | 42.8% |
| `E1-s0-e007` | 9 | 2,324,683 | 0 | 165,945 | 59.8% | 70.0% | 43.5% | 45.4% |
| `E1-s0-e007` | 10 | 2,158,459 | 0 | 240,565 | 57.0% | 71.9% | 45.4% | 48.1% |
| `E2-s0-e007` | 4 | 3,755,339 | 278,287 | 0 | 76.4% | 55.0% | 40.9% | 29.8% |
| `E2-s0-e007` | 5 | 3,335,698 | 183,733 | 0 | 72.9% | 59.1% | 40.9% | 34.3% |
| `E2-s0-e007` | 6 | 3,006,663 | 90,266 | 0 | 69.4% | 62.5% | 40.9% | 37.9% |
| `E2-s0-e007` | 7 | 2,738,484 | 0 | 0 | 66.1% | 65.3% | 40.9% | 40.9% |
| `E2-s0-e007` | 8 | 2,515,524 | 0 | 84,338 | 63.0% | 67.7% | 42.6% | 43.5% |
| `E2-s0-e007` | 9 | 2,324,683 | 0 | 163,552 | 60.0% | 69.9% | 44.4% | 46.0% |
| `E2-s0-e007` | 10 | 2,158,459 | 0 | 237,534 | 57.3% | 71.8% | 46.3% | 48.5% |

## Figures

### Training history

![Training history](figures/training_history.png)

Lines: mean training loss of each epoch; dots: the same loss on the validation panel in evaluation mode. The components are shown separately because the total objectives of E1 and E2 differ. In E1 the strength readout is trained on detached features. Star: selected epoch; the stop reason is under the IR-AP panel.

### Detection history

![Detection history](figures/detection_history.png)

Validation panel at every epoch. Cutoffs are fixed at the final values of each arm's common checkpoint, so the curves show the model and not a moving cutoff.

### Tradeoffs

![Tradeoffs](figures/tradeoffs_test.png)

Every cutoff of the common checkpoints. Markers are the locked cutoffs with their realized FP/frame; gray lines mark 10, 25, 50 and 100 FP/frame. Curves are descriptive.

### Found, missed and extra spots per pattern

![Found, missed and extra spots per pattern](figures/counts_test.png)

All three counts on one axis.

### Primary contrast E2 - E1

![Primary contrast E2 - E1](figures/effects_test.png)

Dots: paired difference averaged over seeds; bars: 95% intervals from whole-family resampling shared by both arms.

### Physical conditions

![Physical conditions](figures/conditions_test.png)

Seed means at the primary cutoff. Strength bins are fixed quantiles of the training strengths; bin 0 holds the faintest 1%.

### Weak recall by angle and thickness

![Weak recall by angle and thickness](figures/angle_thickness_test.png)

Seed means at the primary cutoff.

### Where weak references are lost

![Where weak references are lost](figures/weak_loss_test.png)

Share of weak references that still have a site within 2 px after each step. The last point is the weak recall.

### Predicted against reference strength

![Predicted against reference strength](figures/strength_test.png)

Matched predictions at the F1 cutoff; color is the log count. The dotted curve samples the strength map at the reference itself, which removes the effect of position errors.

### Fixed validation frames

![Fixed validation frames](figures/overlays_validation.png)

Chosen from thickness, crowding and an ID hash before training. The crop holds the most weak references.

### Predeclared test frames

![Predeclared test frames](figures/overlays_test.png)

Fixed in the lock from the manifest alone.

### Failure cases

![Failure cases](figures/failure_cases.png)

Per angle, the validation frame with the lowest F1 of E2 (at least 20 references).

### Reference audit of C2-s0

![Reference audit of C2-s0](figures/reference_audit_C2-s0.png)

Validation, F1 cutoff. Infinite z is drawn at the right edge.

### Reference audit of C2-s1

![Reference audit of C2-s1](figures/reference_audit_C2-s1.png)

Validation, F1 cutoff. Infinite z is drawn at the right edge.

### Reference audit of E1-s0-e007

![Reference audit of E1-s0-e007](figures/reference_audit_E1-s0-e007.png)

Validation, F1 cutoff. Infinite z is drawn at the right edge.

### Reference audit of E2-s0-e007

![Reference audit of E2-s0-e007](figures/reference_audit_E2-s0-e007.png)

Validation, F1 cutoff. Infinite z is drawn at the right edge.

Epoch animations (GIF) and contact sheets: `<runs>/sf-bragg-round2/report/animations`. Blind review panels: `<runs>/sf-bragg-round2/report/review`; open the answer key in `<runs>/sf-bragg-round2/report/review_key` only afterwards.

## Limits

- One E2 - E1 contrast measures the combined effect of three changes; no part of it can be credited to one of them.
- Intervals resample whole composition families and are conditional on the trained seeds.
- These test families were already studied in v2; results are exploratory.
- An extra detection is a disagreement with A7. The lattice check uses the original structures (independent of A7),
  but it is kinematic: no dynamical scattering, no Ewald-sphere curvature, a fixed 0.05 1/Å width along qz, and the
  simulated thickness and pixel sampling are ignored. It says where a reflection is expected, not that it is visible.
- The visibility test asks for an isolated disk. At angles where it also fails on most found references, invisible
  misses are left unresolved.
- The three angles of a specimen share the structure but not the thermal displacements: their potentials are
  near-copies, not independent confirmation.
- Strengths are A7's potential-derived `I_G`, not integrated CBED intensity.
- FCU-Net-style accuracy follows Munshi et al. 2022 Eqs. 1-4 with A7 references, a predicted strength head and the
  matched part of the *predicted* strength in Eq. 2; it is not comparable with the published benchmark values.
- S_int is adapted from Diebold, Ophus et al. 2025: strict one-to-one pairs, fixed scale w = 1, δ = 2 px = 0.04 1/Å.
- overlap: another accepted reference lies closer than twice the geometric disk radius (1, 2, 4 mrad: 2.5, 5.1, 10.2 px); it ignores intensity, disk structure and unlisted neighbours.
