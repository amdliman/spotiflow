# sf-bragg-roundb-mixed

Reference: Mixed of Round 7, chosen by PI, 2026-12-29, seeds [0, 1]. Decision of Round A: Original. Queries of the set detectors: 2000.

State at the time of writing; `launch_roundb.sh status` shows whether a result is still current.

Rationale: Mixed trains on the native orientations (two U, one Z and one F view per slot) on which Round B is judged. Original stays the outcome of the declared Round A rule (weak-site gain of Mixed on Z and F +1.4 points, required +3). Chosen after inspecting the validation results, so Round B is exploratory.

## context

Route: supported

| new | against | role | effect | 95 % interval | coverage | action | reason |
|---|---|---|---|---|---|---|---|
| attention | conv | primary | -0.0 | -0.3 to +0.2 | +0.0 | keep conv | a gain of the useful size is excluded |
| attention | reference | secondary | +0.2 | -0.1 to +0.5 | +0.6 | keep reference | a gain of the useful size is excluded |
| conv | reference | secondary | +0.2 | +0.1 to +0.4 | +0.6 | keep reference | a gain of the useful size is excluded |

Endpoint: weak@50, mean of zone and free views, difference (percent or points).

Primary comparison, attention against conv: keep conv (a gain of the useful size is excluded).

Stage conclusion, attention against the effective baseline Mixed: replace the reference: no (attention against conv: keep conv; attention against reference: keep reference).

Operating points, means over the seeds. `@50`: at 50 false positives per frame. `@recall`: at the common recall, F 5.3%, U 51.9%, Z 14.6% (Round 7 seal: per view, the lower all-site recall of the two Original fits at 50 false positives per frame). Not reached: none.

| views | arm | all@50 | all@50_1px | below_cutoff_weak@50 | bright_fp@50 | bright_fp@recall | bright_ref@50 | undefined_weak@50 | visible@50 | visible_weak@50 | weak@50 | weak@50_1px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ZF | reference | 15.9 | 11.7 | 4.9 | 7.50 | 3.09 | 53.3 | 1.0 | 84.3 | 84.4 | 5.0 | 3.1 |
| ZF | attention | 15.7 | 11.5 | 5.1 | 7.72 | 3.09 | 53.4 | 1.1 | 84.4 | 84.1 | 5.2 | 3.1 |
| ZF | conv | 16.0 | 11.8 | 5.1 | 7.39 | 2.88 | 53.5 | 1.2 | 84.3 | 84.3 | 5.2 | 3.2 |
| U | reference | 42.8 | 33.6 | 20.8 | 7.47 | 13.49 | 72.3 | 6.9 | 92.5 | 76.7 | 19.0 | 12.1 |
| U | attention | 42.4 | 33.1 | 21.8 | 7.27 | 14.47 | 71.7 | 9.3 | 92.2 | 76.9 | 20.3 | 12.7 |
| U | conv | 45.0 | 35.6 | 23.4 | 6.77 | 10.70 | 72.2 | 8.8 | 92.2 | 75.5 | 21.5 | 14.0 |

Views and angles: value at 50 false positives per frame in these frames / at the one threshold of the whole view.

| view | mrad | group | sites or frames | families | reference | attention | conv |
|---|---|---|---|---|---|---|---|
| U | all | weak | 392255 | 37 | 19.0 / 19.0 | 20.3 / 20.3 | 21.5 / 21.5 |
| U | all | visible | 123304 | 37 | 92.5 / 92.5 | 92.2 / 92.2 | 92.2 / 92.2 |
| U | all | visible_weak | 2234 | 31 | 76.7 / 76.7 | 76.9 / 76.9 | 75.5 / 75.5 |
| U | all | below_cutoff_weak | 332090 | 37 | 20.8 / 20.8 | 21.8 / 21.8 | 23.4 / 23.4 |
| U | all | undefined_weak | 57931 | 36 | 6.9 / 6.9 | 9.3 / 9.3 | 8.8 / 8.8 |
| U | all | bright_ref | 255427 | 37 | 72.3 / 72.3 | 71.7 / 71.7 | 72.2 / 72.2 |
| U | all | fp | 2775 | 37 | 50.00 / 50.00 | 50.00 / 50.00 | 50.00 / 50.00 |
| U | all | bright_fp | 2775 | 37 | 7.47 / 7.47 | 7.27 / 7.27 | 6.77 / 6.77 |
| U | 1 | weak | 130942 | 37 | 25.4 / 28.3 | 26.5 / 29.6 | 28.0 / 30.7 |
| U | 1 | visible | 88397 | 37 | 93.7 / 94.4 | 93.5 / 94.3 | 93.3 / 93.9 |
| U | 1 | visible_weak | 2042 | 29 | 76.4 / 78.1 | 77.0 / 78.7 | 75.6 / 77.2 |
| U | 1 | below_cutoff_weak | 119445 | 37 | 26.1 / 29.2 | 27.2 / 30.5 | 28.9 / 31.7 |
| U | 1 | undefined_weak | 9455 | 24 | 5.4 / 6.6 | 7.3 / 8.4 | 6.6 / 7.8 |
| U | 1 | bright_ref | 119006 | 37 | 81.5 / 82.7 | 81.2 / 82.5 | 81.2 / 82.3 |
| U | 1 | fp | 925 | 37 | 50.00 / 62.76 | 50.00 / 63.83 | 50.00 / 60.83 |
| U | 1 | bright_fp | 925 | 37 | 7.76 / 8.91 | 7.74 / 9.04 | 7.37 / 8.28 |
| U | 2 | weak | 130893 | 37 | 19.2 / 19.5 | 20.3 / 20.9 | 21.3 / 22.0 |
| U | 2 | visible | 23425 | 37 | 94.6 / 94.6 | 94.4 / 94.4 | 94.1 / 94.2 |
| U | 2 | visible_weak | 81 | 8 | 84.0 / 84.0 | 82.7 / 83.3 | 80.9 / 80.9 |
| U | 2 | below_cutoff_weak | 117308 | 37 | 20.6 / 20.9 | 21.6 / 22.2 | 22.7 / 23.5 |
| U | 2 | undefined_weak | 13504 | 28 | 6.8 / 6.9 | 8.7 / 8.9 | 8.3 / 8.5 |
| U | 2 | bright_ref | 72811 | 37 | 71.3 / 71.5 | 71.0 / 71.3 | 70.9 / 71.4 |
| U | 2 | fp | 925 | 37 | 50.00 / 51.45 | 50.00 / 52.38 | 50.00 / 53.70 |
| U | 2 | bright_fp | 925 | 37 | 4.86 / 4.95 | 4.63 / 4.79 | 4.53 / 4.80 |
| U | 4 | weak | 130420 | 37 | 11.0 / 9.3 | 12.2 / 10.3 | 13.9 / 11.9 |
| U | 4 | visible | 11482 | 37 | 75.6 / 74.0 | 74.8 / 72.3 | 75.8 / 74.3 |
| U | 4 | visible_weak | 111 | 5 | 52.7 / 44.6 | 50.9 / 38.3 | 45.0 / 40.1 |
| U | 4 | below_cutoff_weak | 95337 | 37 | 12.0 / 10.2 | 12.5 / 10.5 | 15.1 / 12.9 |
| U | 4 | undefined_weak | 34972 | 36 | 8.0 / 6.9 | 11.3 / 9.6 | 10.6 / 9.1 |
| U | 4 | bright_ref | 63610 | 37 | 56.6 / 53.7 | 55.3 / 51.7 | 56.9 / 54.2 |
| U | 4 | fp | 925 | 37 | 50.00 / 35.79 | 50.00 / 33.79 | 50.00 / 35.47 |
| U | 4 | bright_fp | 925 | 37 | 10.55 / 8.54 | 10.55 / 7.96 | 9.14 / 7.24 |
| Z | all | weak | 402415 | 37 | 6.1 / 6.1 | 6.6 / 6.6 | 6.7 / 6.7 |
| Z | all | visible | 89803 | 37 | 82.8 / 82.8 | 82.9 / 82.9 | 82.4 / 82.4 |
| Z | all | visible_weak | 3007 | 35 | 77.7 / 77.7 | 77.5 / 77.5 | 77.5 / 77.5 |
| Z | all | below_cutoff_weak | 346816 | 37 | 6.3 / 6.3 | 6.9 / 6.9 | 6.8 / 6.8 |
| Z | all | undefined_weak | 52592 | 37 | 1.0 / 1.0 | 1.1 / 1.1 | 1.3 / 1.3 |
| Z | all | bright_ref | 193869 | 37 | 53.1 / 53.1 | 53.0 / 53.0 | 52.7 / 52.7 |
| Z | all | fp | 2775 | 37 | 50.00 / 50.00 | 50.00 / 50.00 | 50.00 / 50.00 |
| Z | all | bright_fp | 2775 | 37 | 7.64 / 7.64 | 7.81 / 7.81 | 7.14 / 7.14 |
| Z | 1 | weak | 134293 | 37 | 7.7 / 10.1 | 8.5 / 10.7 | 8.4 / 10.6 |
| Z | 1 | visible | 63338 | 37 | 83.8 / 86.6 | 84.2 / 86.8 | 83.5 / 86.2 |
| Z | 1 | visible_weak | 2753 | 35 | 78.3 / 80.4 | 78.2 / 80.0 | 77.8 / 80.0 |
| Z | 1 | below_cutoff_weak | 122929 | 37 | 6.5 / 9.0 | 7.4 / 9.7 | 7.3 / 9.6 |
| Z | 1 | undefined_weak | 8611 | 33 | 2.1 / 2.8 | 2.4 / 3.1 | 2.1 / 2.7 |
| Z | 1 | bright_ref | 90486 | 37 | 64.5 / 68.0 | 64.8 / 68.1 | 64.2 / 67.5 |
| Z | 1 | fp | 925 | 37 | 50.00 / 74.46 | 50.00 / 73.79 | 50.00 / 72.34 |
| Z | 1 | bright_fp | 925 | 37 | 10.07 / 13.12 | 10.18 / 13.30 | 9.72 / 12.36 |
| Z | 2 | weak | 134268 | 37 | 6.5 / 6.2 | 7.4 / 7.1 | 6.9 / 6.7 |
| Z | 2 | visible | 16930 | 37 | 86.3 / 86.1 | 86.5 / 86.2 | 86.1 / 86.0 |
| Z | 2 | visible_weak | 167 | 15 | 72.2 / 71.9 | 72.5 / 71.9 | 71.9 / 71.6 |
| Z | 2 | below_cutoff_weak | 121817 | 37 | 6.9 / 6.6 | 7.9 / 7.5 | 7.4 / 7.1 |
| Z | 2 | undefined_weak | 12284 | 34 | 1.2 / 1.2 | 1.6 / 1.5 | 1.4 / 1.3 |
| Z | 2 | bright_ref | 54484 | 37 | 52.4 / 51.9 | 52.2 / 51.5 | 52.1 / 51.7 |
| Z | 2 | fp | 925 | 37 | 50.00 / 46.29 | 50.00 / 45.86 | 50.00 / 47.30 |
| Z | 2 | bright_fp | 925 | 37 | 4.46 / 4.23 | 4.62 / 4.25 | 4.14 / 3.96 |
| Z | 4 | weak | 133854 | 37 | 3.3 / 2.2 | 3.2 / 2.2 | 3.9 / 2.7 |
| Z | 4 | visible | 9535 | 37 | 54.3 / 51.1 | 54.3 / 50.9 | 54.0 / 51.0 |
| Z | 4 | visible_weak | 87 | 7 | 12.1 / 4.6 | 10.3 / 6.9 | 13.2 / 9.8 |
| Z | 4 | below_cutoff_weak | 102070 | 37 | 4.1 / 2.7 | 3.9 / 2.7 | 4.6 / 3.2 |
| Z | 4 | undefined_weak | 31697 | 37 | 0.9 / 0.5 | 0.8 / 0.4 | 1.6 / 1.0 |
| Z | 4 | bright_ref | 48899 | 37 | 30.4 / 26.7 | 30.3 / 26.7 | 30.2 / 26.6 |
| Z | 4 | fp | 925 | 37 | 50.00 / 29.24 | 50.00 / 30.35 | 50.00 / 30.35 |
| Z | 4 | bright_fp | 925 | 37 | 8.38 / 5.57 | 8.63 / 5.89 | 7.69 / 5.09 |
| F | all | weak | 392843 | 37 | 3.8 / 3.8 | 3.7 / 3.7 | 3.7 / 3.7 |
| F | all | visible | 62571 | 37 | 85.9 / 85.9 | 85.9 / 85.9 | 86.1 / 86.1 |
| F | all | visible_weak | 2612 | 37 | 91.1 / 91.1 | 90.6 / 90.6 | 91.0 / 91.0 |
| F | all | below_cutoff_weak | 335507 | 37 | 3.6 / 3.6 | 3.4 / 3.4 | 3.4 / 3.4 |
| F | all | undefined_weak | 54724 | 37 | 1.1 / 1.1 | 1.1 / 1.1 | 1.1 / 1.1 |
| F | all | bright_ref | 130556 | 37 | 53.6 / 53.6 | 53.9 / 53.9 | 54.2 / 54.2 |
| F | all | fp | 2775 | 37 | 50.00 / 50.00 | 50.00 / 50.00 | 50.00 / 50.00 |
| F | all | bright_fp | 2775 | 37 | 7.35 / 7.35 | 7.62 / 7.62 | 7.63 / 7.63 |
| F | 1 | weak | 131115 | 37 | 5.3 / 5.9 | 5.2 / 5.8 | 5.2 / 5.8 |
| F | 1 | visible | 44290 | 37 | 90.9 / 91.9 | 90.9 / 91.9 | 91.1 / 92.1 |
| F | 1 | visible_weak | 2427 | 37 | 92.1 / 92.7 | 91.5 / 92.2 | 92.0 / 92.6 |
| F | 1 | below_cutoff_weak | 118602 | 37 | 3.8 / 4.5 | 3.7 / 4.3 | 3.7 / 4.3 |
| F | 1 | undefined_weak | 10086 | 37 | 1.9 / 2.1 | 2.1 / 2.3 | 2.1 / 2.3 |
| F | 1 | bright_ref | 60058 | 37 | 71.1 / 73.0 | 71.2 / 73.2 | 71.5 / 73.5 |
| F | 1 | fp | 925 | 37 | 50.00 / 71.87 | 50.00 / 71.51 | 50.00 / 71.02 |
| F | 1 | bright_fp | 925 | 37 | 12.29 / 15.21 | 12.69 / 15.68 | 12.89 / 15.78 |
| F | 2 | weak | 131088 | 37 | 4.5 / 4.5 | 4.3 / 4.3 | 4.4 / 4.4 |
| F | 2 | visible | 11201 | 37 | 86.8 / 86.8 | 87.2 / 87.1 | 87.1 / 87.1 |
| F | 2 | visible_weak | 152 | 10 | 85.2 / 85.2 | 86.2 / 85.9 | 85.2 / 85.5 |
| F | 2 | below_cutoff_weak | 117103 | 37 | 4.7 / 4.7 | 4.5 / 4.5 | 4.5 / 4.5 |
| F | 2 | undefined_weak | 13833 | 37 | 2.0 / 2.0 | 2.0 / 1.9 | 2.3 / 2.3 |
| F | 2 | bright_ref | 35452 | 37 | 53.6 / 53.7 | 54.2 / 54.0 | 54.1 / 54.1 |
| F | 2 | fp | 925 | 37 | 50.00 / 51.29 | 50.00 / 48.05 | 50.00 / 49.69 |
| F | 2 | bright_fp | 925 | 37 | 3.36 / 3.42 | 3.68 / 3.59 | 3.65 / 3.63 |
| F | 4 | weak | 130640 | 37 | 1.5 / 1.0 | 1.4 / 0.9 | 1.4 / 1.0 |
| F | 4 | visible | 7080 | 36 | 48.3 / 46.3 | 48.4 / 46.5 | 48.8 / 47.0 |
| F | 4 | visible_weak | 33 | 7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| F | 4 | below_cutoff_weak | 99802 | 37 | 1.9 / 1.2 | 1.6 / 1.2 | 1.7 / 1.2 |
| F | 4 | undefined_weak | 30805 | 37 | 0.4 / 0.3 | 0.4 / 0.3 | 0.3 / 0.3 |
| F | 4 | bright_ref | 35046 | 37 | 22.8 / 20.2 | 22.8 / 20.6 | 23.7 / 21.2 |
| F | 4 | fp | 925 | 37 | 50.00 / 26.84 | 50.00 / 30.44 | 50.00 / 29.28 |
| F | 4 | bright_fp | 925 | 37 | 5.90 / 3.44 | 5.68 / 3.60 | 5.73 / 3.49 |

False positives on F views along the image axes (random directions: 11%; description only): reference-s0 22%, reference-s1 24%, attention-s0 22%, attention-s1 23%, conv-s0 22%, conv-s1 22%; A8 sites 11%.

