# Scientific record of Round 7

Status: verified. An independent recount from the saved detections agrees with every number compared.

Question: on crystal families held out of the detector training, how much weak-site recall is gained by replacing two repeated views with two native simulations, at the same number of optimizer updates and the same number of false positives per frame?

## Identity

| Field | Value |
|---|---|
| Experiment | sf-bragg-round7 |
| Protocol SHA-256 | 2811b0504155c1b0528584e50c089253fda0709d58c470067887ef6b3893ac76 |
| Data version | ml-ai-4dstem-native-v1 |
| Code revision | 745bd042407c3b1d0496e86e0bdaa682d379acee |
| Uncommitted changes | 0 entries, SHA-256 of the difference 12ae32cb1ec02d01eda3581b127c1fee3b0dc53572ed6baf239721a03d82e126 |
| Protocol frozen (UTC) | 2026-12-28T21:24:00Z |
| Package written (UTC) | 2026-12-29T11:28:56Z |
| Seeds | 0, 1 for training, 0 for the bootstrap |
| GPU | NVIDIA A100-SXM4-40GB |
| Python | 3.12.12 |
| Packages | torch 2.14.1+cu130, spotiflow 0.6.5, numpy 2.5.4, pandas 3.1.1 |

Units: positions in detector pixels of 0.02 1/angstrom, row then column, beam at (128, 128); intensities as fractions of the beam; angles in mrad; thickness in angstrom.

## Data

A crystal is left out with all its views if `max|M M' - M' M| / max|M M'| > tolerance`, tolerance 1e-06. This removes 654 crystals of 616 families. Largest metric change among the crystals that stay: 8.59e-07. Exclusion list SHA-256 `bc8c9359c724fd6d3b2ff810bb79f63c0d978b1d687b0425b1d75a7d5a8decea`.

Views per check. A view counts at the first check that it fails.

| Role | Outcome | U | Z | F |
|---|---|---|---|---|
| detector | before | 629 | 3,420 | 3,145 |
| detector | catalog_only | 0 | 275 | 1 |
| detector | distorted_parent | 415 | 2,064 | 2,069 |
| detector | extra_training_view | 0 | 856 | 854 |
| detector | incomplete | 0 | 11 | 7 |
| detector | kept | 214 | 214 | 214 |
| head | before | 69 | 375 | 345 |
| head | catalog_only | 0 | 30 | 0 |
| head | distorted_parent | 43 | 215 | 215 |
| head | reserved_role | 26 | 130 | 130 |
| test | before | 172 | 940 | 860 |
| test | catalog_only | 0 | 80 | 0 |
| test | closed_role | 60 | 300 | 299 |
| test | distorted_parent | 112 | 560 | 560 |
| test | incomplete | 0 | 0 | 1 |
| validation | before | 87 | 465 | 435 |
| validation | catalog_only | 0 | 30 | 1 |
| validation | distorted_parent | 50 | 250 | 249 |
| validation | incomplete | 0 | 0 | 1 |
| validation | kept | 37 | 185 | 184 |
| withheld | before | 43 | 225 | 215 |
| withheld | catalog_only | 0 | 10 | 0 |
| withheld | closed_role | 9 | 45 | 45 |
| withheld | distorted_parent | 34 | 170 | 170 |

Crystals and families per crystal system:

| Role | System | Crystals before | Crystals used | Families before | Families used |
|---|---|---|---|---|---|
| detector | cubic | 105 | 103 | 105 | 103 |
| detector | hexagonal | 58 | 0 | 57 | 0 |
| detector | monoclinic | 109 | 0 | 103 | 0 |
| detector | orthorhombic | 142 | 74 | 140 | 72 |
| detector | tetragonal | 91 | 37 | 89 | 36 |
| detector | triclinic | 55 | 0 | 48 | 0 |
| detector | trigonal | 69 | 0 | 68 | 0 |
| validation | cubic | 15 | 15 | 15 | 15 |
| validation | hexagonal | 8 | 1 | 8 | 1 |
| validation | monoclinic | 15 | 0 | 15 | 0 |
| validation | orthorhombic | 22 | 14 | 22 | 14 |
| validation | tetragonal | 12 | 7 | 12 | 7 |
| validation | triclinic | 5 | 0 | 5 | 0 |
| validation | trigonal | 10 | 0 | 8 | 0 |

Frames in use:

| Part | Kind | Families | Crystals | Views | Frames | Accepted sites | Unresolved sites |
|---|---|---|---|---|---|---|---|
| train | U | 210 | 214 | 214 | 16,050 | 8,483,961 | 2,162,977 |
| train | Z | 210 | 214 | 214 | 16,050 | 8,591,000 | 3,263,370 |
| train | F | 210 | 214 | 214 | 16,050 | 8,148,983 | 3,538,515 |
| primary | U | 37 | 37 | 37 | 2,775 | 1,570,966 | 352,518 |
| primary | Z | 37 | 37 | 37 | 2,775 | 1,611,278 | 633,002 |
| primary | F | 37 | 37 | 37 | 2,775 | 1,572,838 | 611,990 |
| additional | Z | 37 | 37 | 148 | 11,100 | 6,290,355 | 2,140,068 |
| additional | F | 37 | 37 | 147 | 11,025 | 6,175,310 | 2,363,563 |

The three stored potential planes of a depth agree within 0.0736 px; the largest median displacement of strong peaks is 18.3 px. 0 pairs of views are near duplicates and 52 pairs have parallel requested directions.

Input window, all opened planes:

| Views | mrad | Planes | Clipped pixels | Largest value |
|---|---|---|---|---|
| F | 1 | 31,300 | 0 | 1.0429 |
| F | 2 | 31,300 | 0 | 1.2917 |
| F | 4 | 31,300 | 0 | 1.9548 |
| U | 1 | 6,275 | 0 | 0.9957 |
| U | 2 | 6,275 | 0 | 1.2629 |
| U | 4 | 6,275 | 0 | 1.9316 |
| Z | 1 | 31,375 | 0 | 1.0023 |
| Z | 2 | 31,375 | 0 | 1.2176 |
| Z | 4 | 31,375 | 0 | 1.9976 |

Constants from the original training views only:

| mrad | Disk radius (px) | Smallest area (px) | Largest area (px) | Visible above C | Bright above I | Very bright above I | Bright in contrast above C |
|---|---|---|---|---|---|---|---|
| 1 | 2.585441 | 21 | 21 | 9.4e-05 | 0.000134 | 0.002128 | 2.6e-05 |
| 2 | 4.686511 | 69 | 69 | 0.001336 | 0.000719 | 0.012148 | 0.000107 |
| 4 | 9.853147 | 305 | 305 | 0.005125 | 0.003672 | 0.039543 | 0.000365 |

The radius is that of a circle with the area of the median training probe above half of its maximum; the smallest and the largest area are those of the single training probes. All 8,274 opened stacks were simulated with a probe of the training files, so the radii hold for them.

## Training

One network with 11,843,331 parameters, random initial weights, the same for both trainings of a seed. AdamW, learning rate 0.0001 to 1e-06 (cosine), batch 16, fp32. 16,032 frames per pass, 4 passes. Schedule SHA-256 `0a960b950b2d15fcdc27527ca7ad8d00e276549608b3213db8a577fd60f58076`.

| Training | Frames shown | Different frames | Views per training slot |
|---|---|---|---|
| mixed native views | 64,128 | 48,096 | 1 F, 2 U, 1 Z |
| repeated original view | 64,128 | 16,032 | 4 U |

| Fit | Updates | Training loss, last pass | Panel loss before | Panel loss after | Minutes |
|---|---|---|---|---|---|
| repeated original view, seed 0 | 4,008 | 1.907 | 16.81 | 3.063 | 7.6 |
| mixed native views, seed 0 | 4,008 | 2.525 | 16.81 | 2.908 | 7.7 |
| repeated original view, seed 1 | 4,008 | 1.907 | 13.63 | 3.04 | 7.9 |
| mixed native views, seed 1 | 4,008 | 2.544 | 13.63 | 2.911 | 7.8 |

Initial weights: seed 0 `a33a4e54d433de744371f65a024e9a5ca54d97db200e05297fd382e13eaf965b`, seed 1 `dd61ab334871e99608e402157ef1be75b44476a046b7606dfd1b506d10113bf0`.

Differences from the defaults of the installed Spotiflow package:

- learning rate 1e-4 with a cosine decay to 1e-6 (package: 3e-4, reduced on plateau), as in Rounds 3 to 6
- effective batch 16 without random crops or augmentation (package: batch 4, crops of 512)
- maxima are decoded without a probability threshold and suppressed below 2 px (package: tuned threshold, 1 px)
- the input is the fixed logarithmic window (package: percentile normalization per image)
- FiLM layers on the semiangle are added to two encoder levels and the finest decoder level

## Results

Recall at 50 counted false positives per frame, interpolated between two real lists. ZF is the mean of zone and free views.

| Quantity | Views | Repeated original | Mixed views | Change | 95 % interval | Seeds 0, 1 | Valid draws | Families |
|---|---|---|---|---|---|---|---|---|
| Weak sites | ZF | 3.6 % | 5.0 % | +1.4 points | +0.8 points to +1.9 points | +1.3 points, +1.5 points | 2,000 of 2,000 | 37 |
| Weak sites | Z | 5.6 % | 6.1 % | +0.5 points | -0.6 points to +1.4 points | +0.5 points, +0.5 points | 2,000 of 2,000 | 37 |
| Weak sites | F | 1.5 % | 3.8 % | +2.3 points | +1.9 points to +2.6 points | +2.2 points, +2.4 points | 2,000 of 2,000 | 37 |
| Weak sites | U | 27.8 % | 19.0 % | -8.7 points | -13.9 points to -4.0 points | -9.4 points, -8.1 points | 2,000 of 2,000 | 37 |
| Visible weak sites | ZF | 67.1 % | 84.4 % | +17.3 points | +12.0 points to +21.5 points | +14.3 points, +20.2 points | 2,000 of 2,000 | 37 |
| Visible weak sites | Z | 64.4 % | 77.7 % | +13.3 points | +7.6 points to +18.2 points | +10.5 points, +16.1 points | 2,000 of 2,000 | 35 |
| Visible weak sites | F | 69.9 % | 91.1 % | +21.3 points | +14.2 points to +26.6 points | +18.1 points, +24.4 points | 2,000 of 2,000 | 37 |
| Visible weak sites | U | 72.8 % | 76.7 % | +3.9 points | -6.4 points to +12.2 points | +2.5 points, +5.3 points | 2,000 of 2,000 | 31 |
| Visible sites | ZF | 64.3 % | 84.3 % | +20.0 points | +16.4 points to +23.7 points | +17.9 points, +22.0 points | 2,000 of 2,000 | 37 |
| Visible sites | Z | 65.8 % | 82.8 % | +17.0 points | +11.5 points to +23.0 points | +14.7 points, +19.2 points | 2,000 of 2,000 | 37 |
| Visible sites | F | 62.9 % | 85.9 % | +23.0 points | +20.5 points to +25.0 points | +21.2 points, +24.8 points | 2,000 of 2,000 | 37 |
| Visible sites | U | 90.6 % | 92.5 % | +1.9 points | -0.01 points to +4.6 points | +1.3 points, +2.4 points | 2,000 of 2,000 | 37 |
| Bright true sites | ZF | 38.1 % | 53.3 % | +15.3 points | +13.3 points to +17.6 points | +14.2 points, +16.4 points | 2,000 of 2,000 | 37 |
| Bright true sites | Z | 41.3 % | 53.1 % | +11.8 points | +7.9 points to +16.5 points | +10.6 points, +13.0 points | 2,000 of 2,000 | 37 |
| Bright true sites | F | 34.9 % | 53.6 % | +18.7 points | +17.2 points to +20.6 points | +17.8 points, +19.7 points | 2,000 of 2,000 | 37 |
| Bright true sites | U | 73.6 % | 72.3 % | -1.3 points | -4.0 points to +1.9 points | -1.4 points, -1.2 points | 2,000 of 2,000 | 37 |
| All sites | ZF | 10.2 % | 15.9 % | +5.7 points | +4.7 points to +6.6 points | +5.4 points, +5.9 points | 2,000 of 2,000 | 37 |
| All sites | Z | 14.9 % | 18.3 % | +3.5 points | +1.9 points to +5.2 points | +3.3 points, +3.7 points | 2,000 of 2,000 | 37 |
| All sites | F | 5.5 % | 13.4 % | +7.9 points | +7.2 points to +8.6 points | +7.5 points, +8.2 points | 2,000 of 2,000 | 37 |
| All sites | U | 52.5 % | 42.8 % | -9.7 points | -13.8 points to -5.1 points | -9.4 points, -10.1 points | 2,000 of 2,000 | 37 |
| Close pairs | ZF | 0.0 % | 0.1 % | +0.1 points | +0.04 points to +0.1 points | +0.1 points, +0.04 points | 2,000 of 2,000 | 36 |
| Close pairs | Z | 0.0 % | 0.0 % | 0.0 points | -0.03 points to +0.05 points | 0.0 points, 0.0 points | 2,000 of 2,000 | 27 |
| Close pairs | F | 0.0 % | 0.1 % | +0.1 points | +0.1 points to +0.2 points | +0.2 points, +0.1 points | 2,000 of 2,000 | 32 |
| Close pairs | U | 0.0 % | 0.2 % | +0.2 points | 0.0 points to +0.5 points | +0.4 points, 0.0 points | 2,000 of 2,000 | 15 |
| Weak sites, 1 px | ZF | 2.0 % | 3.1 % | +1.1 points | +0.6 points to +1.5 points | +1.1 points, +1.2 points | 2,000 of 2,000 | 37 |
| Weak sites, 1 px | Z | 3.1 % | 3.5 % | +0.3 points | -0.6 points to +1.0 points | +0.3 points, +0.4 points | 2,000 of 2,000 | 37 |
| Weak sites, 1 px | F | 0.8 % | 2.7 % | +1.9 points | +1.7 points to +2.2 points | +1.8 points, +2.0 points | 2,000 of 2,000 | 37 |
| Weak sites, 1 px | U | 18.5 % | 12.1 % | -6.4 points | -11.0 points to -2.7 points | -6.8 points, -5.9 points | 2,000 of 2,000 | 37 |
| Average precision | ZF | 17.3 % | 26.2 % | +8.9 points | +7.5 points to +10.2 points | +8.4 points, +9.3 points | 2,000 of 2,000 | 37 |
| Average precision | Z | 24.3 % | 30.1 % | +5.8 points | +3.4 points to +8.3 points | +5.5 points, +6.2 points | 2,000 of 2,000 | 37 |
| Average precision | F | 10.3 % | 22.2 % | +11.9 points | +10.9 points to +12.8 points | +11.4 points, +12.4 points | 2,000 of 2,000 | 37 |
| Average precision | U | 71.1 % | 59.8 % | -11.3 points | -15.2 points to -7.2 points | -10.4 points, -12.2 points | 2,000 of 2,000 | 37 |
| Bright FP per frame at equal recall | ZF | 4.08 | 3.09 | -0.99 | -1.95 to -0.49 | -0.77, -1.21 | 2,000 of 2,000 | 37 |
| Bright FP per frame at equal recall | Z | 5.29 | 4.96 | -0.34 | -2.06 to +0.53 | -0.32, -0.35 | 2,000 of 2,000 | 37 |
| Bright FP per frame at equal recall | F | 2.86 | 1.21 | -1.64 | -2.26 to -1.12 | -1.21, -2.08 | 2,000 of 2,000 | 37 |
| Bright FP per frame at equal recall | U | 6.26 | 13.49 | +7.23 | +3.38 to +16.40 | +5.78, +8.69 | 2,000 of 2,000 | 37 |
| Very bright FP per frame at equal recall | ZF | 0.40 | 0.31 | -0.08 | -0.19 to -0.02 | -0.10, -0.07 | 2,000 of 2,000 | 37 |
| Very bright FP per frame at equal recall | Z | 0.61 | 0.52 | -0.09 | -0.31 to +0.03 | -0.11, -0.08 | 2,000 of 2,000 | 37 |
| Very bright FP per frame at equal recall | F | 0.18 | 0.11 | -0.07 | -0.13 to -0.03 | -0.09, -0.06 | 2,000 of 2,000 | 37 |
| Very bright FP per frame at equal recall | U | 0.76 | 1.38 | +0.62 | +0.31 to +1.04 | +0.50, +0.74 | 2,000 of 2,000 | 37 |

Weak sites per angle and at other rates:

| Quantity | Views | Repeated original | Mixed views | Change | 95 % interval | Seeds 0, 1 | Valid draws | Families |
|---|---|---|---|---|---|---|---|---|
| Weak sites at 10 FP per frame | ZF | 1.2 % | 2.3 % | +1.1 points | +0.6 points to +1.4 points | +1.0 points, +1.1 points | 2,000 of 2,000 | 37 |
| Weak sites at 25 FP per frame | ZF | 2.2 % | 3.5 % | +1.3 points | +0.8 points to +1.7 points | +1.2 points, +1.4 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | ZF | 3.6 % | 5.0 % | +1.4 points | +0.8 points to +1.9 points | +1.3 points, +1.5 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | ZF_1 | 5.1 % | 6.5 % | +1.4 points | +0.7 points to +2.1 points | +1.6 points, +1.3 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | ZF_2 | 3.5 % | 5.5 % | +2.0 points | +1.3 points to +2.6 points | +1.9 points, +2.0 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | ZF_4 | 1.7 % | 2.4 % | +0.7 points | +0.2 points to +1.1 points | +0.5 points, +0.9 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | U_1 | 34.0 % | 25.4 % | -8.6 points | -15.0 points to -3.5 points | -9.3 points, -8.0 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | U_2 | 27.6 % | 19.2 % | -8.4 points | -14.4 points to -3.3 points | -9.9 points, -6.9 points | 2,000 of 2,000 | 37 |
| Weak sites at 50 FP per frame | U_4 | 19.7 % | 11.0 % | -8.7 points | -12.9 points to -5.1 points | -8.9 points, -8.5 points | 2,000 of 2,000 | 37 |

Weak recall if every family counts the same:

| Views | Seed | Repeated original | Mixed views | Change | Families | Families without sites |
|---|---|---|---|---|---|---|
| F | 0 | 1.7 % | 3.7 % | +2.0 points | 37 | 0 |
| F | 1 | 1.6 % | 3.9 % | +2.3 points | 37 | 0 |
| U | 0 | 36.2 % | 24.1 % | -12.1 points | 37 | 0 |
| U | 1 | 33.5 % | 22.5 % | -11.0 points | 37 | 0 |
| Z | 0 | 7.9 % | 7.0 % | -1.0 points | 37 | 0 |
| Z | 1 | 7.6 % | 6.7 % | -0.9 points | 37 | 0 |
| ZF | 0 | 4.8 % | 5.3 % | +0.5 points | 37 | 0 |
| ZF | 1 | 4.6 % | 5.3 % | +0.7 points | 37 | 0 |

Weight of the families: F 37 families act like 31.7 equal ones, the largest holds 5 % of the weak sites; U 37 families act like 30.3 equal ones, the largest holds 5 % of the weak sites; Z 37 families act like 31.5 equal ones, the largest holds 5 % of the weak sites.

Cutoffs frozen at 50 false positives per frame over all primary views (pooled) or on original views (U), applied unchanged:

| Fit | Cutoff from | Views | FP per frame | Precision | Recall | TP | FP | FN | Ignored |
|---|---|---|---|---|---|---|---|---|---|
| repeated original view, seed 0 | pooled | pooled | 50.0 | 74.2 % | 25.2 % | 1,197,589 | 416,250 | 3,557,493 | 98,727 |
| repeated original view, seed 0 | pooled | U | 55.52 | 84.8 % | 54.7 % | 858,887 | 154,068 | 712,079 | 57,780 |
| repeated original view, seed 0 | pooled | Z | 59.24 | 61.2 % | 16.1 % | 259,426 | 164,399 | 1,351,852 | 32,474 |
| repeated original view, seed 0 | pooled | F | 35.24 | 44.8 % | 5.0 % | 79,276 | 97,783 | 1,493,562 | 8,473 |
| repeated original view, seed 0 | U | pooled | 42.68 | 76.5 % | 24.3 % | 1,153,567 | 355,276 | 3,601,515 | 90,279 |
| repeated original view, seed 0 | U | U | 50.0 | 85.8 % | 53.2 % | 835,519 | 138,750 | 735,447 | 53,885 |
| repeated original view, seed 0 | U | Z | 50.59 | 63.6 % | 15.2 % | 245,512 | 140,379 | 1,365,766 | 29,304 |
| repeated original view, seed 0 | U | F | 27.44 | 48.8 % | 4.6 % | 72,536 | 76,147 | 1,500,302 | 7,090 |
| mixed native views, seed 0 | pooled | pooled | 50.0 | 74.7 % | 25.9 % | 1,231,634 | 416,250 | 3,523,448 | 98,110 |
| mixed native views, seed 0 | pooled | U | 83.53 | 77.0 % | 49.4 % | 776,480 | 231,784 | 794,486 | 50,765 |
| mixed native views, seed 0 | pooled | Z | 53.47 | 67.2 % | 18.9 % | 304,199 | 148,386 | 1,307,079 | 35,365 |
| mixed native views, seed 0 | pooled | F | 13.0 | 80.7 % | 9.6 % | 150,955 | 36,080 | 1,421,883 | 11,980 |
| mixed native views, seed 0 | U | pooled | 29.15 | 81.5 % | 22.4 % | 1,066,591 | 242,684 | 3,688,491 | 71,016 |
| mixed native views, seed 0 | U | U | 50.0 | 83.2 % | 43.8 % | 688,040 | 138,750 | 882,926 | 37,331 |
| mixed native views, seed 0 | U | Z | 31.03 | 74.4 % | 15.5 % | 250,317 | 86,097 | 1,360,961 | 24,425 |
| mixed native views, seed 0 | U | F | 6.43 | 87.8 % | 8.2 % | 128,234 | 17,837 | 1,444,604 | 9,260 |
| repeated original view, seed 1 | pooled | pooled | 50.0 | 74.0 % | 24.9 % | 1,182,395 | 416,250 | 3,572,687 | 101,251 |
| repeated original view, seed 1 | pooled | U | 61.97 | 83.4 % | 55.1 % | 866,005 | 171,954 | 704,961 | 62,580 |
| repeated original view, seed 1 | pooled | Z | 58.69 | 60.6 % | 15.5 % | 250,029 | 162,871 | 1,361,249 | 31,960 |
| repeated original view, seed 1 | pooled | F | 29.34 | 44.9 % | 4.2 % | 66,361 | 81,425 | 1,506,477 | 6,711 |
| repeated original view, seed 1 | U | pooled | 37.5 | 77.8 % | 23.0 % | 1,094,021 | 312,213 | 3,661,061 | 84,233 |
| repeated original view, seed 1 | U | U | 50.0 | 85.4 % | 51.9 % | 814,797 | 138,750 | 756,169 | 53,217 |
| repeated original view, seed 1 | U | Z | 44.08 | 64.6 % | 13.9 % | 223,387 | 122,317 | 1,387,891 | 26,107 |
| repeated original view, seed 1 | U | F | 18.43 | 52.2 % | 3.6 % | 55,837 | 51,146 | 1,517,001 | 4,909 |
| mixed native views, seed 1 | pooled | pooled | 50.0 | 74.2 % | 25.2 % | 1,196,128 | 416,250 | 3,558,954 | 97,768 |
| mixed native views, seed 1 | pooled | U | 80.67 | 76.7 % | 46.9 % | 736,248 | 223,871 | 834,718 | 47,828 |
| mixed native views, seed 1 | pooled | Z | 56.23 | 66.3 % | 19.1 % | 307,061 | 156,027 | 1,304,217 | 37,536 |
| mixed native views, seed 1 | pooled | F | 13.1 | 80.8 % | 9.7 % | 152,819 | 36,352 | 1,420,019 | 12,404 |
| mixed native views, seed 1 | U | pooled | 30.7 | 80.4 % | 22.0 % | 1,047,548 | 255,586 | 3,707,534 | 72,706 |
| mixed native views, seed 1 | U | U | 50.0 | 82.6 % | 41.8 % | 656,594 | 138,750 | 914,372 | 35,916 |
| mixed native views, seed 1 | U | Z | 35.34 | 72.6 % | 16.1 % | 259,570 | 98,066 | 1,351,708 | 27,157 |
| mixed native views, seed 1 | U | F | 6.76 | 87.5 % | 8.4 % | 131,384 | 18,770 | 1,441,454 | 9,633 |

Weak recall on the other views of the same crystals at the pooled cutoff:

| Fit | Views used | Kind | Views | Weak sites | Pooled | Mean over families |
|---|---|---|---|---|---|---|
| repeated original view, seed 0 | additional | Z | 148 | 1,570,876 | 8.9 % | 11.1 % |
| repeated original view, seed 0 | additional | F | 147 | 1,542,435 | 1.8 % | 1.9 % |
| repeated original view, seed 0 | all views | Z | 185 | 1,973,291 | 8.3 % | 10.4 % |
| repeated original view, seed 0 | all views | F | 184 | 1,935,278 | 1.7 % | 1.9 % |
| repeated original view, seed 0 | all views without repeats | Z | 173 | 1,865,984 | 7.9 % | 10.1 % |
| repeated original view, seed 0 | all views without repeats | F | 184 | 1,935,278 | 1.7 % | 1.9 % |
| mixed native views, seed 0 | additional | Z | 148 | 1,570,876 | 8.9 % | 10.2 % |
| mixed native views, seed 0 | additional | F | 147 | 1,542,435 | 3.8 % | 3.9 % |
| mixed native views, seed 0 | all views | Z | 185 | 1,973,291 | 8.3 % | 9.5 % |
| mixed native views, seed 0 | all views | F | 184 | 1,935,278 | 3.8 % | 3.9 % |
| mixed native views, seed 0 | all views without repeats | Z | 173 | 1,865,984 | 8.1 % | 9.2 % |
| mixed native views, seed 0 | all views without repeats | F | 184 | 1,935,278 | 3.8 % | 3.9 % |
| repeated original view, seed 1 | additional | Z | 148 | 1,570,876 | 8.3 % | 10.5 % |
| repeated original view, seed 1 | additional | F | 147 | 1,542,435 | 1.7 % | 1.8 % |
| repeated original view, seed 1 | all views | Z | 185 | 1,973,291 | 7.8 % | 10.0 % |
| repeated original view, seed 1 | all views | F | 184 | 1,935,278 | 1.6 % | 1.8 % |
| repeated original view, seed 1 | all views without repeats | Z | 173 | 1,865,984 | 7.4 % | 9.6 % |
| repeated original view, seed 1 | all views without repeats | F | 184 | 1,935,278 | 1.6 % | 1.8 % |
| mixed native views, seed 1 | additional | Z | 148 | 1,570,876 | 8.4 % | 9.5 % |
| mixed native views, seed 1 | additional | F | 147 | 1,542,435 | 3.9 % | 4.1 % |
| mixed native views, seed 1 | all views | Z | 185 | 1,973,291 | 7.9 % | 8.9 % |
| mixed native views, seed 1 | all views | F | 184 | 1,935,278 | 3.9 % | 4.1 % |
| mixed native views, seed 1 | all views without repeats | Z | 173 | 1,865,984 | 7.7 % | 8.7 % |
| mixed native views, seed 1 | all views without repeats | F | 184 | 1,935,278 | 3.9 % | 4.1 % |

## Decision

| Field | Status | Reason |
|---|---|---|
| Data validity | valid | no problem found |
| Effect | useful gain excluded | the mean effect is below the useful minimum |
| Support | sufficient | 37 families, 2000 of 2000 draws defined, range without one family +1.3 points to +1.5 points; not fragile |
| Safeguards | kept | bright true sites: kept, lower bound +13.3 points; visible sites: kept, lower bound +16.4 points |
| Trade-offs | 3 | weak sites on original views lose 8.7 points of recall; weak sites on 4 mrad original views lose 8.7 points of recall; bright true sites on 4 mrad original views lose 5.0 points of recall |
| Recommendation | keep the reference | a gain of the useful size is excluded |

Declared before the comparison: useful gain 3 points in the mean, both seeds favorable, lower bound above zero; visible and bright true sites may not lose more than 1 point (lower bound).

Without nearly repeated views: no view of the primary panel is flagged; the result is unchanged.

## Diagnostics

Integer counts belong to the longest real list with at most 50 false positives per frame, not to the interpolated values above.

**At equal recall of all sites, how many bright detections are false?** repeated original view 4.08, mixed native views 3.09: 31 % fewer per frame (difference -0.99 per frame). At equal recall, mixed views give fewer bright false detections. Based on 1,611,278 Z + 1,572,838 F sites, 5,550 frames, 37 families. Bright means measured intensity above the 90th percentile of the training views at that angle. A false detection is one without an accepted A8 site. It may still be a real reflection. Tables: [effects](tables/effects.csv.gz), [bright_counts](tables/bright_counts.csv.gz), [penalty](tables/penalty.csv.gz).

**Are both disks of a close pair found, 2.5 to 4 px apart?** repeated original view 0.0 %, mixed native views 0.1 %: +0.1 points. Mixed views find more complete close pairs on zone and free views. Based on 177,792 Z + 103,218 F pairs, 5,550 frames, 36 families. Tables: [effects](tables/effects.csv.gz), [operating_points](tables/operating_points.csv.gz), [support](tables/support.csv.gz).

**At which step are weak disks lost?** no candidate within 2 px: repeated original view 61.8 % and 60.5 %; mixed native views 57.5 % and 54.7 %. Found: repeated original view 3.7 % and 3.5 %; mixed native views 5.0 % and 5.0 %. Most weak disks are lost for this reason: no candidate within 2 px, with both methods. Based on 402,415 Z + 392,843 F sites, 5,550 frames, 37 families. Counts are those of the longest real list with at most 50 false positives per frame. Tables: [outcomes](tables/outcomes.csv.gz), [site_transitions](tables/site_transitions.csv.gz), [coverage](tables/coverage.csv.gz).

**Do candidates near weak disks show more than chance?** Weak disks with a candidate within 2 px: repeated original view 37.6 % and 38.9 %; mixed native views 41.3 % and 44.3 %. The same with random points: repeated original view 28.7 % and 29.7 %; mixed native views 31.4 % and 32.4 %. More than half of this coverage could be chance, so it overstates what a better ranking could recover. Based on fixed panel of 192 zone and free frames. Panel only. Random points keep the number of candidates in every frame. Tables: [chance](tables/chance.csv.gz), [coverage](tables/coverage.csv.gz), [ideal_coverage](tables/ideal_coverage.csv.gz).

**Are weak disks detected more often than background of the same frame?** A listed detection within 2 px of a weak disk: repeated original view 3.8 % and 3.7 %; mixed native views 5.2 % and 5.2 %; of a matched background place: repeated original view 0.7 % and 0.7 %; mixed native views 0.7 % and 0.8 %. Yes, with both methods and seeds. Recall of weak disks above the visibility limit: repeated original view 69.9 % and 64.0 %; mixed native views 84.0 % and 83.9 %; below it: repeated original view 3.6 % and 3.5 %; mixed native views 5.0 % and 4.9 %. Based on 710,844 weak sites with a background place. This is proximity, not recall: one detection can serve several places. Low contrast in the measured disk does not prove that a site has no signal. Tables: [proximity](tables/proximity.csv.gz), [background_balance](tables/background_balance.csv.gz), [visibility](tables/visibility.csv.gz), [contrast](tables/contrast.csv.gz).

**Does the detector complete a lattice where A8 sees no site?** Empty nodes with a detection: repeated original view 7.9 % and 7.4 %; mixed native views 7.2 % and 5.9 %; places in the gaps: repeated original view 0.7 % and 0.7 %; mixed native views 1.1 % and 0.8 %. Recall on minus off the lattice at equal brightness, crowding and angle: repeated original view +12.6 points and +12.5 points; mixed native views +11.9 points and +9.1 points. Detections occur more often at empty lattice nodes than in the gaps. The detector completes the pattern there, or A8 leaves real reflections out. Based on 52 of 192 panel frames have a fitted lattice. A diagnostic only: no lattice enters the model, the targets or the scoring. A frame without a fitted lattice is not an example of a missing lattice. Tables: [lattice_fits](tables/lattice_fits.csv.gz), [lattice_recall](tables/lattice_recall.csv.gz), [lattice_nodes](tables/lattice_nodes.csv.gz).

**Does the predicted offset improve the centers?** Median center error of the same detections, integer peak: repeated original view 0.60 px and 0.59 px; mixed native views 0.50 px and 0.49 px; corrected: repeated original view 0.47 px and 0.46 px; mixed native views 0.40 px and 0.41 px. Change of the recall within 1 px: repeated original view +0.4 points and +0.4 points; mixed native views -0.01 points and +0.02 points. The offset reduces the center error in every fit. Based on up to 506,693 matched detections per fit. Accuracy is measured against A8 centers, not against an independent standard. Tables: [flow_errors](tables/flow_errors.csv.gz), [flow_changes](tables/flow_changes.csv.gz), [center_errors](tables/center_errors.csv.gz), [synthetic_single](tables/synthetic_single.csv.gz).

**Can a fixed number of queries hold all disks of a frame?** 300 queries: at most 54.0 % of the sites, 76.1 % of the frames overflow; 2400 queries: 100.0 % and 0.0 %. 1,300 queries per frame are the smallest tabulated number that can cover 99 % of the sites. Based on 48,150 detector-training frames. A ceiling says what is possible, not what a set decoder would reach. Tables: [capacity](tables/capacity.csv.gz), [capacity_counts](tables/capacity_counts.csv.gz), [matching_cost](tables/matching_cost.csv.gz), [memory](tables/memory.csv.gz), [training_counts](tables/training_counts.csv.gz).

## Conditional checks and later comparisons

| Schedule check | Trigger | Decision | Reason |
|---|---|---|---|
| Mixed-wide | not eligible | skip | Mixed is not adopted (primary result: keep the reference) |
| Eight-pass | not eligible | skip | weak recall and held-out loss do not both improve from pass 3 to 4 in Original-s0, Mixed-s0, Original-s1 |

| Later comparison | Status | Loss today | Recoverable at most | Plausible benefit | Loss above the visibility cutoff (%) | Bright true sites found today (%) | Reason |
|---|---|---|---|---|---|---|---|
| candidate formation | supported | close pairs merged by the ideal target: 0.0 and 0.0 %; close pairs without two peaks: 92.3 and 91.2 %; weak sites without a surviving candidate: 63.0 and 61.7 % | 63.0 and 61.7 | 5.7 and 5.1 | 0.1 and 0.1 | 38.4 and 37.1 | weak sites: plausible benefit of 5.7 and 5.1 points in the two seeds, minimum 3; close pairs: plausible benefit of only 0.3 and 0.1 points, below the minimum of 5 |
| candidate ranking | supported | weak sites with a candidate below the cutoff: 33.3 and 34.8 %; weak sites with a distinct candidate that are not found: 33.2 and 34.7 % | 7.7 and 8.0 | 7.7 and 8.0 | 0.4 and 0.5 | 38.4 and 37.1 | plausible benefit of 7.7 and 8.0 points in the two seeds, minimum 3, with a perfect ranking |
| bright errors | supported | bright errors per frame at the common recall: 3.77 and 4.38 | 74.2 and 74.7 | 74.2 and 74.7 | - | 38.4 and 37.1 | plausible benefit of 74.2 and 74.7 % of these errors in the two seeds, minimum 15 |
| set detector | unresolved | weak sites without a distinct candidate: 63.1 and 61.8 % | 63.1 and 61.8 | 5.7 and 5.1 | 0.1 and 0.1 | 38.4 and 37.1 | plausible benefit of 5.7 and 5.1 points in the two seeds, minimum 3; candidate formation has to be tested first |
| subpixel refinement | unsupported | median center error of fixed anchor-site pairs (px): 0.47 and 0.46 | 2.5 and 2.3 | 2.5 and 2.3 | - | 38.4 and 37.1 | recall within 1 px: plausible benefit of only 2.5 and 2.3 points, below the minimum of 3 |

Pairs of numbers belong to seeds 0 and 1. Benefits are points of recall, for bright errors the percentage of these errors. The plausible benefit decides the status. Among supported comparisons, the one with the largest recoverable loss in units of its minimum is recommended.

Recommended: candidate formation: one 32 x 32 global self-attention block against parameter-matched convolutional block at 32 x 32. An association in these diagnostics does not establish that a model would benefit.

## Costs

- 0.66 of at most 6 GPU-hours are charged. All timed GPU units took 76.9 min.
- CPU time of the CPU jobs: post 4.17 h, prepare 4.69 h.
- Speed: 142 training frames and 352 inferred frames per second. The inference includes the decoder.
- Median delay for one frame on NVIDIA A100-SXM4-40GB: 1.0 mrad: network 4.7 ms, plane to list 11.2 ms; 2.0 mrad: network 4.7 ms, plane to list 12.2 ms; 4.0 mrad: network 4.7 ms, plane to list 13.0 ms.
- Peak memory: GPU 7.1 GB allocated, 8.2 GB reserved; host of the GPU job 30.8 GB with file cache; largest CPU process 17.5 GB.
- Scratch: 42.7 GB in 2,738 files.

## Choices of this implementation

- The 200 timed updates are divided evenly between the two training sets; the slower price is used.
- Views that nearly repeat another view of their parent are kept. The primary comparison is repeated without them.
- The bootstrap interval without a family uses the draws that happen to lack this family.
- Row-level results are one compressed table per fit and part, with row groups, instead of many shard files.
- Conditional schedule checks infer the primary validation panel only.
- Head-family arrays are not opened. Their labels and proposals have to be prepared before a ranking comparison.
- The layer layout is read from the configuration file of the official model. Its weights are never loaded.
- Background places are drawn in a seeded random order among the pixels that qualify.
- A place in a lattice gap lies more than 2 px from every node and at most 4 px from its own.
- Query ceilings have no additional decoder limit, because no top-K cut is proposed.
- The benefit of new candidates assumes that they are found as often as present ones. Lost weak sites count even below the visibility cutoff. Their share is shown as a risk.
- Plotted curves keep about 400 real cutoffs per list. All tables use every cutoff.

## Limits

- Developmental result on validation families that earlier rounds have seen. The interval describes the choice of material families, given these two trained seeds.
- All patterns are simulated. Nothing here measures performance on experimental data.
- The archive says whether a view is a zone or a free view. The crystal axes that were written are not known.
- Orientations of the free views are not claimed to be uniformly random.
- A crystal is left out if its stored cell has a changed metric. That does not prove the other cells right.
- 817 of the 1,000 archived supercells lack atoms and six structure files hold one corrupted coordinate. These defects were known before and are limits here, not reasons for exclusion.
- A false positive is a detection without an accepted A8 site. A8 alone cannot identify forbidden reflections or dynamical scattering.
- The input window constants 7.55e-5 and 2.02 come from an earlier round. Clipped pixels are listed per angle.
- The score is a ranking score, not a calibrated probability.

## Figures

![Views left after every eligibility check](figures/eligibility.png)

**Views left after every eligibility check.** Checks are applied in the order shown; a view counts at the first check that it fails. Source: [eligibility](tables/eligibility.csv.gz).

![Original specimens per crystal system before and after the exclusions](figures/crystal_systems.png)

**Original specimens per crystal system before and after the exclusions.** Systems with few surviving specimens support no conclusion. Source: [crystal_systems](tables/crystal_systems.csv.gz).

![Families, views and frames in every part](figures/coverage_by_role.png)

**Families, views and frames in every part.** Training uses a fixed subset of children; every view has three angles and 25 depths. Source: [coverage_by_role](tables/coverage_by_role.csv.gz).

![Recall at 50 FP per frame by kind of view](figures/results_by_view.png)

**Recall at 50 FP per frame by kind of view.** Values at 50 FP per frame are interpolated between two real lists. Source: [operating_points](tables/operating_points.csv.gz).

![Mixed minus Original with 95 % family intervals](figures/differences.png)

**Mixed minus Original with 95 % family intervals.** Values at 50 FP per frame are interpolated between two real lists. The useful gain applies to the first row, the safeguard to visible and bright true sites. Bright false positives are compared at the recall that both Original seeds reach. Source: [effects](tables/effects.csv.gz).

![Learning curves on the fixed progress panel](figures/training_curves.png)

**Learning curves on the fixed progress panel.** The panel is a subset of primary validation and was not used to choose a model. Source: [learning_curves](tables/learning_curves.csv.gz).

![Recall against counted false positives per frame](figures/recall_curves.png)

**Recall against counted false positives per frame.** Lines join real lists. Large markers are the real lists at the cutoff frozen over U, Z and F together. Source: [curves](tables/curves.csv.gz), [frozen_cutoffs](tables/frozen_cutoffs.csv.gz).

![Change of weak recall per validation family](figures/family_differences.png)

**Change of weak recall per validation family.** Values at 50 FP per frame are interpolated between two real lists. Source: [family_changes](tables/family_changes.csv.gz).

![First reason why weak sites are missed](figures/site_outcomes.png)

**First reason why weak sites are missed.** Counts are those of the longest real list with at most 50 FP per frame in each kind of view. Source: [outcomes](tables/outcomes.csv.gz).

![Close pairs that stay separate after every step](figures/close_pairs.png)

**Close pairs that stay separate after every step.** Counts are those of the longest real list with at most 50 FP per frame in each kind of view. Source: [pair_summary](tables/pair_summary.csv.gz).

![Outcome of the same close pair with both methods](figures/pair_transitions.png)

**Outcome of the same close pair with both methods.** Counts are those of the longest real list with at most 50 FP per frame in each kind of view. Both seeds are added. Source: [pair_transitions](tables/pair_transitions.csv.gz).

![Bright false positives against recall](figures/bright_errors.png)

**Bright false positives against recall.** Bright means at least the 90th percentile of measured training intensity at the same angle. Source: [curves](tables/curves.csv.gz).

![Distance to the matched center before and after the flow correction](figures/center_errors.png)

**Distance to the matched center before and after the flow correction.** Counts are those of the longest real list with at most 50 FP per frame in each kind of view. Source: [center_errors](tables/center_errors.csv.gz).

![Weak sites near a candidate, compared with random points](figures/chance_coverage.png)

**Weak sites near a candidate, compared with random points.** Fixed diagnostic panel only. Black ticks are the mean of repeated random placements with equal counts. Source: [chance](tables/chance.csv.gz).

![Weak recall against measured contrast](figures/contrast_bands.png)

**Weak recall against measured contrast.** Counts are those of the longest real list with at most 50 FP per frame in each kind of view. Zone and free views are pooled. Source: [contrast](tables/contrast.csv.gz).

![Detections near weak sites and near matched background](figures/background_controls.png)

**Detections near weak sites and near matched background.** Proximity counts, not recall: one detection can serve several places. Source: [proximity](tables/proximity.csv.gz).

![What a fixed number of queries could reach at best](figures/query_ceilings.png)

**What a fixed number of queries could reach at best.** Detector-training frames, actual counts per frame. Source: [capacity](tables/capacity.csv.gz).

![Example: ordinary U, 1 mrad](examples/ordinary_U_1_mrad.png)

**Example: ordinary U, 1 mrad.** Chosen by hash: smallest hash of the frame ID; crop at the site of median strength. 925 items in 925 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: ordinary U, 4 mrad](examples/ordinary_U_4_mrad.png)

**Example: ordinary U, 4 mrad.** Chosen by hash: smallest hash of the frame ID; crop at the site of median strength. 925 items in 925 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: ordinary Z, 1 mrad](examples/ordinary_Z_1_mrad.png)

**Example: ordinary Z, 1 mrad.** Chosen by hash: smallest hash of the frame ID; crop at the site of median strength. 925 items in 925 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: ordinary Z, 4 mrad](examples/ordinary_Z_4_mrad.png)

**Example: ordinary Z, 4 mrad.** Chosen by hash: smallest hash of the frame ID; crop at the site of median strength. 925 items in 925 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: ordinary F, 1 mrad](examples/ordinary_F_1_mrad.png)

**Example: ordinary F, 1 mrad.** Chosen by hash: smallest hash of the frame ID; crop at the site of median strength. 925 items in 925 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: ordinary F, 4 mrad](examples/ordinary_F_4_mrad.png)

**Example: ordinary F, 4 mrad.** Chosen by hash: smallest hash of the frame ID; crop at the site of median strength. 925 items in 925 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: dense 4 mrad frame](examples/dense_4_mrad_frame.png)

**Example: dense 4 mrad frame.** Chosen by content: most accepted sites at 4 mrad; crop at the site with the closest neighbor. 1581362 items in 2775 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: close pairs](examples/close_pairs.png)

**Example: close pairs.** Chosen by content: zone or free frame with the most pairs 2.5 to 4 px apart; crop at the closest one. 281010 items in 3213 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: weak rescue](examples/weak_rescue.png)

**Example: weak rescue.** Chosen by outcome: zone or free frame with the most weak sites found by Mixed and missed by Original in both seeds; crop at the strongest of them. 12585 items in 3403 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: weak regression](examples/weak_regression.png)

**Example: weak regression.** Chosen by outcome: zone or free frame with the most weak sites found by Original and missed by Mixed in both seeds; crop at the strongest of them. 3760 items in 1166 frames qualify. Source: [examples](tables/examples.csv.gz).

![Example: bright false positives](examples/bright_false_positives.png)

**Example: bright false positives.** Chosen by outcome: zone or free frame with the most bright false positives of both methods, seed 0; crop at the brightest. 64824 items in 4266 frames qualify. Source: [examples](tables/examples.csv.gz).

![Bright false positives beside matched true detections](examples/bright_pairs.png)

**Bright false positives beside matched true detections.** Chosen by hash among the matched pairs; same angle, thickness band and intensity class. Source: [bright_pairs](tables/bright_pairs.csv.gz).

![The three stored potential planes of the same view and depth](examples/plane_alignment.png)

**The three stored potential planes of the same view and depth.** Detector-training views chosen by hash. Contours at 15 and 50 % of the maximum in the crop. Source: [plane_alignment](tables/plane_alignment.csv.gz).

![Predicted heatmaps during training](examples/training_snapshots.png)

**Predicted heatmaps during training.** One fixed 2 mrad validation frame per kind of view. Source: [training_snapshots](tables/training_snapshots.csv.gz).
