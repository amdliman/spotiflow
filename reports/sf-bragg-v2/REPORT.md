# Spotiflow Bragg detection — sf-bragg-v2

**Status: complete.** Test results are **exploratory**: the test families were evaluated in an earlier project (17_DINOexplora).

| Question | Evidence (test; seed-mean paired effect [95% family-bootstrap interval]) | Answer |
|---|---|---|
| 1. Do general / synth_complex weights beat random initialization at equal budget? | A1-C1 IR-AP -0.0828 [-0.0918, -0.0737] (s0 -0.0805, s1 -0.0852)<br>B1-C1 IR-AP -0.0527 [-0.0595, -0.0461] (s0 -0.0529, s1 -0.0526)<br>A2-C2 IR-AP -0.0842 [-0.0936, -0.0744] (s0 -0.0812, s1 -0.0872)<br>B2-C2 IR-AP -0.0557 [-0.0629, -0.0484] (s0 -0.0564, s1 -0.0550) | No pretrained-vs-random IR-AP difference is resolved; random is better for A1-C1, B1-C1, A2-C2, B2-C2. |
| 2. Does Soft Dice improve detection or only move the precision-recall tradeoff? | A2-A1 IR-AP +0.0045 [+0.0037, +0.0053] (s0 +0.0046, s1 +0.0044); AP +0.0016 [+0.0011, +0.0021]; @F1 precision -0.000, recall +0.003, FP/frame +1.12<br>B2-B1 IR-AP +0.0029 [+0.0021, +0.0037] (s0 +0.0018, s1 +0.0040); AP +0.0005 [-0.0000, +0.0011]; @F1 precision +0.006, recall -0.002, FP/frame -3.33<br>C2-C1 IR-AP +0.0058 [+0.0034, +0.0081] (s0 +0.0053, s1 +0.0064); AP +0.0044 [+0.0025, +0.0064]; @F1 precision +0.007, recall +0.003, FP/frame -3.38 | A2-A1: improves ranked detection; B2-B1: improves ranked detection; C2-C1: improves ranked detection. |
| 3. Which configuration best recovers weak / overlapping reflections, especially at 4 mrad, without excess FPs or worse localization? | A1: weak recall 0.025, overlap recall 0.216, FP/frame 85.02, MAE 0.737 px<br>A2: weak recall 0.027, overlap recall 0.222, FP/frame 92.54, MAE 0.746 px<br>B1: weak recall 0.040, overlap recall 0.252, FP/frame 90.67, MAE 0.713 px<br>B2: weak recall 0.039, overlap recall 0.250, FP/frame 88.69, MAE 0.719 px<br>C1: weak recall 0.087, overlap recall 0.338, FP/frame 103.69, MAE 0.719 px<br>C2: weak recall 0.091, overlap recall 0.339, FP/frame 101.56, MAE 0.732 px | C2 recovers the most weak 4-mrad references (descriptive, no interval); its 4-mrad FP/frame ranks 5/6 and MAE 4/6 (1 = lowest). Overall weak-recall effects with intervals are in the effects table. |

## Budget

- Updates per fit: **4973** (batch 16, ≈ 1.52 passes over 52350 training frames), identical for all 12 fits and fixed before the first fit (budget).
- GPU time used by training: 2.01 h over 1 job(s) (cap 3.0 h); calibration 0.107 s/update on NVIDIA A100-SXM4-40GB, loader wait 0.00 of update time.

| config | val-subset IR-AP at update 0 | at the end | change over the last third (seed mean; seed 0 / seed 1) |
|---|---|---|---|
| A1 | 0.1658 | 0.6172 | +0.0099 (+0.0079 / +0.0119) |
| A2 | 0.1658 | 0.6220 | +0.0101 (+0.0089 / +0.0113) |
| B1 | 0.1285 | 0.6485 | +0.0083 (+0.0067 / +0.0098) |
| B2 | 0.1285 | 0.6505 | +0.0082 (+0.0051 / +0.0113) |
| C1 | 0.0520 | 0.7002 | +0.0106 (+0.0081 / +0.0132) |
| C2 | 0.0520 | 0.7083 | +0.0118 (+0.0073 / +0.0163) |

A clearly positive change over the last third means training was still improving when the budget ran out: the comparison then describes this budget, not converged models. Update 0 of the pretrained configurations is the off-the-shelf model on Bragg frames (zero-shot).

## Run identity

- Split SHA-256: `3ed56ffbf8a9c39068d40dc0566911490405bbe613da09c66751dc03ec2b1437`
- Manifest SHA-256: `3987edcb76f95f3dcb3720fddda9d51c9f18986cc7b3aacaff49994e10512ad9`
- Lock SHA-256: `e1ba8fd5f488cd97eef2c0f333bfca5e675ada9c84e5fe2de7c65a96055678a5`; chosen configuration (validation, before test): **C2**
- Code: commit `236f7e39d0281ba42c6651f6e18f73e7d0684a8e`, uncommitted changes: yes (diff SHA-256 `c853971f7b6d05b3`)
- Test: 161 families, 12900 frames; validation 82 families, 6525 frames
- Bootstrap: 2000 whole-family draws, seed 0, conditional on training seeds 0 and 1

## Six configurations (test, seed mean)

| config | init | Dice | IR-AP | AP | precision@F1 | recall@F1 | FP/frame@F1 | weak recall@F1 | S | MAE px refined | MAE px anchor | strength recall@cap | FP/frame@cap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | general | 0.0 | 0.6255 [0.6016, 0.6500] | 0.3584 | 0.534 | 0.331 | 121.48 | 0.079 | 0.295 | 0.527 | 0.619 | 0.601 | 50.21 |
| A2 | general | 0.5 | 0.6300 [0.6063, 0.6543] | 0.3600 | 0.534 | 0.334 | 122.59 | 0.080 | 0.296 | 0.536 | 0.622 | 0.604 | 50.36 |
| B1 | synth_complex | 0.0 | 0.6556 [0.6302, 0.6806] | 0.4000 | 0.568 | 0.375 | 120.41 | 0.107 | 0.323 | 0.536 | 0.627 | 0.630 | 50.67 |
| B2 | synth_complex | 0.5 | 0.6585 [0.6332, 0.6834] | 0.4006 | 0.573 | 0.374 | 117.08 | 0.106 | 0.323 | 0.540 | 0.625 | 0.630 | 50.59 |
| C1 | random | 0.0 | 0.7083 [0.6794, 0.7373] | 0.4755 | 0.587 | 0.477 | 141.17 | 0.196 | 0.363 | 0.587 | 0.658 | 0.677 | 55.31 |
| C2 | random | 0.5 | 0.7142 [0.6848, 0.7438] | 0.4800 | 0.594 | 0.479 | 137.79 | 0.201 | 0.365 | 0.594 | 0.657 | 0.680 | 55.34 |

## Paired effects (test)

| family | contrast | metric | effect [95% interval] | seed 0 | seed 1 | reading |
|---|---|---|---|---|---|---|
| init | A1-C1 | irap | -0.0828 [-0.0918, -0.0737] | -0.0805 | -0.0852 | worse (interval excludes 0) |
| init | A1-C1 | ap | -0.1171 [-0.1328, -0.1028] | -0.1158 | -0.1185 | worse (interval excludes 0) |
| init | A1-C1 | weak_recall | -0.1170 [-0.1367, -0.0991] | -0.1183 | -0.1157 | worse (interval excludes 0) |
| init | A1-C1 | S | -0.0678 [-0.0759, -0.0602] | -0.0683 | -0.0672 | worse (interval excludes 0) |
| init | A1-C1 | fp_per_frame | -19.6956 [-26.2070, -13.3871] | -18.4859 | -20.9053 | better (interval excludes 0) |
| init | A1-C1 | mae_px | -0.0597 [-0.0705, -0.0488] | -0.0559 | -0.0634 | better (interval excludes 0) |
| init | B1-C1 | irap | -0.0527 [-0.0595, -0.0461] | -0.0529 | -0.0526 | worse (interval excludes 0) |
| init | B1-C1 | ap | -0.0755 [-0.0872, -0.0648] | -0.0781 | -0.0729 | worse (interval excludes 0) |
| init | B1-C1 | weak_recall | -0.0886 [-0.1042, -0.0740] | -0.0938 | -0.0835 | worse (interval excludes 0) |
| init | B1-C1 | S | -0.0399 [-0.0463, -0.0339] | -0.0433 | -0.0365 | worse (interval excludes 0) |
| init | B1-C1 | fp_per_frame | -20.7613 [-25.8540, -15.7991] | -21.5550 | -19.9675 | better (interval excludes 0) |
| init | B1-C1 | mae_px | -0.0512 [-0.0599, -0.0424] | -0.0502 | -0.0522 | better (interval excludes 0) |
| init | A2-C2 | irap | -0.0842 [-0.0936, -0.0744] | -0.0812 | -0.0872 | worse (interval excludes 0) |
| init | A2-C2 | ap | -0.1200 [-0.1367, -0.1046] | -0.1165 | -0.1234 | worse (interval excludes 0) |
| init | A2-C2 | weak_recall | -0.1209 [-0.1420, -0.1018] | -0.1174 | -0.1244 | worse (interval excludes 0) |
| init | A2-C2 | S | -0.0694 [-0.0782, -0.0612] | -0.0673 | -0.0715 | worse (interval excludes 0) |
| init | A2-C2 | fp_per_frame | -15.1949 [-21.3393, -9.1944] | -14.9446 | -15.4453 | better (interval excludes 0) |
| init | A2-C2 | mae_px | -0.0583 [-0.0693, -0.0473] | -0.0580 | -0.0586 | better (interval excludes 0) |
| init | B2-C2 | irap | -0.0557 [-0.0629, -0.0484] | -0.0564 | -0.0550 | worse (interval excludes 0) |
| init | B2-C2 | ap | -0.0794 [-0.0920, -0.0677] | -0.0802 | -0.0786 | worse (interval excludes 0) |
| init | B2-C2 | weak_recall | -0.0949 [-0.1120, -0.0793] | -0.0927 | -0.0970 | worse (interval excludes 0) |
| init | B2-C2 | S | -0.0424 [-0.0492, -0.0357] | -0.0433 | -0.0415 | worse (interval excludes 0) |
| init | B2-C2 | fp_per_frame | -20.7063 [-25.5006, -15.8998] | -18.1957 | -23.2169 | better (interval excludes 0) |
| init | B2-C2 | mae_px | -0.0546 [-0.0638, -0.0456] | -0.0540 | -0.0552 | better (interval excludes 0) |
| dice | A2-A1 | irap | +0.0045 [+0.0037, +0.0053] | +0.0046 | +0.0044 | better (interval excludes 0) |
| dice | A2-A1 | ap | +0.0016 [+0.0011, +0.0021] | +0.0012 | +0.0020 | better (interval excludes 0) |
| dice | A2-A1 | weak_recall | +0.0012 [+0.0007, +0.0016] | -0.0002 | +0.0025 | better (interval excludes 0) |
| dice | A2-A1 | S | +0.0006 [+0.0002, +0.0010] | +0.0010 | +0.0002 | better (interval excludes 0) |
| dice | A2-A1 | fp_per_frame | +1.1190 [+0.4789, +1.7363] | -1.5241 | +3.7620 | worse (interval excludes 0) |
| dice | A2-A1 | mae_px | +0.0088 [+0.0081, +0.0096] | +0.0074 | +0.0103 | worse (interval excludes 0) |
| dice | B2-B1 | irap | +0.0029 [+0.0021, +0.0037] | +0.0018 | +0.0040 | better (interval excludes 0) |
| dice | B2-B1 | ap | +0.0005 [-0.0000, +0.0011] | -0.0003 | +0.0013 | not resolved (interval includes 0) |
| dice | B2-B1 | weak_recall | -0.0012 [-0.0018, -0.0007] | -0.0001 | -0.0024 | worse (interval excludes 0) |
| dice | B2-B1 | S | -0.0003 [-0.0006, +0.0001] | -0.0000 | -0.0005 | not resolved (interval includes 0) |
| dice | B2-B1 | fp_per_frame | -3.3267 [-3.8087, -2.8731] | -1.7060 | -4.9474 | better (interval excludes 0) |
| dice | B2-B1 | mae_px | +0.0041 [+0.0036, +0.0046] | +0.0057 | +0.0025 | worse (interval excludes 0) |
| dice | C2-C1 | irap | +0.0058 [+0.0034, +0.0081] | +0.0053 | +0.0064 | better (interval excludes 0) |
| dice | C2-C1 | ap | +0.0044 [+0.0025, +0.0064] | +0.0019 | +0.0070 | better (interval excludes 0) |
| dice | C2-C1 | weak_recall | +0.0050 [+0.0030, +0.0073] | -0.0011 | +0.0112 | better (interval excludes 0) |
| dice | C2-C1 | S | +0.0022 [+0.0009, +0.0036] | -0.0000 | +0.0045 | better (interval excludes 0) |
| dice | C2-C1 | fp_per_frame | -3.3817 [-4.6145, -2.2909] | -5.0654 | -1.6981 | better (interval excludes 0) |
| dice | C2-C1 | mae_px | +0.0075 [+0.0059, +0.0091] | +0.0095 | +0.0055 | worse (interval excludes 0) |
| general_vs_synth | A1-B1 | irap | -0.0301 [-0.0334, -0.0265] | -0.0276 | -0.0326 | worse (interval excludes 0) |
| general_vs_synth | A1-B1 | ap | -0.0416 [-0.0464, -0.0368] | -0.0377 | -0.0455 | worse (interval excludes 0) |
| general_vs_synth | A1-B1 | weak_recall | -0.0284 [-0.0336, -0.0234] | -0.0246 | -0.0323 | worse (interval excludes 0) |
| general_vs_synth | A1-B1 | S | -0.0279 [-0.0304, -0.0253] | -0.0250 | -0.0308 | worse (interval excludes 0) |
| general_vs_synth | A1-B1 | fp_per_frame | +1.0657 [-1.9835, +4.2279] | +3.0691 | -0.9378 | not resolved (interval includes 0) |
| general_vs_synth | A1-B1 | mae_px | -0.0084 [-0.0127, -0.0037] | -0.0057 | -0.0112 | better (interval excludes 0) |
| general_vs_synth | A2-B2 | irap | -0.0285 [-0.0316, -0.0251] | -0.0248 | -0.0322 | worse (interval excludes 0) |
| general_vs_synth | A2-B2 | ap | -0.0406 [-0.0453, -0.0359] | -0.0363 | -0.0449 | worse (interval excludes 0) |
| general_vs_synth | A2-B2 | weak_recall | -0.0260 [-0.0310, -0.0212] | -0.0246 | -0.0274 | worse (interval excludes 0) |
| general_vs_synth | A2-B2 | S | -0.0271 [-0.0295, -0.0245] | -0.0241 | -0.0301 | worse (interval excludes 0) |
| general_vs_synth | A2-B2 | fp_per_frame | +5.5114 [+2.8078, +8.3609] | +3.2511 | +7.7716 | worse (interval excludes 0) |
| general_vs_synth | A2-B2 | mae_px | -0.0037 [-0.0077, +0.0006] | -0.0040 | -0.0034 | not resolved (interval includes 0) |

Full table: `evaluation/effects.csv`.

## By angle (test, seed mean)

| config | IR-AP 1 mrad | IR-AP 2 mrad | IR-AP 4 mrad | AP 1 | AP 2 | AP 4 |
|---|---|---|---|---|---|---|
| A1 | 0.7058 | 0.6532 | 0.5404 | 0.4485 | 0.3668 | 0.2609 |
| A2 | 0.7089 | 0.6560 | 0.5425 | 0.4493 | 0.3686 | 0.2616 |
| B1 | 0.7299 | 0.6819 | 0.5693 | 0.4958 | 0.4078 | 0.2944 |
| B2 | 0.7347 | 0.6840 | 0.5692 | 0.4971 | 0.4084 | 0.2934 |
| C1 | 0.7691 | 0.7355 | 0.6290 | 0.5574 | 0.4968 | 0.3688 |
| C2 | 0.7767 | 0.7419 | 0.6333 | 0.5641 | 0.5028 | 0.3701 |

## Matching-radius sensitivity, anchor vs refined, weak-miss reasons (test, seed mean)

| config | IR-AP r=1 | IR-AP r=2 | IR-AP r=4 | IR-AP anchor r=2 | weak misses: no candidate / below threshold / competition |
|---|---|---|---|---|---|
| A1 | 0.5370 | 0.6255 | 0.7473 | 0.6257 | 721038 / 527748 / 35 |
| A2 | 0.5394 | 0.6300 | 0.7518 | 0.6303 | 746308 / 500902 / 34 |
| B1 | 0.5649 | 0.6556 | 0.7686 | 0.6560 | 702654 / 507606 / 40 |
| B2 | 0.5657 | 0.6585 | 0.7724 | 0.6591 | 721223 / 490722 / 40 |
| C1 | 0.6104 | 0.7083 | 0.8061 | 0.7091 | 698754 / 391246 / 138 |
| C2 | 0.6133 | 0.7142 | 0.8125 | 0.7152 | 714510 / 368673 / 136 |

## Figures

![learning curves](figures/learning_curves.png)

![PR](figures/pr_curves.png)

![configurations](figures/config_comparison.png)

![effects](figures/effects_forest.png)

![strata](figures/strata.png)

![localization](figures/localization_ecdf.png)

![overlays C2-s0](figures/overlays_C2-s0.png)

![overlays C1-s0](figures/overlays_C1-s0.png)

## Limits for experimental CBED

- **Simulated, noise-free input.** `dataMeas` comes from pyprismatic multislice (300 kV, defocus 0, one frozen-phonon
  configuration, 2 Å slices), unrotated orientations, no shot noise, detector MTF, inelastic background, descan,
  distortion or beam tilt. Experimental CBED will differ in all of these; nothing here measures that transfer.
- **Reference is a proxy.** Accepted centers come from the A7 detector on the companion `dataPots` plane, not from
  measured intensities; A7's z >= 7 cut defines which reflections count and what "weak" means (lowest within-frame
  strength quartile). Misses of reflections A7 rejects are invisible here.
- **Fixed intensity window.** The log window (offset 7.55e-5, ceiling 2.02) is in simulation units; real counts need
  a re-derived window, which changes the input distribution the fine-tuned models saw.
- **Three angles, one detector grid.** alpha in {1, 2, 4} mrad, thickness 20-500 Å, 256 x 256 at 0.02 Å⁻¹ per pixel.
- **Test split previously inspected.** The test families were the 17_DINOexplora test split, already evaluated in that
  project; all results here are exploratory with respect to that prior inspection.
- **Fixed small budget.** All 12 fits share 3 GPU-hours, so each sees roughly one to two passes over the training
  frames. The comparisons hold at this budget; ranking at convergence may differ, most likely in favour of random
  initialization catching up. The Budget section shows whether the learning curves were still rising.
- **Uncertainty.** Intervals resample whole families (2,000 draws) and are conditional on the two training seeds;
  seed-to-seed variation is shown, not modelled.
- **Overlap proxy is geometric** (another reference within twice the disk radius), not a measured overlap.
- **Soft Dice on soft targets** has a positive floor even at p = y (sigma-1 Gaussian targets), so it pushes
  probabilities toward 1 inside target support; Dice effects mix detection and calibration changes.
