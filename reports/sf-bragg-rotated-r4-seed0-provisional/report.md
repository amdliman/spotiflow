# Rotated Bragg detector study: Run 1, PROVISIONAL, exploratory: validation families

> **Provisional.** The run stopped at its last check, so this is not the official report. `README.md` says what is missing.

37 material families, one zone (Z) and one free (F) view each, 25 depths, 1, 2 and 4 mrad. Main number: recall of all A8 sites at 50 counted false positives per frame, matched within 2 px. Z and F count equally. Learned systems are read at their refined positions, FCU-Net at its own.

> **One training run per system.** Every system was trained once, with seed 0. All intervals describe the choice of material families for these fitted weights. How much the results vary between independent training runs is unknown.

## Decision and scorecard

**Keep Spotiflow.** No center detector passed the rule for a useful gain over it. This choice is exploratory: it was made on validation families, and it holds for these fitted weights.

| System | Recall @50 | Weak recall | Visible recall | Cutoff: precision | recall | F1 | Count AP | Strength recall | IR-AP | Bright FP/frame | ms/frame, batch 1 | ms/frame, batch 32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spotiflow (continued) | 23.4 | 9.6 | 84.3 | 72.1 | 23.4 | 35.2 | 0.362 | 48.5 | 0.572 | 8.91 | 9.6 | 8.0 |
| Ordinary DETR | 19.1 | 4.4 | 70.4 | 68.2 | 19.1 | 29.8 | 0.309 | 41.7 | 0.491 | 10.72 | 18.6 | 5.6 |
| DiffuDETR-inspired | 20.9 | 8.9 | 72.7 | 69.9 | 20.9 | 32.1 | 0.272 | 43.5 | 0.457 | 7.78 | 20.3 | 5.9 |
| DiffuDINO-inspired | 20.8 | 9.1 | 73.6 | 69.7 | 20.8 | 31.9 | 0.275 | 44.3 | 0.479 | 9.21 | 21.2 | 6.0 |
| FCU-Net (released) | 19.4 | 2.5 | 69.9 | 68.9 | 19.4 | 30.2 | 0.328 | 46.8 | 0.543 | 13.10 | 981.4 | 943.9 |

Recalls, precision and F1 in percent. The three columns from *Cutoff* on belong to the real cutoffs, count AP and IR-AP to the whole list, everything else to 50 false positives per frame.

## Before and after the flow

The same candidates with the same scores at their raw and at their refined position. Recall of all sites at 50 false positives per frame, in percent:

| System | Matched within | Raw | Refined | Change, points [95%] |
| --- | --- | --- | --- | --- |
| Spotiflow (continued) | 2 px | 23.3 | 23.4 | +0.1 [0.0, +0.2] |
| Spotiflow (continued) | 1 px | 18.2 | 19.1 | +0.9 [+0.7, +1.1] |
| Spotiflow (continued) | 0.5 px | 11.0 | 14.4 | +3.3 [+2.9, +3.9] |
| Ordinary DETR | 2 px | 19.2 | 19.1 | -0.1 [-0.1, -0.1] |
| Ordinary DETR | 1 px | 13.8 | 13.7 | -0.1 [-0.1, 0.0] |
| Ordinary DETR | 0.5 px | 9.9 | 10.0 | 0.0 [0.0, +0.1] |
| DiffuDETR-inspired | 2 px | 21.0 | 20.9 | -0.1 [-0.1, 0.0] |
| DiffuDETR-inspired | 1 px | 16.3 | 16.2 | -0.1 [-0.1, 0.0] |
| DiffuDETR-inspired | 0.5 px | 11.8 | 12.1 | +0.2 [+0.2, +0.3] |
| DiffuDINO-inspired | 2 px | 20.9 | 20.8 | -0.1 [-0.1, -0.1] |
| DiffuDINO-inspired | 1 px | 16.6 | 16.5 | -0.2 [-0.2, -0.1] |
| DiffuDINO-inspired | 0.5 px | 12.3 | 12.2 | -0.1 [-0.1, -0.1] |

At the real cutoffs, both views together. Centers are compared only where the same candidate finds the same site before and after:

| System | Radius | Sites | Gained | Lost | Kept | Moved to another site | Kept raw position | Close pairs resolved | Raw error, px | Refined error, px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spotiflow (continued) | 2 px | 3,184,116 | 12,258 | 11,036 | 735,770 | 1,997 | 75,138 of 1,116,138 | 2,668 → 2,536 of 281,010 | 0.551 | 0.438 |
| Spotiflow (continued) | 1 px | 3,184,116 | 43,823 | 23,010 | 606,695 | 55 | 75,138 of 1,116,138 | 1,240 → 1,363 of 281,010 | 0.408 | 0.288 |
| Spotiflow (continued) | 0.5 px | 3,184,116 | 130,872 | 44,305 | 376,690 | 0 | 75,138 of 1,116,138 | 384 → 458 of 281,010 | 0.267 | 0.179 |
| Ordinary DETR | 2 px | 3,184,116 | 4,645 | 6,018 | 604,497 | 1,368 | 313,989 of 953,553 | 4,107 → 4,021 of 281,010 | 0.537 | 0.534 |
| Ordinary DETR | 1 px | 3,184,116 | 10,734 | 12,403 | 479,240 | 67 | 313,989 of 953,553 | 1,455 → 1,561 of 281,010 | 0.318 | 0.310 |
| Ordinary DETR | 0.5 px | 3,184,116 | 21,617 | 20,589 | 355,250 | 0 | 313,989 of 953,553 | 346 → 437 of 281,010 | 0.199 | 0.189 |
| DiffuDETR-inspired | 2 px | 3,184,116 | 7,438 | 8,723 | 660,857 | 1,515 | 205,376 of 1,026,170 | 922 → 892 of 281,010 | 0.518 | 0.506 |
| DiffuDETR-inspired | 1 px | 3,184,116 | 18,310 | 20,410 | 535,529 | 64 | 205,376 of 1,026,170 | 399 → 355 of 281,010 | 0.336 | 0.318 |
| DiffuDETR-inspired | 0.5 px | 3,184,116 | 39,783 | 33,700 | 378,219 | 0 | 205,376 of 1,026,170 | 118 → 91 of 281,010 | 0.210 | 0.191 |
| DiffuDINO-inspired | 2 px | 3,184,116 | 6,848 | 8,563 | 657,466 | 1,610 | 165,596 of 1,019,960 | 928 → 904 of 281,010 | 0.486 | 0.492 |
| DiffuDINO-inspired | 1 px | 3,184,116 | 14,447 | 19,965 | 544,432 | 46 | 165,596 of 1,019,960 | 481 → 440 of 281,010 | 0.322 | 0.320 |
| DiffuDINO-inspired | 0.5 px | 3,184,116 | 26,539 | 32,735 | 395,785 | 2 | 165,596 of 1,019,960 | 159 → 119 of 281,010 | 0.204 | 0.197 |

`tables/flow` splits this by view and angle and holds the distribution of the changes.

## Direct contrasts

| Comparison | Recall @50, points [95%] | Visible recall | Bright true sites | Bright FP/frame | Verdict |
| --- | --- | --- | --- | --- | --- |
| Ordinary DETR − Spotiflow (continued) | -4.3 [-5.3, -3.3] | -14.0 [-15.9, -11.7] | -6.6 [-9.1, -4.5] | +1.81 | worse |
| DiffuDETR-inspired − Ordinary DETR | +1.8 [+0.9, +2.8] | +2.3 [+0.2, +4.2] | -0.4 [-2.2, +1.7] | -2.95 | smaller gain |
| DiffuDINO-inspired − DiffuDETR-inspired | -0.1 [-0.6, +0.3] | +0.9 [+0.5, +1.3] | +1.2 [+0.6, +1.8] | +1.44 | useful gain excluded |
| DiffuDETR-inspired − Spotiflow (continued) | -2.5 [-3.2, -1.8] | -11.6 [-13.2, -9.9] | -7.0 [-8.2, -5.9] | -1.14 | worse |
| DiffuDINO-inspired − Spotiflow (continued) | -2.6 [-3.4, -1.9] | -10.8 [-12.4, -9.1] | -5.8 [-7.0, -4.8] | +0.30 | worse |
| DiffuDINO-inspired − Ordinary DETR | +1.7 [+0.6, +2.8] | +3.2 [+0.9, +5.2] | +0.8 [-1.4, +3.2] | -1.51 | smaller gain |
| Spotiflow (continued) − FCU-Net (released) | +4.1 [+0.8, +7.3] | +14.4 [+10.9, +18.8] | +3.1 [-3.3, +11.4] | -4.18 | trade-off |
| Ordinary DETR − FCU-Net (released) | -0.3 [-3.2, +3.0] | +0.4 [-3.5, +5.7] | -3.6 [-8.5, +3.0] | -2.37 | uncertain |
| DiffuDETR-inspired − FCU-Net (released) | +1.6 [-1.6, +4.7] | +2.8 [-1.7, +7.9] | -3.9 [-9.6, +3.5] | -5.32 | uncertain |
| DiffuDINO-inspired − FCU-Net (released) | +1.4 [-1.8, +4.5] | +3.6 [-0.9, +8.8] | -2.8 [-8.9, +5.0] | -3.88 | uncertain |

Intervals: paired percentile 95%, from 2,000 resamples of whole families for one training run per system. A useful gain needs at least 2 points and a lower bound above zero. Guardrails: lower bounds of visible and bright true-site recall at least −1 point, no more bright false positives. A missing gain does not show that two systems are equal.

## Views and angles

Recall in percent at 50 false positives per frame within the cell / at the one real cutoff of the view:

| System | Z 1 mrad | Z 2 mrad | Z 4 mrad | F 1 mrad | F 2 mrad | F 4 mrad |
| --- | --- | --- | --- | --- | --- | --- |
| Spotiflow (continued) | 31.5 / 33.9 | 29.6 / 30.2 | 24.4 / 21.6 | 20.4 / 22.3 | 19.0 / 19.5 | 15.2 / 13.1 |
| Ordinary DETR | 25.2 / 24.1 | 23.8 / 23.6 | 19.0 / 19.9 | 17.6 / 16.8 | 16.6 / 17.0 | 12.9 / 13.1 |
| DiffuDETR-inspired | 27.6 / 28.1 | 26.7 / 27.3 | 21.6 / 20.7 | 18.2 / 18.6 | 17.4 / 17.7 | 13.8 / 13.2 |
| DiffuDINO-inspired | 28.0 / 29.3 | 26.8 / 26.7 | 21.6 / 20.5 | 17.9 / 19.0 | 16.8 / 16.8 | 13.4 / 12.5 |
| FCU-Net (released) | 31.7 / 29.2 | 21.6 / 21.3 | 11.6 / 12.5 | 28.7 / 27.4 | 17.8 / 17.5 | 7.7 / 8.3 |

`tables/counts` holds found and eligible sites of every strength quarter, and the real false-positive rate of every list; `tables/points` the recalls of all groups.

## Close pairs, center error, strict matching

| System | Pairs 2.5 to 4 px, both found | Matched sites | Mean error, px | RMS | Median | 90th percentile |
| --- | --- | --- | --- | --- | --- | --- |
| Spotiflow (continued) | 0.8 | 748,028 | 0.46 | 0.64 | 0.29 | 1.16 |
| Ordinary DETR | 1.2 | 609,142 | 0.54 | 0.76 | 0.32 | 1.43 |
| DiffuDETR-inspired | 0.3 | 668,295 | 0.52 | 0.72 | 0.33 | 1.33 |
| DiffuDINO-inspired | 0.3 | 664,314 | 0.50 | 0.69 | 0.32 | 1.27 |
| FCU-Net (released) | 2.2 | 617,612 | 0.30 | 0.46 | 0.17 | 0.70 |

Errors cover the sites a system finds at its cutoff, so a system that finds more difficult sites can show a larger error.

Recall differences with 1 px matching: Ordinary DETR − Spotiflow (continued) -5.3 [-6.2, -4.5]; DiffuDETR-inspired − Spotiflow (continued) -2.9 [-3.3, -2.4]; DiffuDINO-inspired − Spotiflow (continued) -2.6 [-3.1, -2.1]; Spotiflow (continued) − FCU-Net (released) +1.5 [-1.5, +4.3]; Ordinary DETR − FCU-Net (released) -3.9 [-6.8, -0.9]; DiffuDETR-inspired − FCU-Net (released) -1.4 [-4.2, +1.5]; DiffuDINO-inspired − FCU-Net (released) -1.2 [-4.0, +1.7].

Recall differences with 0.5 px matching: Ordinary DETR − Spotiflow (continued) -4.4 [-5.0, -3.8]; DiffuDETR-inspired − Spotiflow (continued) -2.3 [-2.6, -2.0]; DiffuDINO-inspired − Spotiflow (continued) -2.2 [-2.5, -1.8]; Spotiflow (continued) − FCU-Net (released) -1.0 [-3.5, +1.4]; Ordinary DETR − FCU-Net (released) -5.4 [-7.9, -2.9]; DiffuDETR-inspired − FCU-Net (released) -3.3 [-5.8, -0.8]; DiffuDINO-inspired − FCU-Net (released) -3.2 [-5.6, -0.7].

FCU-Net recipes, mean recall at 50: height 2 px 8.6, height 3 px 9.3, relative 2 px 6.3, relative 3 px 7.3, contrast 2 px 19.1, contrast 3 px 19.4. Used: contrast, 3 px, chosen on validation; the earlier rounds used contrast, 3 px.

## Sites gained and lost against Spotiflow

Counts at the real cutoffs, over all scored frames:

| System | Gained | without a Spotiflow candidate within 2 px | with a candidate ranked too low | Lost | Close pairs gained | Close pairs lost |
| --- | --- | --- | --- | --- | --- | --- |
| Ordinary DETR | 135,449 | 38,376 | 97,073 | 274,335 | 3,299 | 1,814 |
| DiffuDETR-inspired | 120,398 | 27,328 | 93,070 | 200,131 | 652 | 2,296 |
| DiffuDINO-inspired | 114,332 | 24,732 | 89,600 | 198,046 | 637 | 2,269 |
| FCU-Net (released) | 303,071 | 149,717 | 153,354 | 433,487 | 6,077 | 2,322 |

`tables/rescues` splits the sites by view, angle and visibility, `tables/pair_rescues` the pairs.

## Learning curves

All-site recall in percent at 50 false positives per frame on 384 fixed validation frames, and the mean train loss of the pass, after further passes 7, 8 and the last one, 18:

| System | Recall, pass 7 | pass 8 | last (18) | Last two changes, points | Train loss, pass 7 | pass 8 | last (18) | Last two changes | Panel recall is |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spotiflow (continued) | 22.5 | 23.8 | 25.0 | +0.1 / -0.1 | 2.639 | 2.605 | 2.474 | +0.000 / -0.009 | steady |
| Ordinary DETR | 19.7 | 19.5 | 20.2 | -0.2 / 0.0 | 2.529 | 2.473 | 2.262 | +0.003 / -0.013 | steady |
| DiffuDETR-inspired | 19.9 | 20.4 | 22.4 | 0.0 / +0.1 | 2.810 | 2.774 | 2.620 | +0.000 / -0.003 | steady |
| DiffuDINO-inspired | 19.4 | 20.3 | 22.2 | -0.1 / +0.2 | 2.821 | 2.787 | 2.641 | +0.001 / -0.004 | steady |

This only describes the training. A longer cosine schedule also has higher learning rates in its early passes, so pass 8 here is not the end of a training of 8 passes. Every system is used with its last scheduled weights: no earlier checkpoint was selected and no training was extended. The train losses of different systems are different quantities, so they are only comparable within a row.

## Training cost

| Fit | Updates | GPU hours | Peak GPU memory, GB |
| --- | --- | --- | --- |
| Shared start of all four, counted once | 4,008 | 0.13 | 6.8 |
| Spotiflow (continued) | 18,036 | 0.59 | 7.4 |
| Ordinary DETR | 18,036 | 1.60 | 11.5 |
| DiffuDETR-inspired | 18,036 | 1.65 | 11.5 |
| DiffuDINO-inspired | 18,036 | 1.70 | 11.6 |

With the shared start every system saw 352,704 training frames in the same order: 160,173 distinct ones and 192,531 repeats.

## Figures

![Recall against false positives](figures/recall_curves.png)
![Before and after the flow](figures/flow.png)
![Direct contrasts](figures/differences.png)
![Views and angles](figures/by_angle.png)
![Learning curves on a small fixed panel](figures/learning_curves.png)
![Measured pattern with all outcomes](figures/example_F_1mrad.png)
![Measured pattern with all outcomes](figures/example_F_2mrad.png)
![Measured pattern with all outcomes](figures/example_F_4mrad.png)
![Measured pattern with all outcomes](figures/example_Z_1mrad.png)
![Measured pattern with all outcomes](figures/example_Z_2mrad.png)
![Measured pattern with all outcomes](figures/example_Z_4mrad.png)

## Answers

1. **Does replacing the heatmap improve detection when all systems keep the same trainable refinement?** Ordinary DETR against Spotiflow (continued): a demonstrated loss, -4.3 [-5.3, -3.3] points of recall; failed guardrails: visible-site recall, bright true-site recall, bright FP per frame; worse in weak-site recall, strength-weighted recall, IR-AP, bright FP per frame at equal recall. DiffuDETR-inspired against Spotiflow (continued): a demonstrated loss, -2.5 [-3.2, -1.8] points of recall; failed guardrails: visible-site recall, bright true-site recall; worse in weak-site recall, strength-weighted recall, IR-AP, bright FP per frame at equal recall. DiffuDINO-inspired against Spotiflow (continued): a demonstrated loss, -2.6 [-3.4, -1.9] points of recall; failed guardrails: visible-site recall, bright true-site recall, bright FP per frame; worse in weak-site recall, strength-weighted recall, IR-AP, bright FP per frame at equal recall.
2. **Does diffusion beat ordinary DETR, and does contrastive training add to it?** DiffuDETR-inspired against Ordinary DETR: a demonstrated gain, but smaller than the useful size, +1.8 [+0.9, +2.8] points of recall; failed guardrails: bright true-site recall; worse in IR-AP. The sign of the mean holds in 6 of 6 cells of view and angle. DiffuDINO-inspired against DiffuDETR-inspired: a useful gain is excluded, -0.1 [-0.6, +0.3] points of recall; failed guardrails: bright FP per frame; worse in bright FP per frame at equal recall. The sign of the mean holds in 4 of 6 cells of view and angle. DiffuDINO-inspired against Ordinary DETR: a demonstrated gain, but smaller than the useful size, +1.7 [+0.6, +2.8] points of recall; failed guardrails: bright true-site recall; worse in IR-AP. If only this last one is a gain, it belongs to the combination.
3. **What does applying the flow change?** Spotiflow (continued): it helps recall within 1 px (+0.90 [+0.68, +1.14]) and helps recall within 0.5 px (+3.34 [+2.88, +3.90]); within 1 px it gains 43,823 and loses 23,010 sites, and moves centers that stay on their site by -0.120 px on average. Ordinary DETR: it hurts recall within 1 px (-0.06 [-0.12, -0.01]) and has no clear effect on recall within 0.5 px (+0.04 [-0.05, +0.12]); within 1 px it gains 10,734 and loses 12,403 sites, and moves centers that stay on their site by -0.008 px on average. DiffuDETR-inspired: it has no clear effect on recall within 1 px (-0.05 [-0.12, 0.00]) and helps recall within 0.5 px (+0.25 [+0.18, +0.31]); within 1 px it gains 18,310 and loses 20,410 sites, and moves centers that stay on their site by -0.018 px on average. DiffuDINO-inspired: it hurts recall within 1 px (-0.17 [-0.24, -0.11]) and hurts recall within 0.5 px (-0.10 [-0.14, -0.06]); within 1 px it gains 14,447 and loses 19,965 sites, and moves centers that stay on their site by -0.001 px on average.
4. **Does the selected system beat the released FCU-Net?** Spotiflow (continued) against FCU-Net (released): a gain that breaks a guardrail, +4.1 [+0.8, +7.3] points of recall; failed guardrails: bright true-site recall. In the other direction: a demonstrated loss for FCU-Net. Weak sites found: 9.6% against 2.5%; bright false positives per frame: 8.91 against 13.10; one frame takes 9.6 against 981.4 ms and 0.74 against 0.94 GB of GPU memory. Training Spotiflow (continued) took 0.72 GPU-hours with the shared start; FCU-Net is used as released, and the cost of its training is not published.

## Provenance

Experiment `sf-bragg-rotated-r4-seed0`, protocol `a05ec5d34e40badd`, code `5c3dda70f4632ad4a2191d6e87ec9400ab4114e4`. Schedule 4+18 passes, 76,152 updates, chosen from measured prices before the first production update: the first schedule in the fixed order that fits together with the full confirmation.

Weights are 32-bit floats. On the GPU convolutions use TF32, which rounds their inputs to about three decimal digits; the attention between queries uses 16-bit floats (bfloat16), and losses, matching and positions 32-bit floats.

The independent recount found no difference in any recounted number, but its check of raw brightness failed, so the recount as a whole has **not passed** yet; see `README.md`.

## Strength of the evidence

- DiffuDETR and DiffuDINO predict boxes; these are point-detector adaptations of their main ideas.
- The three center detectors start from a Spotiflow trained on this data, not from random weights.
- The four systems share their first passes, so they show what switching is worth then.
- After the fork all four systems train the flow with one common loss that weights pixels by the target heatmap; the native Spotiflow loss also weights them by its predicted heatmap, so the matched Spotiflow differs from that of earlier rounds in this term.
- Validation families were seen in earlier rounds; Run 1 is exploratory.
- The confidence is a ranking score, not a calibrated probability.
- FCU-Net maps agree better with the target when the model gets the probe of the frame instead of that of another angle on 12 of 12 frames at 1 mrad (median +0.110), 12 of 12 frames at 2 mrad (median +0.103), 7 of 12 frames at 4 mrad (median +0.015) of the training panel. 1 and 2 mrad decide; every frame gets its own probe. `tables/fcunet_probe` holds every frame with its thickness and crowding.
- 74 of 74 scored views are in the simulation library behind the released FCU-Net. Whether it was trained on them is not published; that could only help it.
- One training run per system, see the top. Views, angles, passes, random starts of the diffusion and family resamples are no further training runs and are not counted as such.
- Simulated patterns only; nothing here was measured on an experiment.
