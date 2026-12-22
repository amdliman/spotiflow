# Spotiflow Round 2 | Recover weak Bragg reflections and control false detections

## Assignment for the VS Code coding agent on NERSC Perlmutter

Implement the complete experiment in [amdliman/spotiflow](https://github.com/amdliman/spotiflow). Build the training, evaluation, audit, visualization, tests, and launcher. Use the existing `spotiflow` environment and repository conventions. Deliver a reproducible implementation and one command for Iman to launch the production chain manually. Do not submit production jobs, overwrite prior results, or change the official labels during implementation.

**Scientific objective.** Find more weak potential-derived Bragg centers while reducing false alarms. Establish whether longer training and the proposed changes help, especially at 4 mrad. Separate failures of detection from disagreements with the reference definition. Treat this as one focused round with two C2 variants.

Read these first, including any newer relevant local changes. The completed study is the baseline for behavior.

- [Original assignment](Spotiflow_Bragg_Detection_Master_Prompt.md), [configuration](../configs/experiment.yaml), [README](../README.md)
- [Completed report](../reports/sf-bragg-v2/REPORT.md), [fit metrics](../reports/sf-bragg-v2/fit_metrics.csv), [study log](../reports/STATUS.md) under Scientific validation
- [Source package](../src/bragg_spotiflow/) including `a7.py`, `targets.py`, `model.py`, `loss.py`, `train.py`, `decode.py`, `matching.py`, `metrics.py`, `evaluate.py`, `benchmark.py`, and `report.py`. Inspect the existing notebook, tests, and Slurm scripts.

The reference revision is `d3d3a16233e286b08e9d4ab7e6a5aed3e4e812aa`. Preserve local work. Reuse verified code and caches where compatible. Use a new config, experiment ID and run directory such as `sf-bragg-round2`. Keep v2 runnable and its artifacts read-only. This prompt supersedes the previous six-configuration matrix and fixed final-checkpoint rule for Round 2 only.

## 1. What the previous run established

C2 means random initialization, all layers trainable, standard masked Spotiflow loss plus 0.5 Soft Dice. It led both pretrained alternatives at 4,973 updates, about 1.52 passes. All configurations were still improving. The earlier report contains an inconsistent opening sentence about pretraining. Use the numerical effects and the study log.

| Historical C2 result | Value |
|---|---:|
| Test IR-AP / AP | 0.7142 / 0.4800 |
| Precision / recall at validation-selected F1 cutoff | 59.4% / 47.9% |
| Strongest 10% / weakest 25% recall | 90.2% / 20.1% |
| Weak recall at 4 mrad | about 9.1% |
| TP / FP / FN per test frame | 201.7 / 137.8 / 219.3 |
| Weak misses with no nearby decoded candidate | about 66% |
| Weak misses with a candidate below threshold | about 34% |
| Weak recall / actual FP per test frame at the old 50-FP validation policy | 11.3% / 55.3 |

These numbers describe two seeds at the old operating points. Compare like with like. A confidence cutoff alone cannot recover references with no nearby candidate. An FP relative to A7 is a disagreement with the reference. Its physical origin needs separate evidence.

## 2. Preserve the data and reference contract

- Read only from `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/unrotated_data/ml-ai-4dstem-main-unrotated`. Use the existing configured scratch root and environment overrides.
- Keep the exact v2 family split and frame pairing. Expect 52,350 train, 6,525 validation and 12,900 exploratory test frames from 665, 82 and 161 families, respectively. The 42 reserved families (3,225 frames) stay closed. Verify split and frame membership against the v2 hashes before training. Reconcile any mismatch explicitly. No random per-frame split.
- Retain native 256 × 256, 300 kV, 0.02 Å⁻¹/px, 1/2/4 mrad, 20–500 Å. Preserve the fixed v2 log window on single-channel `dataMeas`, geometry, coordinate conventions, and no augmentation. Pair each frame to the same stack and thickness index.
- Preserve A7 on native linear `dataPots`, including z ≥ 7, 3 px minimum spacing, beam and border rules, target masks, subpixel coordinates, and the background-subtracted peak height `I_G`. Repeat legacy parity checks. Treat `I_G` as a potential-derived strength proxy. It is distinct from integrated CBED intensity and model confidence.
- No `dataPots`, A7 masks, reference strength, family identity, other angles or labels at inference. They may be used for training targets and offline analysis. Keep the historical scoring policy even when a rejected A7 candidate was ignored in training. Analyze this asymmetry separately.
- Use training data for all fitted preprocessing, mining and target scales. Select models and thresholds on validation only. Lock them with hashes, configuration, matching rules, seed list, checkpoints and frame IDs before evaluating the test split. Do not use test data to select figures illustrating training progress, change labels, mine negatives or tune filters. Results remain exploratory because these families were studied before.

## 3. Train only the random + Dice model family

| Run | Detector training | Purpose |
|---|---|---|
| E1 | Original C2 objective and architecture, longer training | Determine the gain from additional optimization |
| E2 | Same C2 plus joint strength prediction, weak-center weighting and conservative hard-negative mining | Test the combined improvement under the same training exposure |

No new pretrained fits, no Dice-free fits and no restart from a trained v2 checkpoint. Keep the v2 C2 model, optimizer (AdamW, initial LR 1e-4, weight decay 0.01), effective batch 16, σ = 1 px and masked loss behavior as the starting point. Use identical shared initialization, batch order, preprocessing and LR at each common update for each paired seed. Isolate the head RNG and verify this with hashes.

### Compute plan and selection

- Keep the previous 3 GPU-hour ceiling as a conservative configurable default for this round. A larger budget requires an explicit launch option from Iman. The original 3 hours covered the entire old study. Never assume 3 hours per fit. No automatic over-budget resubmission.
- Calibrate both variants on actual training batches, including evaluation, checkpoint and time-to-exit overheads. Freeze and save the feasible plan before substantive training. Forecast epochs, updates, wall time, GPU-hours, CPU evaluation time and storage. Reinitialize after calibration. Count all production GPU use against the cap.
- Target up to 30 epochs, with roughly 35% of usable GPU time for E1 and 65% for E2. Prioritize a common training horizon beyond 4,973 updates over extra seeds or E2-only time. Use paired seeds 0 and 1 if feasible for meaningful longer runs, otherwise one paired seed 0. Record the limitation. If longer paired training is infeasible, show the minimum estimated budget and the feasible reduced comparison without implying convergence.
- Freeze a common cosine schedule toward 1e-6 over the planned maximum per-seed horizon. Do not compress the schedule differently for E1. Use a common comparison window up to the shorter run. If time remains, continue E2 up to the cap. Label any extended E2 result separately. Return unused compute when both runs stop.
- Track a fixed deterministic 768-frame validation panel balanced by angle every epoch, plus update 0 and update 4,973 when reached. Use panel IR-AP for early stopping with default patience 5 epochs, minimum improvement 0.001 and at least 5 epochs when feasible. Save best, latest resumable state, historical-update and common-horizon checkpoints plus fixed visualization snapshots. Retain epoch checkpoints until both arms finish so the exact common update and best checkpoints inside that window can be recovered even if one stops early.
- Use the last shared completed epoch for each paired seed as the primary comparison, with identical update counts. Also report best-validation checkpoints within that window and the extended E2 separately. Use full validation to set operating thresholds for each reported checkpoint. Save progression on validation only. Compare E1 early versus late within its own schedule. Historical v2 comparisons are descriptive because its schedule differed.
- A single E1/E2 contrast estimates the effect of the combined changes. Do not attribute a gain to one component without a controlled ablation.

## 4. Make strength prediction and filtering testable

### 4.1 Predict strength independently of detection confidence

Emit `row, col, confidence, I_G_hat` for every decoded candidate, including false positives. Preserve raw logits, anchors, offsets and IDs. Keep `qx, qy` conversion explicit and tested.

- Attach a lightweight nonnegative scalar prediction map to the finest shared features. Train on every valid accepted A7 center by differentiable bilinear sampling. At inference sample at the predicted refined coordinates using the same pixel convention. Avoid a hard peak extraction step in the training gradient path.
- Let `s` be the median strictly positive training `I_G`. Predict `u = (I_G / s)^0.25` with a nonnegative output and a masked Smooth L1 loss averaged over valid centers. Recover `I_G_hat = s * u_hat^4`. Save the scale, address zero and empty cases, and check finite values. Measure bias, MAE, rank correlation and calibration by strength and angle on matched centers, including common matches. Also evaluate the head at reference coordinates offline to separate regression from localization error.
- To measure intensity metrics for both arms, give E1 the same readout trained on **detached** features with a separate optimizer and RNG. Its gradients, clipping, optimizer, training order and predictions must leave the original detector untouched. Verify equivalence over multiple steps against plain C2. E2 lets the strength loss update the shared features. If an equivalent E1 readout cannot be implemented, leave E1 intensity-only results explicitly unavailable and still compute E2. Never substitute confidence, sampled target values or measured brightness.

### 4.2 Improve recall and reject likely false positives

Use conservative configurable starting values below. Record them before training. No broad hyperparameter search.

1. **Weak positives.** Use the existing bottom quartile by within-frame `I_G` rank, with the same tie handling as v2. Also report fixed absolute strength bins derived on train to expose very low absolute signals. Upweight valid finest-level positive heatmap contributions within 1 px of weak centers by 1.5×. Apply once in overlaps, preserve masks and normalize effective weights. Do not boost the whole background of weak frames.
2. **Hard negatives.** After one warm-up epoch, mine detached high-score local maxima on training batches only. Start with up to 16 per frame. Exclude invalid regions, positive support, neighborhoods within 3 px of accepted centers and within 2 px of rejected candidates. Use the latter guard only for the extra penalty. If few clean negatives remain, record that and use fewer. Add at most one extra copy of their original finest-level BCE contributions, normalized on the same valid support. Never mine directly from test errors. Log eligible and selected counts, distances and examples.
3. **Objective.** Preserve the existing base, flow and Soft Dice definitions. E2 uses the modified heatmap weights plus original flow plus 0.5 Soft Dice plus strength loss. Start with strength coefficient 0.1 in normalized units. Log each term and inspect its gradient magnitude on the shared features during training-only calibration. Expose switches for parity tests. Do not add Colin's metric, Munshi accuracy or optimal transport to the loss.
4. **Filtering.** Keep confidence-only ranking as the common primary comparison. As a secondary, low-cost E2 analysis, compare it with a simple learned verifier using only confidence logit and predicted transformed strength. Fit a regularized logistic model on one family-disjoint portion of validation using the original confidence-ranked 2 px TP/FP labels for candidates, and select cutoffs on the other. Fix this split by family hash in advance. Compare confidence alone on that same cutoff subset. Freeze the model, split, scaling and cutoffs before test. Re-sort and re-match after rescoring. No third detector fit. Never simply discard all faint predictions. Report if the filter sacrifices weak recall or merely changes the threshold.

## 5. Evaluate detection, localization and intensity separately

### 5.1 Common detection protocol and decision

Preserve the original geometric mask, local maxima, 3 px nonmaximum suppression (NMS), flow refinement and all-candidate output. Keep the v2 ranked greedy one-to-one matcher at 2 px inclusive, deterministic ties, and 1 and 4 px sensitivity. Match all references before stratifying. Retain the original ordinary AP, frame-balanced linear IR-AP and optimal unit-strength set agreement S. Label all units and denominators.

- **Primary comparison for weak detection.** Compare E2 minus E1 weakest-quartile recall at the common training horizon under the same validation policy of at most 50 FP/frame. Choose the threshold maximizing weak recall within that cap, then fewer FP, then higher cutoff. Include the no-prediction endpoint. Report realized FP/frame on test, including violations. Do not retune test thresholds.
- Also reproduce v2's two distinct validation policies (maximum count F1 and maximum strength recall at ≤50 FP/frame). Show weak-recall versus FP/frame curves for both models. Mark 10, 25, 50 and 100 FP/frame and show descriptive comparisons at common achieved rates, separately from the locked deployment results. Recompute the same metrics for saved v2 predictions when available. Keep the old strength-optimized policy distinct from the new weak-optimized one.
- At each locked operating point report TP, FP and FN totals and means per frame, precision, recall, F1, strength recall, weak and strongest-decile recall, mean Euclidean error, RMSE and error on shared matches. Include unthresholded AP and IR-AP. Report 1, 2 and 4 mrad, thickness, strength, geometric overlap and the weak × 4 mrad subset. Explain the overlap proxy and its limits.
- Show seed-specific numbers and paired differences with 95% intervals from 2,000 whole-family bootstrap draws shared across variants. Preserve all views of a family. State that the intervals condition on the trained seeds. Separately report the fraction of undefined cases and their handling.
- Claim better weak recovery at comparable FP only if supported by the paired difference and achieved FP rates. Report whether FP **and** FN per frame both decreased at the locked F1 policy, with intervals. State tradeoffs if they move in opposite directions. Report effects on strong reflections, localization and IR-AP. Do not equate IR-AP with a detection percentage.

### 5.2 Colin Ophus-inspired intensity agreement

Keep A7 as the reference extraction rule. Add this **evaluation-only** comparison alongside the existing `matching.set_agreement`. It scores two peak lists and cannot independently decide whether A7 is correct.

Read [Diebold, Ophus et al. (2025)](https://doi.org/10.1093/mam/ozaf019) and [py4DSTEM CrystalPhase.quantify_single_pattern](https://github.com/py4dstem/py4DSTEM/blob/68746cd7a586e614685769c6b437997fd353b53e/py4DSTEM/process/diffraction/crystal_phase.py#L411-L523). Document the distinction. The paper describes nearest pairing, fitted scaling and half-penalties. The public code uses distance-weighted basis entries, unmatched rows and nonnegative least squares. The following deliberately simple adaptation uses calibrated common strength units and strict one-to-one pairing.

For predicted strength `p_i = (I_G_hat_i / s)^0.25`, reference `g_j = (I_G_j / s)^0.25` and normalized distance `r = d_ij / 2 px`, take the global intensity scale factor w = 1. Use the same training scale on both sides. Avoid fitting away prediction errors on individual test frames.

```text
C_pair(i,j)  = abs(p_i - g_j) * (1 - r) + g_j * r     for r < 1
C_extra(i)   = 0.5 * p_i
C_missing(j) = 0.5 * g_j
C0           = 0.5 * (sum_i p_i + sum_j g_j)
saving(i,j)  = C_extra(i) + C_missing(j) - C_pair(i,j)
C_min        = C0 - maximum total positive saving over partial one-to-one assignments
S_int        = 1 - C_min / C0
```

Solve only sparse connected components as for S. Leave nonpositive savings unpaired. Report the individual cost terms, raw cost, normalized score and per-family mean. With positive total strength on one side only, score zero. With zero combined strength mark undefined. Verify unit strengths reproduce S, including its zero-credit boundary. Explicitly distinguish these assignments from AP and Munshi matching. Show examples where S and S_int disagree, including nearly zero predicted strengths that hide false alarms. Always keep count metrics visible.

### 5.3 Munshi et al. FCU-Net intensity-weighted accuracy

Implement [Munshi et al. (2022), equations 1–4 and accompanying matching description](https://doi.org/10.1038/s41524-022-00939-9). Look for a local `munshi.py` and tests first. Reuse only after checking definitions. Otherwise add a tested module in this package.

- Use the selected predictions at each locked operating point. For this metric only, sort eligible prediction–reference edges by increasing Euclidean distance, then stable IDs, accepting an edge if neither endpoint was used. Use **0.05 Å⁻¹ = 2.5 px** on this dataset and document inclusive boundary handling. Do not round to 2 px or reuse confidence-order matches. A separately named 2 px sensitivity is useful.
- Use the restored **linear** predicted strengths and linear reference `I_G`. No fourth roots in sums. The paper describes “true peak intensities” in Eq. 2. State explicitly that we use the matched predicted portion of the predicted total. Label this an adaptation to A7 and a predicted strength head. Do not claim direct numerical equivalence to the paper's detector, intensity extraction or benchmark.

```text
P = sum of all predicted strengths          G = sum of all reference strengths
T = sum of matched predicted strengths      F = sum of unmatched predicted strengths
M = sum of unmatched reference strengths

TP_int = T / P
FP_int = F / P
FN_int = M / G
accuracy = TP_int / (TP_int + FP_int + FN_int)
```

Compute per frame first. Store counts, five sums and all four metrics. Verify T + F = P. If a required denominator is zero, preserve defined components, mark undefined ratios and accuracy as NA and report counts by cause. Keep empty frames in ordinary count metrics. Include a separately labeled sensitivity counting no predictions with positive reference mass as zero accuracy. Report frame means and family-balanced means, including matched valid-frame coverage across arms. Show why predicting tiny FP strengths can improve this score while count precision remains poor.

## 6. Investigate the ground truth without changing it

Start with saved v2 C2 validation predictions and labels if accessible, then repeat on E1/E2. Use cached predictions without retraining. Do not treat old test results as a tuning set. If old predictions are unavailable, document it and continue with the new runs.

1. **Continuous evidence.** At every TP, FP and FN, record the coordinate type, nearest accepted and rejected peak distances, local linear `dataPots` height, local background, scaled MAD, contrast, and significance. Evaluate both predicted and reference sites on matched pairs. Reuse A7's blur, ring and interpolation. Distinguish a sampled coordinate from an actual local maximum. Reconstruct rejected subpixel candidates and reasons with the unchanged A7 functions because a Boolean ignore pixel alone loses this information. Preserve infinite z and separate near-zero background cases.
2. **Controls.** Sample reproducible eligible locations matched within frame on distance from the beam and local peak density. Apply the same exclusions as the event under comparison, including the unmatched condition for FP controls. Report control coverage, chance associations, paired family intervals and absolute denominators. Compute the fraction of FPs on ignored pixels and near rejected candidates, including a z-near-7 breakdown. An ignored training pixel can still incur an evaluation FP. Do not erase it.
3. **Threshold sensitivity.** On validation only rerun acceptance with z minima 4, 5, 6, 7, 8, 9 and 10. Keep candidate extraction, geometry, model, predictions and cutoffs fixed. Show gained and lost labels, FP/FN transitions, counts, precision, recall and weak recall. Track the original z=7 weak cohort separately from re-ranked cohorts. Never choose the official z by maximizing model performance. Identify separately any minimum-spacing or geometry effects that sweeping z cannot reveal.
4. **Across angles.** Verify specimen, orientation, thickness, simulation pairing and grid before comparing the 1/2/4 mrad views. Check `pots_digest` and map agreement, using common valid geometry. Measure position persistence of unmatched predictions with a 2 px one-to-one rule and compare with controls. Repeated copies of a target are not independent corroboration. Preserve the distinction between structure-factor support and CBED visibility.
5. **Why weak peaks disappear.** Instrument pre-NMS maxima, suppression, refinement, thresholding and assignment. Track candidate lineage. Assign mutually exclusive miss categories including no nearby raw maximum, suppressed candidate, displacement by refinement, below threshold and competition. Verify counts sum to weak FN. Also retain v2's three categories for comparison. Report candidate coverage before and after each operation by angle and strength.
6. **Independent review.** Prepare balanced, reproducibly sampled blind panels of agreements, disagreements and controls for the PI, with a separate keyed answer sheet. If suitable original structures, orientations and simulation conventions are accessible, independently check a small representative validation subset against projected reciprocal positions and allowed strengths. Include predicted physically plausible sites missed by both methods. Record the limits of this check, including dynamical scattering, finite thickness and sampling. If unavailable, state what is missing and leave physical correctness unresolved. A7-derived evidence, visible regularity or model confidence alone cannot establish label error.

Classify the evidence as consistent with a detector failure, possible reference omission, low observability, or unresolved. Quantify how often each diagnosis is supported and document the decision rules. Keep the official labels unchanged in all cases. Where several explanations remain plausible, report them.

## 7. Make the results easy to inspect

Deliver an executable results notebook such as `notebooks/Spotiflow_Bragg_Round_2.ipynb` and a compact `reports/sf-bragg-round2/REPORT.md` regenerated from saved outputs. Include a short explanation with each figure, units, sample sizes, checkpoint IDs, thresholds and definitions. Distinguish measured facts from hypotheses. Save plotting tables so figures can be rebuilt without the GPU.

| Figure | Required content |
|---|---|
| Training history | Epoch and update axes, train and validation losses, heatmap, flow, Dice, strength and mining terms, learning rate, selected epoch and stop reason. Show common loss components separately because total objectives differ. |
| Detection history | Validation AP, IR-AP, F1, precision, recall, weak recall, TP/FP/FN per frame, strength agreement and Munshi accuracy. Use fixed cutoffs for comparable epoch trends or clearly label panel-selected thresholds. |
| Tradeoffs | Precision–recall, strength recall and weak recall versus FP/frame by model, angle and filter. Annotate locked operating points and realized FP counts. |
| Physical conditions | Recall and localization error versus angle, thickness, overlap and strength, angle × thickness heatmaps, weak-at-4-mrad summary and candidate-loss breakdown. |
| Reference audit | TP/FP/FN/control strength and significance distributions, rejected-site enrichment, z sensitivity, cross-angle persistence, predicted versus reference strength with identity line and binned calibration. |
| Practical interpretation | Per-pattern found, missed and extra counts on one scale, paired effect intervals, plus a table giving the result for 100 weak reference spots. |

Choose fixed validation frames before looking at performance. Include all angles and multiple thickness and crowding levels. Use the same frames, intensity windows, crop boxes, detector orientation and axes for both arms and across epochs. Save compact render inputs at training time.

- Show `dataMeas`, `dataPots` with A7 labels and prediction overlays at epochs 1, 5, 10, best and last, plus 20/30 if reached. Omit unavailable epochs honestly. Include a zoomed weak or overlapping region.
- Mark TP with green circles, FP with red crosses and FN with blue squares. Yellow outlines can identify rejected or ambiguous candidates as an independent annotation. Define all symbols, print TP/FP/FN and keep official classifications unchanged.
- Produce an epoch animation (GIF or MP4) and a static contact sheet. Use the final validation-selected threshold consistently for retrospective overlays and label it. Show a fixed-display comparison of E1 and E2. Include test examples only after the lock and only from a predeclared selection.
- Start the notebook with the main scientific answers. End with limitations, representative failure cases, and one recommendation for the next decision. Do not report a negative result as an improvement.

## 8. Execution, verification and handoff

- Provide a dedicated launcher, preferably `slurm/launch_round2.sh`, with checks, dry run, audit, isolated smoke run, training, evaluation, resume and report-only modes. One `all` command must orchestrate the NERSC jobs with success dependencies. Preserve current site configuration, offline workers and the existing environment. Require no manual notebook edits or multiple submissions from the PI.
- Separate expensive preparation, inference and CPU scoring from cheap report regeneration. Record paths, revisions, config, environment, seed, runtime, GPU-hours, frame IDs, provenance, digests and any warnings. Keep full checkpoints, input caches, predictions and large animations in scratch. Commit only compact outputs under repository conventions. No credentials, source data or machine-specific secrets in Git.
- Save optimizer, scheduler, separate head optimizer where used, random state, sampler cursor and early-stop state. Guard against duplicate submissions, stale locks, wrong checkpoint sidecars and partial writes. Resume within the remaining authorized budget. Avoid converting full prediction tables inside a per-frame loop. Avoid dense all-pixel pairwise matrices.
- Run existing tests and add targeted CPU tests. Use tiny synthetic fixtures and a bounded end-to-end smoke chain in a separate root. Record exactly what ran and what requires production compute. Verify v2 behavior remains intact. Do not fabricate production numbers.

### Minimum acceptance tests

1. Preserve legacy A7 counts and coordinates, masks, input pairing, family disjointness, deterministic training order, and test/holdout guards. Tests must catch a swapped frame or a reference-derived inference feature.
2. Verify the unchanged C2 loss, masked gradients, detached E1 parity, E2 head gradient flow, fourth-root inverse and full versus accumulated batches. Check weak/negative masks, overlapping positives, excluded sites and empty eligible sets.
3. Confirm deterministic one-to-one matches, duplicates, ties, subpixel offsets, physical-to-pixel conversion and edge distances. Test a 2.25 px pair accepted by the paper matcher and rejected by the project's 2 px matcher.
4. For Munshi accuracy, use matched predicted strength 160, total predicted 200, missing reference 50 and total reference 250. Expect TP_int = 0.8, FP_int = 0.2, FN_int = 0.2 and accuracy = 2/3. Also test perfect, all-missed, all-extra, both-empty and zero-strength cases.
5. For Colin-inspired agreement test exact, shifted, extra, missing, duplicate and zero-mass cases. Validate optimal assignment against brute force on tiny examples. Two exact unit matches plus one extra unit prediction must score 0.8. One unit pair displaced by 1 px must score 0.5.
6. Verify thresholds and learned filter use only their designated validation data. Verify miss accounting, per-frame totals, paired family resampling, overlay counts, checkpoint selection, interrupt/resume equivalence and report reproducibility without retraining.

### What to return to Iman

After implementation, give a concise change summary, tests passed or blocked, expected compute and storage, and **one copy-paste terminal command** from the actual checkout for manual production submission. Prefer the following form if the existing path is verified.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round2.sh all
```

After results exist, answer these questions with effect sizes, uncertainty and practical counts.

1. How much did longer C2 training help, and was validation still improving?
2. At common training exposure and comparable false alarms, did E2 recover more weak reflections, particularly at 4 mrad?
3. Did the learned filter reduce both kinds of errors or mainly move the operating point?
4. What fraction of disagreements has evidence of a possible label problem, and which cases remain unresolved?
5. Do count accuracy, strength-weighted ranking, the two agreement scores and FCU-Net-style accuracy tell the same story? If they disagree, show why.

Defer changing A7, full continuous-map reconstruction, unbalanced optimal transport, neighbor-aware networks and other initializations. Preserve the data needed to revisit them if this round identifies a specific remaining limitation.
