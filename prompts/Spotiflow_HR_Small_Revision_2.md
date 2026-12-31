# Spotiflow HR Small | Revision 2 before training

**For the VS Code coding agent working on `amdliman/spotiflow`, branch `round-b`**

Implement this revision, test it, and **commit and push the finished work to GitHub for independent review**. Leave all job submissions and real runs to Iman. This is a revision of the existing comparison. Training results come later.

## 1. Start from the reviewed implementation

Fetch `origin/round-b` and include the commit containing this brief. Verify that it descends from [the reviewed implementation at e646647](https://github.com/amdliman/spotiflow/tree/e646647387fa1026ce052f6e3de1acbd5bb721f8). Inspect the worktree, instructions and existing run state first. Use the dedicated `20_spotiflow_roundb` checkout. Preserve unrelated work, historical results and ledgers. Never merge into `main`, force-push or edit a running study.

Read the [original implementation brief](Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md), [configuration](../configs/hr_small.yaml), [study package](../src/bragg_spotiflow/hr_small/), [launcher](../slurm/launch_hr_small.sh) and [preflight record](../reports/sf-bragg-hr-small-preflight.md). This revision supersedes conflicting instructions on training warm-up, final BatchNorm statistics, decision rules, accounting and GitHub delivery. Keep the rest of the original protocol and the corrections through `e646647`. This brief contains the requested review changes in full. No external review attachment is required.

**Scientific question.** Does either high-resolution backbone improve Bragg disk localization in simulated CBED, especially for weak or closely spaced disks? Separate better heatmap peaks, better flow refinement and gains at reference sites with little measured contrast. A gain in the last group alone cannot demonstrate better localization of visible disks.

| Keep fixed | Implementation |
|---|---|
| Three independent fits | Fresh Spotiflow U-Net, HRFormer-Small, HRVMamba-Small. Seed 0 only. Both Small backbones replace the entire U-Net. Preserve the stride-one stem and full-resolution branch. |
| Inputs and labels | Native rotated archive only, Z and F views at 1, 2 and 4 mrad. No artificial rotations, flips or unrotated data. Keep the existing family splits, A8 labels from aligned `dataPots`, masks and cohort checks. Only the image and convergence angle enter the networks. |
| Heads and conditioning | Four heatmap levels and one full-resolution flow head. Keep the three angle-only FiLM sites, matching donor initialization and independent storage. Preserve the angle-swap diagnostic. |
| Loss | Native MS4. Keep the fine-level weight 11 if target or detached raw logit is at least 0.01, otherwise 1. Apply it to the whole fine BCE and flow L1. Keep coarse BCE coefficients 1/4, 1/16, 1/64 and full-update valid-pixel denominators. |
| Fair comparison | Same frame IDs, order, physical batch boundaries, effective batch 16, number of updates and final checkpoint rule. Keep matching, decoding, angular scopes and the independent recount. |

## 2. Use the actual A100 measurements

Keep the existing single manual `compare` command. Its initial in-allocation checks already measure all three networks on the target 40 GB A100. Reuse these measurements. No extra benchmark job, prototype-based forecast, substitution of Tiny, reduction in resolution or removal of a challenger.

- **Set the default and absolute cumulative study limit to 7.0 GPU-hours (25,200 GPU-seconds).** Include setup, checks, timing, new diagnostics, training, prediction, pauses, failures and retries. A smaller explicit limit still applies. Keep the existing project-balance checks, locked schedule, time reserves, safety margin and separate accounting. Leave the other studies' limits unchanged.
- Enforce the ceiling in HR Small configuration validation, CLI, direct runner and resume paths. The inherited validator permits eight hours. Add a study-specific check so neither a config edit nor an override can silently restore eight. Preserve prior charges across revisions. Keep the existing study ID and order key for this unstarted study. If a real run has already begun, preserve it and flag the conflict before changing its inputs. Bind the revised science settings and code to receipts and reject stale artifacts.
- Measure the extra calibration and reporting work where relevant. Report per-model seconds per complete 16-frame update, physical batch, memory, precision, and estimated total hours for 10, 18 and 22 passes. Retain the current policy selection and numerical tolerances, including the BF16 checks. Use training data only to decide feasibility.
- Aim for 18–22 matched passes. Label 10–17 as limited training evidence. If no verified policy supports 10, stop before fitting and provide the measured shortfall. Keep that evidence available through `status`. Never spend beyond the cap or launch a smaller experiment automatically.

## 3. Improve training and check normalization

### Shared learning-rate warm-up

Keep AdamW, the existing initialization, dropout and drop path. Test one controlled change across all three fits. Within the original horizon, ramp the learning rate linearly from `1e-5` at update index 0 to `1e-4` at index 499, then cosine-decay continuously to `1e-6` at the last update. Advance once per optimizer step. Count these 500 updates toward each fit. The five disposable timing warm-up steps serve a different purpose.

Implement this locally to HR Small. Save the horizon and update index, restore exactly on resume and define a safe shortened schedule for tiny synthetic fixtures. Maintain comparable FP32/BF16 evidence at identical optimizer states, frames, RNG and learning rates within each pair. Preserve the strict numerical checks and disclose how the probe schedule relates to production.

At least at update indices 0, 25, 250, 499 and the end of each pass, record learning rate, loss components, gradient and backbone weight norms. At the same points log the fraction of valid background pixels (`target < 0.01`) receiving weight 11 and the fraction of valid pixels with raw logits within 0.05 of 0.01. Combine counts across microbatches. Report valid target coverage above 0.99 at each heatmap level on a fixed training panel. Keep these diagnostics detached. A flat late curve under cosine decay does not establish convergence.

### Recalculate BatchNorm statistics for final inference

Accumulating gradients to 16 frames leaves BatchNorm dependent on the physical batch. Preserve training-time BatchNorm and LayerNorm, including the existing protection against double updates during recomputation. Report the actual batch and flag batches of one or two prominently. Recalibration addresses running statistics at inference. It cannot undo noisy training gradients.

1. Before fitting, freeze a common ordered panel of 480 distinct eligible training frames, 80 from each view × angle cell, spread across families. Record IDs, order and digest. Use a scaled, deterministic equivalent in synthetic tests.
2. At the final checkpoint of each fit, create an isolated evaluation copy. Re-estimate all tracked BatchNorm means and variances, including the flow head, on that panel only. Use the largest common safe inference batch that divides the panel size. Mix angles and views across batches. Reset the running buffers and use a documented cumulative estimator. Enable updates only for BatchNorm. Keep dropout and drop path off and gradients disabled. Return to evaluation mode. Preserve original weights, training buffers, optimizer, RNG and sampler state.
3. **Use the recalibrated copy for all final scores**, raw and refined lists, angle diagnostics, final batch checks and reported inference timing. Hash and save its buffers and provenance. A resume must reuse or reproducibly regenerate them from the same checkpoint. A missing or invalid calibration must never silently select a different policy.
4. On the same small, existing validation progress panel, compare original and recalibrated final statistics at 50 FP/frame for each model and report the change in recall, including by angle where supported. Keep ordinary progress curves clearly labeled. Never select a version from validation performance. The earlier 23.4% result used a continued U-Net and provides historical context only.

## 4. Show where the improvement comes from

Keep refined all-site recall within 2 px at **50 counted FP per frame**, averaged equally over Z and F, as the primary endpoint. Pool angles within each view for this endpoint. Use the existing complete score blocks, interpolation and support rules. Preserve all three pairwise contrasts, 2,000 paired whole-family draws over 37 validation families, 95% intervals, the minimum of 1,980 valid paired draws and the simultaneous sensitivity analysis. Intervals cover family sampling for these fitted weights. One seed cannot measure training variability.

Add the following to the existing compact Markdown report and machine-readable tables. Reuse saved predictions and current tables wherever possible.

| Question | Required evidence |
|---|---|
| Are visible disks detected better? | Split accepted sites into visible, below the calibrated visibility threshold and undefined. Give denominators, recall and model differences in percentage points for each, also within the existing weak group (bottom quarter of within-frame reference strength). Use the same all-site operating point for these groups. |
| Which sites account for the overall gain? | Within each view, divide the change in each group's interpolated hits by **all** accepted sites in that view. Average those contributions equally over Z and F. They must sum to the primary difference within numerical tolerance. Preserve undefined visibility separately. |
| Does tighter localization support the conclusion? | Show the 1 px result beside 2 px, retain 0.5 px, crowded-pair recovery, and signed row and column residuals. Show the effect of flow first at the identical real cutoff and candidate IDs, then separately at equal FP rates. Include counts of hits gained, lost, retained and switched, and offset fallbacks. |
| Does ignoring unresolved sites affect the ranking? | Report ignored detections per frame. As a sensitivity analysis only, charge each ignored detection as an FP, rebuild the ranked curves and interpolate again at 50. Keep the ranked accepted-site match events and reference denominator fixed. Recompute which score blocks contribute at the new FP rate. Report any reversal. |
| Does a pooled threshold hide angle effects? | Show recall, realized FP/frame and bright FP/frame per view and angle at the view's frozen cutoff, alongside supported angle-specific matched-FP results. |

### Decision rule locked before predictions

Use full precision. Each difference is candidate minus reference. Report estimates and intervals even if a decision is unresolved.

- Keep the primary gain requirement of at least **+2 percentage points** with a lower 95% bound strictly above zero.
- Require lower 95% bounds of at least **−1 percentage point each** for visible, bright true-site **and weak-site** recall. Replace the [old regression case](https://github.com/amdliman/spotiflow/blob/e646647387fa1026ce052f6e3de1acbd5bb721f8/tests/test_hr_small_rules.py#L200-L207) that permits a +3 point total gain with a −2 point weak-site loss. That case must fail to qualify.
- For the change in bright FP/frame at the training 90th percentile, retain zero as the no-increase target and use the paired 95% interval. Upper bound ≤ 0 clears the guard. Lower bound > 0 shows an increase. An interval spanning both acceptable and adverse values means **uncertain bright-FP effect**. Report a qualifying recall gain with this uncertainty as promising but inconclusive. Never declare it safe or harmful solely from the sign of a tiny point estimate. Show the previous bright-FP point test alongside this interpretation for comparison only.
- A useful gain requires the primary criterion and all four guards. Show missing or unsupported evidence as unresolved. Separate a failed noninferiority criterion from demonstrated harm. Preserve other outcome categories where applicable. Report the direct HRVMamba–HRFormer contrast even if only one challenger qualifies against the U-Net. Distinguish qualification against baseline from evidence that one challenger beats the other. Retain the U-Net if neither qualifies. Keep the earlier tie guidance for two qualifiers.
- Update the study's independent recount to reconstruct the new guards, decisions and contribution totals from the underlying records. Keep shared historical rules intact. A discrepancy blocks a final recommendation.

## 5. Investigate bright unmatched detections

Use a CPU analysis of the existing validation predictions and authorized inputs. At each model's frozen 2 px cutoff, examine bright **counted** FPs on the refined list, retaining the original brightness anchor. Keep ignored candidates separate. This analysis must have no effect on labels, model inputs, training, cutoffs or the decision.

- During reference preparation retain the continuous score, class, shoulder flag, coordinates and eligibility of A8 candidates, including those below 3, in a separate analysis table. Reuse the existing [candidate finder](../src/bragg_spotiflow/a8/rule.py). For each bright FP record the nearest candidate, distance, and whether one lies within 2 px. Distinguish subthreshold, unresolved, accepted but already claimed, masked and absent cases.
- Check for a retained detection within 1 px in each other model on the same frame, and in the same model at the other convergence angles for the **same parent, child, depth and orientation**. Match spatial coordinates on the common detector grid. Verify alignment and eligibility first. Count unavailable comparisons separately. Record whether the counterpart was matched, ignored or counted as an FP.
- Reuse the calibrated disk footprint and rim contrast in `dataMeas`. Summarize results by angle, depth, distance to the beam mask and detector edge. For depth trends show bright unmatched detections per eligible frame as well as the fraction with each diagnostic feature. Use valid comparisons as denominators, include a matched-site or background control and account for chance agreement in dense regions. Provide a small reproducible set of raw and log overlays across contrasting cases.
- Explain which patterns merit inspection for detector error, a missed reference or a possible scattering effect. Agreement across models, recurrence across angles and thickness trends are clues. None proves dynamical diffraction or validates a new label. Keep thickness and derived contrast features out of the model. Leave synthetic disk injection and new experiments for a separate study.

## 6. Reliability and evidence before handoff

**Prevent repeated failures.** If a production fit encounters a nonfinite loss or gradient, stop before the bad optimizer step, preserve the last valid state and atomically record the system, pass, update, precision, failed quantity and study identity. Make the reason visible in `status`. An unchanged relaunch must refuse another GPU allocation for that failure. Keep ordinary wall-time interruptions resumable. A rejected disposable BF16 probe must still allow a valid FP32 plan.

Use synthetic fixtures and non-submitting CPU checks during development. Do not open real arrays, start training on the dataset, request allocations or submit jobs. Keep real data preparation and hardware tests inside Iman's manual command. Historical test, reserved and withheld data remain sealed.

| Test area | Minimum regression evidence |
|---|---|
| Training and resume | Learning-rate endpoints, exact restart across warm-up, gradients, weighted-loss diagnostics, identical frame hashes and no duplicated BatchNorm updates. |
| Calibration | Known statistics on a controlled fixture, training-only IDs, deterministic repeat, independent buffers, dropout disabled, unchanged training state, saved inference state actually consumed and corruption detected. |
| Scoring | Weak-site regression above, exact guard boundaries, intervals straddling zero, unsupported groups, reverse contrasts, tie blocks, ignored-as-FP reranking, contribution sum and recount mismatch. |
| Bright unmatched analysis | Below-threshold and shoulder examples, duplicates, absent or masked peers, different siblings, alignment and coordinate tests. Verify original label and matching hashes are unchanged. |
| Launch and budget | Seven-hour ceiling across overrides and retries, funding checks, shortfall before fitting, locked resume, persistent nonfinite failure, normal interruption, stale receipts and accounting for added work. |
| Precision and integration | Run the existing HR Small suite and synthetic end-to-end comparison with crash and resume. Exercise BF16 selection, rejection, training, resume and prediction paths with supported CPU fixtures or test doubles. Label simulated checks explicitly. Keep actual GPU accuracy, memory, speed and real-data checks pending. |

Rerun relevant earlier-study tests, the real-size architecture checks on synthetic CPU inputs and operator build checks where supported. Verify `status`, `compare --dry-run` and `compare --preflight` without submitting. Use only scheduler test mode for Slurm validation. Document skips, failures and environment limits. Update the README, preflight record and status page with the revised protocol, evidence and pending checks. Preserve prior records as history.

## 7. GitHub handoff after every completed coding task

**Publishing the implementation is part of completion for this study, including follow-up fixes.** Iman wants another reviewer to see the exact source, tests, settings, launcher and evidence without requesting an upload.

1. Review the diff and stage only intended files. Keep private data, credentials, caches, binaries, checkpoints and raw job outputs out of Git. Commit the code and tests. Verify the tested files match the commit. If long checks are still running when sharing a review snapshot, use a separate candidate branch, label it provisional and give its exact SHA. Never present pending checks as passed.
2. Record the tested SHA and test commands in the preflight record. A subsequent documentation-only commit may cite that SHA. If executable files change, rerun affected tests and identify the new tested SHA. On completion, push the reviewed work to **`origin/round-b`**. Verify its remote tip against local HEAD and check the remote files. Preserve any concurrent work. If blocked, report the exact cause and local commit, and do not claim publication.
3. Reply briefly with **READY FOR MANUAL LAUNCH** or **HOLD**, the tested and final full SHAs, commit-pinned GitHub links to source, configuration, tests and preflight, and a compare link from `e646647387fa1026ce052f6e3de1acbd5bb721f8` to the final commit. Include the test totals, what remains unverified, the seven-hour ceiling, any deviations and the report location. READY means the launcher can safely perform the pending checks.
4. Give Iman one verified launch/resume command for `tmux` and the status command. **Print the manual launch line without executing it.** End after GitHub verification. Do not create a PR, merge, submit a job or run the study.

