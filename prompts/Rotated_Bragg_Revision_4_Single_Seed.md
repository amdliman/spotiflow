# Rotated Bragg detector study · Revision 4

**One training seed and longer matched training · 30 December 2026**

Implement this amendment in one pass on `amdliman/spotiflow`, branch `round-b`, starting from [the reviewed implementation](https://github.com/amdliman/spotiflow/commit/e17b7c8228f6bf683b0baf90957adddd9dad60af) or its compatible successor. This amendment replaces the two-seed requirements, training schedules, related arithmetic and reporting in the [study protocol](Rotated_Bragg_Detector_Study.md) and [prelaunch corrections](Rotated_Bragg_Revision_3_Prelaunch_Corrections.md). All other design choices and safeguards stand.

**Iman launches the study manually.** Check the worktree, job status, ledger and existing study records first. If a production run has started, preserve it and flag the situation before changing its checkout or protocol. Do not cancel jobs, submit jobs, obtain an allocation, start production training, open real validation, test or withheld arrays, authorize confirmation, touch the A8 repair or merge to `main`. Use guarded synthetic fixtures and non-submitting preflight checks. Keep Run 2 optional and separately authorized.

## 1. Give each model more time after the shared start

Use **one prespecified training seed, 0**, for the entire comparison. The three new query decoders start learning only after the split. Put the saved time into that part of training, equally for all four models. We want to know which fitted pipeline works best under this budget. One training run per model cannot measure sensitivity to a different initialization or data order.

- In [rotated.yaml](../configs/rotated.yaml) set `training.seeds` to `[0]`. Give the experiment a fresh ID such as `sf-bragg-rotated-r4-seed0`, with separate outputs for both modes. Keep the existing cumulative Round B ledger. Reject stale plans, fits, receipts, manifests and authorizations from previous versions. Record the resolved stream identities because the experiment ID participates in seeding.
- Train one shared Spotiflow from scratch. From its final state make four independent continuations, **continued Spotiflow, ordinary DETR, DiffuDETR-inspired and DiffuDINO-inspired**. Match the inherited U-Net, FiLM and flow weights. Preserve identical initialization of corresponding query-decoder tensors and paired diffusion draws. Use separate optimizers, identical frame order, effective batch 16 and the same number of further updates. Keep the common flow loss and the existing baseline heatmap loss.
- Preserve native rotated Z/F data, all three angles, A8 references, the training-only query capacity rule, center queries, multiscale deformable attention, dilation 1 and full-resolution flow. Keep the frozen FCU-Net benchmark, its existing input checks and five-map average. The own-probe advantage gate uses 1 and 2 mrad only. Technical checks and scoring keep 1, 2 and 4 mrad. Keep three diffusion starts on the diagnostic panel and score draw 0. Keep the bootstrap random stream. These serve different purposes from repeating training.
- Expect **five production fits** including the shared fit. With FCU-Net available, score **nine final lists** in Run 1, four raw, four refined and one native FCU-Net list. Keep the six validation recipe checks separate. With a blocked benchmark, follow the existing eligibility rules and keep the learned comparisons intact.

## 2. Replace the eight-pass ceiling

Changing the seed list alone leaves the old ceiling in place. Replace the production schedule list in the configuration. Let W be shared passes and B be additional passes **per model**. Try W = 4 with B = 20, 19, 18, …, 4 in descending integer steps, then the existing limited-evidence fallbacks 2 + 4 and 2 + 3. The 20-pass ceiling allows for a faster GPU than projected. Execute only one schedule.

Use measured timings from disposable models on training frames before examining validation scores. Choose the first schedule that funds the complete comparison and projected full confirmation. If none covers both, keep the existing Run 1-only fallback and disclose the shortfall. If no complete comparison fits, stop before fitting. Never drop an arm or change the chosen schedule after seeing results.

- For N verified updates per pass, shared updates are W × N, each continuation gets B × N, and total production updates are **N × (W + 4B)**. Count shared work once. Keep all inference, timing, checkpoint, progress-panel, latency and session costs. Price confirmation from the actual frozen models with no retraining.
- Preserve the **8 GPU-hour cumulative ceiling**, lower user caps, one A100, one CPU node for up to 60 minutes per CPU stage, 20% planning margin, 300 seconds unrequested once, 180 seconds of exit reserve per allocation and whole-minute requests. Reuse the corrected [planner](../src/bragg_spotiflow/rotated/plan.py) and [runner](../src/bragg_spotiflow/rotated/gpu.py). Keep the automatic session handoff and resumable manual command.
- Extend the [sampler](../src/bragg_spotiflow/rotated/sampler.py) checks and saved stream digests through all W + B passes. Continue at pass W after the split. Cycle siblings as before and report distinct frames and repeats. Set the shared and continuation cosine learning-rate horizons to their actual lengths before training. Restore the exact schedule, model, optimizer, stream and random states on resume. Use the last scheduled weights.

### Reproducible planning checks

Use the [reviewed timing fixture](https://github.com/amdliman/spotiflow/blob/e17b7c8228f6bf683b0baf90957adddd9dad60af/reports/sf-bragg-rotated-preflight/revision3/budget.py) with the new seed list and schedules. The fixture has 1,002 updates per pass, 5,550 comparison frames, 9,000 confirmation frames, 2,288 seconds previously charged, 422 seconds elapsed, 25,790 usable seconds left at selection and a four-hour first allocation. Use 0.113 s per shared and Spotiflow update, 12 s per pass end and the other existing fixture costs.

| Seconds per update for ordinary / diffusion / advanced | Previous plan per seed | Expected one-seed plan | Further updates per model | Total production updates |
|---|---|---|---:|---:|
| 0.32 / 0.30 / 0.34 | 4 + 8 | 4 + 17 | 17,034 | 72,144 |
| 0.35 / 0.35 / 0.40 | 4 + 7 | 4 + 15 | 15,030 | 64,128 |
| 0.46 / 0.43 / 0.49 | 4 + 5 | 4 + 12 | 12,024 | 52,104 |

The single-seed fixture projects 780 seconds for full Run 2 including margin and rounding. These are regression checks only. Use live accounting, actual Q, measured times and verified counts in production. Regenerate the budget evidence and CPU estimates for the new workload. Keep prior evidence labeled by version.

## 3. Make the conclusions valid for one training seed

**Primary endpoint.** Compute all-site recall within 2 px at 50 counted false positives per frame separately on Z and F, then average the views equally. Use the single paired difference for each contrast. Use refined Spotiflow seed 0 validation recall at 50 FP/frame in each view as its frozen equal-recall target. Keep the original support rules, real cutoffs, FCU-Net recipe selection and raw versus refined comparisons. Keep `dataPots` strength metrics and `dataMeas` visibility and bright-error metrics. Exclude adapted Munshi accuracy everywhere.

**Decision.** Remove the requirement for positive results in both training seeds. A useful gain for these fitted systems still requires at least +2 percentage points of recall, a lower 95% bound above zero, lower bounds of at least −1 point for visible and bright true-site recall changes, and no increase in mean bright FP/frame. Preserve the support, uncertainty and trade-off rules, preference for the simpler system, all direct comparisons and the separate verdict against FCU-Net. Attribute diffusion using diffusion versus ordinary, and the contrastive task using advanced versus diffusion.

**Uncertainty.** Keep 2,000 paired whole-material-family bootstrap draws, support requirements and the existing Run 1 pointwise and Run 2 simultaneous primary intervals. State prominently in both reports that intervals cover family sampling conditional on the fitted weights. Variation across independent training runs is unknown. Run 2 evaluates the same frozen models on other families. It cannot establish reproducibility across training seeds. Do not count checkpoints, views, inference draws or bootstrap draws as replicate trainings.

**Learning curves.** Use the existing fixed panel to show progress at further passes 7 and 8 when available, the final pass and the last two changes for each model. Show train loss alongside panel recall and flag continued improvement, deterioration or instability. This comparison is descriptive because the longer cosine schedule also changes early learning rates. Never select an earlier checkpoint or extend training from these curves.

## 4. Verify and hand back one launch command

1. Audit the entire rotated package for two-seed assumptions, including [evaluation](../src/bragg_spotiflow/rotated/evaluate.py), [decisions](../src/bragg_spotiflow/rotated/decide.py), [scorecards](../src/bragg_spotiflow/rotated/scorecard.py), [independent recount](../src/bragg_spotiflow/rotated/recount.py), [reports](../src/bragg_spotiflow/rotated/report.py) and [figures](../src/bragg_spotiflow/rotated/figures.py). Remove columns for the absent seed, duplicate points and claims of seed agreement. Retain view and angle breakdowns. Ensure the frozen decision and independent recount implement the same amended rule.
2. Run guarded synthetic tests of both modes. Cover the three timing cases, one-second boundaries, a lower cap and no-fit exit, long sibling cycling, equal updates and streams, a session interruption during seed 0, exact recovery and a completed rerun with no new charge. Replace tests that interrupt `diffusion-s1` or assume a fixed unit index with named work in the active schedule. Keep historical tests and evidence meaningful.
3. Verify one-seed tables, interval and guardrail calculations, raw and refined matches, independent corruption checks, benchmark failure isolation, full and minimum confirmation, locked thresholds and rejection of altered plans or extra seeds. Preserve the manual Run 2 gate. Update the active README, status and preflight evidence. Leave the historical briefs identifiable.
4. Run dry-run and non-submitting Slurm checks. Commit only relevant changes, push to `round-b` and verify the remote SHA. Report **READY** or **HOLD**, tests run and skipped, forecast with both runs, expected passes, actual remaining risks and one exact manual Run 1 command if ready. Submit nothing.
