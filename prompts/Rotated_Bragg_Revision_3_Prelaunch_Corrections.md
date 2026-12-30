# Rotated Bragg detector study · Final checks before Run 1

**Implementation brief for the NERSC coding agent · 30 December 2026**

Complete these corrections in **one development pass** on `amdliman/spotiflow`, branch `round-b`. The review covered [a0bcbff](https://github.com/amdliman/spotiflow/commit/a0bcbffb2071279ad354b608f397a57def55aec9). Start from the latest compatible branch tip. Inspect local instructions, changes and any follow-up test results first. Preserve other work and verify fixes already present.

Read the [Revision 3 study protocol](Rotated_Bragg_Detector_Study.md), [preflight record](../reports/sf-bragg-rotated-preflight.md) and [configuration](../configs/rotated.yaml). This addendum resolves the issues below. All other Revision 3 decisions stand.

**Iman launches the study manually.** Do not submit a job, obtain an allocation, start a production fit, access real validation, test or withheld arrays for this work, authorize Run 2, touch the repaired A8 cache or its backup, or merge to `main`. Keep all tests in guarded temporary roots. Use synthetic fixtures, existing permitted evidence and non-submitting scheduler checks.

## 1. Keep the scientific comparison fixed

The question is whether replacing Spotiflow’s heatmap improves detection and whether diffusion and contrastive training justify their added cost. Two damaged rows in Section 4 of the original brief have the following intended meaning. Correct those rows in the documentation. The implementation already follows this interpretation.

| Key | Initial detection | Final center |
|---|---|---|
| S · `spotiflow` | Continued Spotiflow heatmap | Trainable Spotiflow flow |
| D1 · `ordinary` | Ordinary DETR | Trainable Spotiflow flow |
| D2 · `diffusion` | DiffuDETR-inspired center denoising | Trainable Spotiflow flow |
| D3 · `advanced` | D2 plus the training-only contrastive task | Trainable Spotiflow flow |
| F · `fcunet` | Colin’s released FCU-Net, frozen | Native peak extraction and refinement |

- Keep native rotated zone and free families only, all three semiangles, seeds 0 and 1, the common warm-up, equal further training and the last scheduled checkpoints. Keep one center per `(x, y)` query, the existing capacity rule, dilation 1, 256 × 256 features, multiscale deformable attention and the common flow loss. No new model, sweep, training stage or data split.
- Preserve the primary endpoint of all-site recall within 2 px at 50 counted false positives per frame, equal averaging across views and seeds, 2,000 paired family resamples, the two-percentage-point gain rule and all guardrails. Keep A8 references and strength metrics from `dataPots`, measured visibility and bright errors from `dataMeas`. Exclude adapted Munshi accuracy everywhere.
- Keep the FCU-Net probe advantage gate at 1 and 2 mrad. Retain technical checks and evaluation at 1, 2 and 4 mrad. A failed gate leaves only FCU-Net comparisons unresolved.

## 2. Make the forecast and the running job agree

Inspect [the launcher](../src/bragg_spotiflow/rotated/launch.py), [GPU job](../src/bragg_spotiflow/rotated/gpu.py), [schedule selection](../src/bragg_spotiflow/rotated/plan.py) and [budget replay](../reports/sf-bragg-rotated-preflight/revision3/budget.py). The launcher and replay allow for 300 unrequested seconds. The running job passes the full remaining ledger credit to the schedule selector. Near a boundary this consumes the intended reserve on paper and can overstate Run 2 coverage.

**Reproduce the discrepancy before fixing it.** Use the published replay inputs with a fixed clock, 1,002 updates per pass, 5,550 comparison frames, 9,000 confirmation frames, 12 seconds per pass end, 0.113 seconds per shared or Spotiflow update and all other replay defaults. Use a four-hour first session. The sample ledger has 28,800 seconds total, 2,288 already charged, no other reservations and 422 elapsed for setup and timing. That leaves **26,090 seconds gross and 25,790 after the buffer**, before request rounding. Each schedule gives shared passes per seed followed by further passes per model per seed. Use these numbers only as test fixtures.

| D1 / D2 / D3 seconds per update | Reviewed runtime choice | Expected choice protecting full Run 2 |
|---|---|---|
| 0.32 / 0.30 / 0.34 | 4 + 8 | 4 + 8 |
| 0.35 / 0.35 / 0.40 | 4 + 7 | 4 + 7 |
| 0.46 / 0.43 / 0.49 | 4 + 6 | **4 + 5** |

In the last case, 4 shared passes and 6 further passes per model would require about 25,808 seconds including full confirmation and reserves. A schedule of 4 + 5 fits. The observed discrepancy concerns the safety margin. The review found no actual overcharge.

1. Use one calculation of usable credit throughout launch, timing, schedule selection, pace checks, resume, confirmation and the published replay. Keep cumulative credit separate from the current allocation’s wall time. Reconcile live charges, concurrent reservations and elapsed time without counting the active grant twice. Preserve lower user caps, the **8 GPU-hour cumulative ceiling** on the existing Round B ledger, the 300-second buffer once, 20% planning margin, setup costs, 180-second exit reserve per allocation and whole-minute Slurm requests. Check that future requests really fit after rounding.
2. Preserve the seven schedules and their order. Prefer a complete comparison plus full confirmation. If only the comparison fits, record the shortfall. If none fits, stop before fitting. Once training starts, preserve the schedule, optimizer horizon, seeds and completed updates. Reconcile unused time on resume. Keep the original policy for finishing a locked schedule without charging the planning margin again.
3. Exercise the actual launcher-to-job path through `Job.credit()`, `settle()` and plan persistence with mocked time and accounting. Passing a pre-adjusted balance directly to `choose_schedule()` misses the bug. Test the cases above, exact and just-missed boundaries, minute rounding, lower caps, reservations, a second session, confirmation and a completed rerun. Regenerate the timing table from the corrected logic and label estimates.

## 3. Lock the complete scientific decision before confirmation

Review [frozen.py](../src/bragg_spotiflow/rotated/frozen.py), [guard.py](../src/bragg_spotiflow/rotated/guard.py), [settings.py](../src/bragg_spotiflow/rotated/settings.py) and their callers. At the reviewed commit, changing only the top-level confirmation comparisons in a synthetic `frozen.json` left `contents` unchanged. The pre-authorization check accepted the edited list. The later file hash cannot detect a change that preceded its creation.

- Reconstruct the selected model, claims, full and minimum confirmation sets, controls, FCU-Net eligibility, ordered contrasts, omissions and selection rule from verified Run 1 decisions and the fixed protocol. Bind them to the same verified record as the weights, thresholds, recipe, calibration, versions and code. Compare against that authoritative record when reusing a manifest, before authorization, on resume and before any test access. Include relevant preparation and scheduling code in the active checks, including `rotated/prepare.py`.
- Bind the chosen full or minimum plan in the authorization to that verified set. Keep the original lock on resume even as credit changes. Reject inconsistent fields, stale records and edited authorization lists before data access. Do not silently regenerate a changed lock or reopen a completed test run.
- With synthetic fixtures, independently alter one item at a time. Drop `advanced - diffusion`, change the winner or a claim, alter the minimum controls, change FCU-Net eligibility, edit the authorized comparison list and change covered code. Assert refusal before the first test-array read. Also prove untouched full and minimum confirmations and a valid resume work. Keep the manual authorization requirement.

## 4. Keep test thresholds fixed and verify the detailed results

**Thresholds.** [scorecard.py](../src/bragg_spotiflow/rotated/scorecard.py) applies the frozen cutoffs correctly but also computes and saves `best_on_this_run`. [recount.py](../src/bragg_spotiflow/rotated/recount.py) also searches for a best cutoff during confirmation.

- Optimize real operating thresholds only on Run 1 validation for each deployed pipeline, seed and view. Raw and refined lists and every matching radius share those cutoffs. In Run 2 require the frozen values, equal-recall targets and single FCU-Net recipe. Remove test-optimal cutoff searches and exports from both scoring paths. Keep matched-rate curves, AP, IR-AP and reporting of realized rates.
- Make the synthetic confirmation fail if either cutoff optimizer or a recipe sweep is called. Verify that changing synthetic test scores changes realized performance while the operating thresholds remain fixed. Check that an absent threshold blocks confirmation.

**Independent recount.** The current checker reproduces the main results and several flow effects. Extend it to compare the actual detailed tables exported by [evaluate.py](../src/bragg_spotiflow/rotated/evaluate.py). Reuse the independent matching pass and frozen references. Avoid calling the production table builders to generate expected values.

- Compare matched reference identities and distances as well as detection status. Reconstruct `flow.parquet` for 0.5, 1 and 2 px at the shared real cutoff, including gained, lost and retained sites, switches, fallbacks, same-candidate localization changes and pair gains and losses. Keep unresolved matching at 2 px.
- Verify `pair_rescues.parquet` against the corresponding Spotiflow seed, with both hits within the smaller of 2 px and half the pair separation. Check the existing separation groups, especially 2.5 to under 4 px, view and angle, denominators, rescues and losses. Preserve the visibility and candidate-availability breakdowns in Section 6.5. Check the reported close-pair flow effect at 50 FP/frame as well.
- Check keys, missing or duplicate rows, integer counts, supported estimates and undefined cells. Document numerical tolerances. Use small synthetic examples including a switched match and a rescued pair. Deliberately corrupt individual values to prove the independent checker catches each discrepancy even when a file integrity check alone would pass. Block a successful report on disagreement. Keep this CPU-only within the existing scoring step.

## 5. Verify the manual launch and finish the handoff

Use [NERSC queue limits](https://docs.nersc.gov/jobs/policy/) and [interactive job guidance](https://docs.nersc.gov/jobs/interactive/) with site checks. Retain the fast interactive option where supported. Check how the allocation is obtained, how the job ID, GPU request, deadline and exit status reach the runner, and which signal settings are actually applied when a script is run via Bash. Do not rely on batch directives alone in that path.

- Exercise the first deadline, saved checkpoint, exit 75, accounting delay, new reservation, second session and final CPU evaluation with a simulated scheduler and synthetic fits. Verify exact continuation, no duplicate charge or repeated work and no automatic restart on a different failure. Distinguish simulation from site execution.
- Check the existing `GPU_QOS=shared CPU_QOS=regular` batch option as a single-GPU-allocation alternative. Use dry runs and supported non-submitting preflight checks only. If the interactive path cannot be verified, recommend the supported batch path. Preserve one A100 and the one-node, 60-minute ceiling per CPU stage. Update CPU estimates for the extended recount.
- Reconcile the pending results. The reviewed commit listed 16 pending tests. Five GPU tests were subsequently reported passed, leaving eight end-to-end and three Round 7 miniature tests to confirm. Use actual logs and rerun affected tests on the corrected code. Include both synthetic modes, new regressions, write guards and launcher checks. Identify previous results, skipped tests and any remaining limits separately. Never infer a pass from an earlier count.
- Update the preflight and status records with concise evidence. Commit and push only relevant changes to `round-b`, verify the remote SHA and preserve unrelated work. Return **READY** or **HOLD**, the evidence for each correction, final test counts, estimated budget for both runs and any remaining material risk. If ready, give Iman **one exact manual Run 1 command** and a short recovery instruction. Leave Run 2 locked. Submit nothing.
