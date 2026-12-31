# Spotiflow HR Small | Revision 3 before manual launch

**Assignment for the VS Code coding agent on [amdliman/spotiflow](https://github.com/amdliman/spotiflow), branch `round-b`**

Fix the three findings below, add regression tests, update the preflight record, then **commit, push and verify the tested implementation on GitHub**. Iman will have the pushed code independently reviewed before he launches the study. Leave the actual launch to him.

## Scope and starting point

- Fetch `origin/round-b` in the dedicated `20_spotiflow_roundb` checkout. Include the commit containing this brief and verify ancestry from [the reviewed commit](https://github.com/amdliman/spotiflow/tree/05741d2c3c7b7f09404f58bb568a06853ad5639b) (`05741d2c3c7b7f09404f58bb568a06853ad5639b`). Check for active runs and local changes. Preserve unrelated work, existing outputs, receipts and charges. Leave active studies untouched.
- Follow [Revision 2](Spotiflow_HR_Small_Revision_2.md) except for the three corrections here. Keep the fresh U-Net, HRFormer-Small and HRVMamba-Small, seed 0, native rotated data only, no artificial rotation, A8 labels, matched schedules, FiLM, four heatmaps, flow, weighted loss, BatchNorm recalibration, numerical tolerances and decision criteria.
- Keep the **seven GPU-hour cumulative ceiling**, the 10-pass minimum, and the single resumable manual command. No additional fits or GPU requests. Use CPU and synthetic tests only during development. Do not open real arrays, submit jobs, allocate a GPU, merge into `main` or open a PR.

The findings below came from code inspection and isolated synthetic probes. They establish behavior of the checks and analysis. Actual A100 accuracy, memory and throughput are still unknown.

## 1. Enforce final prediction consistency before accepting results

**Finding.** [The initial batch search](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/timing.py#L218-L231) applies the configured limits. [The final check](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/gpu.py#L337-L357) records the differences without enforcing them. Injecting an RMS error of 0.05 still reached the completion record despite a limit of 0.005.

**Required behavior**

1. Use the existing [batch comparison](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/predict.py#L324-L347) on each final recalibrated model, using the same frame IDs for single-frame and batched inference. Exercise the partial last batch where applicable. If the chosen batch is one, identify the comparison as a repeat at batch one.
2. Require all three systems and valid, finite, nonnegative `logit_rms` and `flow_rms`. Compare unrounded values with [the existing limits](../configs/hr_small.yaml) `checks.batch_logit` and `checks.batch_flow`, currently 0.005 each. Equality passes. Keep maxima and peak overlap as diagnostics. Reject missing or malformed evidence. Bind it to the correct model, calibration, batch and frames.
3. Persist any failure atomically with the system, metric, observed value or missing field, limit, frame IDs and batch. Surface it in `status`. Preserve completed fits and predictions for investigation. Block official selection, freeze and success reporting. An unchanged relaunch must explain the failure without requesting another GPU job. Preserve ordinary crash recovery when the check has yet to finish.
4. Validate the saved evidence on resumption and before [postprocessing](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/evaluate.py#L651-L674), including direct entry. The launcher can reach the CPU stage with no GPU work pending. A GPU-only check would leave that path open. Include the final values and pass status in the successful report.

**Regression tests.** Exercise exact limits, one metric just over the limit, 0.05, NaN, infinity, negative values, absent fields, missing systems and stale records. Inject a failure in one model with the other two passing. Demonstrate that direct postprocessing and resume cannot issue a verdict or silently repeat the failed job. Retain a successful end-to-end case.

## 2. Measure joint agreement at the same displaced positions

**Finding.** The [bright unmatched analysis](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/unmatched.py#L385-L401) multiplies marginal agreement rates. Models share images and angles share a specimen. Their responses can coincide spatially. The product loses that information.

Keep the original eight control positions 6 px away and the 1 px matching tolerance. For each detection, retain a hit flag and validity flag **per offset and partner**, including which offsets are shared. Two eight-bit masks per partner are sufficient. Apply the same logic to other models and sibling angles.

1. Fix the eligible partners at the original detection. Exclude self, missing or misaligned frames and invalid positions using the existing rules. Keep partner identity and the existing outcome labels.
2. For a joint comparison, use only offsets valid in the source and every included partner. At each such offset, compute whether **all** partners hit and whether **at least one** hits. Average each indicator over those common valid offsets. Preserve the individual rates over each partner's own valid offsets.
3. With one eligible partner, both measures reduce to that partner's rate. Label how many partners were available. With no partners, mark the comparison unavailable. With no common valid offsets, leave the control undefined and report its support. Never convert a missing control to zero. When comparing observed and control rates, show them over the same supported detections. Preserve counts of excluded cases.
4. Keep this inspection after the frozen decision. Keep the known-disk overlap diagnostic. Describe the displaced-position rate as a local control. It cannot by itself establish the physical origin of an unmatched feature.

**Required examples for both models and angles.** Each partner hits four of eight valid offsets.

| Control hits for A | Control hits for B | All hit | At least one hits |
|---|---|---:|---:|
| 1, 2, 3, 4 | 1, 2, 3, 4 | 50% | 50% |
| 1, 2, 3, 4 | 5, 6, 7, 8 | 0% | 100% |
| 1, 2, 3, 4 | 3, 4, 5, 6 | 25% | 75% |

Replace the [test that requires multiplication](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/tests/test_hr_small_unmatched.py#L258-L263). Cover partially overlapping validity masks, one or zero available partners, and zero shared valid offsets. Verify that summaries use the correct denominators and the frozen decision and primary scores remain identical.

## 3. Validate the saved BF16 comparison step and learning rate

**Finding.** [The precision probe](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/timing.py#L459-L465) writes `update_index` and `learning_rate`. [The evidence validator](https://github.com/amdliman/spotiflow/blob/05741d2c3c7b7f09404f58bb568a06853ad5639b/src/bragg_spotiflow/hr_small/plan.py#L143-L183) accepted both missing fields and a fabricated index 0 with rate 5.0 when the other metrics passed.

- Keep the full-rate comparison. Derive the expected pair from the frozen schedule and shared learning-rate logic independently of the submitted evidence. Use the probe horizon, the last warm-up index and the rate at that index. Production expects index **499** and rate **1e-4**. Short synthetic schedules have their own expected pair. This index selects the comparison rate. The disposable state has only had the documented probe updates.
- Validate both fields in every system's row when selecting a policy and when loading a locked BF16 plan. Require a true integer index and a finite positive numeric rate matching the expected values. Reject booleans, strings, missing fields and malformed values with a clear reason. Retain all existing checks on precision, optimizer state, frames, strict mode, memory mode and tolerances.
- Before fitting, invalid BF16 evidence excludes BF16. Allow a qualifying FP32 schedule. If neither fits, retain the measured shortfall. For a locked BF16 schedule, reject inconsistent evidence before another GPU request. Do not change precision or reschedule a started fit.

**Regression tests.** Start with a passing comparison. Remove and corrupt each field independently, including a single bad model, wrong but mutually consistent rows, wrong rate at the right index, wrong index at the right rate, nonfinite values and type errors. Verify the valid production and shortened schedules, FP32 fallback, and refusal on resume even when copies of the same bad metadata agree.

## 4. Verification and mandatory GitHub delivery

1. Reproduce each finding with a focused test against the reviewed code where practical. Run the corrected tests, the HR Small CPU suite, the synthetic end-to-end study including interruption and resume, and relevant earlier-study regressions. Update code digests and receipt dependencies where needed. Exercise `status`, `compare --dry-run` and non-submitting `compare --preflight` in the available environment. Document skipped or blocked checks accurately.
2. Commit the implementation and regression tests. Verify that the tested files match that commit. Update the [preflight record](../reports/sf-bragg-hr-small-preflight.md) with the tested SHA, commands, counts and a short before/after example for each fix. Update the status page and any affected usage notes. Rerun affected checks if executable files change. Report GPU and real-data validation as pending.
3. **Push the completed work to `origin/round-b` after this task and every follow-up correction for this study.** Include source, tests, applicable settings and compact evidence. Exclude raw data, private credentials, binaries, caches and checkpoints. Do not force-push. Preserve concurrent changes. Fetch again, verify remote `round-b` equals local HEAD and confirm the published code matches the tested snapshot.
4. **Return the full tested SHA and full final SHA**, links pinned to the final commit for source, tests and preflight, and the GitHub comparison from `05741d2c3c7b7f09404f58bb568a06853ad5639b` to the final SHA. Identify any differences after testing. If pushing or verification fails, report **HOLD**, the local SHA and the exact blocker. A local commit alone does not complete this task.
5. Give Iman a concise readiness assessment, remaining risks, and the manual launch/resume and status commands. **Do not execute the launch.** Stop after verifying GitHub delivery so the independent reviewer can assess the exact code.
