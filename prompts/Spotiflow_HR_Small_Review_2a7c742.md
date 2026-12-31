# HR Small review of `2a7c742`

**Recommendation for Iman — hold the manual launch.** Two cases still need corrections before the first production run. The normal FP32 fallback works in my simulation. Both remaining failures required deliberate test inputs. I saw no evidence of an actual excess charge or a production run using invalid precision.

I reviewed [the 22-file diff](https://github.com/amdliman/spotiflow/compare/1db800be26565c32554084a7a81f69dd02d94fad...2a7c742b1e016a5dd924e57ba75f963e1b064529) with the [six requests](https://github.com/amdliman/spotiflow/blob/1db800be26565c32554084a7a81f69dd02d94fad/prompts/Spotiflow_HR_Small_Prelaunch_Review_2612576.md). The candidate still carries the previous preflight report. The code and tests at [`2a7c742b1e016a5dd924e57ba75f963e1b064529`](https://github.com/amdliman/spotiflow/commit/2a7c742b1e016a5dd924e57ba75f963e1b064529) are the basis of this review.

## 1. Retain the lowest observed project balance across sessions

[The launcher](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/launch.py#L252-L265) remembers the **first** project reading and the study charge at that time. It reads the balance again [after CPU preparation and before another session](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/launch.py#L299-L316). A lower reading after preparation limits the first GPU request but is forgotten when computing the next one. This matters if the project balance is slow to update or temporarily unavailable.

I replayed the interactive launch function with a simulated scheduler and an eight-hour study limit.

| Event | Project GPU-hours |
|---|---:|
| Before CPU preparation | 8.0 |
| Immediately before the first GPU session | 5.5 |
| First GPU session charged to the study | 4.0 |
| Next project reading is either stale or unavailable | 5.5 or unknown |
| Conservative remaining balance before the reserve | **1.5** |

The second command carried `--project-seconds 14400` instead of **5400**. The 300-second reserve leaves **5100 seconds** available. With a simulated saved plan and about 4297 seconds of work left, the second request was **93 minutes**. It should have been capped at **85 minutes**. With a fresh 1.5-hour reading the cap worked. The independent eight-hour study ceiling stayed intact.

**Requested change.** At every balance check retain a conservative remaining balance and the study charge at that check. Subtract only the increase in study charges from the retained balance. Take the smaller of that result and any fresh reading, then update both stored values. Apply the unrequested reserve once, after this calculation. Keep the existing distinction between project credit and the four-hour session limit.

Extend [the session tests](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/tests/test_hr_small_launcher.py#L183-L210) to combine the balance drop during CPU preparation with delayed accounting. The following test fits the existing launcher test file and its simulated Slurm fixture.

```python
@pytest.mark.parametrize("last", [19800.0, None, 5400.0])
def test_lower_project_reading_survives_next_session(s, slurm, here, monkeypatch, last):
    readings = iter([28800.0, 19800.0, last])
    monkeypatch.setattr(L, "project_seconds", lambda *_: next(readings))
    sessions(s, slurm)
    L.launch(s, environment=here)
    second = slurm.sent()[2]
    assert walltime(second) == 5100
    assert second.endswith("--project-seconds 5400")
```

Keep the existing tests for a fresh charge, stable balance and project exhaustion. With a saved plan whose remaining work exceeds the corrected balance, refuse the second request before submission.

## 2. Verify what the saved precision comparison actually tested

[The producer](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/timing.py#L480-L509) records the precision pair, frame positions, numerical settings, comparison batch, checkpoint mode, per-model state identities and scores. [The validator](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/plan.py#L92-L145) checks the scores and several identities but ignores some of that information. The [resume check](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/gpu.py#L52-L61) relies on the same validator.

I changed one field at a time in a synthetic passing comparison. For the resume cases I modified the plan receipt while leaving the saved schedule file unchanged, as in the [existing test](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/tests/test_hr_small_probe.py#L198-L235).

| Injected condition | Candidate behavior | Expected behavior |
|---|---|---|
| Precision pair is `["fp32", "fp32"]` | BF16 selected and resume allowed | Reject BF16 |
| Empty frame list | BF16 selected and resume allowed | Reject BF16 |
| Strict mode differs from the selected policy | Resume allowed | Reject inconsistent evidence |
| Missing model row, failed cosine, NaN, infinity or stale code digest | BF16 rejected during planning | Keep this behavior |
| Missing `rows` key or missing row `system` | Unhandled `KeyError` | Explain the failure and reject BF16 |
| Numeric metric stored as a string | Unhandled `ValueError` while formatting | Explain the failure and reject BF16 |

**Requested change.** Validate a complete FP32 versus BF16 comparison before using it. Check the ordered precision pair, training-frame positions for one effective batch, strict mode, configured limits and the existing per-model checks. Compare against the frozen schedule or its recorded identity where available. On resume, verify the saved plan record agrees with its schedule file and the recorded comparison. Handle malformed fields without exceptions. Continue to judge the metrics against the current frozen tolerances. A valid comparison may use a smaller common batch than the eventual BF16 training batch.

- Before training, fall back to an affordable FP32 plan when comparison evidence fails. If no plan supports 10 matched passes, stop before fitting.
- On resume, reject inconsistent evidence without changing an already locked training policy. Never switch precision partway through a fit.
- Extend `spoiled()` and the parametrization in [the probe tests](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/tests/test_hr_small_probe.py#L198-L235) with these mutations. Update [the planner fixture](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/tests/test_hr_small_plan.py#L50-L56) so valid synthetic evidence includes the expected fields.

## What the reported BF16 results mean

The [two gradient metrics](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/timing.py#L469-L476) use the same nonzero vectors. Let `c` be cosine similarity, `r` the ratio of BF16 to FP32 gradient norms and `e` the relative gradient error. Then `e² = (r − c)² + 1 − c²`. The [15% error limit](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/configs/hr_small.yaml#L61-L62) therefore requires a cosine of at least **0.988686** (rounded). A cosine just below 0.98 already implies a relative error above approximately 19.9%.

Keep all tolerances unchanged. Print enough digits to distinguish a value such as `0.97999` from the limit `0.98`. The current reason rounds both to `0.98`. In the final record include the actual errors, cosine and FP32 control for each network. Distinguish small CPU experiments from the pending full-resolution GPU checks. The noise experiment suggests rounding sensitivity. It does not isolate the cause.

## Checks that held up

| Area | Independent finding |
|---|---|
| [Optimizer state](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/timing.py#L303-L327) | Each load copies the optimizer state. I exercised this with mutable stand-ins for the step and Adam moments. The agent's exact FP32 control is supported by the [test code](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/tests/test_hr_small_probe.py#L241-L308). |
| [Numerical checks](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/checks.py#L173-L187) | Source inspection confirms both trials, references and individual gradients are checked before aggregation. I reproduced rejection of nonfinite scores and fallback on comparison memory failure. |
| [Checkpoint recovery](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/training.py#L347-L395) | With substitute serialization, interruption before the pointer change recovered the prior state. Interruption just after it recovered the new state. Altered checkpoint bytes were rejected. |
| [Latency](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/predict.py#L310-L335) | With a counting decoder and simulated maps, five warm-ups and 30 measured iterations made 35, 280 and 1120 calls for batches 1, 8 and 32. |
| [Source notices](https://github.com/amdliman/spotiflow/blob/2a7c742b1e016a5dd924e57ba75f963e1b064529/src/bragg_spotiflow/hr_small/csrc/README.md) | Both requested license files and the modification notices are present. I ran the source inventory test against all 23 files in that directory. |

**Review scope.** I ran selected Python functions extracted from the pinned source with synthetic inputs, temporary files and stand-ins for unavailable dependencies. PyTorch and the NERSC environment were unavailable here. I did not rerun the full test suites, compile operators, open real data, submit jobs or measure an A100. The regression snippet above is for the coding agent to run in the project environment.

**Return to Iman.** Keep the approved models, rotated data, seed, loss, thresholds and budget. Finish the pending checks, run the regressions and affected checks on the final code, update the preflight and status records, and send the final `round-b` SHA and changes from `2a7c742`. Leave job submission to Iman. Do not merge into `main` or merge this instructions branch.
