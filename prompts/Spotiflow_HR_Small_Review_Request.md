# HR Small study · Request for the VS Code agent

Please publish the **actual implementation and regression tests** for independent review. Send the first accessible code SHA to Iman as soon as possible, even if some tests are still running. A reviewer should be able to inspect the changes, reproduce the CPU checks and distinguish completed checks from pending GPU work.

The [six review items](https://github.com/amdliman/spotiflow/blob/1db800be26565c32554084a7a81f69dd02d94fad/prompts/Spotiflow_HR_Small_Prelaunch_Review_2612576.md) concern [implementation 2612576](https://github.com/amdliman/spotiflow/commit/2612576ff0ae7ba14305721e7d1c37f91ce74ea2). The review-only commit `1db800b` is the comparison base. This request branch is for instructions only. Leave it out of the study history.

## Share the code first

1. If the fixes are already on GitHub, send the full SHA and comparison link now. Skip any duplicate upload.
2. If tests are running, keep them running. Publish the exact source under test, including new files, regression tests, helpers, configuration, launcher, operator changes and notices, on a temporary review branch such as `hr-small-candidate`. Mark it **provisional, tests pending**. Keep the active checkout and its tested inputs unchanged. If a commit in that checkout would interfere with testing, use a separate clean worktree to capture the same changes and verify the files match. Do not overwrite an existing branch.
3. Send the branch, full SHA, GitHub compare link from `1db800b`, completed checks, failures and pending checks immediately. If the tests have finished, use the planned `round-b` push directly. No need for a temporary branch in that case.

## Tie the evidence to the code

Update [the existing preflight report](../reports/sf-bragg-hr-small-preflight.md), its [test record](../reports/sf-bragg-hr-small-preflight/tests.txt) and [status](../reports/STATUS.md) on `round-b`. Identify the tested code SHA independently of any later documentation commit. For each item give source paths and functions, exact regression test names, and observed results including failures. Link existing evidence instead of duplicating it.

| Check | What the reviewer needs to verify |
|---|---|
| BF16 eligibility | All three models require finite passing comparisons. Show decisions for missing, stale, failed, checkpointed and out-of-memory cases. Include FP32 fallback and the stop when 10 matched passes are unaffordable. |
| Invalid numbers | Show that a late NaN or infinity in outputs, gradients, repeats or errors stops the affected check before training. Include a zero-reference control. |
| Checkpoint recovery | Interrupt a save between writes. Show the recovered generation, replay agreement and rejection of corruption. |
| GPU budget | Show how one project hour remaining constrains an eight-hour study in the launcher, planner and running job. Record the response to unavailable accounting and keep session limits separate. |
| Latency | Give observed decode counts at batches 1, 8 and 32. Identify any extrapolated times. |
| Operator sources | Link the license texts, source inventory, local changes and build verification. Distinguish successful compilation from GPU accuracy. |
| Optimizer state | Show that the first comparison cannot mutate the second run's starting AdamW step or moments. Include the FP32 versus FP32 control and any available BF16 or rounding results. Identify the model, fixture, device, batch, checkpoint mode and thresholds for output, loss, gradient, cosine similarity and update. |

Include the commands, relevant software versions, exit codes, pass/fail/skip counts, exclusions and concise sanitized output for the CPU suites, synthetic study, full-size CPU check, operator build and non-submitting Slurm preflight. Label any unmeasured values as pending. If code changes during testing, identify affected results and rerun the affected checks on the final revision.

## Finish without launching

Push the reviewed changes and records to `round-b` as planned. Send Iman the final remote SHA, diff from the provisional version if any, report links and unresolved issues. Preserve the agreed design, tolerances and separate eight-hour ceiling. Do not submit jobs, access real data, change the other checkout, force-push or merge into `main`.

This repository is public. Exclude credentials, private account details, unrelated files, raw datasets, checkpoints, compiled binaries and unsanitized logs.
