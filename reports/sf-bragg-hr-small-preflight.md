# Spotiflow U-Net, HRFormer-Small, HRVMamba-Small: checks before the first fit (2026-12-31)

For the PI and the reviewers of branch `round-b`. The study trains three networks once each, with seed 0. They differ only in the backbone; heatmap heads,
flow head, angle input, labels, loss, optimizer and frame order are the same. **No fit exists.** The preparation ran on the real data, and the first GPU job stopped at a numerical check. This page
shows that the code works. It says nothing about which network is better.

**Assessment: READY FOR MANUAL LAUNCH, once the PI decides.** The cause of the stop is found and corrected in commit `3c8d92f`, and the check stage now passes on a GPU. Memory, speed and BF16 are
still unmeasured. They are measured first inside the job, before any time goes into a fit. The one exception is the final batch check, which needs the finished fits (see *Known limits*, 1).

Briefs: `prompts/Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md` (commit `e4f9c82`), `prompts/Spotiflow_HR_Small_Revision_2.md` (commit `1186e66`) and
`prompts/Spotiflow_HR_Small_Revision_3.md` (commit `4c64e71`). Experiment: `sf-bragg-hr-small-s0-v1`. Usage: README, *HR Small study*. Status and next step: first section of `STATUS.md`.

## Correction after the first GPU job (2026-12-31)

The PI started the study on `1993133`. The preparation finished (job 64265047, 16 min). The GPU job 64265332 ended after 2 min with exit 76, because one of 31 numerical checks failed. No fit began;
0.03 GPU-hours were charged.

| | |
|---|---|
| Failed check | DCNv4 on 3 images of 9 x 16 pixels, 128 channels: relative forward error 0.64, limit 1e-4 |
| Cause | The kernel works in blocks of pixels. `operators.py` searched the block size with the pixels of the whole batch (432), as the reference does, and got 27. One block then ran across images 1 and 2 (144 pixels each). The kernel takes the image from the first pixel of a block, so 27 of 432 pixels read the wrong image |
| Evidence | A CPU imitation of this index arithmetic gives 0.6414979, the job logged 0.6414976. The old block size on the GPU of the login node gives the logged value to the last digit |
| Correction | The search uses the pixels of one image, forward and backward. The backward pass had the same fault on other shapes (2 x 7 x 5: error 0.88), which the checks do not contain |
| Effect on the study | None on its numbers. On all grids of the three networks (inputs of 256, 128 and 32 px, batches of 1 to 64) the block sizes are the same as before, and a block always fits into one image |
| Unchanged | kernel sources and binaries, all checks and tolerances, networks, data, seed, loss, decision rule, budget |

- **Now.** The whole check stage passes on the GPU of the login node: 31 of 31. The next job runs it again on its own GPU.
- **Tests.** Two new tests: no block runs across two images (they fail on `1993133` for three shapes), and the blocks on the grids of the networks do not depend on the batch.
  On `3c8d92f` all 726 tests of this study and all 14 end-to-end tests pass. Tests of earlier studies were not repeated: none of their files changed. Details: `tests_revision4.txt`.
- **Before the next GPU job** the protocol is frozen again, because it covers this file. The launch command does this by itself. All data steps stay valid.
- **Records of the stopped job.** Values of all checks: `gpu_checks_job_64265332.json`. Its protocol, source snapshot and receipts are kept in `logs/stopped_64265332/` of the run.
- **For the PI to correct:** the study keeps its ID, because no fit exists and nothing scientific changed.

## Revision 3: three corrections

Compared with `05741d2`. Networks, seed, data, loss, angle input, tolerances, decision rule and the limit of 7 GPU-hours are as before. There is no new fit and no new GPU request.
Each defect was first reproduced with a focused test on the sources of `05741d2`.

| Correction | Example | Before (`05741d2`) | Now |
|---|---|---|---|
| 1. The final models must predict in batches what they predict frame by frame | HRFormer-Small differs by 0.05 in the logits (root mean square, limit 0.005); the other two agree | GPU job ends with success, the launcher asks for the evaluation | GPU job ends with exit 76: `hrformer_s: logit_rms 0.05 (above the limit; limit 0.005)`. Launcher, evaluation, freeze and report refuse with this reason |
| 2. Several partners are compared at the same displaced positions | partners hit positions 1-4 and 1-4 | all 25%, at least one 75% | 50%, 50% |
| | 1-4 and 5-8 | 25%, 75% | 0%, 100% |
| | 1-4 and 3-6 | 25%, 75% | 25%, 75% |
| 3. A BF16 comparison must come from the last update of the warm-up | all metrics pass, but the update is number 0 at 1e-5, or neither is recorded | BF16 is chosen | BF16 is excluded, the affordable FP32 schedule is taken; a locked BF16 schedule is refused before a GPU request |

**1. Final batch check** (`agreement.py`; tests `agreement`, `study`)

- All three systems need a finite root mean square difference of logits and of flow between 0 and 0.005, unrounded; equality passes. Largest differences and equal maxima are only reported.
- `accounting/batch_agreement.json` is written in one step, passed or not: values, limits, failures, batch, frame IDs, checkpoint and statistics of each model, code. Every later step judges the
  numbers again and compares the rest with the present study. Evidence of other models, statistics, batches, frames, limits or code is refused.
- A failure keeps fits and predictions, blocks selection, freeze and report, shows in `status`, and the unchanged command starts no job. A check that was cut off has left no file and runs again.
- At batch 1 the check is called *repeat at batch 1*, because it then says nothing about batches.

**2. Local control of the inspection** (`unmatched.py`; tests `unmatched`, `study`)

- Every partner keeps one byte for its hits and one for its valid positions among the eight at 6 px. Partners are fixed at the detection itself. A joint rate counts only positions that are valid for
  all of them. With one partner both joint rates are its own. Without a partner or a shared position there is no control, never a zero.
- The report shows agreement and control over the same detections, how many have one or two partners and how many have a control. It says *local control* instead of *chance*. The control cannot
  establish the physical origin of a detection.
- The inspection still runs after the frozen decision. All other files of the study stay byte for byte the same.

**3. Update of the BF16 comparison** (`plan.py`; tests `plan`, `probe`)

- Index 499 and rate 1e-4 are derived from the frozen schedule and the learning-rate function of the fits. Short synthetic schedules get their own pair. Both fields are checked in the row of
  every system, when a schedule is chosen and when a locked one is loaded. Copies that agree with each other do not make a wrong value right.

### Choices made here, for the PI to correct

- **A failed final check stays closed until someone decides**, like a value that is not finite, also after a change of code. To repeat it after a decision, move `accounting/batch_agreement.json` away; the
  launch command then runs only this unit again.
- **The launcher names a lasting stop also when only CPU work is left.** Before, it looked for one only if GPU work was missing.
- **The learning rate must match to the last digit.** Both sides come from the same function, and JSON keeps all digits.
- **Compared frames.** One full batch and one of half the size, from the fixed frames of the latency measurement, as before.

## Tests of revision 3

CPU of a login node, synthetic data, no GPU visible. Tested snapshot: commit `16f28eb`. Only part of the end-to-end study ran on it directly; everything else ran on `6a2860d`, which has the
same `src/`, `configs/` and `slurm/` and differs in one end-to-end test. BF16 fits and the scheduler are simulated, as before.

| Group | Result |
|---|---|
| Tests of this study: agreement 70 (new), calibration 14, data 25, launcher 68, loss 16, models 29, operators 43, plan 146, predict 15, probe 91, recount 67, rules 84, training 30, unmatched 22 | 720 passed, none failed |
| The whole study on synthetic patterns, `test_hr_small_study.py`: too small balance, signal, end of an allocation, crash and resume with the real scripts, a final model that depends on its batch, inspection, report | 14 passed in three parts |
| Tests of the earlier studies, 58 files, `-m "not slow and not gpu and not data"` | 1,273 passed, none failed, 5 skipped because they need a GPU |
| `status`, `compare --dry-run`, `compare --preflight` at the site | Slurm accepts all three requests; nothing was submitted or recorded |
| `ruff check` on the files of the study, `bash -n` on the launcher | pass |

Results per file and all commands: `sf-bragg-hr-small-preflight/tests_revision3.txt`.

**Repeated runs.** At first too many groups ran at once and filled the 30 GiB that a login node allows per user. The memory guard then paused synthetic GPU jobs, or the system ended a test
process. These runs do not count and were repeated with fewer groups at once. On `6a2860d` one new end-to-end test failed because of a mistake in the test; `16f28eb` corrects it.

**Not run:** any code of this study on a GPU, any real frame, the full data size, a real Slurm job, and the tests of earlier studies marked `gpu`, `slow` or `data`. The networks of real width and
depth were last tried on `161887c`; their code did not change. **BF16 is still likely to be refused**, for the reasons in *History: tests of revision 2*.

## Revision 2: what changed and where it is tested

Brief: `prompts/Spotiflow_HR_Small_Revision_2.md` (commit `1186e66`); compared with `e646647`. The three fits, data, seed, frame order, loss, heads, matching, cutoffs and the primary number are as
before. Nothing had been trained under the earlier version, so the experiment keeps its ID. Receipts of the earlier code or settings are refused.

| Request | Now | Tested by (`tests/test_hr_small_*.py`, synthetic, CPU) |
|---|---|---|
| Limit of 7 GPU-hours for everything | 25,200 s in the configuration, launcher, direct runner and resume; a higher value is refused, a lower one is allowed; earlier charges count | `launcher`, `plan`, `probe` |
| Costs before training | `status` and the report show, per network, seconds per update of 16 frames, batch, memory, precision and the hours of the whole study for 10, 18 and 22 passes, and the missing hours if 10 do not fit | `plan`, `launcher` |
| Warm-up | 1e-5 at update 0, 1e-4 at 499, then a cosine to 1e-6 at the last one; schedule and position are saved and compared on resuming | `training`: end points for 10, 14, 18 and 22 passes, exact restart inside and after the warm-up |
| Diagnostics of the training | updates 0, 25, 250, 499 and the last one of every pass: learning rate, loss terms, gradient and weight norms, background with weight 11, logits within 0.05 of 0.01; coverage of the targets above 0.99 on the 480 fixed training frames | `training`: counts by hand and over split updates; `data` |
| New statistics of batch normalization | 480 training frames, 80 per view and angle, frozen before the fits; estimated on a copy of the final model; used by every final list, diagnostic, batch check and latency; compared with the training statistics on the small validation panel | `calibration`: known values, repeat, earlier buffers, random layers off, unchanged checkpoint and random state, damaged, missing or foreign files; `study`: a lost file comes back identical |
| Values that are not finite | the fit stops before the optimizer step, a lasting record names update, frames and quantity, and no command goes on | `training`, `launcher` |
| Visible, weak and undefined sites; contributions | recall and differences by disk contrast, also in the weakest quarter; contributions over all sites add up to the primary difference | `rules`, `recount` |
| Localization, ignored detections, angles | 1 and 0.5 px, close pairs, signed errors, retained hits; ignored detections charged as errors; every view and angle at the common cutoff and at 50 of its own | `rules`, `recount` |
| Decision | gain of 2 points and four guards; an uncertain change of the bright false positives gives *promising but inconclusive*; loss not excluded and loss shown are different words; a gain of 3 points with a loss of 2 at weak sites no longer qualifies | `rules`; every state is derived again in `recount` |
| Bright detections without a site | A8 candidate and class at the place, agreement of other networks and angles against a local control (corrected in revision 3) and found sites, disk contrast, trends with thickness and distance, examples | `unmatched`; `study`: no other file changes |

## Choices made here, for the PI to correct

- **Order.** The inspection of bright detections runs after recount and freeze, so it cannot reach a decision.
- **Statistics.** The new variance is the mean of the batch variances (PyTorch, `momentum=None`), as in training. The panel is evaluated in FP32 in the largest safe
  prediction batch that divides 480, also after a BF16 fit.
- **Short warm-up for synthetic fits only.** At most a quarter of the updates. Every allowed schedule has more than 10,000 updates and gets all 500.
- **Learning rates of the measurements before the fits.** The throwaway updates of the timing have the rates of the first updates of every schedule; these do not depend on the
  number of passes. The one update that compares BF16 with FP32 has the full rate of 1e-4 (index 499). Its starting state comes from those few updates, not from a trained network.
- **Bright false positives.** An interval that touches zero from below clears the guard. Agreement with another list means a detection within 1 px; the local control is measured 6 px away.
- **Other angles** are compared only if view, depth and label grid agree and the position is valid at both. Everything else is counted as unavailable.

## History: tests of revision 2

CPU of a login node, synthetic data, commit `161887c5b32139191b009a15bc20e20f6637297d`. A guard refuses every write outside the temporary folder of the tests. BF16 fits and the scheduler
are simulated: the autocast of the CPU and a fake `srun` stand in for the real ones.

| Group | Result |
|---|---|
| Tests of this study: calibration 14, data 25, launcher 68, loss 16, models 29, operators 43, plan 37, predict 15, probe 79, recount 67, rules 84, training 30, unmatched 14 | 521 passed, none failed |
| The whole study on synthetic patterns, `test_hr_small_study.py`: too small balance, signal, end of an allocation, crash and resume with the real scripts, new statistics, inspection, report | 13 passed, 35 min in three parallel parts |
| Networks of real width and depth: check stage at 32 px, four updates at 128 px, new batch statistics at 64 px | passed for all three: gradients finite, every sampling and scan parameter moved, repeated statistics equal, weights unchanged; at most 15.0 GiB of memory |
| Compiled operators | the stored build belongs to the present sources, compiler and PyTorch; it was not run on a GPU |
| Tests of the earlier studies on `7c12768`, 58 files, `-m "not slow and not gpu and not data"` | 1,278 passed, none failed, none skipped. Five of them, in `test_rotated_models.py`, ran on the shared A100 of the login node; they test the rotated study and no code of this one |
| `status`, `compare --dry-run`, `compare --preflight` at the site | Slurm accepts all three requests; nothing was submitted or recorded |

Command per file: `PYTHONPATH=src python -m pytest -p no:cacheprovider -q tests/test_hr_small_<name>.py`. Results per file: `sf-bragg-hr-small-preflight/tests_revision2.txt`.

**One failure on the way.** On `7c12768` one of the 13 end-to-end tests failed, because the test named the folder of the receipts wrongly. `161887c` corrects that line and changes nothing else. All
tests of this study then ran again on `161887c`.

**Not run:** any code of this study on a GPU, any real frame, the full data size, and the tests of earlier studies marked `gpu`, `slow` or `data`. These include three whole files:
`test_rotated_study.py`, `test_round7_miniature.py` and `test_round2_gpu.py`. No source file of an earlier study changed, and none of them imports code of this study.

**BF16 is still likely to be refused.** The small CPU experiment of the first version, repeated with the new learning rates, stays outside the unchanged limits in all 12 BF16 runs: gradient
cosine 0.15 to 0.60 (U-Net), 0.80 to 0.95 (HRFormer) and 0.65 to 0.80 (HRVMamba) against 0.98. HRFormer is further away than before (0.94 to 0.98). A likely reason is the warm-up: the compared state is
now closer to the random start. FP32 with noise of the size of BF16 rounding fails as well, and FP32 against FP32 differs by nothing. If the real networks behave the same way, FP32 must reach 10
passes within 7 GPU-hours, or the study stops before training. Values: `precision_cpu_revision2.csv`.

## History: corrections after the second review

This section and the next two describe commit `8464b6c`. The limit of 8 GPU-hours named there is replaced by 7.

Review of `2a7c742`: `prompts/Spotiflow_HR_Small_Review_2a7c742.md` on branch `hr-small-review-request`. Models, data, seed, loss, thresholds, tolerances and budget are unchanged.

| Point of the review | Now | Tested by (`tests/test_hr_small_*.py`) |
|---|---|---|
| 1. A lower project balance read after the CPU preparation was forgotten when the next session was requested | At every look the launcher keeps the lowest balance seen so far, less what the study was charged since, and compares it with a fresh reading. The 300 s that are never requested come off once, at the end. The example of the review now gives 85 min instead of 93 | `launcher`: the reviewer's case, extended to six orders of stale, unknown, lower and higher readings; a saved plan that fits is cut to 5,100 s, one that does not fit is refused before the second request |
| 2. The check of a saved BF16 comparison ignored part of its record | The comparison must state FP32 and BF16 in this order, one update of different training frames, the strict mode of the chosen policy and the configured limits, besides the earlier checks per network. The frames must equal those in the frozen schedule, which now lists them. Anything missing or malformed is a reason and never an exception | `plan`: every field missing or replaced by 13 other values. `probe`: 22 kinds of bad evidence, each in planning and on resume |
| On resume, plan, schedule file and comparison must agree | A chosen schedule is locked. Its record must equal `schedule_choice.json`, and its policy, prices and comparison those in `timing.json`. Otherwise a running job stops before the next fit, and a new launch command refuses before any request. Once a fit exists, no other schedule is chosen, even if a file is lost | `probe`: eight kinds of damage, for BF16 and FP32; no fit starts, nothing is measured again, no file changes |
| Reasons rounded 0.97999 to 0.98 | A value is printed with as many digits as it takes to tell it from its limit | `plan` |

Run on the sources of `2a7c742`, 33 of these new test cases fail because of its behavior; two more cannot run there because a function got a new argument. The balance is kept within one run of the launch command; a new command starts from a fresh reading.

## History: corrections after the first review

Review of `2612576`: `prompts/Spotiflow_HR_Small_Prelaunch_Review_2612576.md`. The design of the study, all numerical tolerances and the minimum of 10 passes are unchanged.

| Point of the review | Now | Tested by (`tests/test_hr_small_*.py`) |
|---|---|---|
| 1. BF16 could be chosen without a comparison with FP32 | BF16 needs a saved comparison that passes for all three networks, from the same weights, optimizer state and frames. It is judged again from its numbers when a schedule is chosen and when a job resumes. Without a state trained in FP32, BF16 is not available. If the comparison runs out of memory, a smaller common batch is tried, and the measured FP32 plan stays valid | `probe`: no FP32 state, missing network, failed network, memory-saving reference, memory failure, valid BF16. Each test checks which fits start |
| 2. A NaN could disappear in a maximum | Every reference, output, gradient and repeat is checked first. A failure names the check, the input or head, its shape and the trial. Throwaway updates check all gradients before the optimizer. After four updates the offsets, modulation weights and scan parameters of all blocks must have moved. A failure is stored and stops the study as before | `probe`: NaN and infinity in a later gradient, in the second repetition and in heatmap 2; a reference of exact zeros passes |
| 3. A crash between checkpoint and record could lose the fit | Every state gets its own file. `resume.json` names the valid one and is replaced in one step after the state and its hash are on the disk. Only then the old state is deleted | `training`: end of the process at four points of a save, also of the first one; the finished weights equal those of an undisturbed fit. A damaged file is refused |
| 4. The job did not know the balance of the project | The launcher asks for it again right before the GPU request and hands it to the job. Planner and pace check use the smaller of the two balances. The time limit of a session stays separate. If only the project is short, the measurement is kept and the study is not closed | `launcher`, `probe`: one project hour and eight study hours; balance that falls during the preparation; charges posted late count once |
| 5. Latency with decoding was extrapolated from two frames | Every frame of the batch is decoded inside the measured time. Batch 1 has its own columns | `predict`: 1, 8 and 32 calls of the decoder per repeat |
| 6. License texts were missing | OpenGVLab MIT and Apache 2.0 texts added, the four locally changed files marked, all files compared with their origin, no NOTICE file found upstream. The operators were built again from the new sources (`39e2e3eae5b6e85b`) | `operators`, `csrc/README.md` |

The tests of these corrections found one more defect: **the two precisions did not start from the same optimizer state.** PyTorch keeps loaded optimizer tensors without a copy where it can. On a GPU this
concerns the step counter, so BF16 would have started one step later than FP32. Now every run gets a copy.

**Rules chosen here.** If a reference is exactly zero, the plain difference is compared with the same tolerance. The balance of an unattended batch chain is the one at submission,
because nothing runs between its jobs.

## History: BF16 may be refused although it works

Measured on `8464b6c`, with a cosine from the first update on. The tolerances and the comparison are unchanged; its one update now has the full learning rate of the warm-up.

**These are small CPU experiments, not the check of the job.** They use the small networks of the tests (32 and 64 px, two synthetic frames, state after four updates). The check that counts uses the
real networks, 256 px, 16 real training frames and an A100. It is pending.

Each cell gives the smallest and largest value of four runs (two frame sizes, 2 and 3 CPU threads). Limits: output 0.05, loss 0.01, gradient 0.15, cosine 0.98, update 0.35.

| Network | Second run | Output | Loss | Gradient error | Cosine | Update | Within all limits |
|---|---|---:|---:|---:|---:|---:|---:|
| U-Net | FP32 again (control) | 0 | 0 | 0 | 1 | 0 | 4 of 4 |
| | BF16 | 0.0038 to 0.0051 | 0.0038 to 0.0121 | 0.881 to 1.140 | 0.3178 to 0.5892 | 0.605 to 0.705 | 0 of 4 |
| | FP32 with noise | 0.0017 to 0.0022 | 0.0002 to 0.0081 | 0.708 to 1.015 | 0.5107 to 0.7521 | 0.499 to 0.579 | 0 of 4 |
| HRFormer-Small | FP32 again (control) | 0 | 0 | 0 | 1 | 0 | 4 of 4 |
| | BF16 | 0.0011 to 0.0016 | 0.0076 to 0.0098 | 0.204 to 0.333 | 0.9434 to 0.9791 | 0.078 to 0.091 | 0 of 4 |
| | FP32 with noise | 0.0009 | 0.0003 to 0.0012 | 0.095 to 0.221 | 0.9752 to 0.9956 | 0.067 to 0.078 | 1 of 4 |
| HRVMamba-Small | FP32 again (control) | 0 | 0 | 0 | 1 | 0 | 4 of 4 |
| | BF16 | 0.0014 to 0.0016 | 0.0009 to 0.0105 | 0.477 to 0.688 | 0.7786 to 0.8889 | 0.088 to 0.132 | 0 of 4 |
| | FP32 with noise | 0.0009 | 0.0003 to 0.0045 | 0.352 to 0.477 | 0.8881 to 0.9368 | 0.060 to 0.088 | 0 of 4 |

- **The comparison itself is exact.** FP32 against FP32 differs by nothing in all runs, with and without the memory-saving mode. This mode does not change the BF16 numbers either.
- **The gradients of these small networks are sensitive to rounding.** FP32 with noise of the size of BF16 rounding (2^-9 on every convolution and linear output) exceeds the limits in 11 of 12 runs. The
  number of CPU threads alone, which changes the order of sums in the four updates before, moves the BF16 cosine of HRFormer at 64 px from 0.9791 to 0.9434. BF16 is always further from FP32 than the noise is, so
  the noise does not explain the whole difference. The experiment does not isolate the cause.
- **The limit on the gradient error is the strict one.** An error of at most 15% needs a cosine of at least 0.98869, more than the limit of 0.98 (calculation of the reviewer).
- **Consequence for the launch.** If the real networks behave like this, BF16 is refused, and FP32 must reach 10 passes alone or the study stops before training. This is the safe outcome.
  Only the GPU job can tell.

All values: `sf-bragg-hr-small-preflight/precision_cpu.csv`; script and command: `precision_cpu.py` beside it.

## Known limits, most important first

1. **The final batch check comes after the fits.** If one final model misses 0.005, up to 7 GPU-hours are spent and there is no verdict. Before the fits the same limits are applied to
   briefly trained weights, so only a change through training can cause this. The brief keeps the limits. How to go on would be a decision of the PI.
2. **The study may stop without a comparison.** Nobody has timed the two Small networks at 256 x 256 pixels on an A100. The job measures them. If 10 passes for all
   three do not fit into 7 GPU-hours, or into what the project has left, it ends before the first fit and reports how many hours would be missing. There is no forecast.
3. **The physical batch may be small.** All three networks use the largest batch that the most memory-hungry one can train with. Gradients still add up to 16 frames
   per update, but batch normalization sees only the physical batch. The report states the batch and warns if it is 1 or 2. The new statistics after a fit correct the running averages
   for prediction. They cannot undo the noise that small batches put into the gradients.
4. **One training run per network.** The intervals describe the choice of validation families for these fitted weights. How much another training run would differ
   is unknown.
5. **The compiled kernels are checked on a GPU, but not in training at full size.** On `3c8d92f` they agree with the 64-bit calculation on every grid of the networks. Their speed and memory with real
   batches are the next measurement of the job.
6. **Repeated fits of HRVMamba need not be bitwise equal.** The backward pass of its deformable convolution adds with atomic operations. The job measures the size of the effect.
7. **Reused validation families.** They were seen in earlier rounds. The result is exploratory, on simulated data only.

## From the papers to the code

Pinned sources: HRFormer `1245b88`, HRVMamba `7222bc4`, VMamba `2ed52ea` (selective scan kernel). Modules below `src/bragg_spotiflow/hr_small/`.

### Adaptations made on purpose

| Published | Here | Why | Code |
|---|---|---|---|
| Three input channels | one | CBED has one | `layers.HRBackbone` |
| Stem with two stride-2 convolutions, so 1/4 resolution | both with stride 1, so the finest branch keeps 256 x 256 | centers must be found on the native grid | `layers.HRBackbone` |
| Pose code returns the finest branch only | all four branches after the last fusion | four heatmap heads need them | `layers.HRBackbone.forward` |
| Pose head | 1 x 1 convolution, BatchNorm and ReLU per branch (32, 32, 64, 128 channels), then the four Spotiflow heads and the flow head | same heads for all three networks | `layers.HRBackbone`, `models.Heads` |
| No angle input | FiLM at three places: entry of the 256 and the 128 branch, finest output | same as in the U-Net | `layers.ConvNorm`, `models.HRDetector` |
| Relative position bias is commented out in the pinned pose code of HRFormer | switched on | required by the brief, part of the paper | `hrformer.WindowAttention` |
| Attention also reads the zero padding at the border | padded keys are masked | 256, 128, 64 and 32 are no multiples of 7 | `hrformer._excluded` |
| HRVMamba passes a grid to a DCNv4 module that expects a flat sequence and a shape | the kernel receives the true height and width | no geometry is guessed from the number of tokens | `operators.deform` |
| Compiled cross scan and merge | the same orders by PyTorch permutations; the recurrence itself is compiled | fewer kernels to build; tested on non-square grids | `hrvmamba.cross_scan`, `cross_merge` |
| Bilinear resizing by `F.interpolate` | the same weights as two matrix products | its backward pass is deterministic | `layers.upsample` |
| DCNv4 in the type of its input | DCNv4 and scan always in FP32 | the published DCNv4 backward writes FP32 into a buffer of the input type | `operators.py` |
| Weight decay 0.01 except on the position bias table; HRVMamba also marks two scan parameters as exempt | 0.01 on every parameter | the brief asks for it, one rule for all three networks | `training.py` |
| ImageNet weights, augmentation, pose loss, flip test | none | excluded by the brief | |

### Kept as published

| Part | Setting | Code |
|---|---|---|
| Stages | modules 1, 1, 4, 2; two blocks per branch; widths 32, 64, 128, 256; seven fusions; 44 blocks (14, 14, 12, 4 by resolution) | `layers.py` |
| Fusion | 1 x 1, BatchNorm, one direct resize; downwards depthwise 3 x 3 with stride 2 and 1 x 1; sum, ReLU | `layers.Fuse` |
| HRFormer block | 7 x 7 windows, 1, 2, 4, 8 heads, no shift; feed-forward part 4x with a 3 x 3 depthwise convolution on the whole grid | `hrformer.py` |
| HRVMamba block | depthwise 3, 5, 7, 9 with channel shuffle; DCNv4 on 2C channels in 2, 4, 8, 16 groups; SiLU; four scans with one state; feed-forward part 2x | `hrvmamba.py` |
| Initial values | convolutions normal with 0.001; DCNv4 offsets and weights zero, also after the global initialization; scan states as in VMamba | `layers.initialize`, `hrvmamba.py` |

### Regularization that is really active

| | U-Net | HRFormer-Small | HRVMamba-Small |
|---|---|---|---|
| Drop path | none | 0 to 0.1 over 14 positions | 0 to 0.1 over 14 positions |
| Dropout | none | none | 0.1 after the state-space layer and twice in the feed-forward part |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Learning rate | 1e-5 to 1e-4 over 500 updates, cosine to 1e-6 | the same | the same |
| BatchNorm | eps 1e-5, momentum 0.1 | the same | the same |
| Augmentation, early stopping, averaging of weights | none | none | none |

### Size

| | U-Net | HRFormer-Small | HRVMamba-Small |
|---|---:|---:|---:|
| Trainable parameters | 10,072,835 | 8,580,365 | 13,119,251 |
| Used for prediction | 9,491,331 | 7,998,861 | 12,537,747 |

The difference between the two rows are the three coarse heatmap heads, which only train the shared features. Heads, angle encoder and FiLM layers have the same shapes and
the same initial numbers in all three.

## Checks inside the GPU job

The first four rows passed on the GPU of the login node (`3c8d92f`) and run again in the job. The other rows are pending.

All but the last run before any fit. If one fails, the job ends with exit code 76, the reason is stored, and the same command refuses to spend GPU time until code or settings change. A value
that is not finite is always a failure. In BF16 it only rules out BF16.

| Check | Tolerance |
|---|---|
| DCNv4, selective scan, window attention and resizing against a 64-bit calculation, up to 256 x 256 | 1e-4 forward, 1e-3 gradients |
| Two backward passes of the same input | 1e-4 |
| Whole network on GPU and CPU with equal weights | 1e-2 |
| Four updates of each network at 128 px | all gradients finite; every sampling and scan parameter moves |
| Largest common training batch of 16, 8, 4, 2, 1, on the 32 most crowded training frames | 4 GB of the GPU stay free |
| Predictions in the common batch against one frame at a time | 5e-3 |
| BF16 against FP32 for all three networks, only if FP32 trained and does not reach 18 passes | cosine of the gradients at least 0.98; output 0.05, loss 0.01, gradient 0.15, update 0.35 |
| Time of complete updates, end of a pass, predictions, latency | then the largest of 22, 21, ..., 10 passes that fits with 20% margin |
| After the fits: predictions of the three final models in the common batch against one frame at a time | 5e-3 for logits and for flow, all three; otherwise no result |

## Budget

- **Ceiling: 7.00 GPU-hours**, on a ledger of this study's own, with 0.03 used by the stopped job. The second revision lowered it from 8. The PI confirmed on 2026-12-30 that this study has its
  own budget. The ledger of Round B (6.61 of 8.00 h charged) is only read and shown. `--gpu-hours` can set a lower limit, never a higher one.
- **Project balance** on 2026-12-30: 342 GPU-hours left on `m5483_g`, so the ceiling of the study is the lowest limit. The launcher reads the
  balance at the start and again right before every GPU request, keeps the lowest one, never asks for more than the smaller of the two, and hands the balance to the job.
- **Sessions.** One interactive allocation lasts four hours at most. If more is needed, the launcher starts the next session by itself from the saved state.
- **Without a forecast.** Setup, checks and timing are planned with about 0.28 h. This is a planning number, not a measurement.

## History: tests of `8464b6c`

All on the CPU of a login node, with synthetic data. A guard refuses every write outside the temporary folder of the tests.

| Group | Result |
|---|---|
| Tests of this study on `8464b6c`: operators 43, networks 29, loss 16, training 21, prediction 15, planner 29, probe 79, rules 32, launcher 62, data 23, recount 45 | 394 tests passed, none failed |
| The whole study on synthetic patterns on `8464b6c`, `test_hr_small_study.py` | 11 passed, 32 min |
| The check stage of the GPU job on `8464b6c`: networks of real width and depth, 32 px inputs, CPU | passed: seven fusions, 14 + 14 + 12 + 4 blocks, 44 calls of DCNv4, strict deterministic mode; 19 s |
| Four updates of each real network at 128 px on `8464b6c`, CPU | passed for all three: gradients finite, every sampling and scan parameter moved; at most 53 s and 15.9 GiB of memory |
| Tests of the earlier studies, 58 files, run on `2a7c742` | 1,273 passed, none failed, 5 skipped because they need a GPU |

The last correction changed only files of this study, and no test of an earlier study reads them. So the results on `2a7c742` in the last row hold for the final code.

**Not run.** Tests marked `gpu`, `slow` or `data` in the earlier files, because they need a GPU or open the real dataset, and two long end-to-end tests of earlier studies
(`test_rotated_study.py`, `test_round7_miniature.py`). No source file of those studies changed.

Results per file: `sf-bragg-hr-small-preflight/tests.txt`.

What the first brief asked for, and where it is tested:

| Request | Test file `tests/test_hr_small_*.py` |
|---|---|
| Routing, shapes, seven fusions, 44 blocks, flow and heatmap from the same tensor, FiLM places | `models` |
| Kernels against independent small calculations, scan orders, window padding, position bias, resizing | `operators` |
| Loss fixtures, masks, equality with native MS4, split batches | `loss` |
| BatchNorm buffers, recomputation, interruption and exact replay, learning a small pattern | `training` |
| Refused views, roles, paths and changed files; A8 rule | `data` |
| Decoding with the flow example of the brief, small and incomplete batches | `predict` |
| Metric examples of the brief, decision limits, reversed comparisons | `rules` |
| Feasible and impossible schedules, exact limits, BF16 rule | `plan`, `probe` |
| Values that are not finite, evidence for BF16, locked schedule, balance of the project inside the job | `probe` |
| Caps, ledger, sessions, refusals, Slurm options | `launcher` |
| Altered cells, coordinates and brightness that only the recount can notice | `recount`, `study` |
| Too small balance, signal, end of an allocation, crash and replay with the real scripts, repeated command without new GPU time | `study` |

### Defects that these checks found, all corrected

- **The kernel check would have refused correct kernels.** The gradient of a sampling offset jumps where a sample crosses the center of a pixel. Among 1.2 million random samples, 17
  lay so close to one that rounding to 32 bits changed their gradient, and the check compares the largest error. The test input now keeps 0.01 px distance. The tolerances did not
  change. A correct 32-bit calculation now stays 7 times below the forward and 70 times below the gradient tolerance.
- **The angle diagnostic stopped the CPU evaluation** because its frames were stored in the order of their selection.
- **Recomputed blocks moved the running averages of BatchNorm twice.**

## Slurm

Checked at the site on 2026-12-30 with `compare --preflight`, on `8464b6c`, `161887c` and the sources of `16f28eb`; it creates no job. Slurm accepts all three requests. The start times in the table are from the check of `2612576`
on the same day.

| Route | GPU step | CPU steps |
|---|---|---|
| Interactive, the default | `shared_interactive`, 1 A100, up to 4 h per session, starts at once | `shared_interactive`, 128 threads, limit 1 h, starts at once |
| Batch, `GPU_QOS=shared CPU_QOS=regular` | estimated start after 15 h | estimated start after 33 h (`shared`: after 9 days) |

The CPU steps are expected to take 10 to 25 min each, because the same steps of the rotated study did. The preparation of this study took 16 min and
166 GiB at full size (job 64265047); the evaluation has not run yet. The largest memory of the earlier jobs was 217 GiB; half a node gives 238 GiB, and an equal request finished with 212 GiB on 2026-12-28.

## Not checked

- Memory, speed and BF16 on a GPU. Pending until the job runs.
- The HRVMamba repository has no license file. `hrvmamba.py` follows its published pose code but holds no copy of a file. Whether that needs a question to the authors is for the PI.
- During a fit every update checks the loss terms and the largest gradient entry before the optimizer step. Norms of the parts are logged every 250 updates and at the updates named above.
- The full data size in every step after the preparation, a real Slurm limit, and a real change from one session to the next. The last was tested with the real scripts and a simulated scheduler.
- Any scientific hypothesis.

## Where to find what

| Topic | File |
|---|---|
| Settings; everything not named there comes from `configs/round7.yaml` and its chain | `configs/hr_small.yaml` |
| New batch statistics | `normalization.py` |
| Decision rule | `rules.py` |
| A8 candidates and bright detections without a site | `candidates.py`, `unmatched.py` |
| Networks | `layers.py`, `hrformer.py`, `hrvmamba.py`, `models.py` |
| Compiled operators, their origin and licenses | `operators.py`, `csrc/README.md` |
| Data, labels, calibration, frame order, frozen protocol | `prepare.py`, with the guarded readers of `rotated/` |
| Loss, one update, one fit, recovery | `training.py` |
| Checks, timing, choice of the passes, GPU job, ledger | `checks.py`, `timing.py`, `plan.py`, `gpu.py`, `budget.py` |
| Predictions, both positions, angle diagnostic, latency | `predict.py` |
| Final batch check | `agreement.py` |
| Scores, reasons of missed sites, decision | `evaluate.py`, `misses.py` |
| Second implementation of the numbers | `recount.py` |
| Figures, report, launcher | `figures.py`, `report.py`, `launch.py`, `slurm/launch_hr_small.sh` |
| Tests | `tests/test_hr_small_*.py`, `tests/hr_small_helpers.py`, `tests/simulated_hr_slurm.py` |

All modules lie below `src/bragg_spotiflow/hr_small/`.
