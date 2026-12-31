# Spotiflow U-Net, HRFormer-Small, HRVMamba-Small: checks before the first launch (2026-12-30)

For the PI and the reviewers of branch `round-b`. The study trains three networks once each, with seed 0. They differ only in the backbone; heatmap heads,
flow head, angle input, labels, loss, optimizer and frame order are the same. **Nothing was submitted, no fit exists, and no real array was opened.** This page
shows that the code works. It says nothing about which network is better.

**Assessment: READY FOR MANUAL LAUNCH, once the PI decides.** Two independent reviews found six points in `2612576` and two more in `2a7c742`. All eight are corrected and tested; see the next
two sections. The CPU checks passed on the final code, commit `8464b6c`. Everything that needs a GPU is pending and runs first inside the job, before any time goes into a fit.

Brief: `prompts/Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md` (commit `e4f9c82`). Experiment: `sf-bragg-hr-small-s0-v1`. Usage: README, *HR Small study*.
Status and next step: first section of `STATUS.md`.

## Corrections after the second review

Review of `2a7c742`: `prompts/Spotiflow_HR_Small_Review_2a7c742.md` on branch `hr-small-review-request`. Models, data, seed, loss, thresholds, tolerances and budget are unchanged.

| Point of the review | Now | Tested by (`tests/test_hr_small_*.py`) |
|---|---|---|
| 1. A lower project balance read after the CPU preparation was forgotten when the next session was requested | At every look the launcher keeps the lowest balance seen so far, less what the study was charged since, and compares it with a fresh reading. The 300 s that are never requested come off once, at the end. The example of the review now gives 85 min instead of 93 | `launcher`: the reviewer's case, extended to six orders of stale, unknown, lower and higher readings; a saved plan that fits is cut to 5,100 s, one that does not fit is refused before the second request |
| 2. The check of a saved BF16 comparison ignored part of its record | The comparison must state FP32 and BF16 in this order, one update of different training frames, the strict mode of the chosen policy and the configured limits, besides the earlier checks per network. The frames must equal those in the frozen schedule, which now lists them. Anything missing or malformed is a reason and never an exception | `plan`: every field missing or replaced by 13 other values. `probe`: 22 kinds of bad evidence, each in planning and on resume |
| On resume, plan, schedule file and comparison must agree | A chosen schedule is locked. Its record must equal `schedule_choice.json`, and its policy, prices and comparison those in `timing.json`. Otherwise a running job stops before the next fit, and a new launch command refuses before any request. Once a fit exists, no other schedule is chosen, even if a file is lost | `probe`: eight kinds of damage, for BF16 and FP32; no fit starts, nothing is measured again, no file changes |
| Reasons rounded 0.97999 to 0.98 | A value is printed with as many digits as it takes to tell it from its limit | `plan` |

Run on the sources of `2a7c742`, 33 of these new test cases fail because of its behavior; two more cannot run there because a function got a new argument. The balance is kept within one run of the launch command; a new command starts from a fresh reading.

## Corrections after the first review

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

## BF16 may be refused although it works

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

1. **The study may stop without a comparison.** Nobody has timed the two Small networks at 256 x 256 pixels on an A100. The job measures them. If 10 passes for all
   three do not fit into 8 GPU-hours, or into what the project has left, it ends before the first fit and reports how many hours would be missing. There is no forecast.
2. **The physical batch may be small.** All three networks use the largest batch that the most memory-hungry one can train with. Gradients still add up to 16 frames
   per update, but batch normalization sees only the physical batch. The report states the batch and this limit.
3. **One training run per network.** The intervals describe the choice of validation families for these fitted weights. How much another training run would differ
   is unknown.
4. **The compiled kernels have never run on a GPU here.** They build and load. Whether they compute the right numbers is the first test of the job (tolerances below).
5. **Repeated fits of HRVMamba need not be bitwise equal.** The backward pass of its deformable convolution adds with atomic operations. The job measures the size of the effect.
6. **Reused validation families.** They were seen in earlier rounds. The result is exploratory, on simulated data only.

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
| BatchNorm | eps 1e-5, momentum 0.1 | the same | the same |
| Augmentation, early stopping, averaging of weights | none | none | none |

### Size

| | U-Net | HRFormer-Small | HRVMamba-Small |
|---|---:|---:|---:|
| Trainable parameters | 10,072,835 | 8,580,365 | 13,119,251 |
| Used for prediction | 9,491,331 | 7,998,861 | 12,537,747 |

The difference between the two rows are the three coarse heatmap heads, which only train the shared features. Heads, angle encoder and FiLM layers have the same shapes and
the same initial numbers in all three.

## Checks inside the GPU job, all pending

They run before any fit. If one fails, the job ends with exit code 76, the reason is stored, and the same command refuses to spend GPU time until code or settings change. A value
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

## Budget

- **Ceiling: 8.00 GPU-hours**, on a ledger of this study's own, with 0.00 used. The PI confirmed on 2026-12-30 that this study has its own
  budget. The ledger of Round B (6.61 of 8.00 h charged) is only read and shown. `--gpu-hours` can set a lower limit, never a higher one.
- **Project balance** on 2026-12-30: 342 GPU-hours left on `m5483_g`, so the ceiling of the study is the lowest limit. The launcher reads the
  balance at the start and again right before every GPU request, keeps the lowest one, never asks for more than the smaller of the two, and hands the balance to the job.
- **Sessions.** One interactive allocation lasts four hours at most. If more is needed, the launcher starts the next session by itself from the saved state.
- **Without a forecast.** Setup, checks and timing are planned with about 0.28 h. This is a planning number, not a measurement.

## Tests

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

What the brief asked for, and where it is tested:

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

Checked at the site on 2026-12-30 with `compare --preflight` on `8464b6c`; it creates no job. Slurm accepts all three requests. The start times in the table are from the check of `2612576`
on the same day.

| Route | GPU step | CPU steps |
|---|---|---|
| Interactive, the default | `shared_interactive`, 1 A100, up to 4 h per session, starts at once | `shared_interactive`, 128 threads, limit 1 h, starts at once |
| Batch, `GPU_QOS=shared CPU_QOS=regular` | estimated start after 15 h | estimated start after 33 h (`shared`: after 9 days) |

The CPU steps are expected to take 10 to 25 min each, because the same steps of the rotated study did. The steps of this study were never run at full size. The largest
memory of those jobs was 217 GiB; half a node gives 238 GiB, and an equal request finished with 212 GiB on 2026-12-28.

## Not checked

- Anything on a GPU: numbers of the compiled kernels, memory, speed, BF16. Pending until the job runs.
- Real data: no real frame was read. Pending until the first CPU step runs.
- The HRVMamba repository has no license file. `hrvmamba.py` follows its published pose code but holds no copy of a file. Whether that needs a question to the authors is for the PI.
- During a fit the loss is checked at every update and the size of the gradients every 250 updates, not every gradient at every update as in the throwaway updates.
- The full data size, a real Slurm limit, and a real change from one session to the next. The last was tested with the real scripts and a simulated scheduler.
- Any scientific hypothesis.

## Where to find what

| Topic | File |
|---|---|
| Settings; everything not named there comes from `configs/round7.yaml` and its chain | `configs/hr_small.yaml` |
| Networks | `layers.py`, `hrformer.py`, `hrvmamba.py`, `models.py` |
| Compiled operators, their origin and licenses | `operators.py`, `csrc/README.md` |
| Data, labels, calibration, frame order, frozen protocol | `prepare.py`, with the guarded readers of `rotated/` |
| Loss, one update, one fit, recovery | `training.py` |
| Checks, timing, choice of the passes, GPU job, ledger | `checks.py`, `timing.py`, `plan.py`, `gpu.py`, `budget.py` |
| Predictions, both positions, angle diagnostic, latency | `predict.py` |
| Scores, reasons of missed sites, decision | `evaluate.py`, `misses.py` |
| Second implementation of the numbers | `recount.py` |
| Figures, report, launcher | `figures.py`, `report.py`, `launch.py`, `slurm/launch_hr_small.sh` |
| Tests | `tests/test_hr_small_*.py`, `tests/hr_small_helpers.py`, `tests/simulated_hr_slurm.py` |

All modules lie below `src/bragg_spotiflow/hr_small/`.
