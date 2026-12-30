# Spotiflow U-Net, HRFormer-Small, HRVMamba-Small: checks before the first launch (2026-12-30)

For the PI and the reviewers of branch `round-b`. The study trains three networks once each, with seed 0. They differ only in the backbone; heatmap heads,
flow head, angle input, labels, loss, optimizer and frame order are the same. **Nothing was submitted, no fit exists, and no real array was opened.** This page
shows that the code works. It says nothing about which network is better.

**Assessment: READY FOR MANUAL LAUNCH.** The CPU checks passed. Everything that needs a GPU is pending and runs first inside the job, before any time goes into a fit.

Brief: `prompts/Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md` (commit `e4f9c82`). Experiment: `sf-bragg-hr-small-s0-v1`. Usage: README, *HR Small study*.
Status and next step: first section of `STATUS.md`.

## Known limits, most important first

1. **The study may stop without a comparison.** Nobody has timed the two Small networks at 256 x 256 pixels on an A100. The job measures them. If 10 passes for all
   three do not fit into 8 GPU-hours, it ends before the first fit and reports how many hours would be missing. There is no forecast.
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

They run before any fit. If one fails, the job ends with exit code 76, the reason is stored, and the same command refuses to spend GPU time until code or settings change.

| Check | Tolerance |
|---|---|
| DCNv4, selective scan, window attention and resizing against a 64-bit calculation, up to 256 x 256 | 1e-4 forward, 1e-3 gradients |
| Two backward passes of the same input | 1e-4 |
| Whole network on GPU and CPU with equal weights | 1e-2 |
| Largest common training batch of 16, 8, 4, 2, 1, on the 32 most crowded training frames | 4 GB of the GPU stay free |
| Predictions in the common batch against one frame at a time | 5e-3 |
| BF16 against FP32, only if FP32 does not reach 18 passes | output 0.05, loss 0.01, gradient 0.15, update 0.35 |
| Time of complete updates, end of a pass, predictions, latency | then the largest of 22, 21, ..., 10 passes that fits with 20% margin |

## Budget

- **Ceiling: 8.00 GPU-hours**, on a ledger of this study's own, with 0.00 used. The PI confirmed on 2026-12-30 that this study has its own
  budget. The ledger of Round B (6.61 of 8.00 h charged) is only read and shown. `--gpu-hours` can set a lower limit, never a higher one.
- **Project balance** on 2026-12-30: 342 GPU-hours left on `m5483_g`, so the ceiling of the study is the lowest limit. The launcher reads the
  balance before every request and never asks for more than the smaller of the two.
- **Sessions.** One interactive allocation lasts four hours at most. If more is needed, the launcher starts the next session by itself from the saved state.
- **Without a forecast.** Setup, checks and timing are planned with about 0.28 h. This is a planning number, not a measurement.

## Tests

All on the CPU of a login node, with synthetic data. A guard refuses every write outside the temporary folder of the tests.

| Group | Result |
|---|---|
| New tests: operators 42, networks 29, loss 16, training 13, prediction 12, planner 26, rules 32, launcher 44, data 23, recount 45 | 282 passed, none failed |
| The whole study on synthetic patterns, `test_hr_small_study.py` | 11 passed, 27 min |
| The check stage of the GPU job at real network size, run on the CPU with random inputs | passed: seven fusions, 14 + 14 + 12 + 4 blocks, 44 calls of DCNv4, strict deterministic mode; 74 s |
| Tests of the earlier studies, 58 files | 1,273 passed, none failed, 5 skipped because they need a GPU |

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
| Feasible and impossible schedules, exact limits, BF16 rule | `plan` |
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

Checked at the site on 2026-12-30 with `compare --preflight`; it creates no job. Slurm accepts all three requests.

| Route | GPU step | CPU steps |
|---|---|---|
| Interactive, the default | `shared_interactive`, 1 A100, up to 4 h per session, starts at once | `shared_interactive`, 128 threads, limit 1 h, starts at once |
| Batch, `GPU_QOS=shared CPU_QOS=regular` | estimated start after 15 h | estimated start after 33 h (`shared`: after 9 days) |

The CPU steps are expected to take 10 to 25 min each, because the same steps of the rotated study did. The steps of this study were never run at full size. The largest
memory of those jobs was 217 GiB; half a node gives 238 GiB, and an equal request finished with 212 GiB on 2026-12-28.

## Not checked

- Anything on a GPU: numbers of the compiled kernels, memory, speed, BF16.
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
