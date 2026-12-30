# Rotated study, revision 4: checks before the first launch (2026-12-30)

For the PI and the reviewers of branch `round-b`. The study now trains every system once, with seed 0, and spends the saved GPU time on longer
training. Both runs are implemented and tested on synthetic data. **Nothing was submitted, no production fit exists, and no validation, head, test
or withheld stack was opened.** This page shows that the code works. It says nothing about which detector is better.

**Assessment: READY for Run 1.** Run 2 stays closed until the PI gives its phrase.

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, amended by `prompts/Rotated_Bragg_Revision_4_Single_Seed.md` (commit `cc75b61`). Experiment:
`sf-bragg-rotated-r4-seed0`. Status and next step: first section of `STATUS.md`. History: [revision 3](sf-bragg-rotated-preflight/revision3.md),
[revision 2](sf-bragg-rotated-preflight/revision2.md).

## Known limits, most important first

1. **One training run per system.** The intervals describe the choice of families for these fitted weights. How much another training run would
   differ is unknown, and Run 2 cannot show it, because it scores the same weights. A difference near 2 points may be chance of the training.
2. **The GPU price is an estimate.** The center detectors were never timed on a free production GPU. The job measures every system first and takes
   the longest schedule that fits. [Timing, budget, schedule](sf-bragg-rotated-preflight/revision4/timing.md)
3. **Longer training repeats frames.** After 10 passes every training view was used once. With 4 + 17 passes each frame is shown two or three times. So the
   end of the training may bring little, or overfit. The report shows it, and nothing is selected from it.
4. **Run 1 needs two GPU sessions.** The launcher starts the second one by itself. This was tested with the real job scripts and a simulated
   scheduler, never with real Slurm jobs of this study.
5. **Reduced number formats** (bfloat16 in the query attention, TF32 in the convolutions). Their effect on a full training is unknown, and a longer training
   does not make it smaller. [Numbers](sf-bragg-rotated-preflight/revision3/precision.md)
6. **FCU-Net may still get no verdict.** Its input checks run again in the preparation of Run 1. A failure leaves only the comparisons with it open.

## What changed against revision 3

| Topic | Now | Where |
|---|---|---|
| Identity | new experiment name, so new outputs; plans, fits, receipts, manifests and permissions of earlier versions are refused. The ledger of Round B goes on | `configs/rotated.yaml`, `rotated/settings.py`, `frozen.py` |
| Random streams | the name enters most streams, so frame order, new decoder weights and noise differ from revision 3; the U-Net keeps its old random start. `protocol.json` lists every stream with its resolved seed | `random_streams` in `rotated/prepare.py` |
| Work | five fits (one shared, four further ones) and nine final lists; any other seed is refused | `rotated/settings.py` |
| Schedules | 4 + 20 down to 4 + 4, then 2 + 4 and 2 + 3; all other rules of the choice as before | `rotated/plan.py` (unchanged logic) |
| Frames | digests of all 24 possible passes; distinct frames and repeats in the record and in the report | `rotated/sampler.py` |
| Useful gain | at least 2 points, lower bound above zero, all guardrails. The condition on the second seed is gone | `rotated/decide.py`, and again in `recount.py` |
| Common recall for the FP comparison | recall of the refined Spotiflow at 50 false positives per frame, per view | `rotated/evaluate.py` |
| Reports | the limit of one training run stands before the decision in both reports; no columns, points or statements about seeds | `rotated/report.py`, `figures.py` |
| Learning curves | panel recall and train loss after further passes 7, 8 and the last, the last two changes, and a word for the trend | `learning_summary` in `rotated/report.py` |

**Trend of the panel recall.** *Still improving* or *deteriorating*: more than one point up or down in the last pass or the last two together, or an end more than one
point below pass 8. *Unstable*: the last two changes both exceed one point and have opposite signs. The report also flags a train loss that rose by more
than 5% in the last two passes. The limits were chosen before any result. They describe and decide nothing.

**Unchanged.** Data, angles, A8 labels, number-of-queries rule, networks, losses, optimizer, effective batch 16, shared start, last scheduled weights, metrics,
2,000 family resamples, budget, CPU limits, session handling, the lock of Run 1 and the gate of Run 2.

## Schedule from measured prices

The three fixed cases of the brief, with the code that the job uses:

| Prices of ordinary / diffusion / advanced | Chosen | Further updates per system | All updates | Full Run 2 |
|---|---|---|---|---|
| 0.32 / 0.30 / 0.34 s | 4 + 17 | 17,034 | 72,144 | covered, 780 s |
| 0.35 / 0.35 / 0.40 s | 4 + 15 | 15,030 | 64,128 | covered, 780 s |
| 0.46 / 0.43 / 0.49 s | 4 + 12 | 12,024 | 52,104 | covered, 780 s |

Expected are about 5.7 GPU-hours for Run 1 and 0.13 for Run 2, of 7.36 left.

## Tests

**On this code: 323 passed, none failed, 5 skipped.** All on the CPU of a login node, with synthetic data in guarded folders.

| Group | Result |
|---|---|
| Rules 71, launcher 75, usable credit 13, detailed recount 33 | 192 passed |
| Data 33, flow 20, write guard 23 | 76 passed |
| Rotated models, with the frame stream through 24 passes | 23 passed, 5 skipped because they need a GPU |
| Both runs end to end: interruptions during seed 0, sessions, reports, altered files, full and minimum confirmation | 32 passed |

What the amendment asked for, and where it is tested:

| Request | Test |
|---|---|
| Three timing cases, one-second boundaries, lower user cap, stop without a fit | `test_rotated_budget.py`, `test_rotated_launcher.py` |
| Long cycling of the views, equal updates and streams for all systems | `test_rotated_models.py` |
| Interruption during seed 0, exact recovery, repeated command without a new charge | `test_rotated_study.py`, also with the real job scripts |
| One-seed tables, intervals, guardrails, raw and refined matches, altered cells found by the recount | `test_rotated_rules.py`, `test_rotated_recount.py`, `test_rotated_study.py` |
| A failed FCU-Net check changes nothing for the other systems | `test_rotated_study.py` |
| Full and minimum confirmation, locked cutoffs; extra seeds, other plans and older versions refused | `test_rotated_study.py`, `test_rotated_launcher.py` |

**Not repeated.** The 5 GPU tests (passed on 2026-12-29; the login GPU was full) and the tests of earlier rounds, whose code did not change.

Times, groups and failures on the way: `sf-bragg-rotated-preflight/revision4/tests.txt`.

## Slurm

**Checked at the site, nothing submitted.** `compare --preflight` on 2026-12-30 at 01:40 PST: Slurm accepts all three requests with `--test-only`.

| Form | GPU | Estimated start | CPU | Estimated start |
|---|---|---|---|---|
| Interactive, the default | `shared_interactive`, 4 h | at once | `interactive`, 1 h | at once |
| Batch, `GPU_QOS=shared CPU_QOS=regular` | `shared`, 7:16 h | after about 19 h | `regular`, 1 h | after about 36 h |

The ledger holds 0.64 h of 8.00 h and no reservation. The queue of the user is empty, and no folder of the study exists in the runs directory. How a job is
started, what reaches it and how its signal works has not changed: [revision 3](sf-bragg-rotated-preflight/revision3.md#slurm).

`confirm` is refused as long as Run 1 has no frozen manifest and the PI has not given the phrase.

## Not checked

- Any update on a free production GPU, a real Slurm limit, and a real change from one session to the next.
- The full data size. CPU times and memory are projected from the rehearsal of revision 3 on six real training parents. It was not repeated: networks, losses
  and predictions are the same code.
- Whether the reduced number formats change the scores of a full training.
- Any scientific hypothesis.

## Where to find what

| Topic | File |
|---|---|
| Settings; everything not named there comes from `configs/round7.yaml`, `round5.yaml`, `roundb.yaml`, `round3.yaml` | `configs/rotated.yaml` |
| Data access, only rotated Z and F views of open roles | `rotated/guard.py`, `census.py`, `integrity.py` |
| Labels, inputs, training order, scales, number of queries | `rotated/arrays.py`, `sampler.py`, `calibration.py`, `capacity.py` |
| Decoder and diffusion | `roundb/setmodel.py`, `roundb/diffusion.py`; with flow head: `rotated/detector.py` |
| Matching and set loss; contrastive task | `roundb/setloss.py`; `rotated/contrastive.py` |
| Training steps and loop | `rotated/arms.py`, `rotated/training.py` |
| Inference and both positions | `rotated/predict.py`, `rotated/positions.py`; FCU-Net: `rotated/fcunet.py` |
| Scores, intervals, decision rules, report | `rotated/tables.py`, `scorecard.py`, `decide.py`, `evaluate.py`, `report.py` |
| Second implementation of the numbers | `rotated/recount.py`, `rotated/recount_tables.py` |
| Budget, timing, schedule, sessions | `rotated/plan.py`, `timing.py`, `gpu.py`, `launch.py` |
| Run 2 | `rotated/frozen.py`, same modules with mode `confirm` |
| Tests | `tests/test_rotated_{rules,launcher,budget,recount,data,flow,models,study}.py`, `tests/simulated_slurm.py`, `tests/rotated_helpers.py` |

All modules lie below `src/bragg_spotiflow/`.
