# Rotated study, revision 3: checks before the first launch (2026-12-29)

For the independent review of branch `round-b`. Both runs are implemented and tested. **Nothing was submitted, no production fit exists,
and no validation, head, test or withheld stack was opened.** This page shows that the code works. It says nothing about which detector is better.

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, revision 3 (commit `e4ab519`). Experiment: `sf-bragg-rotated-v2`. Status and next step: first
section of `STATUS.md`. The page of revision 2 is kept as [history](sf-bragg-rotated-preflight/revision2.md).

## Known limits, most important first

1. **The GPU price is an estimate.** The center detectors were never timed on a free production GPU. Expected are 5 to 6 GPU-hours for Run 1, of
   7.36 left. The job measures every system first and takes the longest schedule that fits. [Timing, budget, schedule](sf-bragg-rotated-preflight/revision3/timing.md)
2. **Run 1 probably needs two GPU sessions.** The interactive QOS allows four hours. The launcher starts the second session by itself; this was
   tested with a fake scheduler and with interrupted synthetic runs, not with real Slurm jobs.
3. **Reduced number formats.** The attention between queries uses bfloat16 and the convolutions TF32. Short comparisons with 32-bit floats show
   small differences. They cannot prove that a full training ends the same. [Numbers](sf-bragg-rotated-preflight/revision3/precision.md)
4. **FCU-Net may still get no verdict.** Its input checks run again in the preparation of Run 1. The probe check is now decided by 1 and 2 mrad, where
   91% and 93% of 96 training frames each gain from their own probe; 75% are needed. A failure leaves only the comparisons with FCU-Net open.
5. **One garbled table in the brief.** In Section 4 the rows of Spotiflow and of the contrastive detector are damaged. They were read as `spotiflow`
   (heatmap, then flow) and `advanced` (diffusion plus the task of Section 4.3), as Sections 4.1 to 4.5 and 6.4 say.

## What changed against revision 2

| Topic | Now | Where |
|---|---|---|
| Center detectors | keep and train the flow head of the shared Spotiflow; only the heatmap head is dropped | `rotated/detector.py`, `arms.py` |
| Flow loss after the fork | the same term for all four systems, weighted by the target heatmap alone | `flow_loss` in `rotated/detector.py` |
| Positions | raw `q` and refined `rint(q) + offset`, one ranking, one suppression, a reason for every fallback | `rotated/positions.py`, `predict.py` |
| Evidence of the fork | separate hashes of U-Net, angle input, flow and heatmap head; gradient norms per loss term | `rotated/training.py` |
| Scores | nine lists, radii 2, 1 and 0.5 px, before/after tables, close pairs gained and lost against Spotiflow | `rotated/tables.py`, `scorecard.py` |
| FCU-Net | probe check decided by 1 and 2 mrad, 4 mrad shown; one recipe in Run 2; an unusable FCU-Net changes nothing for the others | `rotated/fcunet.py`, `evaluate.py`, `decide.py` |
| Budget | 8 GPU-hours, seven schedules, 60 minutes per CPU step, several sessions | `rotated/plan.py`, `timing.py`, `launch.py` |
| Timing | every system for itself, on training frames only, before any validation prediction | `rotated/timing.py` |
| Recount | second implementation also for raw lists, all radii, flow tables and pair rescues | `rotated/recount.py` |
| Test safety | no test can write outside its temporary folder or reach the real scheduler | `tests/guard/write_guard.py` |

Files of earlier rounds that changed: `round7/smoke.py` (fixture of the miniature, in no receipt) and `roundb/launch.py` (interactive QOS, and an own
error for a job that ended with a code). Models, losses and results of the earlier rounds are untouched.

## Tests

| Group, final code | Result |
|---|---|
| Rotated study: rules, launcher, data, flow, models; write guard | 206 passed |
| Both runs end to end on synthetic patterns, part 1: Run 1, reports, recount, Run 2 | 7 passed |
| Part 2: failed evaluations, changed files, changed code | **pending**, 8 tests |
| Rotated models on a GPU: repeatability, number formats | **pending**, 5 tests |
| Round B and Round 6 | 341 passed |
| Round 7 without the miniature | 184 passed |
| Round 7 miniature in a checkout with another name | **pending**, 3 tests; passed earlier on 2026-12-29 |
| A8 and Rounds 1 to 5 | 463 passed, 12 slow or GPU tests left out |

No test failed. Times and groups: `sf-bragg-rotated-preflight/revision3/tests.txt`.

## Rehearsal on real training parents

Six detector-training parents; three of them play the validation families in scratch tables only. 2,250 + 450 frames, networks at full size, 1,500
queries, one shared and one further pass. Everything went to a scratch folder. Script: `sf-bragg-rotated-preflight/revision3/rehearsal.py`.

- **Complete chain.** Preparation, timing, ten fits (12 updates each), prediction, evaluation, decisions, recount, manifest and report ran through:
  GPU job 1,156 s on the shared login GPU, evaluation 563 s with 8 processes.
- **Recount.** 17 lists (four learned systems with two seeds, raw and refined, and FCU-Net) agree with the report within 1e-9, no difference.
- **FCU-Net.** All input checks passed; the GPU port differs from the release by 9 parts in a million. The old rule over three angles would have
  failed (4 mrad: 1 of 2 frames positive). The record keeps that verdict as `original` and in the unused Round 3 field `gpu_passed`.
- **Changed afterwards.** Wording and figures of the report, the account of the CPU requests, one docstring, and the recount, which became faster.
  The final recount was run again on the rehearsal tables: 17 lists, no difference. Everything else is the code that ran.

## Slurm, without submitting

- `bash slurm/launch_rotated.sh compare --dry-run` and `--preflight`: Slurm accepts all three requests with `--test-only`; no job was created.
- Estimated start on 2026-12-29 at 21:08 PST: interactive GPU and CPU at once. One unattended GPU job of 7:16 h in `shared` about 20 h later, a CPU
  node in `regular` about 36 h later. Therefore the interactive sessions are the default.
- `confirm` is refused as long as Run 1 has no frozen manifest and the PI has not given the phrase.

## A8 training cache

Rebuilt as separate maintenance and verified: 11 array hashes, 52,350 frames, 31,145,433 peaks, 7,485,952 unresolved sites, frame order. The damaged copy
is kept. [Incident and outcome](sf-bragg-rotated-preflight/a8_cache_incident.md)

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
| Second implementation of the numbers | `rotated/recount.py` |
| Budget, timing, schedule, sessions | `rotated/plan.py`, `timing.py`, `gpu.py`, `launch.py` |
| Run 2 | `rotated/frozen.py`, same modules with mode `confirm` |
| Tests | `tests/test_rotated_{rules,launcher,data,flow,models,study}.py`, `tests/rotated_helpers.py` |

All modules lie below `src/bragg_spotiflow/`.

## Not checked

- Any update on a free production GPU, a real Slurm limit, and a real change from one session to the next.
- The full data size. The CPU times are projected from the rehearsal.
- Whether the reduced number formats change the scores of a full training.
- Any scientific hypothesis.
