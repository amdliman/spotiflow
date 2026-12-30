# Rotated study, revision 3: checks before the first launch (2026-12-30)

> **Historical.** This is the page of commit `e17b7c8` with two training seeds and at most 4 + 8 passes. Revision 3 never ran and is superseded by
> revision 4; the current page is `../sf-bragg-rotated-preflight.md`. Only this note and the links were changed.

For the PI and the reviewers of branch `round-b`. Both runs are implemented and tested. **Nothing was submitted, no production fit exists,
and no validation, head, test or withheld stack was opened.** This page shows that the code works. It says nothing about which detector is better.

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, revision 3 (commit `e4ab519`). Experiment: `sf-bragg-rotated-v2`. Status and next step: first
section of `STATUS.md`. The page of revision 2 is kept as [history](revision2.md).

## Known limits, most important first

1. **The GPU price is an estimate.** The center detectors were never timed on a free production GPU. Expected are 5 to 6 GPU-hours for Run 1, of
   7.36 left. The job measures every system first and takes the longest schedule that fits. [Timing, budget, schedule](revision3/timing.md)
2. **Run 1 probably needs two GPU sessions.** The interactive QOS allows four hours. The launcher starts the second session by itself. This was
   tested with the real job scripts and a simulated scheduler, never with real Slurm jobs of this study.
3. **Reduced number formats.** The attention between queries uses bfloat16 and the convolutions TF32. Short comparisons with 32-bit floats show
   small differences. They cannot prove that a full training ends the same. [Numbers](revision3/precision.md)
4. **FCU-Net may still get no verdict.** Its input checks run again in the preparation of Run 1. The probe check is now decided by 1 and 2 mrad, where
   91% and 93% of 96 training frames each gain from their own probe; 75% are needed. A failure leaves only the comparisons with FCU-Net open.
5. **The lock covers the code that makes numbers.** Launcher, ledger, report text and figures are outside of it on purpose. They can be repaired
   without a new Run 1.

## Corrections before the launch

Request: `prompts/Rotated_Bragg_Revision_3_Prelaunch_Corrections.md`. Design, architectures, metrics, rules and budget are unchanged.

| Finding | Now | Evidence |
|---|---|---|
| Two damaged rows in Section 4 of the brief | Repaired. They say what the code already did | `prompts/Rotated_Bragg_Detector_Study.md` |
| The job counted 300 s more credit than the launcher | One function, `usable_credit`, for launch, timing, choice, pace, resume, Run 2 and replay. 0.46 / 0.43 / 0.49 s now gives 4 + 5, before 4 + 6 | `test_rotated_budget.py`; [before and after](revision3/timing.md) |
| The manifest did not bind the whole decision | Winner, claims, full and minimum system lists, controls, FCU-Net status, ordered contrasts, omissions and rule are computed again from the saved scores and compared. Preparation and schedule code are covered. The authorization has its own digest | One item changed at a time: refused before the first test array is read. The untouched full and minimum runs and a resumed one work |
| Run 2 could search cutoffs or a recipe | It only reads the choices of Run 1. A missing one stops it. The search runs on validation alone | The tests replace every search function by one that fails. Changed scores change results, not cutoffs |
| The recount did not cover the detailed tables | It also rebuilds matches, distances, counts, center errors, flow, rescued sites, close pairs and all summaries. A difference stops the report | Single values changed in every exported table; `test_rotated_recount.py` |
| An interactive job got no signal before its limit | `srun` does not read `#SBATCH` lines, so the launcher passes `--signal=USR1@150`. A signal long before the limit does not start another session | Real scripts with a simulated scheduler, see *Slurm* |

**Tolerances of the recount.** Counts, matches, flags and identities must be equal. Distances and shares may differ by 1e-9, summaries over families by
1e-8. It runs on the CPU, inside the evaluation step.

**Scoring against recount at full density.** Eight random sets of 12 frames with 600 sites and about 1,300 detections per frame, two of them with
many equal scores: no difference in any match or table. If the recount should ever disagree on real lists, the report waits, but no GPU work is lost.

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

**On the corrected code: 303 passed, none failed, 5 skipped.** All on the CPU of a login node, with synthetic data in guarded folders.

| Group | Result |
|---|---|
| Rules 58, launcher 67, usable credit 13, detailed recount 33 | 171 passed |
| Data, flow, write guard | 76 passed |
| Rotated models | 22 passed, 5 skipped because they need a GPU |
| Both runs end to end: Run 1, sessions, reports, altered files, full and minimum confirmation | 31 passed |
| Round 7 miniature in a checkout with another name | 3 passed |

**Previous results, not repeated.** 993 tests on code that has not changed since: the 5 GPU tests above (passed on 2026-12-29), Round B and Round 6 (341), Round 7
without the miniature (184), A8 and Rounds 1 to 5 (463). 12 slow or GPU tests of the early rounds were left out then and now.

The 16 tests that were pending at `b064c4f` are settled: the 8 end-to-end and 3 miniature tests are in the first table, the 5 GPU tests are the previous result.

**Coverage of the lock.** A complete synthetic Run 1 was traced. Outside the locked code only the launcher, the ledger and the figures executed anything.

Times and groups: `sf-bragg-rotated-preflight/revision3/tests.txt`.

## Rehearsal on real training parents

Done on 2026-12-29, before the corrections above. The networks, losses and predictions have not changed since. The extended recount was not run on it.

Six detector-training parents; three of them play the validation families in scratch tables only. 2,250 + 450 frames, networks at full size, 1,500
queries, one shared and one further pass. Everything went to a scratch folder. Script: `sf-bragg-rotated-preflight/revision3/rehearsal.py`.

- **Complete chain.** Preparation, timing, ten fits (12 updates each), prediction, evaluation, decisions, recount, manifest and report ran through:
  GPU job 1,156 s on the shared login GPU, evaluation 563 s with 8 processes.
- **Recount.** 17 lists (four learned systems with two seeds, raw and refined, and FCU-Net) agree with the report within 1e-9, no difference.
- **FCU-Net.** All input checks passed; the GPU port differs from the release by 9 parts in a million. The old rule over three angles would have
  failed (4 mrad: 1 of 2 frames positive). The record keeps that verdict as `original` and in the unused Round 3 field `gpu_passed`.
- **Changed afterwards.** Wording and figures of the report, the account of the CPU requests, one docstring, and the recount, which became faster.
  The final recount was run again on the rehearsal tables: 17 lists, no difference. Everything else is the code that ran.

## Slurm

**Checked at the site, nothing submitted.** `compare --preflight` on 2026-12-30 at 00:07 PST: Slurm accepts all three requests with `--test-only`, in both forms.

| Form | GPU | Estimated start | CPU | Estimated start |
|---|---|---|---|---|
| Interactive, the default | `shared_interactive`, 4 h | at once | `interactive`, 1 h | at once |
| Batch, `GPU_QOS=shared CPU_QOS=regular` | `shared`, 7:16 h | after about 19 h | `regular`, 1 h | after about 36 h |

- **How a job is started.** The launcher calls `srun` once per job. That creates the allocation and runs the job script in it, as the NERSC guide describes.
  Other jobs were running this way in the same QOS, and earlier jobs of this account ended normally with a direct `srun`.
- **What reaches the job.** The job ID comes from Slurm, the end of the allocation from `squeue`, the ledger entry from the environment. The exit code of
  `srun` goes back to the launcher: 0 is done, 75 means saved and unfinished, 76 means nothing fits, anything else stops the chain.
- **Signal.** The interactive form passes `--signal=USR1@150`; the batch form keeps `B:USR1@150` in the script. The job does not depend on it: it
  saves its state by its own clock 180 s before the end.

**Simulated.** The real launcher and job scripts ran on synthetic data with a fake `srun`, `sbatch`, `squeue` and `sacct` and a clock that jumps: a first
session up to its deadline, a second one ended by an early signal to all its processes, late accounting, a crash that starts nothing further, the
repeated command, and the CPU evaluation. Weights, losses and delivered frames equal those of the uninterrupted fits, no saved update was repeated, and every session was
charged once. The batch chain was tested in the same way.

**Not seen at the site.** This launcher's own `srun` request, the delivery of its signal, and a real change of session. The first job is the CPU
preparation, so a problem with `srun` shows before any GPU time is used.

`confirm` is refused as long as Run 1 has no frozen manifest and the PI has not given the phrase.

## A8 training cache

Rebuilt as separate maintenance and verified: 11 array hashes, 52,350 frames, 31,145,433 peaks, 7,485,952 unresolved sites, frame order. The damaged copy
is kept. [Incident and outcome](a8_cache_incident.md)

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

## Not checked

- Any update on a free production GPU, a real Slurm limit, and a real change from one session to the next.
- The full data size. The CPU times are projected from the rehearsal.
- Whether the reduced number formats change the scores of a full training.
- Any scientific hypothesis.
