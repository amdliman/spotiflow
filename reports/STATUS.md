# Project record — HR Small study, 5 epochs per model (`sf-bragg-hr-small-5ep-s0-v1`): corrected after the review, waits for the PI

Stage: **training of the three detectors for 5 epochs each. The run is prepared and its jobs are ready; no fit and no result exists.**

- **Question, data, models, loss, learning-rate rule, decision rules.** Unchanged, see the sections below. The test, head and withheld families stay closed.
- **What the PI changed on 2026-12-31, before any fit.** 5 epochs (50 passes, 50,100 updates) for every model instead of 10 to 22 passes, 4 frames at once, one 80 GB A100 and one batch job per model, and
  the best three weights of every fit beside the final ones. This replaces the limit of 7 GPU-hours for this run. Its own run ID and folder keep it apart from the stopped run.
- **Measured before.** Job 64276327 (40 GB): 31 of 31 numerical checks passed; 10 passes did not fit 7 GPU-hours, nothing was trained. Jobs 64280450 and 64280452 (80 GB, `debug`): with 4 frames at once
  1.487 s per update for HRFormer (35 GB) and 3.700 s for HRVMamba (41 GB); 8 frames leave HRVMamba only 3 GB.
  Evidence: `batch_test_80gb.md` and `timing_job_64276327.json` in `reports/sf-bragg-hr-small-preflight/`.
- **Expected.** 2.58 h for the U-Net, 21.18 h for HRFormer, 52.30 h for HRVMamba in two jobs; 76.07 GPU-hours with the final check, at most 92 with the four time limits (`m5483_g`; 23 GPU-node hours).
  Each price rests on 20 timed updates; that of the U-Net on batch 2 and a 40 GB GPU. Hashing the inputs adds about 1 min per job. On 2026-12-31 `m5483_g` had 341 GPU-hours left.

## Handoff

- **Implementation.** Code of commit `e65ad68` on `round-b`, after the review `prompts/Spotiflow_HR_Small_5_Epoch_Review.md` of `f2bc511`. Changed are `hr_small/epochs.py`, `hr_small/report.py`, one comment in
  `configs/hr_small_5_epochs.yaml`, tests and documents. Models, batch, FP32, seed, epochs, loss, schedule and decision rules did not change, and none of the code that the frozen protocol covers.
  1. *Final check.* One job at a time, under a lock on the shared file system that is held until the result is signed. A saved failure closes the run and is never repeated or overwritten; a signed success
     is verified; a check that was cut off is repeated. The run asks `gpu.blocker` only for the message about a value that is not finite.
  2. *Input arrays.* Hashed before the first update of every job, also on resuming. A difference ends the job (exit 76) and is recorded, so no later job uses a state that may come from changed inputs. An
     error while hashing ends the job before any update. Free space and the scratch quota are checked at the start (60 GB).
  3. *Best three weights.* The weights of every ranked check stay until the fit has finished. A restart drops checks after the last committed state, and a repeated check replaces its score, also by none.
  4. *Report and accounting.* Frames for 50 passes come from `run.json`; the report names the run, its source revision, every job and the time that Slurm charged, and the first study as its parent.
  5. *New commands.* `epochs check` (before submitting) and `epochs evaluate` (scores and report of this run; there was no command for it).
- **Static validation.** `ruff check` and `bash -n` pass. Slurm accepts the requests with `--test-only`; no job was created. The source copy of the run was made again from `e65ad68`: all 318
  files equal the commit, and `epochs check` finds no problem (inputs hashed in 54 s, 20 TB may be written, no fit).
- **Runtime testing.** On the CPU, details in `reports/sf-bragg-hr-small-preflight/tests_5_epochs.txt`: 33 tests of the run (31 quick, 2 end to end), 14 end-to-end tests of the first study and 541 other
  tests pass. Each of four defects, put into a copy of the code, makes new tests fail. The lock holds between two login nodes on the scratch file system.
  Not run: anything on a GPU since the changes, HRFormer or HRVMamba in this script on real data, the lock between two GPU nodes, and a time limit under Slurm itself.
- **Scientific validation.** Unrun; no fit and no result exists. Known limits: one seed, simulated patterns, validation families used in earlier rounds. The kept best weights were picked on validation frames, so
  their scores are optimistic. Input arrays that change while a job trains are noticed when its fit ends or when the next job starts, not at once. Nothing limits the GPU time of repeated submissions.
- **PI approval.** Given on 2026-12-31: 5 epochs, 4 frames at once, separate jobs with two for HRVMamba, best three weights; and the corrections of the review with commit and push to `round-b`. The PI submits
  the jobs. Not given: merge into `main`, use of test, head or withheld families.
- **Next authorized action.** The independent reviewer looks at the changes since `f2bc511`. Then the PI decides whether to submit the four jobs, whose IDs are to be noted here. None for the agent until then.

# Project record — HR Small study after the first GPU job: U-Net, HRFormer-Small, HRVMamba-Small (`sf-bragg-hr-small-s0-v1`): ready for a second manual launch

Stage: **the first GPU job (64265332, 2026-12-31) stopped at a numerical check before any fit. The cause is corrected and the check stage passes on a GPU. No fit and no result exists.**

Stage definition (hypothesis, assumptions and units, baseline, acceptance, data, evidence needed): unchanged, see the next section. Evidence: `reports/sf-bragg-hr-small-preflight.md`, section
*Correction after the first GPU job*.

## Handoff

- **Implementation.** Branch `round-b`, code of commit `3c8d92f`; the commit after it only updates README and reports. The blocks of the DCNv4 kernel are now chosen from one image instead of the
  whole batch. On the grids of the networks they are the same as before. Kernels, checks, tolerances, networks, data, seed, loss, decision rule and budget did not change.
- **Static validation.** On `3c8d92f`: `ruff check` passes on the files of the study. `status`, `compare --dry-run` and `compare --preflight` ran at the site on 2026-12-31; Slurm accepts all three
  requests with `--test-only`, and nothing was created.
- **Runtime testing.** Preparation on the real data: finished in job 64265047 (16 min, at most 166 GiB). First GPU job on `1993133`: 30 of 31 checks passed, DCNv4 on 3 x 9 x 16 pixels failed, exit 76, 0.03
  GPU-hours. On `3c8d92f`: 31 of 31 on the A100 of the login node; 726 tests of this study and 14 end-to-end tests passed on the CPU, none failed. Not run: timing, memory with real batches, BF16, any
  fit, and the tests of earlier studies, whose files did not change. Results: `reports/sf-bragg-hr-small-preflight/tests_revision4.txt`.
- **Scientific validation.** Unrun. No fit, prediction or score exists. The known risks of the next section remain: BF16 may fail its limits, 10 passes may not fit into 7 GPU-hours, and a final model may
  depend on its batch.
- **PI approval.** Given on 2026-12-31: this correction, its tests on the CPU and briefly on the GPU of the login node, commit and push to `round-b`. Not given: a second launch, any use of test, head or
  withheld families, a merge into `main`.
- **Next authorized action.** The independent reviewer looks at the changes since `1993133`. Then the PI decides whether to start `bash slurm/launch_hr_small.sh compare` again inside `tmux`. None for the
  agent until then; no job may be submitted.

# Project record — HR Small study, revision 3 (`sf-bragg-hr-small-s0-v1`)

Stage: **history; the handoff is replaced by the section above.** The stage definition below still holds. State of 2026-12-30: implemented and checked on the CPU with synthetic data, not launched.

Briefs: `prompts/Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md` (commit `e4f9c82`), amended by `prompts/Spotiflow_HR_Small_Revision_2.md` (commit `1186e66`) and
`prompts/Spotiflow_HR_Small_Revision_3.md` (commit `4c64e71`). Usage: README, *HR Small study*. Evidence, choices and limits: `reports/sf-bragg-hr-small-preflight.md`.

## Stage definition

- **Hypothesis.** A network that keeps the native 256 x 256 grid in parallel with coarser branches finds more Bragg centers on zone (Z) and free (F) views than the
  U-Net, if heads, flow, angle input, labels, loss, optimizer, learning rate and frame order are the same.
- **Physical assumptions and units.** 256 x 256 frames, beam at (128, 128), semiangles 1, 2 and 4 mrad, A8 labels, distances in detector pixels. No unrotated array is read.
- **Baseline.** The Spotiflow U-Net, trained anew in the same run with the same number of passes. The 23.4% of the rotated study came from a continued U-Net and is only context.
- **Acceptance (validation, seed 0, paired whole-family bootstrap, 2,000 draws).** Recall of all accepted sites after the flow, within 2 px at 50 counted false positives per
  frame, Z and F equal: at least +2 points and a lower bound above zero. Four guards: lower bounds of visible, bright true-site and weak-site recall of at least -1 point; upper bound
  of the change of bright false positives per frame of at most zero. Otherwise the U-Net stays. A gain whose only open point is the bright false positives is *promising but inconclusive*.
- **Condition for any verdict.** Each of the three final models gives the same logits and flow in batches as frame by frame, within 0.005 (root mean square). Otherwise nothing is
  selected, frozen or reported.
- **Data.** 214 training parents in 210 families, 1,002 updates of 16 frames per pass; 37 validation families with 2,775 Z and 2,775 F frames. Test, head and withheld
  families stay closed.
- **Evidence needed to start the fits.** The numerical checks of the compiled kernels pass on the GPU, and at least 10 matched passes fit into 7 GPU-hours by measured times.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`; compiled operators in `/pscratch/sd/i/iman/0_conda/hr_small_ops/`, rebuilt from source if missing.

## Handoff

- **Implementation.** Branch `round-b`, code of commit `16f28eb`; the commit after it only updates README and reports. Three corrections: the final batch check is binding for the job, launcher,
  evaluation, freeze and report; the local control of several partners counts the same displaced positions; a BF16 comparison must come from update 499 at 1e-4. Networks, data, seed, loss,
  tolerances, decision rule and budget did not change.
- **Static validation.** On the sources of `16f28eb`: `ruff check` passes on all files of the study, `bash -n` on the launcher. `launch_hr_small.sh status`, `compare --dry-run` and `compare --preflight` ran at the
  site on 2026-12-30; Slurm accepts all three requests with `--test-only`, and nothing was created.
- **Runtime testing.** CPU only, synthetic data, tested snapshot `16f28eb`: 720 tests of this study passed, none failed; the whole study end to end: 14 passed; 58 test files of earlier studies: 1,273 passed,
  none failed, 5 skipped because they need a GPU. The three defects were reproduced on `05741d2` first. BF16 fits and the scheduler were simulated. Some runs were repeated because too many ran at
  once for the memory of the login node. Not run: this study on a GPU, real frames, the full data size, a real Slurm job, and earlier tests marked `gpu`, `slow` or `data`.
  Results per file: `reports/sf-bragg-hr-small-preflight/tests_revision3.txt`.
- **Scientific validation.** Unrun. No fit, prediction or score on real frames exists. Known risks: BF16 may fail its unchanged limits, and then FP32 must reach 10 passes alone within 7
  GPU-hours, or the study stops before training and names the missing hours. A final model that depends on its batch would end the study after the fits without a verdict.
- **PI approval.** Approved on 2026-12-30: implementation, tests, documentation, commit and push of revision 3 to `round-b`. Not given: the launch, which the PI does by hand after an
  independent review; any use of test, head or withheld families; a merge into `main`.
- **Next authorized action.** The independent reviewer looks at the changes since `05741d2`. Then the PI decides whether to start `bash slurm/launch_hr_small.sh compare` inside `tmux`. None for the
  agent until then; no job may be submitted.

# Project record — HR Small study, revision 2 (`sf-bragg-hr-small-s0-v1`)

Stage: **history, replaced by the section above.** Hypothesis, assumptions, baseline, acceptance and data are the same.

## Handoff

- **Implementation.** Branch `round-b`, code of commit `161887c`; the commit after it only updates README and reports. New: limit of 7 GPU-hours, warm-up, training diagnostics,
  final batch statistics from 480 training frames, four guards, sources of a gain, inspection of bright detections without a site, lasting stop at values that are not finite. Only files of this
  study changed, besides the README and this page. Models, data, seed, loss, matching and numerical tolerances did not change.
- **Static validation.** On `161887c`: `ruff check` passes on all files of the study, `bash -n` on the launcher. `launch_hr_small.sh status`, `compare --dry-run` and `compare --preflight` ran at the
  site on 2026-12-30; Slurm accepts all three requests with `--test-only`, and nothing was created.
- **Runtime testing.** CPU only, synthetic data, on `161887c`: 521 tests of this study passed, none failed; the whole study end to end: 13 passed, 35 min; networks of real size on small inputs:
  passed; 58 test files of earlier studies, on `7c12768`: 1,278 passed, none failed; five of these used the GPU of the login node, none of them for code of this
  study. BF16 fits and the scheduler were simulated. Not run: this study on a GPU, real frames, the full data size, a real Slurm job, and earlier tests marked `gpu`, `slow` or `data`.
  Results per file: `reports/sf-bragg-hr-small-preflight/tests_revision2.txt`.
- **Scientific validation.** Unrun. No fit, prediction or score on real frames exists. The known risk from the first version remains: BF16 may fail its unchanged limits, and then FP32 must
  reach 10 passes alone within 7 GPU-hours, or the study stops before training and names the missing hours.
- **PI approval.** Approved on 2026-12-30: implementation, tests, documentation, commit and push of revision 2 to `round-b`. Not given: the launch, which the PI does by hand after an
  independent review; any use of test, head or withheld families; a merge into `main`.
- **Next authorized action.** The PI, with the reviewer, looks at the changes since `e646647` and decides whether to start `bash slurm/launch_hr_small.sh compare` inside `tmux`. None for the
  agent until then; no job may be submitted.

# Project record — HR Small study before revision 2 (`sf-bragg-hr-small-s0-v1`)

Stage: **history, replaced by the section above. The text below is the record of commit `8464b6c`; its limit of 8 GPU-hours and its decision rule no longer apply.**

Then: implemented, corrected after two independent reviews and checked on the CPU (2026-12-30), not launched.

Brief: `prompts/Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md` (commit `e4f9c82`). Usage: README, *HR Small study*. Evidence, adaptations of the published
networks and limits: `reports/sf-bragg-hr-small-preflight.md`.

## Stage definition

- **Hypothesis.** A network that keeps the native 256 x 256 grid in parallel with coarser branches finds more Bragg centers on zone (Z) and free (F) views than the
  U-Net, if heads, flow, angle input, labels, loss, optimizer and frame order are the same.
- **Physical assumptions and units.** 256 x 256 frames, beam at (128, 128), semiangles 1, 2 and 4 mrad, A8 labels, distances in detector pixels. No unrotated array is read.
- **Baseline.** The Spotiflow U-Net, trained anew in the same run with the same number of passes.
- **Acceptance (validation, seed 0, paired whole-family bootstrap, 2,000 draws).** Recall of all accepted sites after the flow, within 2 px at 50 counted false positives per
  frame, Z and F equal: at least +2 points and a lower bound above zero; lower bounds of visible and bright true-site recall not below -1 point; no more bright false
  positives per frame. Otherwise the U-Net stays.
- **Data.** 214 training parents in 210 families, 1,002 updates of 16 frames per pass; 37 validation families with 2,775 Z and 2,775 F frames. Test, head and withheld
  families stay closed.
- **Evidence needed to start the fits.** The numerical checks of the compiled kernels pass on the GPU, and at least 10 matched passes fit into 8 GPU-hours by measured times.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`; compiled operators in `/pscratch/sd/i/iman/0_conda/hr_small_ops/`, rebuilt from source if missing.

## Handoff

- **Implementation.** Branch `round-b`, code of commit `8464b6c`; the commit after it only updates the reports and the README. First version `2612576`, corrected after the first review in `2a7c742` (six points) and after the second in `8464b6c`
  (lowest project balance kept across sessions; complete check of the BF16 comparison and of the locked schedule). Design, tolerances and budget did not change. The run stores the exact sources and their digests. New files only: `src/bragg_spotiflow/hr_small/`, `configs/hr_small.yaml`, `slurm/launch_hr_small.sh`, `slurm/hr_small_{cpu,gpu}.sbatch`,
  `tests/test_hr_small_*.py` with two helpers. `README.md` and this file got one section each. No source file of an earlier study changed.
- **Static validation.** On `8464b6c`: `ruff check` passes on all files of the study, `bash -n` on the scripts. `launch_hr_small.sh status`, `compare --dry-run` and `compare --preflight` ran at the site
  on 2026-12-30; Slurm accepts all three requests with `--test-only`, and nothing was created.
- **Runtime testing.** CPU only, synthetic data, on `8464b6c`: 394 tests passed, none failed; the whole study end to end: 11 passed, 32 min; check stage of the job with the real networks on small inputs, and four updates of each at 128 px: passed. On `2a7c742`: tests of earlier studies, 1,273 passed, none failed, 5 skipped because they need a GPU; their files did not change
  since. Not run: anything on a GPU, the full data size, a real Slurm job of this study. Results per file: `reports/sf-bragg-hr-small-preflight/tests.txt`.
- **Scientific validation.** Unrun. No fit, prediction or score on real frames exists. Known risk: on the small test networks (CPU) BF16 fails its unchanged limits for all three, with gradient cosines of 0.32 to 0.59 (U-Net),
  0.943 to 0.979 (HRFormer) and 0.78 to 0.89 (HRVMamba) against 0.98. If the real networks behave the same way, FP32 must reach 10 passes alone, or the study stops before training. The check on the GPU is pending.
- **PI approval.** Approved on 2026-12-30: implementation, tests, preflight, the corrections of both reviews, and the commit and push to `round-b`. Decided: this study has its own budget of 8 GPU-hours; the ledger of
  Round B stays as it is, and the limits of the project apply. Not given: the launch, which the PI does by hand after an independent review; any use of test, head or withheld
  families; a merge into `main`.
- **Next authorized action.** The PI, with the reviewer if wanted, looks at the changes since `2a7c742` and decides whether to start `bash slurm/launch_hr_small.sh compare` inside `tmux`. None for
  the agent until then; no job may be submitted.

# Project record — Rotated study, Run 1 (`sf-bragg-rotated-r4-seed0`, revision 4): complete and frozen

Stage: **Run 1 is complete (2026-12-30). The recount passed, the manifest is frozen, and the results are ready for review. Run 2 is closed until the PI
decides.** Report: `reports/sf-bragg-rotated-r4-seed0/report.md`. Guide and run records: `reports/sf-bragg-rotated-r4-seed0-records/README.md`.

- **Result by the fixed rules: keep Spotiflow.** Recall of all sites within 2 px at 50 false positives per frame: Spotiflow 23.4%, DiffuDETR-inspired 20.9%,
  DiffuDINO-inspired 20.8%, FCU-Net 19.4%, ordinary DETR 19.1%. Against Spotiflow the center detectors lose 2.5 [1.8, 3.2], 2.6 [1.9, 3.4] and 4.3 [3.3, 5.3]
  points. One training run per system, validation families, exploratory.
- **One stop on the way.** The first CPU step ended at a check of the recount that was itself wrong: it rounded a site at column 226.5 up, while the
  measurement rounds halves to the even pixel. Commit `2b772eb` corrects it. With the right rule none of the 3,184,116 sites differs, and no result changed.
- **Cost.** 6.61 of 8.00 GPU-hours are charged on the Round B ledger, 5.97 of them for Run 1. 1.39 are left. CPU: 0.8 node-hours, 0.2 of them for the repeated step.
- **Schedule.** 4 + 18 passes, chosen from measured prices (0.309 / 0.305 / 0.319 s per center update), in two GPU sessions. The first ended with exit
  code 75 as planned, and the second resumed the diffusion fit at update 15,400.

## Handoff

- **Implementation.** Branch `round-b`. Data preparation, training, inference and scoring ran at `5c3dda7`; recount, manifest and report at `c48e2f9`, with the corrected
  check of `2b772eb` (one line in `rotated/recount.py`, one test). Nothing that the frozen protocol covers has changed.
- **Static validation.** `ruff check` passes. `launch_rotated.sh status` shows all three stages of Run 1 finished, no job in the queue and no reservation.
- **Runtime testing.** On the corrected code 34 recount, 71 rules and 75 launcher tests passed. The miniature end-to-end tests of recount, report and
  manifest were still running at this commit; the real run has passed through the same three steps at full size.
  The repeated CPU step, job 64226113, finished in 12:16 with exit code 0.
- **Scientific validation.** The independent recount agrees in all nine lists, three radii, tables, 2,001 bootstrap rows, intervals and decisions
  (`records/recount.json`). The manifest agrees with the files of the run, the 29 files of the package match their receipt, and a separate count from the saved
  outcome of every site gives the same recall at the cutoffs for all five systems. Pending: interpretation by the reviewer. Not done: any confirmation on test families.
- **PI approval.** Approved: Run 1, which the PI started on 2026-12-30, and publishing its results for review. Not approved: Run 2, any submission by the
  agent, a merge into `main`.
- **Next authorized action.** The reviewer interprets Run 1 from the report. Then the PI decides whether Run 2 takes place. None for the agent until then.

# Project record — Rotated study: can a DETR replace the Spotiflow heatmap? (`sf-bragg-rotated-r4-seed0`, revision 4)

Stage: **history since the launch of Run 1, see above. The text below is the record of commit `5c3dda7`, before the launch.**

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, amended by `prompts/Rotated_Bragg_Revision_4_Single_Seed.md` (commit `cc75b61`). Usage: README, *Rotated
study*. Checks and evidence: `reports/sf-bragg-rotated-preflight.md`. Revisions 3 and 2 never ran; their records follow below.

## Stage definition

- **Hypotheses.** On zone (Z) and free (F) views a set of center queries finds more Bragg disks than the heatmap of a continued Spotiflow, if
  both keep the same trainable flow head; diffusion adds to ordinary center refinement; contrastive training adds to diffusion; the
  selected system beats the released FCU-Net. All of this for one training run per system.
- **Physical assumptions and units.** 256 x 256 frames, beam at (128, 128), semiangles 1, 2 and 4 mrad, 25 thicknesses from 20
  to 500 Å, A8 labels from the three `dataPots` planes, distances in detector pixels. No unrotated array is read.
- **Baselines.** Spotiflow continued from the same shared fit, the ordinary set detector, and the released FCU-Net.
- **Acceptance (validation, training seed 0, paired whole-family bootstrap, 2,000 draws).** Recall of all accepted sites after the
  flow, within 2 px at 50 counted false positives per frame, Z and F equal: at least +2 points and a lower bound above zero; lower bounds of
  visible and bright true-site recall not below -1 point; no more bright false positives per frame.
- **Data.** 214 training parents in 210 families; 37 validation families with 2,775 Z and 2,775 F frames. Run 2 opens the
  historical test families only after the PI's phrase. Withheld and head families stay closed.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`, as in Round B.

## PI decisions (2026-12-30, revision 4)

1. One training seed, 0. The GPU time of the second seed goes to longer training of all four systems. No other seed is added after a result was seen.
2. Four shared passes with 20 to 4 further ones, then 2 + 4 and 2 + 3. Measured times alone choose the schedule.
3. The condition "positive in both seeds" is gone. Both reports state the limit of one training run at the top.
4. Everything else stays: design, data, metrics, 8 GPU-hours on the Round B ledger, up to 60 minutes per CPU step, Run 2 with its own permission.

The decisions of revision 3 on flow head, probe check and A8 cache still hold.

## Cost forecast

Ceiling 8.0 GPU-hours on the Round B ledger; 0.64 used, 7.36 left. All prices and hours are estimates until the job has timed itself.

| Shared + further passes | Center price per update | Run 1 expected | With 20% margin and reserve |
|---|---|---|---|
| **4 + 17** (likely) | 0.32 / 0.30 / 0.34 s | **5.7 h** | **6.9 h** |
| **4 + 15** (likely) | 0.35 / 0.35 / 0.40 s | **5.6 h** | **6.9 h** |
| 4 + 12 | 0.46 / 0.43 / 0.49 s | 5.5 h | 6.8 h |
| 4 + 9 | 0.60 / 0.64 / 0.66 s | 5.5 h | 6.8 h |
| Run 2, afterwards | | 0.13 h | 0.22 h |

- **Both runs.** About 6.5 h on the ledger with everything charged before. A full Run 2 fits in every row.
- **If the estimate is wrong.** Up to about 2.2 s per center update a schedule still fits. Above that the job stops after its timing with exit code 76.
- **CPU.** One node for 10 to 20 min before and 8 to 18 min after the GPU work, projected. Limit 60 min each.
- **Sessions.** Two GPU sessions of at most four hours. Calculation: `reports/sf-bragg-rotated-preflight/revision4/timing.md`.

## Concerns

1. **One training run per system.** The intervals cover the choice of families, not the chance of a training. A small difference between two systems can
   vanish with another seed, and Run 2 cannot show that. If a decision hangs on 2 or 3 points, only new training runs can settle it.
2. **Repeated frames.** After 10 passes every training view was used once. 4 + 17 passes show each frame two or three times: more updates, not more specimens.
3. **GPU price.** An estimate until the job has timed itself. It decides the length of training, not the design.
4. **Change of session.** Tested with the real job scripts and a simulated scheduler, not with real Slurm jobs. The terminal must stay open
   (`tmux`). If it closes, the same command goes on from the saved state.
5. **Learning curves.** A longer cosine schedule also changes the early learning rates, so pass 8 of this run is not the end of a training of 8 passes.
6. **Common flow loss.** The matched Spotiflow differs from that of earlier rounds: its flow loss is weighted by the target heatmap alone. Its
   numbers are not a repetition of Round 7.
7. **Reduced number formats.** bfloat16 in the query attention and TF32 in the convolutions change single updates by 2 to 3%. The effect on
   a full training is not known. `reports/sf-bragg-rotated-preflight/revision3/precision.md`
8. **FCU-Net.** If one of its input checks fails in the preparation, comparisons with it stay unresolved. All other results are untouched.
9. **Run 2 evidence.** The historical test families were scored in earlier rounds with other models. They are new to these systems but not
   untouched.
10. **What the lock leaves out.** Launcher, ledger, report text and figures are not part of the manifest. They cannot change a number.

## Handoff

- **Implementation.** Branch `round-b`, the commit "Implement revision 4 of the rotated study: one training seed, longer training", on top of
  `cc75b61`. It contains this record. New: identity, 19 schedules, one-seed effects and rules in the decision and in the recount, stated limit, learning curves,
  frame counts, list of random streams. Networks, losses, data, metrics and budget are unchanged.
- **Static validation.** `ruff check` and `bash -n` pass. `compare --dry-run` shows the accounts `m5483` and `m5483_g`. `compare --preflight`: Slurm accepts the three
  requests without creating a job. `confirm` is refused, because Run 1 has no frozen manifest.
- **Runtime testing.** 323 tests passed on this code, none failed, 5 were skipped because the login GPU was full; those 5 passed on 2026-12-29 on code that
  has changed only in wording since. Both runs ran end to end on synthetic patterns, Run 1 also through the real job scripts with a simulated scheduler
  and interruptions during seed 0. Evidence: `reports/sf-bragg-rotated-preflight/revision4/tests.txt`. Not run: any update on a free production GPU, the full
  data size, a real Slurm limit or change of session.
- **Scientific validation.** Pending. No hypothesis has been tested.
- **PI approval.** Approved: revision 4 with one seed and longer training, its implementation, commit and push to `round-b` (2026-12-30); 8 GPU-hours and 60
  minutes per CPU step as before. Not approved: any submission by the agent, access to validation, test or withheld arrays outside the launched runs, Run 2,
  a merge into `main`.
- **Next authorized action.** The PI starts Run 1 by hand, inside `tmux`:
  `cd /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb && bash slurm/launch_rotated.sh compare`. If it stops, the same command continues it. None for the
  agent until the PI has decided. Run 2 stays closed until the PI gives its phrase.

# Project record — Rotated study, revision 3 (`sf-bragg-rotated-v2`): superseded, never ran

Stage: **history. Revision 4 above replaces its two seeds, its schedules and its next step. No job of revision 3 was submitted and no production fit
exists.** The text below is the record of commit `e17b7c8`.

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, revision 3 (commit `e4ab519`; two damaged table rows repaired on 2026-12-30). Corrections:
`prompts/Rotated_Bragg_Revision_3_Prelaunch_Corrections.md`. Usage: README, *Rotated study*. Checks and evidence:
`reports/sf-bragg-rotated-preflight/revision3.md`. Revision 2 (`sf-bragg-rotated-v1`) never ran; its record follows below.

## Stage definition

- **Hypotheses.** On zone (Z) and free (F) views a set of center queries finds more Bragg disks than the heatmap of a continued Spotiflow, if
  both keep the same trainable flow head; diffusion adds to ordinary center refinement; contrastive training adds to diffusion; the
  selected system beats the released FCU-Net.
- **Physical assumptions and units.** 256 x 256 frames, beam at (128, 128), semiangles 1, 2 and 4 mrad, 25 thicknesses from 20
  to 500 Å, A8 labels from the three `dataPots` planes, distances in detector pixels. No unrotated array is read.
- **Baselines.** Spotiflow continued from the same shared fit, the ordinary set detector, and the released FCU-Net.
- **Acceptance (validation, seeds 0 and 1, paired whole-family bootstrap, 2,000 draws, seed 0).** Recall of all accepted sites after the
  flow, within 2 px at 50 counted false positives per frame, Z and F equal: at least +2 points, both seeds above zero, lower
  bound above zero; visible and bright true-site recall not below -1 point; no more bright false positives per frame.
- **Data.** 214 training parents in 210 families; 37 validation families with 2,775 Z and 2,775 F frames. Run 2 opens the
  historical test families only after the PI's phrase. Withheld and head families stay closed.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`, as in Round B.

## PI decisions (2026-12-29, revision 3)

1. The three center detectors keep and train the flow head of Spotiflow. Every learned system is saved before and after the flow.
2. 8 GPU-hours in total on the Round B ledger and up to 60 minutes per CPU step. The extra time goes to longer matched training.
3. The own-probe check of FCU-Net is decided by 1 and 2 mrad. 4 mrad is measured and shown.
4. The A8 training cache was rebuilt as separate maintenance. All 11 array hashes, the counts and the frame order match both historical
   records. The damaged copy is kept. Details: `reports/sf-bragg-rotated-preflight/a8_cache_incident.md`.

## Cost forecast

Ceiling 8.0 GPU-hours on the Round B ledger; 0.64 used, 7.36 left. The job times every system first and then takes the longest schedule
that fits together with Run 2.

| Shared + further passes | Center price per update | Expected | With 20% margin and reserve |
|---|---|---|---|
| **4 + 8** (likely) | 0.32 / 0.30 / 0.34 s | **5.5 h** | **6.7 h** |
| **4 + 7** (likely) | 0.35 / 0.35 / 0.40 s | **5.4 h** | **6.6 h** |
| 4 + 5 | 0.46 / 0.43 / 0.49 s | 4.8 h | 5.9 h |
| 4 + 4 | 0.60 / 0.64 / 0.66 s | 5.1 h | 6.2 h |
| Run 2, afterwards | | 0.20 h | 0.30 h |

All prices and hours are estimates. The credit is the balance minus 300 s that are never requested, in the launcher and in the job alike.

- **Basis.** Prices of the shared login GPU with the flow head, rebuilt from undisturbed operations and scaled by Spotiflow (0.113 s in job
  64075300). The center detectors were never timed on a free production GPU.
- **If the estimate is wrong.** Up to about 1.0 s per center update a schedule still fits together with Run 2. From about 1.07 s nothing fits, and
  the job stops after its timing with exit code 76.
- **CPU.** One node for 10 to 20 min before and 10 to 25 min after the GPU work, projected from the rehearsal. Limit 60 min each.
- **Sessions.** Two GPU sessions of at most four hours. Calculation: `reports/sf-bragg-rotated-preflight/revision3/timing.md`.

## Concerns

1. **GPU price.** An estimate until the job has timed itself. It decides the length of training, not the design.
2. **Change of session.** The second GPU session was tested with the real job scripts and a simulated scheduler, not with real Slurm jobs. The
   terminal must stay open (`tmux`). If it closes, the same command goes on from the saved state.
3. **Two seeds and one short schedule.** The result says what pays off after common training for a few passes. It cannot name the best possible
   architecture.
4. **Common flow loss.** The matched Spotiflow differs from that of earlier rounds: its flow loss is weighted by the target heatmap alone. This makes
   the four systems comparable, but its numbers are not a repetition of Round 7.
5. **Reduced number formats.** bfloat16 in the query attention and TF32 in the convolutions change single updates by 2 to 3%. The effect on
   a full training is not known. `reports/sf-bragg-rotated-preflight/revision3/precision.md`
6. **FCU-Net.** If one of its input checks fails in the preparation, comparisons with it stay unresolved. All other results are untouched.
7. **Run 2 evidence.** The historical test families were scored in earlier rounds with other models. They are new to these systems but not
   untouched.
8. **What the lock leaves out.** Launcher, ledger, report text and figures are not part of the manifest. They cannot change a number.

## Handoff

- **Implementation.** Branch `round-b`, the commit "Correct budget, lock, cutoffs and recount of the rotated study before its launch", on top of `b064c4f`.
  It contains this record. One calculation of the usable credit; the whole decision of Run 1 in the verified manifest; no search for cutoffs in
  Run 2; a recount of every detailed table; the signal before the limit also in interactive jobs. Design, networks, losses, metrics and budget are
  unchanged.
- **Static validation.** `ruff check` and `bash -n` pass. `compare --preflight`: Slurm accepts the three requests in the interactive and in the batch
  form, without creating a job. `confirm` is refused, because Run 1 has no frozen manifest.
- **Runtime testing.** 303 tests passed on the corrected code, none failed, 5 were skipped because the login GPU was full; those 5 passed on 2026-12-29 before
  the corrections. Both runs ran end to end on synthetic patterns, Run 1 also through the real job scripts with a simulated scheduler. Evidence:
  `reports/sf-bragg-rotated-preflight/revision3.md`. Not run: any update on a free production GPU, the full data size, a real Slurm limit or change of session.
- **Scientific validation.** Pending. No hypothesis has been tested.
- **PI approval.** Approved: revision 3 with its corrections, the A8 cache repair, 8 GPU-hours and 60 minutes per CPU step (2026-12-29); the
  corrections before the launch, commit and push to `round-b`. Not approved: any submission by the agent, access to test or withheld arrays, Run 2, a merge into
  `main`.
- **Next authorized action at that time; superseded by revision 4.** The PI starts Run 1 by hand, inside `tmux`:
  `cd /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb && bash slurm/launch_rotated.sh compare`. If it stops, the same command continues it. None for the
  agent until the PI has decided. Run 2 stays closed until the PI gives its phrase.

# Project record — Rotated study, revision 2 (`sf-bragg-rotated-v1`): superseded, never ran

Stage: **history. Revision 3 above replaces this design, its budget and its next step. No job of revision 2 was submitted and no production fit
exists.** The text below is the record of 2026-12-29 before the PI's decisions on revision 3; its open decisions are settled there.

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, revision 2 (commit `8125dc7`). Usage: README, *Rotated study*. Checks and evidence for
the review: `reports/sf-bragg-rotated-preflight/revision2.md`.

## Stage definition

- **Hypotheses.** On zone (Z) and free (F) views, a center detector finds more Bragg disks than a continued Spotiflow;
  diffusion adds to ordinary center refinement; contrastive training adds to diffusion; the trained systems beat FCU-Net.
- **Physical assumptions and units.** Those of Round 7: 256 x 256 frames, beam at (128, 128), semiangles 1, 2 and 4 mrad,
  25 thicknesses from 20 to 500 Å, A8 labels, distances in detector pixels. No unrotated array is read.
- **Baselines.** Spotiflow continued from the same shared fit, the ordinary set detector, and the released FCU-Net.
- **Acceptance (validation, seeds 0 and 1, paired whole-family bootstrap, 2,000 draws, seed 0).** Recall of all accepted
  sites at 50 counted false positives per frame, Z and F equal: at least +2 points, both seeds above zero, lower bound
  above zero; visible and bright true-site recall not below -1 point; no more bright false positives per frame.
- **Data.** 214 training parents in 210 families; 37 validation families with 2,775 Z and 2,775 F frames. Run 2 opens the
  historical test families only after the PI's phrase. Withheld and head families stay closed.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`, as in Round B.

## Cost forecast

Ceiling 4.0 GPU-hours on the Round B ledger; 0.64 used, 3.36 left. The job times all systems first and then chooses by time alone.

| Shared + further passes | Expected | With 20% margin and reserve |
|---|---|---|
| 4 + 4 | 3.0 h | 3.7 h |
| 2 + 4 | 2.9 h | 3.5 h |
| **2 + 3** (likely) | **2.3 h** | **2.8 h** |
| Run 2, afterwards | 0.20 h | 0.29 h |

- **Basis.** Spotiflow 0.117 s per update; that is the price with Round B's extra block (job 64157938), plain Spotiflow took 0.113 s
  (job 64075300). Center detectors 0.31, 0.32 and 0.36 s, rebuilt from undisturbed kernel times on the shared login GPU and
  scaled by Spotiflow. They were never timed on a free production GPU; up to 0.36, 0.37 and 0.41 s is realistic.
- **End of a pass.** The table assumes 6 s. About 12 s is more likely for the center detectors; 2 + 3 then costs 2.35 h, 2.9 with margin.
- **If the estimate is wrong.** The three center prices average 0.33 s. Up to 0.37 s the plan 2 + 3 still covers Run 2 with
  margin, up to 0.415 s Run 1 alone (0.35 and 0.40 s with 12 s per pass end). Above that nothing fits, and the job stops after its
  timing (about 0.1 h) with exit code 76. Calculation: `reports/sf-bragg-rotated-preflight/timing_and_budget.md`.

## Concerns and open decisions

1. **FCU-Net at 4 mrad (decision before the launch).** The Round 3 input check asks whether the map fits better with the
   frame's own probe than with that of another angle. On rotated training frames this holds for 91% at 1 mrad and 93% at
   2 mrad, but only for 52% of 432 frames at 4 mrad, mostly because of thin and crowded patterns. With the declared panel the
   check passes with a probability of about 0.20 (95%: 0.04 to 0.50). If it fails, all comparisons with FCU-Net stay without a
   verdict; its numbers and intervals are still reported. Setting `fcunet.probe_angles: [1, 2]` before the launch bases the
   verdict on the two angles that can show an input error. All other input checks pass. Calculation: `fcunet_probe_check.md` in the evidence folder.
2. **Two seeds and one short schedule.** The result says what pays off after common training for a few passes. It cannot
   name the best possible architecture.
3. **Run 2 evidence.** The historical test families were scored in earlier rounds with other models. They are new to these
   systems but not untouched.
4. **Damaged file set of an earlier round.** On 2026-12-29 (15:20 to 15:25) a faulty test helper of this study overwrote
   `sf-bragg-a8-v1/training_cache/train` in the runs folder with 36 synthetic frames. The helper is fixed and no other
   file was found changed. This study does not use the cache, and earlier code refuses it because its frames do not match. It
   can be rebuilt from the intact A8 tables and compared with the recorded hashes. That reads unrotated labels, so it waits
   for the PI's approval. The A8 command itself would not repair it. Cause, files, prevention and recovery: `a8_cache_incident.md`.
5. **Existing test that depends on the folder name.** `tests/test_round7_miniature.py` fails in this worktree in its last
   package check, because a path is only shortened if the checkout is called `20_spotiflow`. With the setting
   documented in Round B it passes (3 of 3). It is unrelated to this study and was left as it is. Details: `round7_miniature.md`.
6. **Precision.** The query attention runs in bfloat16. At equal weights the centers move by less than 0.001 px; the effect on a full
   training is not known. The convolutions use TF32, as in all earlier rounds. One text field stored with each fit
   (`rotated/training.py:73`) wrongly says "all else in 32 bits"; the source was not touched. Details: `attention_precision.md`.

## Handoff

- **Implementation.** Branch `round-b`, the commit "Add rotated Bragg detector study for independent review" on top of `8125dc7`. New:
  `configs/rotated.yaml`, `src/bragg_spotiflow/rotated/`, `slurm/launch_rotated.sh`, `slurm/rotated_{cpu,gpu}.sbatch`,
  `tests/test_rotated_*.py`, `tests/rotated_helpers.py`, `reports/sf-bragg-rotated-preflight.md` and the folder of the same name.
  Changed: `src/bragg_spotiflow/roundb/setmodel.py` (faster sampling gradient and attention, same design; it also serves the
  stages `set` and `diffusion` of Round B, which never ran), the README (one section) and this record. Outcome: Run 1 and Run 2
  are complete, from the census to the report.
- **Static validation.** `ruff check` and `bash -n` pass. `compare --preflight`: Slurm accepts the three requests without
  creating a job. `confirm` is refused, because Run 1 has no frozen manifest.
- **Runtime testing.** All tests of the study and of Round B pass; both runs ran end to end on synthetic patterns; Run 1 ran
  through on six real parents. Evidence: `reports/sf-bragg-rotated-preflight.md`. Not run: any update on a free production
  GPU, the full data size, and a Slurm time limit in a real job. The GPU job times itself before the first fit.
- **Scientific validation.** Pending. No hypothesis has been tested.
- **PI approval.** Approved on 2026-12-29: the implementation of both runs; commit and push to `round-b` for an independent review.
  Not approved: any submission, access to test or withheld arrays, a merge into `main`, a change of `fcunet.probe_angles` or of the
  design, a larger budget, and the repair of the A8 training cache (concern 4).
- **Launcher change after the publication (2026-12-29, uncommitted, not yet part of the review).** The PI asked for short waits on GPU
  and CPU. Both launchers (`rotated/launch.py`, `roundb/launch.py`) now run their jobs one after another with `srun` in the
  interactive QOS instead of a chain in `debug` and `shared`; NERSC also forbids production runs in `debug`. The design, the data
  and every code digest are unchanged. `GPU_QOS=shared CPU_QOS=regular` keeps the unattended chain. Outcome: the launcher tests of
  Rounds 6, 7, B and of this study pass, and Slurm accepts the three requests (`--preflight`). Not run: a real `srun` job. Slurm's
  signal 150 s before the limit exists only in the chain; the GPU job still stops itself 180 s before the limit.
- **Next authorized action.** None. See the record of revision 3 above.

# Project record — Round B: controlled follow-ups to Round 7 (`sf-bragg-roundb`)

Stage: **`context` is finished and verified (2026-12-29). Attention finds no more weak sites than the matched convolution, so Mixed
stays unchanged. Waiting for the PI's decision on the next step. Round 7 (Round A) is verified and unchanged.**

Brief: `prompts/Spotiflow_Round_7_Agent_Prompt.md`, Sections 5 to 9. Usage: README, *Round B*.

## PI decisions (2026-12-28)

1. **Start of the set detectors: approved.** D0 to D3 of a seed start from the same trained reference detector (Original or
   Mixed, whichever Round A confirms) and fine-tune it. This covers its whole U-Net, both the downward and the upward path,
   and the angle conditioning. New parts start from random values. Budget, frames, optimizer settings and three decoder
   evaluations are equal. Conclusions come from comparisons among D0 to D3. Those against the reference are descriptive
   and carry no recommendation. There is no run from random weights; the configuration check refuses one.
2. **Lattice feature R2: rejected.** The configuration check refuses it, and the scorers refuse a table with lattice
   distances. A lattice fit may only describe finished results. It never enters inputs, targets, losses or inference.
3. **Code: committed** to the local branch `round-b`. No push, no merge, no job.

On 2026-12-29 the PI asked to push `round-b` to GitHub for an independent review by another agent. No merge, no job.

## PI decisions (2026-12-29, after the review)

1. **Reference arm: Mixed, for an exploratory Round B.** The conclusions of Round A stay as they are: Original under the
   declared rule. Experiment `sf-bragg-roundb-mixed`, `configs/roundb_mixed.yaml`. The choice came after the validation
   results, so every result of the round is a lead and no confirmation.
2. **The recommendations of the review are to be implemented** after a check of every point. The angle conditioning (FiLM)
   stays in all architectures. R2, artificial rotations and lattice assumptions stay excluded.
3. **First experiment: `context`,** attention against the matched convolution. 4 GPU-hours for the whole round, few jobs.
4. **Commit and push to `round-b`; no merge and no job.** The launch needs its own approval.

What the review found, what was confirmed and what changed: `reports/sf-bragg-roundb/review_response.md`.

## PI decisions (2026-12-29, after the second review)

1. **Implement the two reporting corrections** of `prompts/Spotiflow_Round_B_Reporting_Followup.md`, push to `round-b`, no merge.
2. **`context` is the next run:** Mixed as reference, FiLM kept, both seeds, 4 GPU-hours for the whole round, few jobs.
3. **Only the PI submits jobs.** The agent prepares the command, and verifies and publishes light results afterwards:
   reports, tables and figures, no data sets, checkpoints or caches. No later stage may run.

## Result of `context` (2026-12-29, validation, 8,325 frames, 37 families)

Summary, figure and tables: `reports/sf-bragg-roundb/context/summary.md`. Exploratory, see the PI decision on the reference.

| Weak recall on Z and F at 50 false positives per frame | Points | Seeds 0 / 1 | Rule |
|---|---|---|---|
| Attention against convolution (declared) | -0.02 [-0.28, +0.23] | +0.06 / -0.10 | keep the convolution: +3 is excluded |
| Attention against Mixed | +0.18 [-0.11, +0.46] | +0.34 / +0.02 | keep Mixed: +3 is excluded |
| Convolution against Mixed | +0.20 [+0.07, +0.36] | +0.28 / +0.12 | keep Mixed: +3 is excluded |

- **Hypothesis not supported:** one global attention block at 32 x 32 does not form better candidates than a convolution block
  of equal size. Both blocks are in use, so the null result does not come from an idle block.
- **56% of the weak Z and F sites have no candidate within 2 px** in Mixed, attention and convolution alike. Weak sites above the
  visibility cutoff are found to 84%, those below it to 5%.
- **Not part of the decision:** on U the convolution finds 2.5 points more weak sites than Mixed [+1.6, +3.7], with 21% fewer
  bright errors at the common recall [16, 27].

**Recommendation (the PI decides).** Start no further GPU stage yet. First measure on the CPU, from saved tables and frames, whether
the missed weak sites carry enough signal at their known positions to be told apart from matched background. If they do not,
a detector could place them only by completing the pattern from its neighbors, and the primary endpoint should change. If they do,
`set` remains worth a test, although this result weakens its case: it also aims at candidates that the heatmap does not form.
This check does not exist yet and is not approved.

## Stage definition

- **Hypotheses.** One per stage: neighbors help to rank candidates (R3 against R1); a correction from local features brings
  the centers of the same pairs closer (four refiners against the unrefined centers); more weight on bright errors removes
  them (targeted against the reference and against shuffled weights); global context forms better candidates (attention
  against a convolution block of equal size); communication between movable centers forms better candidates (D1 against D0);
  denoising adds to that (D3 against D1, interaction from all four arms).
- **Physical assumptions and units.** Those of Round 7. Distances are detector pixels, corrections at most 2 px.
- **Baseline.** The Round 7 fit of the same seed: Mixed (PI decision of 2026-12-29). `configs/roundb.yaml` still follows
  Round A and would take Original.
- **Acceptance (validation, primary panel, seeds 0 and 1, paired whole-family bootstrap, 2,000 draws, seed 0).** The Round 7
  rule with these minima: weak recall +0.030, pairs +0.050, bright errors at common recall -15%, median center error -10%.
  Safeguards of -0.010 on visible and bright true sites. In addition: better distinct coverage with equally long
  candidate lists for `context`, `set` and `diffusion`; no higher 90th percentile of the center error for `refine`; for
  `bright` the safeguards also at common recall, and the same direction against the shuffled weights. Since the review: a
  weak-site gain with more bright errors at 50 false positives per frame is held for review, and a stage replaces the
  reference only if its candidate also beats the unchanged reference.
- **Data.** Detector training, order of the frames and the validation panel are those of Round 7. The scorers and refiners
  use the reserved head families, which no detector has seen. Test and withheld families stay closed.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`: Python 3.12.12, torch 2.14.1+cu130, spotiflow 0.6.5.

## Known before the launch

- **Only 26 head families remain** (26 specimens, 286 views; 67 families before the exclusion of distorted cells). Counted
  from the catalogs with the Round 7 rule. Expected head part: at most 5,850 frames.
- **Sites per frame** (A8, 47,175 original training frames of Round 5): accepted median about 560, 99% about 1,330, largest
  about 1,714; with unresolved sites 99% about 2,040. The query rule therefore points to 1,500 to 2,400 queries. The final
  number comes from Round A's own training frames.
- **Decoder memory** at 2,000 queries, measured as saved tensors on the CPU: 0.42 GB per frame and evaluation with attention,
  0.29 GB without; 20 and 14 GB per batch of 16 frames with three evaluations, on top of the U-Net.

## Concerns and recommendations

- **Reference arm: Mixed (decided 2026-12-29).** Original trains on U views only, while the decision is made on Z and F: 79 to
  80% of its false positives on F views line up with the image axes (true sites 11%, Mixed 22 to 24%). Mixed finds 20 points
  more visible sites on Z and F, but loses 8.7 points of weak sites on U and makes more bright errors at 50 false positives
  per frame (7.50 against 4.26). The routes recommend `context` with either arm. Numbers: Round 7 record.
- **The primary endpoint is hard to move.** Mixed finds 5.0% of the weak Z and F sites, so +3 points means 60% more, almost all
  of it from sites below the visibility cutoff or without a measurable contrast.
- **Times of the decoder evaluations: open until `set`.** The current [1, 2/3, 1/3] gives inputs with 64, 16 and 4 px of noise,
  although training covers 1 to 64 px; [1, 0.5, 0] gives 64, 8 and 1 px. All four set detectors use the same clock, so the PI
  has to fix it before D0 and D1. It does not concern `context`.
- **Ranking: expect no gain from attention.** Round 5 excluded a useful gain of R3 over R1 (-0.001 [-0.011, +0.008]) with 67
  families, and R3 overfitted them. Now there are 26. Recommendation: run `ranking` only if Round A shows a large coverage
  gap, read it as a repetition on new views, and do not add capacity.
- **The data cannot show generality yet.** The usable crystals are cubic, orthorhombic or tetragonal: 103, 74 and 37 of
  the 214 training specimens, 16, 6 and 4 of the 26 head specimens. Round 7 excludes every monoclinic, triclinic and
  trigonal specimen and 97 of 98 hexagonal ones, because their simulated cell was written distorted. This repairs the
  data and involves no lattice fit to a pattern. Still, a network can learn right-angled patterns from such frames
  although nothing in the method asks for them. Recommendation: before any claim about low-symmetry, disordered or
  amorphous material, simulate such structures correctly and test on them. That is a stage of its own.
- **Bright errors: the target is ambitious.** Round 5 measured 7.2% [5.6, 9.1] fewer bright errors with the same penalty;
  15% is needed now. Protection of zone and free views rests on accepted and unresolved sites only, because the Round 5
  stability test exists for original views. Recommendation: run it only if Round A finds a much larger eligible pool.
- **One attention block is a weak test of H2-DETR.** The paper uses 6 to 8 blocks at stride 16, 2 at stride 32 and a
  distilled backbone. Here one block at stride 8 starts from zero in a U-Net trained from random weights. A null result
  excludes this block, not global context. The median spacing of 6.7 px is below one 8 px token, and 70%
  of the lost close pairs in Round 6 never had two maxima, which context cannot repair at that resolution. The two blocks
  match in parameters (0.04%), not in operations.
- **The set detector starts from the reference encoder.** From random weights 4 passes would undertrain it. D0 to D3 are
  matched with each other, but their encoder has seen twice the passes of the reference, so `D against reference` is
  descriptive (PI decision 1). One use of it remains: the brief opens D2 and D3 only if D1 is competitive with the
  reference and leaves a coverage or localization problem. This gate decides GPU time, not a result.
- **Query attention scales poorly to these frames.** 2,000 queries are seven times the 300 of the papers, matching
  takes 50 to 135 ms per batch beside the GPU, and the initial centers lie on an even grid. D0 and D2 cannot exchange
  information, so they form duplicates; all arms share the 2 px suppression to keep the interaction readable.
- **DiffuDETR's noise schedule does not fit a crowded pattern.** Its last of three steps still has about 37 px of noise, five
  times the disk spacing. The noisy point then lies next to its own site in 2% of the cases, so the assignment, not the
  noise, defines the target. Here training covers 1 to 64 px, geometric in time. `schedule: cosine` gives a
  variance-preserving process, which alone does not reproduce the paper. Clean-center prediction follows the brief;
  DiffuDETR predicts the noise.
- **The denoising arms differ in more than denoising.** Starts, training inputs, time schedule and boundary rule change as
  well, so D3 against D1 measures all of that together. Only D1 against D0 and D3 against D2 isolate one thing, the
  communication between queries.
- **Chord and geodesic loss differ little where refinement works.** Chord = 2 sin(angle/2). Against a zero correction the
  angle is 4% larger than the chord at 0.5 px, 11% at 1 px and 24% at 2 px. Both weigh large pixel errors less, by the local
  scale 2/(1+r²): at 2 px one fifth of the weight at zero. That is the wrong direction for the 90th percentile.
  Recommendation: judge `offset` and `flow_l1` first. All four are fitted in one pass, so the other two cost little, but
  they are secondary, as the brief defers the geodesic loss.
- **Little room for refinement.** The labels are not the limit at 1 mrad: Round 7 found the disks within 0.015 px (median) of
  the A8 centers. With Mixed the route is supported by a small margin: perfect centers would add 3.4 and 3.3 points of
  recall within 1 px, minimum 3 (2.5 and 2.3 with Original).
- **Six more comparisons on one validation panel** of 37 families, with two seeds each. A stage that
  succeeds is a lead for one locked test, not a final result.

## Budget

Ceiling 4.0 GPU-hours for the whole round and all its configurations, failures included. `context` used 0.64 (forecast 0.67);
3.36 are left. `set` and `diffusion` together need 3.52 with margin and no longer fit. Prices: Round 6 and Round 5 measurements;
the factors for the penalty (1.5), the extra block (1.1) and the set detectors (2.5) are assumptions. The GPU job
measures its own prices at full size before the first fit. The table dates from before Round 7 had finished; with its
measured prices `context` needs 0.67 GPU-hours, 0.85 with margin.

| Stages in one GPU job | Expected GPU-hours | With 20% margin |
|---|---|---|
| `ranking` | 0.22 | 0.31 |
| `refine` | 0.25 | 0.35 |
| `context` | 0.69 | 0.87 |
| `bright` | 0.50 | 0.65 |
| `set` (D0, D1) | 1.42 | 1.76 |
| `diffusion` (D2, D3) | 1.42 | 1.76 |
| `ranking,refine,context` | 1.01 | 1.26 |

## Handoff

- **Implementation.** Branch `round-b` (worktree `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb`), the commit that
  adds this record on top of `745bd04`: `configs/roundb.yaml`, `src/bragg_spotiflow/roundb/`, `slurm/launch_roundb.sh`,
  `slurm/roundb_{cpu,gpu}.sbatch`, `tests/test_roundb_*.py`, `tests/roundb_helpers.py`, the README section and this record.
  No Round 7 file changed. Outcome: all arms of the six stages, their controls, the launcher and the evaluation are
  complete. 2026-12-29, after the review, the commit that adds `reports/sf-bragg-roundb/review_response.md`: Mixed as a
  separate experiment with routes of its own, the D1 gate also with an approval, results that depend on their inputs, one
  budget for all configurations, equal feed-forward starts, corrected noise descriptions, and the additional tables and
  conditions of the evaluation. After the second review, the commit that adds `evidence/preflight_followup.txt`: status and
  report show the declared comparison and the conclusion separately and only while current; corrected statements on the angle.
  2026-12-29, for the CPU job of `context`: CPU jobs of at most 30 minutes go to the `debug` QOS (`roundb/launch.py`,
  `configs/roundb.yaml`; resources are not part of the identity of a result).
- **Static validation.** 2026-12-28: `ruff check`, `compileall` and `bash -n` pass on all Round B files. The launcher stops
  with "Round A has not written its routes yet", as it should today. Its requests were checked against stand-ins for
  Slurm only; `sbatch --test-only` has to wait for a verified Round 7. 2026-12-29: `ruff check` and `bash -n` pass again, and
  `sbatch --test-only` accepts the requests of `context`. The same after the review, with Mixed as reference, and after the
  second review.
- **Runtime testing.** 2026-12-28, on a login node without a GPU.
  - 86 Round B tests pass. They show, among others: both context arms start with exactly the outputs of the reference;
    a penalty fit without extra weight reproduces the Round 7 fit bit by bit; interrupted D1 and D3 fits continue bit by
    bit; scorers and refiners change nothing but the score or the center; more candidates alone cannot raise the coverage.
    Six tests cover the PI decisions: D0 to D3 start from the reference weights, differ only in mixing and denoising, and
    a training step changes the encoder; another start and R2 are refused; only the evaluation imports a lattice module;
    scorers have no lattice input; comparisons with the reference are descriptive.
  - 184 tests of Round 7 pass in this checkout: all of its test files but the slow miniature, which was not repeated.
  - The whole chain ran on a synthetic archive: Round 7, then all six stages with both seeds, one Slurm-style interruption,
    and the decisions. The interrupted job ended with code 75 and resumed to completion. A second run of all stages in one
    job reused all 16 fits unchanged and reproduced their 18 candidate tables exactly. The 494 Round 7 files stayed
    byte-identical.
  - Scorers and refiners were refitted in the second run, with 6 instead of 3 CPU threads. Their 12 tables then differ by
    rounding: for seed 0 at most 1.5e-7 in score and 1.5e-5 px. With equal thread counts they repeat exactly (seed 0).
  - After the PI decisions were built in, all six stages were trained again on the synthetic archive with the first thread
    count. Weights and optimizer states of all 16 fits and all 30 candidate tables equal those of the first run, so the
    changes altered no number. The four comparisons with the reference now carry no recommendation. In the first attempt
    the memory limit of the login node (30 GB per user) stopped two stages; they were repeated to completion.
  - 2026-12-29, against the verified Round 7: the plan resolves (reference Original, 2,000 queries). `preflight` passes:
    Slurm accepts both requests of `context` (0.67 GPU-hours expected, 0.85 with margin). Both context arms, D0 and D1 took
    two CPU updates from the real frames and, for D0 and D1, the real checkpoint: finite losses, equal first loss
    within each pair. Nothing was written to the runs folder. Evidence: `reports/sf-bragg-roundb/evidence/`.
  - 2026-12-29, before the push: 961 of the 963 tests of the repository pass, among them all 86 of Round B and all 187 of
    Round 7 with its slow chain. One needs a GPU; one of the first detector version needs its own smoke data. Table:
    `reports/sf-bragg-roundb/verification.md`.
  - 2026-12-29, after the review: 993 of the 995 tests of the repository pass, among them all 118 of Round B and all 187 of
    Round 7 with its slow chain; the two others need a GPU and separate smoke data. All six stages ran again on a synthetic
    archive with Mixed as reference; `set` and `diffusion` were refused despite an approval and then run with that check
    switched off outside the repository. On real frames both context arms and D0 and D1 took two CPU updates with finite,
    pairwise equal first losses, and every slot shows 2 U, 1 Z and 1 F over four passes. FiLM is in use in
    the context arms and D0 to D3 (R1, R3 and the refiners were not measured). The preflight with Mixed passes. All 2,743 Round A files are unchanged. Evidence: `reports/sf-bragg-roundb/`.
  - 2026-12-29, after the second review: all 124 Round B tests pass, six of them new for status and report. No other test was
    repeated, because only `roundb/{report,launch,work}.py`, tests and documents changed. The preflight passes again without
    a submission. Evidence: `reports/sf-bragg-roundb/evidence/preflight_followup.txt`.
  - 2026-12-29, `context` on the real data: GPU job 64157938 (38 min, four fits of 4,008 finite updates, first step repeats
    exactly for both arms, at most 7.8 GB of GPU memory allocated) and CPU job 64163465 (9 min), both at commit `023ec8a`, exit
    code 0. The CPU job ran with the launcher change above, uncommitted at that time. The pending CPU job 64157940 was cancelled
    before it started. All 124 Round B tests pass with the launcher change.
  - Not run: `ranking`, `refine`, `bright`, `set` and `diffusion` on a GPU, and the head part on the real archive.
- **Defects that the checks found, all fixed.** The refinement stage judged the 90th percentile instead of the median; the
  bright stage lacked the safeguards at common recall and the condition against shuffled weights; the price of the
  scorers was 2.5 times too low; the lattice distance of sites used the fitted anchors; a new wording of the report would
  have forced a repetition of the GPU inference; the job timed stages whose fits all existed.
- **Scientific validation.** `context`: done, exploratory, negative (section *Result of `context`*). Separate code matched all
  97,675,969 detections again and reproduced every effect, interval and decision; training and inference were not repeated.
  Evidence: `reports/sf-bragg-roundb/evidence/context_recount.txt` and `context_block_check.txt`. All other stages: pending, their
  hypotheses are untested.
- **PI approval.** On 2026-12-28 the PI approved the implementation, the start of the set detectors and the local commit,
  and rejected R2. On 2026-12-29 the PI approved the push of `round-b` for a review, then Mixed as the exploratory
  reference, the changes that the review recommends, and their push, and then the reporting corrections and the preparation of
  `context`. The PI started its jobs. A merge and every later stage are not approved. The result of `context` awaits the PI's review.
- **Next authorized action.** None beyond the push of these results to `round-b`. The PI decides whether to do the signal check on
  the CPU, open another stage or end Round B.

# Project record — Round 7: native simulations at other orientations (`sf-bragg-round7`)

Stage: **implemented and checked on the CPU (2026-12-28). Nothing was submitted and no fit exists. Waiting for the PI's
launch.**

Brief: `prompts/Spotiflow_Round_7_Agent_Prompt.md` (commit `a710992` on origin/main). Usage: README, *Round 7*.

## Stage definition

- **Hypothesis.** On material families that the detector never saw, replacing two of four repeated original views (U) by one
  native zone view (Z) and one native free view (F) raises the recall of weak sites at the same number of updates and the
  same false-positive cost.
- **Physical assumptions and units.** A8 sites from the mean of the three simulated potential planes of one view and depth
  are the reference; unresolved sites count neither way. Distances are detector pixels (0.02 1/Å), angles mrad (1, 2, 4),
  thickness Å (20 to 500). Zone and free are archive categories; the crystal axes that were written are not known.
- **Baseline.** Original shows U four times per slot (parent, depth, angle). Mixed shows U twice, Z once and F once. Both
  use the MS4 network of Round 6 from random weights, with the same initial weights, order of slots and learning rates.
- **Acceptance (validation, paired whole-family bootstrap, 2,000 draws, seed 0).** Weak-site recall at 50 counted FP per
  frame, mean of Z and F, Mixed minus Original. Adopt only with a mean of at least +0.030, both seeds above 0, a lower
  bound above 0, and lower bounds of at least -0.010 for visible and for bright true sites. A loss of more than 0.030 on
  U, Z or F holds an adoption for review. An upper bound below +0.030 excludes a useful gain.
- **Data and seeds.** The frozen Round 5 and 6 family split without the distorted specimens (next section). Seeds 0 and 1.
  No array of the test (161 families), withheld (42) or reserved scorer families (67) is opened. Validation families were
  seen in earlier rounds, so the result is developmental.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`: Python 3.12.12, torch 2.14.1+cu130, spotiflow 0.6.5.

## Known before the launch

The metadata census reproduces every number and fingerprint of the dataset audit: 1,000 specimens in 950 families, of
which 654 (616 families) have a distorted source cell and leave with their 6,522 complete views. What remains, before the
stacks themselves are checked by the first job:

| | Detector training | Validation |
|---|---|---|
| Specimens with U, Z and F (families) | 214 (210) | 37 (37) |
| Views U / Z / F | 214 / 1,070 / 1,068 | 37 / 185 / 184 |
| Specimens per crystal system | cubic 103, orthorhombic 74, tetragonal 37 | cubic 15, orthorhombic 14, tetragonal 7, hexagonal 1 |

- **What the result can speak for.** Cubic, orthorhombic and tetragonal crystals only. Every monoclinic, triclinic and
  trigonal specimen of both parts is distorted, and all hexagonal ones but Li2Ti3MnO8. With 37 validation families the
  intervals will be wider than in Round 6 (161 test families).
- **Planned per fit.** 5,344 of 5,350 triplets, 1,002 updates per pass, 4,008 updates.
- **The threshold of the audit has no clear gap.** The relative metric change of three kept specimens is 2.1e-7 (RuF6),
  2.5e-7 (NaFeO2) and 8.6e-7 (Li2Ti3MnO8); the smallest excluded one is 2.1e-6 (RuRhS4). The audited limit of 1e-6 is
  used unchanged.
- **Other defects of the legacy archive stay as limits, not as reasons for exclusion.** 817 of 1,000 supercells lack atoms,
  6 XYZ files have one corrupted coordinate, and no written structure of a rotated view exists.
- **Checks on real detector-training views, read through the access guard.** 22 views passed all technical checks. The
  three potential planes are aligned within 0.001 px. A8 labels of 6 specimens equal the archived run exactly
  (126,114 sites, difference 0). Measured disks sit on the A8 centers: median offset at most 0.015 px at 1 mrad for
  each of U, Z and F (5,048 isolated sites in 54 views).
- **The target can separate the close pairs in question.** After target generation and decoding, two analytic centers
  2.5 px apart stay separate in 96 to 100% of the cases, from 2.75 px on always.

## Budget

Hard cap 6.0 GPU-hours for the whole round, failures and later checks included; none is used. Forecast from the unit
times that Round 6 measured on the same GPU type; the GPU job measures its own prices before the first fit.

| | Expected GPU-hours | With 20% margin |
|---|---|---|
| Default command: four fits 0.53, inference 0.12, start and end 0.07 | 0.72 | 0.92 (requested: 00:55:00) |
| Mixed-wide, only through `extensions` if its trigger holds | 0.33 | 0.45 |
| Eight-pass, only through `extensions` if its trigger holds | 1.14 | 1.42 |

- **Requests.** Three jobs. CPU preparation: 128 threads, about 10 min expected, 1 h limit. GPU: one shared A100, about
  43 min expected, 55 min limit. CPU evaluation: 128 threads, about 20 min expected, 1 h limit. The CPU times are scaled
  from production-size measurements with fewer processes.
- **Space.** About 44 GB on scratch.

## Deviations and choices

- **Timed updates.** The 200 updates of the brief are divided between the two arms; the slower price counts.
- **Fragile results.** The complete rule, safeguards and flags included, is repeated without each family. The interval of
  that case uses the draws that do not contain the family.
- **One table per fit and part** instead of many shard files; it is compressed and split into row groups.
- **Head-family arrays are not opened**, so the inputs of a later ranking comparison still have to be prepared.
- **Layer layout.** Widths and depths come from the cached configuration file of the official model. Its weights are never
  loaded. If the file is missing, the run stops instead of downloading it.
- **Parallel or nearly equal views stay in the comparison.** It is repeated without them.
- **Mixed-wide and Eight-pass are secondary.** They are scored on the primary panel only and never start by default.
- **Later comparisons.** A route needs its minimum benefit in both seeds. The estimate assumes that new candidates would
  be found as often as the present ones, and that a perfect ranking could use every distinct candidate except the share
  expected by chance. Weak sites below the visibility cutoff count: 98% of the weak sites that MS4 found on the Round 6
  validation set lie below it. Their share is shown as a risk. Among supported routes the largest recoverable loss, in
  units of its minimum, is recommended.

## Handoff

- **Implementation.** Revision `6c3d2e3` plus uncommitted files: `configs/round7.yaml`, `src/bragg_spotiflow/round7/`,
  `slurm/launch_round7.sh`, `slurm/round7_{cpu,gpu}.sbatch`, `tests/test_round7_*.py`, `tests/round7_helpers.py`, the
  README section and this record. No existing source file changed. Outcome: complete.
- **Static validation.** 2026-12-28: `ruff check` on `src` and `tests`, `compileall` and `bash -n` pass.
  `launch_round7.sh preflight` (`sbatch --test-only`) accepted the three requests, and `all --gpu-hours 6 --dry-run`
  printed them. No job was created.
- **Runtime testing.** 2026-12-28, on a login node without a GPU. Logs and helper scripts:
  `<runs>/sf-bragg-round7-checks/`.
  - 184 quick Round 7 tests pass: launcher and budget 48, evaluation 45, diagnostics 31, identity and access 28,
    labels 12, decoder 11, training 9.
  - Three slow tests run the whole chain on a synthetic archive, from the census to the verified package, and pass.
    Interrupted runs (Slurm signal, hard kill) end with the same weights and candidates, bit for bit, as an
    uninterrupted one.
  - Both conditional checks ran on the synthetic archive with forced triggers. Two extreme inputs, a much better Mixed
    and undefined recalls, lead to "adopt" and "unresolved" as they should.
  - Rehearsal of the whole chain on real detector-training images under synthetic names (17 depths, 24 updates per fit,
    started from Round 6 weights): verified. It tests the code on real images; its numbers mean nothing.
  - Real archive: the census agrees with every count and fingerprint of the audit. All tables up to the training order
    were built at full size from it, with invented scans and labels.
  - Production size (8,262 and 22,032 frames, made by repeating the rehearsal): scoring, family draws, diagnostics,
    recount and the slow serial steps of the preparation were timed. This is the basis of the CPU times above.
  - 678 tests of the earlier rounds pass. Their slow and CUDA tests were not run.
  - Not run: anything on a GPU, and the CPU jobs on the real archive at full size.
- **Defects that these checks found.** All are fixed, the first five with a test of their own. The first four could have
  stopped a production job.
  - Matching bright errors failed when every bright true site already had a partner.
  - The list of bright detections took on the order of 100 GB per fit.
  - The report and the recount failed on undefined values.
  - Two broken views, each with an empty measured plane, counted as copies of each other.
  - The eligibility figure still counted views that exist only in the catalog.
  - A launcher test wrote its stand-in archive to `reports/sf-bragg-round7.zip`. After the real run it would have
    replaced the finished package. The Round 7 tests now write to temporary folders only: after all quick tests the
    project and runs folders held no new or changed file, Python caches aside.
- **Scientific validation.** Pending. No fit exists and the hypothesis is untested.
- **PI approval.** On 2026-12-27 the PI asked for the implementation, the CPU checks and a preflight without submission.
  The launch, a commit and any later stage are not approved.
- **Next authorized action.** The PI starts the round with
  `bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round7.sh all --gpu-hours 6`.

# Project record — Round 6: more heatmap grids for close pairs (`sf-bragg-round6`)

Stage: **complete and verified (2026-12-27). MS16 is not adopted: the test excludes a useful gain on close pairs. Waiting
for the PI's decision on the next stage.**

Brief: `prompts/Spotiflow_Round_6_Agent_Prompt.md` (commit `8400cea`). Usage: README, *Round 6*.

## Stage definition

- **Hypothesis.** Supervising twelve extra intermediate heatmap grids (MS16) lets the same detector find both members of
  close pairs more often than the four native grids (MS4), at the same false-positive cost.
- **Physical assumptions and units.** A8 peaks (z >= 5) from the simulated potentials are the reference; unresolved sites
  count neither way. Distances are detector pixels on the 256 grid, angles mrad (1, 2, 4).
- **Baseline.** MS4 is the Round 5 system B0: same network, flow, input, labels, order, optimizer and decoder. MS16 adds
  no parameter. Both give the auxiliary heatmaps the same total weight.
- **Acceptance (test, paired whole-family bootstrap, 2,000 draws, seed 0).** MS16 minus MS4 in the share of pairs at
  2.5 <= d < 4.0 px with both centers found at 50 counted FP per frame. Adopt only on the full schedule with a mean of
  at least +0.020, every seed favorable, lower bound above 0, and AP and weak-recall bounds of at least -0.010. An upper
  bound below +0.020 excludes a useful gain. A shorter schedule is exploratory.
- **Data and seeds.** The Round 5 split: training 47,175 frames of 598 families, 2,948 updates per epoch; validation
  6,525; test 12,900, opened once after the lock; 3,225 withheld frames stay closed. Seeds 0, 1, 2.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`: Python 3.12.12, torch 2.14.1+cu130, spotiflow 0.6.5.

## Result (2026-12-27, test split, 12,900 frames, 161 families)

Means over three seeds, four epochs (the preferred schedule), at 50 counted FP per frame; brackets are 95% family bootstrap
intervals. Lock `3dd4a4349e11`, package `reports/sf-bragg-round6/`, independent recount passed (`metadata/verification.json`).

| Endpoint | MS4 | MS16 | MS16 minus MS4 | Seeds 0, 1, 2 | Needed | Met |
|---|---|---|---|---|---|---|
| Pairs at 2.5-4 px found | 0.059 | 0.048 | -0.010 [-0.014, -0.004] | -0.003, -0.011, -0.017 | mean +0.020, bound and every seed above 0 | no |
| AP | 0.644 | 0.646 | +0.002 [-0.000, 0.004] | +0.006, +0.013, -0.013 | bound -0.010 | yes |
| Weak recall | 0.215 | 0.218 | +0.003 [0.000, 0.006] | +0.005, +0.012, -0.008 | bound -0.010 | yes |
| Weak recall, 4 mrad | 0.155 | 0.164 | +0.009 [0.005, 0.013] | +0.013, +0.018, -0.004 | alert below -0.010 | no alert |

- **Verdict: gain excluded.** The upper bound (-0.004) is far below +0.020. The two safeguards hold.
- **A useful gain is ruled out; harm is only suggested.** The family interval is conditional on the three trained seeds. A
  t interval over the seed differences, computed after the run, is [-0.028, +0.007]: it also excludes +0.020 but contains 0.
- **The endpoint rests on few families.** 76 of 161 test families have such pairs; five hold 63% of them and 95% of those
  MS4 finds. Among the 76, MS16 is worse in 13, better in 11 and equal in 52. Leaving out any one family keeps the mean
  between -0.011 and -0.009. (Computed after the run from `tables/family_counts.csv.gz`.)
- **Robustness.** The mean is also negative with a 1 px match radius (seeds -0.003, -0.008, -0.007), at equal recall
  (-0.009 [-0.013, -0.003]), at the cutoffs frozen on validation (-0.010 [-0.014, -0.004]) and on validation (-0.040 [-0.061, -0.006]).
- **Where pairs are lost.** 70% of the close pairs in MS4 and 72% in MS16 never have two raw maxima on the 256 heatmap; 18%
  and 17% have them but rank too low; the flow moves 6 to 7% away; suppression loses none. The extra grids did not
  separate centers better at 256. The loss grows as the angle falls: 1 mrad -0.024, 2 mrad -0.007, 4 mrad 0.000.
- **Consistent with the target study below.** Only two of the twelve extra targets keep close pairs apart. That these
  blurred targets caused the loss is a hypothesis; no ablation separates the grids.
- **Cost.** An MS16 update takes 1.49 times as long (168 against 113 ms) and 10.0 against 7.4 GB. The deployed
  network is the same.
- **Limits.** Simulated data and labels; three seeds; four epochs; the test split was used in earlier rounds. The validation
  cutoffs for 50 FP give 58 to 60 FP per frame on test, for both systems alike.

## Known before the first fit

- **Which extra grids can show two centers.** Ideal targets of 180 training frames, 107,701 sites, 7,570 pairs at 2.5-4 px;
  a maximum counts from height 0.5. Source: `<runs>/sf-bragg-round6/diagnostics/targets.csv`.

| Grid side | 256 | 223 | 194 | 169 | 147 | 128 | 111 and coarser |
|---|---|---|---|---|---|---|---|
| Single sites kept | 1.000 | 0.975 | 0.946 | 0.715 | 0.408 | 0.336 | 0.125 or less |
| Pairs at 2.5-4 px kept | 1.000 | 0.613 | 0.422 | 0.000 | 0.000 | 0.000 | 0.000 |

- **What this means.** Only 223 and 194 of the twelve extra targets still separate close pairs. The other ten, like the
  native 128, 64 and 32, show one blob or a saturated area. If MS16 helps pairs, it is likely mostly through these two
  grids or through the larger weight on fine features. This is a finding, not a reason to change the design.
- **Resizing path.** The shared heads contain 3x3 convolutions and nonlinearities, so resizing features and resizing
  logits are not equivalent. MS16 keeps the feature-first path of the brief.
- **Baseline reuse.** Both archived B0 fits (seeds 0 and 1) pass every check on the CPU: hashes, code and configuration,
  data digests, initialization, orders, horizon, numerics, and a step identical to MS4 in outputs, losses, gradients and
  weights (difference 0). Against the proposals Round 5 saved for 96 validation frames (115,000 maxima per seed), 99.7%
  of the maxima agree, the median logit difference is 0.0007 to 0.0009 and the largest 0.022. Emulated TF32 rounding
  alone changes more on the same CPU (99.0%, largest 0.054), and wrong weights share only 30 to 42%. The GPU job repeats
  the check under strict limits before it adopts a fit. Seed 2 has no archive. Source: `<runs>/sf-bragg-round6/reuse.json`.

## Budget

Hard cap 4.0 GPU-hours for the whole round, failures included; **2.25 used in one job**, 1.75 left unused. The forecast
below was made before the launch, assuming 1.25, 1.45 and 2.0 times the MS4 update; measured: 1.49.

| 3 seeds x 4 epochs, four new fits | GPU-hours | With 20% margin |
|---|---|---|
| Optimistic | 2.09 | 2.56 |
| Expected | 2.31 | 2.83 |
| Conservative | 2.92 | 3.56 |

- **Requests.** GPU: one shared A100, 03:34:00. CPU: 64 threads, up to 3 h, only after the GPU job succeeds.
- **Worst case.** The first job cannot charge more than its 3.57 h. A resume can use only what is left of the 4 h.
- **If the GPU rejects an archived fit.** That seed needs a new MS4 fit. With both rejected, three seeds are expected to
  need 3.07 h (3.73 with margin), more than the request, so the job would fall back to two seeds at four epochs.
- **Host memory at full size** (without file cache): background scorer with 6 workers 8.0 GB, main process with the
  training data 2.4 GB. Loader workers and CUDA come on top; the limit is about 57 GB. The job samples its memory every
  20 s and saves and stops above 90%. The 54.1 GB peak of the Round 5 job is still untraced.
- **Outcome.** GPU job 64030338: completed in 2 h 15 min (forecast 2.31 h), GPU idle 4.5% of the time, host peak 37.9 of 60.3 GB
  with file cache. CPU job 64030339: completed in 38 min after 2 h 20 min in the queue.

## Deviations and choices

- **Reuse limits, changed after a first result.** The first full CPU check rejected both archived fits, because it applied
  one set of limits (0.999 common maxima, 0.01 logits, no maximum moved by more than 0.05 px) on every device. Round 5
  predicted on an A100 with TF32 convolutions, which a CPU cannot reproduce. The strict limits now apply in the GPU job,
  on the device type of Round 5; the CPU preview allows 0.99, 0.05 logits (the limit Round 5 used for the same
  comparison) and 0.2% moved maxima. On both devices positions are judged by the share of maxima that moved, because
  rounding alone can move a single one by a pixel. No Round 6 model or test result existed at that time.
- **Smoothing of the extra targets.** The native code defines factors 1, 2, 4 and 8 only. The frozen rule is
  sigma = min(1, log2(256/R)) output pixels with a gain that keeps a single unit pixel at height 1. From factor 2 on it
  equals the native operation.
- **Final gradient diagnostics and all scoring of test data run in the CPU job**, as the brief allows.

## Handoff

- **Implementation.** Revision `8400cea` plus uncommitted files: `configs/round6.yaml`, `src/bragg_spotiflow/round6/`,
  `slurm/launch_round6.sh`, `slurm/round6_{gpu,cpu}.sbatch`, `tests/test_round6_*.py`, `tests/round6_helpers.py`, the
  README section and this record. No existing source file changed. Outcome: complete.
- **Static validation.** `ruff check` on the new code and `tests`, `compileall` and `bash -n` pass. `launch_round6.sh
  preflight` (`sbatch --test-only`) accepted both requests and `all --dry-run` printed them. No job was created.
- **Runtime testing.** On a login node CPU, 2026-12-27:
  - 215 Round 6 tests pass: launcher and budget 61, evaluation and reuse 64, grids 55, outputs 23, training 12.
  - 474 tests of the earlier rounds pass; one is skipped because it needs CUDA (Round 2).
  - `prepare` ran at full size in about 7 min; all four steps are complete.
  - A miniature of the whole chain (2 seeds, a few updates) ran from nothing on the final code: preparation, a fit
    interrupted by the signal and resumed, lock, test passes, scoring, decision, figures, package. Its independent recount
    passed (`verified: true`). It rejects all seven altered copies of the package and an altered event list. Its numbers
    have no scientific meaning. Evidence: `<runs>/sf-bragg-round6-smoke/`.
  - The scorer reproduces the Round 5 validation points of B0 seed 0 exactly at full size.
  - Production, submitted by the PI: jobs 64030338 (GPU) and 64030339 (CPU) completed with exit code 0. On the GPU both
    archived B0 fits reproduced the Round 5 predictions on 96 frames without any difference, so four fits were trained
    (MS4 seed 2, MS16 seeds 0 to 2). Afterwards all 485 checksums and the archive match the package.
- **Scientific validation.** Complete within the limits above: hypothesis not supported, verdict "gain excluded". The
  independent recount reproduced endpoints, effects, decision and lock without a problem. Unrun: experimental data, an
  ablation of single grids, more than three seeds.
- **PI approval.** The PI approved the implementation and launched both jobs. No approval exists for a next stage.
- **Next authorized action.** None beyond the report: the PI passes `reports/sf-bragg-round6.zip` to ChatGPT for the HTML
  report, then decides on the next stage. MS4 remains the baseline.

# Project record — Round 5: center formation, candidate ranking and bright false positives (`sf-bragg-round5`)

Stage: **complete and verified (2026-12-27). None of the three hypotheses met its criterion. Waiting for the PI's
decision on the next stage.**

Brief: `prompts/Spotiflow_Round_5_Agent_Prompt.md` (commit `ee91056`). Usage: README, *Round 5*.

## Stage definition

- **Hypotheses.** (A) A narrower finest target lets the detector find both members of close pairs more often. (C2)
  Attention across the candidates of a frame ranks weak sites better than a comparable independent classifier. (B) An
  extra cost on mined bright errors lowers bright false positives at equal recall, more than the same cost placed at
  random.
- **Physical assumptions and units.** A8 peaks are the reference; unresolved sites count neither way. Distances are
  detector pixels (0.02 Å⁻¹/px), angles mrad (1, 2, 4). Measured brightness (I, C) comes from linear `dataMeas` with
  kernels and percentiles frozen on detector-training frames. A bright unmatched maximum is an error relative to A8
  only.
- **Baseline.** B0, trained new with seeds 0 and 1: four supervised levels, angle FiLM, E4 loss. M0 and M7 of Round 4
  are historical context, not comparators.
- **Acceptance (test, paired family bootstrap).** A\*: pairs at 2.5–4 px +0.020. R3: weak recall at 50 FP per frame
  +0.010 over R1 and +0.020 over B0. B1: bright FP at equal recall at least 20% lower than B0, and lower than Bperm.
  Also: both seeds favorable, 95% lower bound above 0, every safeguard bound at least −0.010.
- **Data and seeds.** Training 52,350 frames, split into 598 detector families (47,175 frames, 2,948 updates per epoch)
  and 67 head families (5,175); validation 6,525; test 12,900, opened once after the lock; 3,225 withheld frames stay
  closed. Seeds 0 and 1, bootstrap 2000 draws, seed 0. The test split was used in earlier rounds: conclusions are
  exploratory.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`: Python 3.12.12, torch 2.14.1+cu130, spotiflow 0.6.5.

## Revision of the protocol (PI decision, 2026-12-26)

The PI set a hard limit of 5 GPU-hours. The 8-epoch plan of the brief needed 5.1 GPU-hours without and 8.6 with the
penalty arms (worst case 10.4). It was never launched, so the run keeps its ID. These are the forecasts of that day.

| | Brief | Revised |
|---|---|---|
| Detector schedule | 8 epochs, cosine | 4 epochs, full cosine; branch still after epoch 2 |
| Second seed of the chosen width | if a width qualifies | the same; counted as part of the core |
| B1 and Bperm (B) | if the audit passes | if the audit passes and they fit the limit |
| Combination (D) | if two components qualify | if two components qualify and it fits the limit |

- **What it gives up.** Every detector gets half of the updates (11,792), and the extra cost of B1 acts for two epochs
  instead of six. A slow-starting effect can be missed, most of all in question B. All comparisons stay matched.
- **Why 4 epochs.** Five epochs would leave no room for the penalty arms. In Round 4, gains were visible at 4 epochs.
- **Guarantee.** The conditional parts start only if everything needed for the test results still fits, with a 5% margin
  and at the speed seen so far. The check is repeated before every fit. A part that did not fit is recorded as not run
  with its reason, never as a negative result.

## Result (2026-12-27, test split, 12,900 frames, 161 families)

Means over two seeds at 50 counted FP per frame; brackets are 95% family bootstrap intervals. Lock `ca5b0a25f203`, package
`reports/sf-bragg-round5/`, independent recount passed (`metadata/verification.json`).

| Question | Endpoint | Effect | Needed | Verdict |
|---|---|---|---|---|
| A: 0.75 px target (A1) vs B0 | pairs at 2.5-4 px found | -0.016 [-0.025, -0.005] (0.059 to 0.043) | +0.020 | useful gain excluded |
| C2: attention (R3) vs B0 | weak recall | -0.003 [-0.013, +0.008] | +0.020 | useful gain excluded |
| C2: attention (R3) vs R1 | weak recall | -0.001 [-0.011, +0.008] | +0.010 | useful gain excluded |
| B: bright penalty (B1) vs B0 | bright FP at equal recall | 7.2% fewer [5.6, 9.1] | 20% fewer | useful gain excluded |
| B: B1 vs Bperm | bright FP at equal recall | 4.0% fewer [3.1, 5.1] | more than 0 | supported |
| D: combination | - | - | two components | not run, none qualified |

- **Largest effect, in a diagnostic.** R2 is R1 plus each candidate's distance to a lattice fitted to the strongest
  detections of the frame. Against R1: weak recall +0.095 [0.075, 0.115] (0.21 to 0.31), AP +0.027 [0.022, 0.033], bright FP
  at equal recall 24% fewer [18, 31]. Both seeds agree. The brief excludes R2 from promotion, so this is a lead, not a result.
- **Where R2 acts.** Only in the 81% of test frames with a lattice fit (weak recall 0.23 to 0.36); in the others it is no
  better than R1 (0.13 to 0.12).
- **What R2 finds.** Weak sites that do not stand out in the measured frame. 99% of the weak references have a contrast below
  the 99th background percentile; for the 1% above it, recall does not change (-0.007 [-0.025, 0.009]). R2 ranks by
  expected position. All data are simulated; strained, defective or multi-grain frames were not assessed separately.
- **Follow-up check after the run (exploratory, training and validation data).** The lattice input was rebuilt from positions
  and scores alone for 502 validation frames per seed: identical, so no label enters it. R3 overfits its 67 families:
  loss 0.344/0.346 on fitted and 0.389/0.396 on validation families (seeds 0/1). R1 (0.382/0.386 and 0.381/0.387) and
  R2 (0.336/0.345 and 0.320/0.321) do not. This points to too few training families for R3; it does not show that
  context is useless. Evidence: `<runs>/sf-bragg-round5-followup/`.
- **Other observations (secondary or descriptive).** Averaging eight views: AP +0.032 [0.024, 0.042], weak recall +0.018
  [0.004, 0.035], for 7.6 times the network time. R1 vs B0: pairs +0.029 [0.007, 0.048], weak recall unchanged. R3 vs B0:
  pairs +0.066 [0.012, 0.109], but recall of visible weak sites -0.035 [-0.059, -0.012].
- **Limits.** Four epochs instead of eight, on 598 of 665 families: B0 reaches a validation AP of 0.670 against 0.700 for M0.
  The penalty acted for two epochs. Two seeds; the test split was used in earlier rounds; labels come from simulation.

## First production job (63991858, 2026-12-26): failed, no result

- **Outcome.** The GPU job ran out of host memory after 51 min (`OUT_OF_MEMORY`, peak 58.8 GB, 0.86 GPU-hours). The CPU
  job did not start. No test data were opened, no decision was taken and no hypothesis was tested.
- **Cause.** `_panel_sites` in `audit.py` copied the whole site table once per frame of the 7,176-frame panel and kept
  every copy. The miniature runs had too few frames to show it, and the `gate` step had never been run at full size.
- **Fix.** The table is converted once. On the job's own files the step now ends in 3.6 min with a peak of 16.8 GB;
  before, it was killed at 27 GB and rising.
- **Kept.** Both B0 fits (seeds 0 and 1, 4 epochs), the first proposals, `measure` and `stability`. Identity and
  receipts are unchanged. `targets` and the scoring of B0 seed 0 are repeated beside the fits, because `audit.py` changed.
- **Accounting fix.** A finished fit now counts before its inference is done. Otherwise the resumed job would have seen a
  70% slower GPU and dropped B1 and Bperm.
- **Known so far (validation or training data only).** B0 seed 0 on validation: AP 0.671, weak recall 0.231 at 50 FP per
  frame. The audit on a copy of the run passes the gate: 5.2 penalizable bright errors per frame in 521 families.

## Cost forecast

Unit costs come from the first job and from production-size samples of the steps it did not reach. For the finished
units the corrected forecast gives 0.87 GPU-hours; 0.86 were charged.

| Path | GPU-hours in total | Still to run |
|---|---|---|
| Core with a second width seed | 2.7 | 1.9 |
| Also B1 and Bperm (expected, the gate passes) | 3.7 | 2.9 |
| Also the combination | 4.2 | 3.4 |

- **Least certain.** The heads and their diagnostics, 9 min per B0 seed. They were timed on a busy login-node GPU, where
  they took 16 min.
- **CPU job.** About 1.4 h: one ranking of validation size takes 6 min and 6.3 GB in one process, one of test size about
  twice that. Six run at once (before: eight), at most 80 of 119 GB.
- **Requests.** GPU: one shared A100, 4 h limit. CPU: 64 threads, 5 h limit.
- **Outcome.** The resumed jobs 63999471 (GPU) and 63999472 (CPU) completed. GPU: 2.65 h (forecast 2.9), 3.51 of 5 h in
  total. CPU: 1.55 h (forecast 1.4). From GPU start to the finished package: 4.55 h.
- **Memory was underestimated.** Slurm reports a peak of 54.1 of 60.3 GB (decimal) for the GPU job, 90% of the limit;
  the forecast was about 35 of 57. The cause has not been traced. Trace it or request more memory before a larger run.
- **What the old forecast got wrong.** Inference was set 2 times and the start 3 times too long, mined updates 35%
  instead of 2 to 15% dearer than plain ones, and the heads too short.

## Handoff

- **Implementation.** Revision `ee91056` plus uncommitted files: `configs/round5.yaml`, `src/bragg_spotiflow/round5/`,
  `slurm/launch_round5.sh`, `slurm/round5_{gpu,cpu}.sbatch`, `tests/test_round5_*.py`, `tests/round5_helpers.py`, the
  README section and this record. No existing source file changed. Outcome: complete.
- **Static validation.** `ruff check` on `src` and `tests`, `compileall` and `bash -n` pass. `launch_round5.sh
  preflight` (`sbatch --test-only`) accepted both requests of the resumed run and `all --dry-run` printed them.
- **Runtime testing.** On login nodes, 2026-12-26:
  - 173 Round 5 tests pass after the fix. 65 of them check the GPU limit: a simulated job at 0.7 to 1.5 times the
    forecast cost and with slowdowns midway always reaches the test results within 5 h.
  - Steps run at full size on a copy of the run (peak host memory): `gate` 16.8 GB, `events` 9.4 GB, `labels` 7.6 GB,
    `targets` 6.5 GB, `matched` 3.2 GB, heads 7.3 GB, mined updates 4.4 GB. The worst mix is about 35 of
    57 GB. Not run at full size: gradients, latency, the lock and everything that reads test data.
    Evidence: `<runs>/sf-bragg-round5-memcheck/measurements/`.
  - 300 tests of the earlier rounds passed before the revision, which changed only Round 5 files. Two were not run: the
    GPU test of Round 2, and the interruption test of the first round, which needs its old smoke folder.
  - Miniature runs of the whole revised chain passed their independent recount (`verified: true`) in all four variants:
    longest path with attention heads on the new width (interrupted twice and resumed), combination of width and
    penalty, no eligible width with a failed gate and no combination, and a GPU limit too short for the penalty arms and
    the combination. These ran on the CPU. The longest path also ran on an A100, but before the revision. After the
    memory fix the longest path was run again on the CPU and passed.
    Evidence: `<runs>/sf-bragg-round5-smoke-{context,penalty,skip,limit}/package/`.
  - Ten kinds of damage to a finished package (changed byte, missing or truncated file, NaN, missing reason) were all
    detected.
  - Data checks on the real training and validation data pass. Scoring at production size reproduces M0's saved weak
    recall, AP and cutoff of Round 4. The miss fractions quoted in the brief (64.3%, 62.0%, 35.7%) also reproduce.
- **Scientific validation.** Done on the locked test split (lock `ca5b0a25f203`, 2026-12-27). A, B and C2 each miss their
  criterion; D was not run. See *Result*. Evidence: `reports/sf-bragg-round5/`, `metadata/verification.json`.
- **PI approval.** The PI approved the scientific direction in the brief and asked for the implementation.
  The PI set the limit of 5 GPU-hours. The 4-epoch schedule is the agent's proposal to meet it; launching accepts it.
  The PI launched both runs. No approval exists for a next stage.

## Defects found by the last checks and fixed

1. The peak-memory column exists only in GPU runs and had no entry in the field dictionary. A production package would
   have ended unverified. Found by the miniature run on the A100.
2. Four outputs that the brief asks for were missing: R2 against R1 on frames with a lattice fit, candidates near the
   edge with averaging, brightness against position, and the record of the simulation seeds.

## Choices made where the brief left room

- The penalty is mined on the GPU with a maximum filter. Frames with equal neighboring logits use the exact decoder. The
  weights equal those of the full extraction.
- A lattice is fitted on half of the anchors and checked on the other half. Ambiguous frames get no fit.
- R2 against R1 is also compared on the frames where the B0 of the same seed has a lattice fit (scope `fit`).
- All eight views cover every scored pixel, because row 0 and column 0 are not scored. The common support is therefore
  the whole scored area. `positions.csv` shows the candidates near the edge.
- R3x and an added self-attention-only control (R3self) run on validation only and cannot be promoted.
- If the GPU job does not finish, the CPU job does not start. The same command continues.
- The ZIP is about 180 MB. It is ignored by git like all ZIPs; the largest file in the folder is about 4 MB.

## Provenance of the three potential maps

All 2,094 training stacks have their own `simulation_seed` in the catalog, and the three stacks of each of the 698
specimens differ in it (`numFP = 1`). This fits separate thermal displacements per file. The stacks carry no attributes,
and nothing records whether `dataMeas` and `dataPots` of one file share a realization; that stays unknown.

**Next authorized action:** none for the agent. The PI reviews the result and decides whether the lattice input (R2) becomes the
hypothesis of the next stage.

---

# Project record — Round 4: conditioning, scale fusion, coverage and cross-angle agreement (`sf-bragg-round4-short`)

Stage: **run and verified on 2026-12-26; decision "useful gain ruled out". Waiting for the PI.**

Brief: `prompts/Spotiflow_Round_4_Agent_Prompt.md` (commit `7e6e5ef`). Usage: README, *Round 4*.

## Revision of the protocol (PI decision, 2026-12-25)

The PI asked for at most 3 to 4 GPU-hours, not about 20, on the grounds that a promising change shows within the first
epochs. The full-length launch (job 63929573, `sf-bragg-round4`) was cancelled by the PI before it started; it used no
GPU time and produced no result. The revised run has its own ID, `sf-bragg-round4-short`.

| | Brief | Revised |
|---|---|---|
| Training | 18 to 22 full fits of 8 epochs | screen: 7 arms, 2 epochs, seed 0; confirm: the winner, 4 epochs, 2 seeds |
| M0 | E4, final | E4's checkpoints of epoch 2 (screen) and 4 (confirm) |
| Test split | every arm | M0 and the winner |
| Dropped | | interpolation check (X0, XC), combined arm M8, fresh-M0 fallback |
| Cap | 40 GPU-h | 4 GPU-h |

## Stage definition

- **Hypothesis.** A change to the E4 detector (fewer levels, angle and probe conditioning, a compact three-scale
  network, a coverage head, cross-angle agreement) finds more weak A8 sites at 50 FP per frame without losing count AP,
  and shows it by epoch 2.
- **Physical assumptions and units.** A8 peaks are the reference; unresolved sites count neither way. Distances are
  detector pixels (0.02 Å⁻¹/px), angles mrad (1, 2, 4), strengths relative within a frame.
- **Baseline.** M0: the archived E4 pair at the same epoch, accepted only if its provenance checks pass and a replay on
  the job's A100 reproduces it; otherwise the job stops.
- **Screen.** The challenger is the best arm on validation after 2 epochs (count AP within 0.010 of the best).
- **Acceptance.** Unchanged: mean weak-recall gain of at least 0.030 on test, paired 95% lower bound above 0, each seed
  above 0, AP lower bound at least −0.010; then the 4 mrad alert and both deployment checks. It now refers to 4-epoch
  models.
- **Limits of the revision.** The screen rests on one seed and 2 epochs, so a slow-starting change can be missed. Seed 0
  of the winner is the run it was picked from. No model is trained to the end of its learning-rate schedule.
- **Data and seeds.** 52,350 training, 6,525 validation, 12,900 test frames; 3,225 withheld frames stay closed. Split
  `3ed56ffb…`, manifest `3987edcb…`, A8 `1c08e8ce…` (full hashes: `configs/round3.yaml`). Seeds 0 and 1, bootstrap 2000
  draws, seed 0. The test split was used in earlier rounds: conclusions are exploratory.
- **Environment.** `/pscratch/sd/i/iman/0_conda/spotiflow`: Python 3.12.12, torch 2.14.1+cu130, spotiflow 0.6.5.

## Handoff

- **Implementation.** Revision `7e6e5ef` plus uncommitted files: `configs/round4.yaml`, `src/bragg_spotiflow/round4/`,
  `slurm/launch_round4.sh`, `slurm/round4_{gpu,cpu}.sbatch`, `tests/test_round4_*.py`, `tests/round4_helpers.py`, the
  README section and this record. No existing source file changed. Outcome: complete.
- **Static validation.** `ruff check` and `bash -n` pass. `launch_round4.sh preflight` (`sbatch --test-only`) accepted
  both requests of the revised run and created no job.
- **Runtime testing.** Before launch, on a login node: 51 Round 4 tests passed, all E4 provenance checks passed, and a
  miniature run of the longest path finished and passed its recount. Production (2026-12-26): GPU job 63931518 completed
  (3.30 GPU-h of 4, idle fraction 0.17), CPU job 63931520 completed (4.4 CPU-h). No error in the job logs; all 91
  entries of `SHA256SUMS` match; the ZIP passes its CRC test.
- **Scientific validation.** Done, see *Result*. Evidence: `reports/sf-bragg-round4-short/` (`verified: true`).
- **PI approval.** The PI set the 4 GPU-hour budget and launched the run. No approval of the result or of a next stage.

## Result (2026-12-26, test split, 12,900 frames, both models at 4 of 8 epochs)

- Screen (validation, 2 epochs, seed 0), weak recall minus M0: M1 -0.002, M2 +0.013 (parent), M3 +0.013, M4 -0.114,
  M5 -0.110, M6 +0.022, M7 +0.027 (winner: angle FiLM plus cross-angle consistency).
- M7 minus M0, weak recall at 50 FP/frame: +0.0155, paired 95% [0.0088, 0.0228], seeds +0.0230 and +0.0081
  (0.2151 to 0.2307). Count AP +0.0169 [0.0134, 0.0205]. 4 mrad +0.0257 [0.0163, 0.0364].
- Decision: useful gain ruled out (upper bound 0.0228 < 0.030). Not recommended for deployment.
- Frozen validation cutoffs gave 58.9 (M0) and 62.5 (M7) test FP/frame, both outside the 45 to 55 band; E4 in Round 3
  gave 59.5.
- Descriptive, not a tested contrast: E4 at 8 epochs has 0.232 weak recall at 50 FP/frame (interpolated from the Round 3
  test curves) and count AP 0.690; M7 at 4 epochs has 0.231 and 0.693.
- M3 does not respond to a mismatched probe (weak recall changes below 0.001). M5's gates stayed near uniform.
- Limits: one seed and 2 epochs in the screen, so M2, M6 and M7 are not clearly ordered and a slow starter (M4, M5)
  cannot be told from a weaker design. Only M7 was tested, so the test gain cannot be split between FiLM and
  consistency.
- `reports/Spotiflow_Round_4.html` reads summary version 1 and needs an update for version 2 (README, *Round 4*).

## Defects found by the checks of the full-length version and fixed

1. A fresh M0 pair would have inherited E4's validation maxima. The fallback no longer exists, and the lock refuses
   validation from another checkpoint.
2. The probe encoder used adaptive average pooling, whose backward pass is not deterministic on CUDA.
3. The independent recount did not apply technical failures (empty consistency targets).

## Choices made where the brief left room

- FiLM sits between the normalization and the activation of each conditioned level.
- The panel for curves, controls and captures is the 768-frame panel of the E4 history (256 per angle).
- AP is recomputed exactly in all 2000 draws (no score bins).
- The teacher of M7 is the parent at epoch 2. Input interventions (M2, M3, M5) run on the screened models.

**Next authorized action:** none for the agent. The PI decides whether to stop here or define a next stage.

---

# Project record — Round 3: A8 training and the frozen FCU-Net benchmark (`sf-bragg-round3`)

Stage: **run completed on 2026-12-25; the preregistered win criterion was not met (`win: false`). PI review is pending.**

Brief: `prompts/Spotiflow_Round_3_A8_and_FCU_Net.md` (commit `bbc2f83`), approved by the PI as the plan of this stage. It
supersedes the sentence "No training or scoring with A8 is authorized" in the A8 record below. Usage: README, *Round 3*.

## Stage definition

- **Hypotheses.** (1) Weighting strong peaks (E5) or the weakest quarter of a frame (E6) changes what the A8 detector (E4)
  finds. (2) The Spotiflow arm chosen on validation finds more weak peaks than the frozen, published FCU-Net at the same
  number of false positives.
- **Physical assumptions and units.** A8 peaks are the reference; unresolved A8 sites count neither way. Distances are in
  detector pixels (0.02 Å⁻¹/px), strengths are relative within a frame, thickness is in Å.
- **Baselines.** E4 for the weighting; FCU-Net (release 2022-04-11, inference only) for the system comparison.
- **Acceptance (win).** Weak-quarter recall at least 3 points higher, its paired 95% family-bootstrap interval above 0,
  count AP at most 0.01 lower, realized FP per frame within 10%. A missed criterion does not show equivalence.
- **Data.** 52,350 training, 6,525 validation, 12,900 test frames; 3,225 withheld frames stay closed. Test inputs and
  test labels open only after the shared lock. The test split was used in earlier rounds: conclusions are exploratory.

## Result (2026-12-25, test split, 12,900 frames)

Validation selected E6 at 2 px NMS and, for FCU-Net, the `contrast` score at 3 px. Thresholds were frozen on validation at
50 FP per frame. **One of the four win checks failed, so the verdict is no win.**

| Check | Spotiflow E6 (mean of 2 seeds) | FCU-Net | Difference (95% interval) | Passed |
|---|---|---|---|---|
| Weak-quarter recall gain at least 3 points, interval above 0 | 0.264 | 0.048 | +21.7 points [18.4, 25.4] | yes (2 checks) |
| Count AP at most 0.01 lower | 0.684 | 0.448 | +0.236 [0.208, 0.263] | yes |
| Realized FP per frame within 10% | 59.7 | 48.9 | 22% apart | **no** |

- **At matched FP rates** (descriptive, `tables/common_rate.csv`): weak recall 0.230 against 0.048 at 48.9 FP per frame,
  and 0.264 against 0.054 at 59.7. This does not change the verdict.
- **The frozen thresholds did not carry over.** Set at 50 FP per frame on validation, they gave 57.5 to 60.0 on test for
  the Spotiflow fits and 48.9 for FCU-Net. The cause has not been investigated.
- **Weighting, frozen thresholds:** E5 − E4 weak recall −1.26 points [−1.64, −0.89]; E6 − E4 +0.18 points
  [−0.22, +0.59] with AP −0.006 [−0.010, −0.002]. E5 ran at 2 fewer FP per frame than E4. At matched rates (post hoc
  interpolation of `tables/test_curves.csv` at 48.9 and 59.5, no interval) E5 − E4 is −0.5 to −0.7 points and E6 − E4
  +0.1 to +0.15. No evidence that the E6 weighting helps.
- **Sensitivity:** without the inspected families the gain over FCU-Net is +21.9 points [18.6, 25.6]. The two E6 seeds
  give weak recall 0.265 and 0.264.
- **Limits:** exploratory. The test split was used in earlier rounds and has now been used again; FCU-Net has probably
  seen these materials; the A8 reference is what Spotiflow was trained on and FCU-Net was not; two seeds; this dataset
  only. A missed criterion does not show equivalence.

## Decisions the PI should know about

- **Three FCU-Net check definitions were corrected before any benchmark scoring.** Each failed on a development panel and
  turned out to test the wrong thing. No limit was loosened. Reasons and first results: `fcunet.amendments` in
  `configs/round3.yaml`. The production run is judged on a third panel that nobody has evaluated.
  1. *Orientation*: crystals that equal their own mirror image are left out of the comparison (first result 0.61, limit
     0.75). Where the image differs, the right direction won 47 of 47 times on the second panel.
  2. *Synthetic peaks*: counts peaks with a candidate within 1 px instead of the refined position within 0.6 px (first
     result 374 of 400). All 400 were extracted; the refinement error is reported separately.
  3. *Release parity*: now requires bit-identical layers at equal precision. The first definition (limit 0.02, result
     0.0204 on one of 12 processes) measured float16 rounding.
- **FCU-Net has probably seen these materials.** All 170 test, 87 validation and 690 training materials occur in its
  parent library, also in other orientations. Which patterns were used for its training is not published.
- **The report folder holds 169.5 MB** in 1,280 files (the A8 package has 169 MB).

## Handoff fields

**Implementation**
- Revision: `bbc2f83` plus uncommitted, unstaged changes. SHA-256 over the listed new files: `728e65c8b57c…`
  (`cat configs/round3.yaml src/bragg_spotiflow/round3/*.py slurm/*round3* tests/*round3* | sha256sum`).
- Scope: `configs/round3.yaml`, `src/bragg_spotiflow/round3/`, `slurm/{launch_round3.sh,round3_cpu.sbatch,
  round3_gpu.sbatch}`, `tests/*round3*`, one new section and two small edits in `README.md`, this record. No existing
  source, configuration, script or test changed; earlier runs are only read.
- The SHA-256 still matched after the run (checked 2026-12-25), so the jobs ran these files.
- Outcome: complete for this stage. The HTML report is left to another agent, as requested.

**Static validation**
- Revision: as above. `ruff check src tests` and `bash -n` on the three scripts passed.
- `launch_round3.sh preflight`: Slurm accepted all ten requests (`sbatch --test-only`; no job was created).

**Runtime testing** (revision as above)
- Production: jobs 63857555, 63857557, 63857563, 63857568, 63857570, 63857578, 63857586, 63857596, 63857607 and
  63857610 all `COMPLETED` with exit 0 (`sacct`). Logs: `<runs>/sf-bragg-round3/logs/slurm/`.
- In those jobs: 78 Round 3 tests passed, 19 of 19 FCU-Net acceptance checks passed (GPU route), six fits finished 8 epochs.
- Report folder: published after its own recount passed; `sha256sum -c SHA256SUMS` passed on 2026-12-25.

Before submission (login node; no number here is scientific evidence):
- Round 3 tests: 78 passed. Existing fast tests: 159 passed. Slow and GPU-marked tests of earlier rounds: not run.
- Whole chain on 75 training and validation frames (the smoke "test" split is made of validation families):
  completed, also through `launch_round3.sh smoke`. The report folder passes its own recount. The late A8 labels equal
  the frozen ones bit for bit on all 24 frames.
- Both batch scripts ran outside Slurm. A fit stopped by USR1 (exit 75) and resumed gives bit-identical weights and
  metrics. Before the lock, test access is refused; after it, changed evaluation code or settings are refused.
- FCU-Net port on the second development panel (36 frames): relative difference 8 × 10⁻⁶ without dropout; all 86 layers
  of the release rebuilt exactly; panel AP 0.210–0.219 (port) and 0.213–0.220 (release). CPU route: 24 frames, distance
  to the port as expected from the pass-to-pass noise.
- Scoring at one tenth of the test size: 35 s and 4.5 GB for the largest pipeline.
- Production manifest, A8 caches and rule digest agree with the frozen hashes.

**Scientific validation**
- Run on 2026-12-25 on the full training set and the test split: win criterion not met (see *Result*). Evidence:
  `reports/sf-bragg-round3/headline.json` and `tables/`, lock `d318b348662d…`. Unrun: the HTML report.

**PI approval**
- Given: the experimental plan and its implementation (2026-12-24 request). The job chain was submitted from the PI's
  account on 2026-12-24 at 17:41 (`sacct`).
- Pending: review and acceptance of the result. Not given: commit, push or any further stage.

## Resource estimates and use

| Item | Limit | Expected | Used |
|---|---|---|---|
| Spotiflow calibration and six fits | 7 GPU-hours together | 6–7 GPU-hours, about 8 epochs | 5.27 GPU-hours, 8 epochs |
| FCU-Net acceptance and validation, test inference, timing | 1:30 + 2:00 | about 1 GPU-hour | 0.95 GPU-hours |
| CPU jobs (128 hardware threads, half a node) | 16.5 h in total | 2–3 h | 39 min in 5 jobs; the last peaked at 67 GB |
| Storage in the runs root | | about 15 GB | 15 GB |
| Wall time | | 6–8 h without queue waits | 3 h 52 min running on the slowest path; 15 h 43 min from submission to end |

## Artifact locations

- Run: `<runs>/sf-bragg-round3/`. Report folder: `reports/sf-bragg-round3/` (written by the last job).
- Development outputs, not part of the run: `<runs>/_dev_round3`, `_dev_round3b`, `_dev_round3c`, `sf-bragg-round3-smoke`.

## Next authorized action

The PI reviews this result. No further job, rerun, change of criterion, commit or push is authorized. A verdict at matched
FP rates would be a new protocol with its own experiment ID, declared before scoring, on a test split whose results are
now known.

---

# Project record — A8 labels from the mean of three angles (`sf-bragg-a8-v1`)

Stage: **completed on 2026-12-24 by the second job; the visual review is pending.** All 19,625 triplets are labelled and
the review package is published and verified. Whether the added labels are real peaks is not decided yet.

Brief: `prompts/Spotiflow_A8_Implementation_and_Visual_Review.md` (commit `f7ef7b9`). Usage: README, *A8 labels*.

## K₃VO₄ at 20 Å and 4 mrad · dataMeas contrast review (2026-12-28)

All five entries refer to `6c3d2e3` plus the new [contrast review](sf-bragg-a8/K3VO4_5a86166c_20A_4mrad_dataMeas_contrast/README.md)
and this record. This follow-up revisits the measurement below for visual inspection only.

- **Implementation** — The [overview](sf-bragg-a8/K3VO4_5a86166c_20A_4mrad_dataMeas_contrast/00_contrast_overview.png)
  and [eight paired views](sf-bragg-a8/K3VO4_5a86166c_20A_4mrad_dataMeas_contrast/K3VO4_20A_4mrad_dataMeas_A8.pdf)
  show the project's fixed log window and separate display adjustments. The right column reuses the prior A8 overlay.
- **Static validation** — Matched the experiment constants and `inputs.log_window` to the input path. Confirmed the
  v2 manifest identity and the 1,091 peaks and 265 unresolved sites from the prior vector PDF.
- **Runtime testing** — One CPU process on login29. Plane digest `8880a2fb4ce21a34`, grids, single-item batch
  equivalence, saved grayscale checks and eight PDF pages passed. The folder notes record the environment and methods.
- **Scientific validation** — At radii ≥96 pixels, 64.1% of pixels fall below 1/255 on the fixed scale. Median
  nearest-peak spacing is 5.86 pixels versus a nominal 20.32-pixel disk diameter. Individual disk visibility and
  detector performance remain unverified. No training, scoring or inference ran.
- **PI approval** — The request covers contrast views of the same 20 Å, 4 mrad `dataMeas` plane for
  `5a86166c-37a2-4311-aec7-89db6e317515` only. Log this repeat exposure to family `fam-84ff17f6ef1c` in future
  assessments. The family remains `withheld` / `fresh_test`. No additional depths, angles or potentials were opened.

**Next authorized action** — PI visual inspection of the saved comparisons.

## K₃VO₄ at 20 Å and 4 mrad · paired visual inspection (2026-12-28)

**Additional exposure.** The follow-up request explicitly included the measured plane for unrotated
`5a86166c-37a2-4311-aec7-89db6e317515`. Family `fam-84ff17f6ef1c` remains Spotiflow `withheld` and DINO V2
`fresh_test`. Disclose the inspection of this measurement and the prior potential review in any exposure assessment.
This review is separate from Round 7. All entries refer to `6c3d2e3` plus these two files and this entry.

- **Implementation** — [Four-panel PNG](sf-bragg-a8/K3VO4_mp-560869_5a86166c_20A_4mrad/K3VO4_20A_4mrad_dataPots_dataMeas_A8.png)
  and [single-page PDF](sf-bragg-a8/K3VO4_mp-560869_5a86166c_20A_4mrad/K3VO4_20A_4mrad_dataPots_dataMeas_A8.pdf).
  The potential uses log limits 0.055–4.5. The measurement uses the project log1p window stretched between the
  off-beam 1st and 99.8th percentiles. Both panels of each row use identical limits.
- **Static validation** — Matched the v2 manifest for simulation `0d141365-eed4-432e-9318-c17d91bc07af`, depth 0.
  Recovered the 4 mrad detector coordinates from the previous vector PDF (SHA-256 `9077e244d0a9…`). The marker
  outlines and colored paths agree for all 1,091 peaks and 265 unresolved sites.
- **Runtime testing** — Ad hoc CPU rendering with `/pscratch/sd/i/iman/0_conda/spotiflow/bin/python -B -i`, no seed.
  Both plane digests and q grids matched. Verified the 3072 × 3408 PNG and rendered the PDF with Ghostscript.
- **Scientific validation** — Both overlays use the same subpixel coordinates. The 20 strongest peaks reproduced
  the earlier 3 × 3 local maximum check on the potential. These labels do not establish visibility in the measurement.
- **PI approval** — The follow-up request covered this specimen's 4 mrad, 20 Å `dataPots` and `dataMeas` only.
  No other source stack or depth was opened for this follow-up. Splits, labels and access controls are unchanged.

**Next authorized action** — PI inspection of the saved figure.

## K₃VO₄ at 20 Å · one-time inspection of a withheld family (2026-12-28)

**Exposure record.** Unrotated `5a86166c-37a2-4311-aec7-89db6e317515` (mp-560869), family `fam-84ff17f6ef1c`,
remains `withheld` in Spotiflow and `fresh_test` in DINO V2. Disclose this visual inspection in future assessments
of prior exposure. This was separate from Round 7 and did not change the split, access rules or training caches.

All entries refer to `6c3d2e3` plus these figures and this record. The earlier two-crystal plot supplied the layout.

- **Implementation** — [PNG](sf-bragg-a8/5a86166c_20A_dataPots_A8.png) and
  [PDF](sf-bragg-a8/5a86166c_20A_dataPots_A8.pdf) show native potentials and angle-eligible A8 sites with a
  shared log scale of 0.055–4.5. No cached labels existed. A8 ran in memory on the mean of the three potentials.
- **Static validation** — The rule and code digest matched `sf-bragg-a8-v1/lock/lock.json` (`431ee5c75efc…`).
  The manifest selection matched the single UUID, family, depth index 0 and semiangles 1, 2 and 4 mrad.
- **Runtime testing** — One CPU process on login29, no seed, GPU disabled, BLAS and OpenMP limited to one thread.
  One-time command `/pscratch/sd/i/iman/0_conda/spotiflow/bin/python -B -u -` with standard input SHA-256
  `5ab3fa32767751c2b2c73f0feba346567ab2ad293818aab5157d9937bdb922f4`. All three grid, thickness and potential
  digest checks passed against the v2 manifest. PNG verification and PDF rendering passed.
- **Scientific validation** — 1,095 / 1,095 / 1,091 eligible peaks and 265 unresolved sites per angle.
  Heights matched the smoothed mean at all 1,360 sites. At each angle the 20 strongest eligible peaks by height
  rounded to 3 × 3 local maxima on the native potential. No model evaluation or physical validation took place.
- **PI approval** — The PI explicitly approved only this 20 Å inspection on 2026-12-28. Only the three requested
  `dataPots` planes were selected. No `dataMeas`, other thickness or rotated view was opened.

**Next authorized action** — PI review of the saved plots. The one-time exception is complete.

## ScSn₃ and Mg₂B₄H₂₂C₂S visual review at 20, 200 and 500 Å (2026-12-28)

This entry covers `6c3d2e3` plus the new [plotting script](../scripts/plot_two_crystals_a8.py), figures and this entry.
The existing Round 7 edits are independent. Both UUIDs are in the unrotated `sf-bragg-v2` training split. No seed is used.

- **Implementation** — The [six-page PDF](sf-bragg-a8/two_crystals/dataPots_A8.pdf) and adjacent PNGs show native
  `dataPots` above the frozen `sf-bragg-a8-v1` sites for `015d53e0-89a8-4344-b418-7f678586ce74` (mp-981383) and
  `0a55132f-928e-4bca-9da2-eafaf2c80057` (mp-1202789). Each page uses one log window across rows and angles.
- **Static validation** — `ruff check --no-cache scripts/plot_two_crystals_a8.py` passed.
- **Runtime testing** — From the project root on a login CPU, Python 3.12.12, Matplotlib 3.11.2,
  `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /pscratch/sd/i/iman/0_conda/spotiflow/bin/python -B scripts/plot_two_crystals_a8.py`
  rendered all six figures. All 18 plane digests, q grids, depths and per-angle A8 counts matched. Ghostscript read
  all six pages. The PNGs passed readback at 2800 × 2270 with grayscale top panels and both marker classes below.
- **Scientific validation** — At depths 0, 9 and 24 the smoothed three-angle mean exactly reproduced the stored
  heights at all 3,617 peak sites across the six triplets. Of the 20 strongest eligible peaks per panel by height,
  348 of 360 rounded centers were 3 × 3 maxima in the individual native planes. The overlays retain the shared
  subpixel coordinates. Physical interpretation remains open.
- **PI approval** — The 2026-12-28 request and thickness selection cover these plots. Labels and splits are unchanged.

**Next authorized action** — PI visual inspection of the two specimens.

## KRuN visual review at 200 Å (2026-12-26)

This display uses the training specimen `4b585c8f-d570-4108-a22b-599b00115e0e` (mp-1245754). All fields below refer
to `bf53fb4` plus the uncommitted plotting script, figures and this entry. Rendering is deterministic and uses no seed.

- **Implementation** — The [plotting script](../scripts/plot_4b585c8f_a8.py) draws three rows at 1, 2 and 4 mrad:
  native `dataPots`, `dataPots` with A8 sites, and the paired `dataMeas` with the same angle-eligible sites.
  The potential panels share a log scale from 5 to 125. Row three uses the
  [Round 2 CBED review display](../src/bragg_spotiflow/round2/figures.py): the project log input (offset 7.55 × 10⁻⁵,
  ceiling 2.02), stretched per frame between the 1st and 99.8th percentiles outside the direct-beam radius plus
  one pixel. This maps each frame's own intensity limits to black and white. The
  [fixed-window figure](sf-bragg-a8/4b585c8f_200A_dataPots_dataMeas_A8.png) and
  [two-row figure](sf-bragg-a8/4b585c8f_200A_dataPots_A8.png) are archived.
- **Static validation** — The plotting script passes `ruff check scripts/plot_4b585c8f_a8.py`.
- **Runtime testing** — From the project root,
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /pscratch/sd/i/iman/0_conda/spotiflow/bin/python scripts/plot_4b585c8f_a8.py`
  rendered the [three-row figure with adaptive contrast](sf-bragg-a8/4b585c8f_200A_dataPots_dataMeas_A8_adaptive.png).
  The three HDF5 stacks identify depth 9 as 200 Å. All six plane digests match their v2 manifest records, and
  both reciprocal axes in each stack match the expected 256-pixel grid. A PNG readback matched the top two rows
  pixel for pixel to the fixed-window figure and verified increased off-beam grayscale contrast in row three.
- **Scientific validation** — Each overlay reproduces its frozen A8 frame counts (274 peaks and 57 unresolved).
  In each native potential plane, the rounded centers of the 20 strongest eligible A8 peaks coincide with 3 × 3
  local maxima. The measured display stretches the fixed log window by 3.52×, 2.29× and 1.77× within the selected
  limits at 1, 2 and 4 mrad. Row three shows the potential-derived labels in measured coordinates. Agreement with
  measured features awaits PI visual review.
- **PI approval** — The 2026-12-26 request and follow-ups authorized the three-angle plot, the measured overlay
  and the revised contrast for visual inspection.

**Next authorized action** — PI inspection of the figure.

## Stage definition

- **Question.** Does A8 recover distinct weak peaks that A7 missed, above all far from the beam, while it moves shoulders
  of stronger peaks to the unresolved class? More labels alone do not answer this.
- **Baseline.** A7 (z ≥ 7, 3 px spacing, one map at a time), unchanged.
- **Rule and units.** `configs/a8.yaml`: z and dip in units of the local ring spread, distances in pixels (0.02 Å⁻¹/px).
- **Acceptance for this stage (technical).** The rule equals the reference functions on shared inputs, A7 is reproduced
  bit for bit, case 04 reproduces 440 TP / 377 FP / 124 FN, its 377 false positives are fully accounted for, and the
  package is verified from its own files. Whether the added labels are real peaks is decided in the later visual review.
- **Data policy.** Labels for training and validation only (19,625 triplets, 58,875 files). Six reviewed test frames open
  after the rule is locked. Withheld families stay closed. No training and no inference.

## Attempt 1: job 63806632, failed

- 2026-12-24 01:03–01:07 on nid004110, exit code 1, source digest `da41a779b5f7…` (committed later as `d7e53e9`). The
  73 tests and the quick comparison passed. The label stage stopped with `KeyError: 0` after 465 of 785 specimens.
- Cause: specimen `6705f9af-d004-4fd2-843a-880541611384` (MoW₃Se₈, train) has a potential of exactly zero at 20 Å for
  all three angles. Its `dataMeas` there is the undeflected probe (total intensity equal to the probe sum within 10⁻⁵),
  so this slice holds no atoms. A7 rightly finds nothing, and the code expected at least one A7 row per plane. These are
  the only 3 of 58,875 planes without A7 rows.
- Decision: it is a valid frame with zero labels, not a rejected one. The rule and all other labels are unchanged.
- The preflight missed it because its six specimens held no such plane. A second fault would have stopped the job later:
  the export failed on a case without sites, and this frame is selected as D22 (`nearly_empty`).
- Fixed in `cohort.py` and `export.py`; the end-to-end test now contains this specimen as an exported case.

## Attempt 2: job 63829718, complete

- 2026-12-24 09:46–09:53 on nid004114, exit code 0, 6 min 38 s, source digest `db0aecb865ee…`. Status `complete`, no
  failed check. 58,875 files labelled, 0 rejected; label content `1c08e8ce0fba…`; 28 cases, 583 files, 169.5 MB.
- Archived E1 detections of the six cases, same positions and cutoffs, only the reference changed:

| | old TP | old FP | old FN | FP → TP | FP → ignored | FP → FP | new TP | new FP | new FN |
|---|---|---|---|---|---|---|---|---|---|
| case 04 | 440 | 377 | 124 | 164 | 118 | 95 | 604 | 95 | 213 |
| all six | 1,838 | 1,102 | 987 | 567 | 238 | 297 | 2,400 | 300 | 2,115 |

- Five old TP lose that status (2 ignored, 3 FP). Precision without ignored detections goes from 62.5 % to 88.9 %,
  recall from 65.1 % to 53.2 %, because A8 has 4,515 reference peaks where A7 had 2,825.
- Exploratory, not in the package: when the old FP are shifted together by 6–12 px in random directions (100 draws),
  about 83 of 1,102 lie within 2 px of a free A8 peak, against 567 unshifted. This speaks against chance matches. It does
  not prove that the peaks are real: E1 was trained on labels from the same potential maps.
- Checked after the job: all checksums; the rule, masks, counts and all E1 outcomes of the 28 cases recounted from the
  CSVs by separate code without a difference; 60 random training-cache frames relabelled from the source without a
  difference; no test or withheld specimen among the labels.
- Known false alarm: the verifier reports `index and files differ: ['COMPLETE.json']` when it is run on the finished
  package, because it was written to run before that file exists. Without that file it finds 0 problems.

## Handoff fields

**Implementation**
- Revision: `d7e53e9` plus uncommitted changes. SHA-256 over the 25 source, configuration and batch files:
  `db0aecb865ee…`; over what decides a label: `431ee5c75efc…` (both from `python -m bragg_spotiflow.a8 env`).
- Scope: `src/bragg_spotiflow/a8/`, `configs/a8.yaml`, `slurm/{launch_a8.sh,a8_cpu.sbatch}`, `tests/*a8*`, one new
  section and two test lines in `README.md`, this record. No existing source, configuration, script or test changed.
- Outcome: complete for this stage.

**Static validation**
- Revision: as above. `ruff check src tests` and `bash -n` on both scripts: passed.
- `launch_a8.sh submit --test-only` (creates no job): accepted (shared QOS, 128 hardware threads, 1:00:00).

**Runtime testing** (login node, revision as above; no number here is scientific evidence)
- A8 tests: 74 passed (two processes). Existing fast tests: 97 passed at the first revision; the code they cover is
  unchanged since. The batch script ran with exit code 0 at the first revision and is unchanged.
- Whole chain on 466 specimens (11,650 triplets, 34,950 files): the 465 finished by attempt 1 plus the empty one, with
  made-up detections in place of the archived ones. Completed; 28 cases, 574 files, 0 problems in the package. Only the
  package README text changed afterwards.
- The other 319 specimens: labels computed for the 20 Å and 500 Å triplets without a problem; none is empty.
- Changed numbers, labels and files in a copy of the package are all detected, even with corrected checksums.
- Against the label study: 532 triplets with 2,045,843 candidates bit-identical to its functions; A7 bit-identical on
  1,596 planes; counts equal in all 1,596 published files. The masked area differs in 15 of them, by at most 2 pixels,
  because the study stored coordinates as float32; with that storage our areas equal the published ones.
- Archived ledger: the TP / FP / FN of all six cases follow from `spots.csv` alone. No test plane was opened.
- Attempt 2 ran the complete cohort, the six reviewed test frames and the published package (above). Unrun: training on
  the A8 caches.

**Scientific validation**
- Technical acceptance met (attempt 2). Whether the added labels are real peaks: pending, needs the visual review.

**PI approval**
- Given: implementation, tests and preflight (2026-12-23 request). The PI submits the job and decides on commits.
- Both jobs were submitted by the PI. Pending: commit of the package, and any use of A8 for training or scoring.

## Resource estimates

| step | request | expected |
|---|---|---|
| whole job | 1 CPU job, shared QOS, 128 hardware threads, 1:00:00 | under 10 min; attempt 1 reached 465 specimens in 4 min 12 s, tests included |
| disk | `$SCRATCH` runs root | about 2 GB |
| package | `reports/sf-bragg-a8/visual_review_data/` | 28 cases, about 165 MB as text, each file < 1 MB |

## Limits known before the run

- 453 of the study's 2,049 published files belong to specimens that our split keeps closed. They are not compared.
- The study's per-site arrays lack their coordinate table. Blocks are located by content and accepted only if unique.
- Crystal system and space group describe the parent structure in the simulation catalog, not the simulated cell.

## Artifact locations

- Runs root: `<runs>/sf-bragg-a8-v1/` (`sites/`, `ignore/`, `frames/`, `training_cache/`, `checks/`, `lock/`,
  `profile.json`, `logs/slurm/`, `commit_paths.txt`). Reference checkout: `<runs>/reference/label_study/`.
- Portable package: `reports/sf-bragg-a8/visual_review_data/`, valid only with its `COMPLETE.json`.

## Next authorized action

The PI commits the paths in `commit_paths.txt`; the visual review is then prepared from the package. No training or
scoring with A8 is authorized.

---

# E1 six-frame crystal and CBED audit · 2026-12-23

**Implementation** — At `d7bcd91ea128ffbcc87365198637ad356596e1e6`, the local exporter, viewer and tests implement
the six-frame audit in `prompts/Spotiflow_E1_Six_Frame_Crystal_and_CBED_Audit.md`. The six audit source hashes
and the exact reproduction command are in [checks.json](sf-bragg-round2/e1_six_frame_review/checks.json).

**Static validation** — At that revision plus the hashed audit sources, Ruff passed on the exporter, both helpers
and the Python test. Python compilation passed and Node accepted the browser test script. The files checked are
listed under `audit_sources` in [checks.json](sf-bragg-round2/e1_six_frame_review/checks.json).

**Runtime testing** — Two focused tests passed, covering inclusive matching across a ring, tied logits, half-open
bands, detector corners, the direct-beam exclusion and undefined denominators. The same source set ran the six-case
extraction on Perlmutter. TIFF, NPZ, fixed input cache, ledger and browser readback passed. The offline WebKitGTK
test covered all six cases and their four views. All 36 ZIP members passed CRC checks. The ZIP SHA-256 is
`0a3b85a83c4bd81dcc777ee1ae9c664ebd15b5b8bc89129255203e4f35c9e6b1`.
[Per-case evidence](sf-bragg-round2/e1_six_frame_review/checks.json)

**Scientific validation** — All six frame IDs and TP/FP/FN triples reproduced the `0fa7e7a` overlay baseline at
the locked E1 seed-0 epoch-7 cutoff. The five families occur only in test. Periodic parent symmetry and parent CIF
readback agreed with the catalog for all five specimens. The legacy periodic simulation geometry differs for cases
01, 05 and 06. At ≥96 px the six frames contain 500 FP, 593 FN and 506 TP, carrying 11.5% of total A7 strength and
6.6% of off-beam CBED intensity in that region. These are descriptive results for the selected examples.
[Crystal and radial evidence](sf-bragg-round2/e1_six_frame_review/README.md)

**PI approval** — The 2026-12-23 request to execute the audit at `d7bcd91` authorized read-only extraction, verification
and handoff for the six named examples. The PI's assessment of the scientific importance of the outer peaks is pending.

**Next authorized action** — PI inspection of the [offline comparison](sf-bragg-round2/e1_six_frame_review/E1_CBED_Crystal_Review.html).

---

# Project record — Round 2: weak reflections and false detections (`sf-bragg-round2`)

Stage: **production run completed on 2026-12-22; results await the PI's decision.**
Report: `reports/sf-bragg-round2/REPORT.md`.
The record of v2 follows unchanged below; its closing "Next authorized action" concerns v2 only.

Brief: `prompts/Spotiflow_Bragg_Detection_Round_2.md` (commit `6b122b1`). Usage: README, *Round 2*.

## Stage definition

- **Arms.** E1: v2's C2 (random initialization, Spotiflow loss + 0.5 Soft Dice) trained longer. E2: E1 plus a joint
  peak-strength head (weight 0.1), 1.5× weight on weak centers and mined hard negatives. Same initial weights, frames
  and order. E1 carries the same strength head on detached features, so its detector is plain C2.
- **Primary hypothesis (tested; acceptance criterion not met, see Scientific validation).** At the last
  epoch both arms completed, E2 has higher weak recall than E1 (weakest
  quarter of each frame's references) at validation cutoffs with at most 50 FP/frame, on the test families.
- **Acceptance.** The 95% whole-family bootstrap interval (2,000 draws) of E2 - E1 lies above 0, and the achieved
  FP/frame are comparable. Both FP and FN must fall at the F1 cutoff before "fewer errors of both kinds" is claimed.
- **Selection.** Cutoffs, the learned filter, checkpoints and test frame IDs come from validation or the manifest and
  are locked before Round 2 opens the test split. A7 with z ≥ 7 stays the official reference. The 42 withheld families
  stay closed.
- **Units.** 0.02 Å⁻¹/px; matching at 2 px (official), 1 and 4 px (sensitivity), 2.5 px = 0.05 Å⁻¹ (FCU-Net-style
  accuracy); strength `u = (I_G / s)^0.25`, with `s` from training references only.

## Handoff fields

**Implementation**
- Revision: the jobs ran from commit `6b122b1d516c65bb10f65384013665897817ed41` plus uncommitted files, which the PI
  committed unchanged, with the results, as `51eaa7e` on 2026-12-23.
  SHA-256 of `configs/round2.yaml`, the three `slurm/*round2*` scripts and `src/bragg_spotiflow/round2/*.py`,
  concatenated in that order: `9fc4fbf8f219…`. Experiment hash (both configurations): `6fafb320b76e…`.
- Scope: `src/bragg_spotiflow/round2/`, `configs/round2.yaml`, `slurm/{launch_round2.sh,round2_cpu.sbatch,
  round2_gpu.sbatch}`, `notebooks/Spotiflow_Bragg_Round_2.ipynb`, `tests/*round2*`; a new section in `README.md`. No
  v2 source, configuration, script, test or notebook was changed (v2 source digest still `a6197bf48286…`).
- Outcome: complete for this stage.

**Static validation**
- Revision: as above. `ruff check src tests` and `bash -n` on the three scripts: passed.
- `launch_round2.sh all --dry-run`: prints three chained requests (audit, GPU training, evaluation) and leaves no
  files behind.
- `sbatch --test-only` (creates no job): all three requests were accepted on 2026-12-22.

**Runtime testing** (login node, revision as above; none of these numbers is scientific evidence)
- Round 2 CPU tests: 52 passed (training 13, metrics 18, audit 12, pipeline and launcher 9).
- v2 tests: 43 fast tests and the slow interruption test passed (the latter with the smoke root in `_dev3`).
- 2026-12-22, first `launch_round2.sh all` by the PI: 94 passed, 1 failed (`test_training.py::test_tiny_overfit`), so
  the launcher stopped and submitted nothing. Cause: two Round 2 test files set 8 CPU threads and did not restore the
  value, and that v2 test then recovers 67% of its spots at update 60 (100% with the launcher's 4 threads;
  reproduced). The files had only been run separately, and the launcher rehearsal had skipped this test because its
  runs root had no cached weights. Fix: both files restore the thread count. No source or v2 test changed.
  After the fix `launch_round2.sh check` (the same test step, one process, same environment): 95 passed.
- GPU functional test (`tests/test_round2_gpu.py`, synthetic frames, 49 s on the login node's A100, memory capped at
  8 GB): calibration, training, pause and resume of both arms passed. After it only the evaluation-time forecast in
  `plan.py` changed on the GPU job's code path. It was not repeated because another process was using that GPU.
- Launcher, `all`, with stand-in `sbatch`/`squeue`: tests, pre-flight, then three submissions chained with `afterok`.
  GPU batch script with a stand-in interpreter: the warning signal is forwarded and the job reports a pause.
- `launch_round2.sh smoke` (90 real frames, 18 updates per arm, CPU): audit → plan → training → lock → test → report →
  notebook, 7 min 21 s. Its models are untrained in practice; its scores mean nothing.
- Report rebuilt twice from the saved smoke outputs: all 50 files (report, figures, animations, tables, review panels)
  byte-identical.
- Scoring at scale, on v2's saved C2-s0 validation candidates (7.6 million): time is linear in frames between 400 and
  1,600; extrapolated to about 8 min per validation and 17 min per test table. v2's quadratic slowdown is absent.
- Production run (revision as above; hash of configuration, scripts and source unchanged at the end): audit 63707328
  (22 min), training 63707331 (1 h 53 min, 1.88 of 3 GPU-hours) and evaluation 63707336 (3 h 42 min) all ended
  `COMPLETED`, exit code 0. E1 ran its 7 planned epochs; E2 stopped early at epoch 10 of 15. One paired seed.
- Checks of the saved outputs on 2026-12-23: 19 checkpoints and 10 prediction tables match their recorded SHA-256; no
  non-finite loss; both arms share initial weights and data order; the lock (2026-12-23T01:46Z) precedes the first
  test prediction (02:56Z); the notebook ran 12 of 12 code cells without error; no broken figure link in the report.
  Known answer: v2's C2 re-scored on test gives its published seed means (IR-AP 0.714, AP 0.480, 137.8 FP/frame).

**Scientific validation** (test: 12,900 frames, 161 families; evidence: `reports/sf-bragg-round2/REPORT.md`, `tables/`)
- Primary contrast E2 - E1, epoch 7, cutoffs at ≤ 50 validation FP/frame: weak recall 20.6% → 21.1%, +0.5 points
  [-0.0, +1.1]; FP/frame -0.1 [-1.7, +1.7]. **Acceptance criterion not met.** FP and FN at the F1 cutoffs do not
  clearly differ. E2 predicts strength better (S_int +0.040 [+0.036, +0.044]).
- 4 mrad, same cutoffs: weak recall -0.9 points [-1.4, -0.5] with 6.1 fewer FP/frame. At an equal 50 FP/frame the arms
  are close (15.8% and 16.4%, descriptive), so the drop reflects a stricter effective cutoff, not a worse detector.
- Longer training (validation, within E1): IR-AP +0.057 [+0.044, +0.071] from v2's update count to epoch 7, with no
  further rise after epoch 5. E1 against v2's C2 on test is descriptive: weak recall 11.1% → 20.6%.
- Learned filter: moves the operating point (fewer FP, more FN); AP unchanged.
- Label audit (validation, F1 cutoff): about 25% of extra detections have lattice support and a rejected potential
  maximum, against about 4% of matched random sites; 64% of missed references stay unresolved. Evidence, not proof.
- Limits: one seed, so seed variation is unmeasured; test families already used in v2, so results are exploratory.

**PI approval**
- Given: implementation and verification of the brief. The brief sets a cap of 3 GPU-hours.
- 2026-12-22: the PI ran `launch_round2.sh all`, which authorizes two CPU jobs and one GPU job of at most 3 GPU-hours.
  Tests passed (95) and Slurm accepted all requests. Chain: audit 63707328 (CPU, 2:00:00) → training 63707331 (GPU,
  3:00:00, `afterok:63707328`) → evaluation and report 63707336 (CPU, 12:00:00, `afterok:63707331`). All three
  completed. Claude has submitted, changed or cancelled no job.
- Pending: the PI's decision on the results.

## Resource estimates

| step | request | expected |
|---|---|---|
| audit | 1 CPU job, shared QOS, 128 hw threads, ≤ 2 h | under 1 h |
| training | 1 GPU job, shared QOS, 1 GPU + 32 hw threads, **3:00:00 hard limit** | up to 3 GPU-hours; one paired seed, about 7 epochs (E1) and 12 (E2) |
| evaluation, report | 1 CPU job, shared QOS, 128 hw threads, ≤ 12 h | about 6 h |
| disk | `$SCRATCH` runs root | about 6–10 GB |

The training job times itself first, then freezes epochs and seeds in `plan.json`. If the cap cannot pay for a paired
comparison longer than v2, it stops with exit code 76 and trains nothing.

## Limits known before the run

- At 3 GPU-hours one paired seed is likely, so variation between seeds is not measured. A second seed needs a higher
  cap (`--gpu-hours`).
- E2 changes three things at once; the primary contrast cannot say which one acts.
- v2 already used these test families, so all test results are exploratory.
- The lattice check is kinematic and ignores dynamical scattering. It can support, not prove, a missing label.

## Artifact locations

- Runs root: `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs/sf-bragg-round2/` (`audit/`, `plan.json`, `fits/`,
  `lock/`, `evaluation/`, `tables/`, `report/`, `logs/slurm/`). Compact copy: `reports/sf-bragg-round2/`.
- Smoke root (780 MB, safe to delete, `launch_round2.sh smoke` rebuilds it): `…/sf-bragg-round2-smoke/`.

## Next authorized action

None until the PI decides on the results. No further run is authorized. Open for the PI: the blind review of 60 panels
(`<runs>/sf-bragg-round2/report/review/`, answers in `response.csv`; open `review_key/` only afterwards).

---

# Project record — Spotiflow Bragg detection (`sf-bragg-v2`, 3 GPU-hour budget)

Stage: **v2 implemented and checked on CPU; no production compute run.** No scientific result exists yet.

`sf-bragg-v2` replaces `sf-bragg-v1` (commit `6a5315e`, never run). v1 needed an estimated 60–175 GPU-hours. On
2026-12-21 the PI capped the whole experiment at 3 GPU-hours, so v2 keeps the v1 questions, configurations, data,
split, labels, loss, decoding and scoring, and changes only the training budget and where evaluation runs.

## Stage definition

- **Hypotheses (untested), at a 3 GPU-hour budget.** H1: fine-tuning from `general` or `synth_complex` weights gives
  higher test IR-AP than random initialization at an equal number of updates. H2: adding 0.5 Soft Dice changes
  ranked detection (IR-AP/AP), as opposed to only moving the operating point. H3: one configuration recovers weak /
  overlapping 4 mrad reflections best without more FP/frame or worse MAE.
- **Budget (new in v2).** One 1-GPU Slurm job with a 3:00:00 limit, never requeued, is the only GPU use. It times
  40 real updates on the allocated GPU and freezes `U`, the largest update count per fit that lets all 12 fits
  finish inside the job (15 min reserve, 60 s per-fit overhead, ×1.15 safety). `U` is identical for all fits and
  recorded in `frozen.json` before the first fit. Below 1,000 updates per fit it stops without training. Expected
  `U` ≈ 2,500–7,000 (0.08–0.20 s/update assumed), i.e. about 0.8–2.2 passes over the 52,350 training frames.
- **Selection (changed).** v1 selected the checkpoint with the best validation IR-AP every 5 epochs. v2 evaluates the
  final checkpoint of every fit (cosine decay to the end). Learning-curve points at update 0 (the initialization,
  i.e. zero-shot for pretrained weights) and at U/3, 2U/3 and U are scored on a fixed 768-frame validation subset
  (256 per angle, hash-chosen). They are diagnostics only.
- **Evaluation device (changed).** Validation and test predictions, the lock, scoring and the bootstrap run on CPU
  after training, so validation-chosen thresholds and test logits come from the same device.
- **Physical assumptions and units.** 300 kV (λ = 0.019687 Å); detector 256 × 256 px at 0.02 Å⁻¹/px with the zero
  at pixel 128; disk radius α/(λ dq) = 2.54 / 5.08 / 10.16 px for 1 / 2 / 4 mrad; thickness 20–500 Å in 20 Å
  steps; coordinates are (row, col) detector pixels.
- **Baseline.** Random initialization (C1/C2) with the same loss, data order and update count.
- **Primary endpoint and acceptance.** Frame-balanced linear IR-AP at 2 px on test families. An effect counts as
  resolved when its 95 % whole-family bootstrap interval (2,000 draws, seed-mean paired difference) excludes 0. All
  test results are exploratory because the test families were evaluated in an earlier project.
- **Reading the result.** The conclusions hold for this budget. If the validation-subset IR-AP is still clearly
  rising over the last third of training (REPORT.md, Budget section), the ranking at convergence may differ;
  random initialization is the configuration most likely to catch up.

## Handoff fields

**Implementation**
- Revision: commit `6a5315e` plus uncommitted v2 changes (see *Source digest*); nothing committed or pushed since.
- Scope of v2:
  - `configs/experiment.yaml`: `experiment_id: sf-bragg-v2`; `train.updates: budget`, `validations: 3`,
    `validation_subset_per_angle: 256`; new `budget` block (`gpu_hours: 3.0`, reserve, overhead, safety, 40
    calibration updates, `min_updates: 1000`); `epochs` / `validate_every` removed.
  - `train.py`: fixed-update fit loop with preloaded data and a deadline pause; learning-curve points; `final.pt`;
    the resume file is removed when a fit completes.
  - `benchmark.py`: `calibrate`, `updates_for_budget`, `freeze_budget` (budget or fixed), `run_budget` (the GPU job),
    smoke runs.
  - `evaluate.py`: validation predictions → lock → test predictions → scoring (`evaluate_all`); each prediction
    table has a sidecar naming its checkpoint SHA-256; `gpu_runs` summary.
  - `report.py`: Budget section (updates per fit, GPU time used, calibration, zero-shot versus final IR-AP and the
    change over the last third per configuration), learning curves against updates, a budget item in Limits.
  - `__main__.py`: `train` runs the whole GPU job (`--deadline`); `evaluate --stage …`; `benchmark` = calibration
    only.
  - `slurm/launch.sh` (`all`: tests → CPU audit → GPU job → CPU evaluation; `resume HH:MM:SS` is the only way to add
    GPU time), `slurm/fit.sbatch` (the single GPU job; its deadline is the earlier of Slurm's end time and the
    budget), `slurm/site.env.example` (cannot change the GPU budget), `README.md`.
  - `slurm/launch.sh`, after the first submission attempt (see *PI approval*): the GPU job is charged to the
    project's GPU allocation account (`<default account>_g`, or `GPU_ACCOUNT` in `site.env`); every request is
    checked with `sbatch --test-only` before anything is submitted; a single queued `sfb-audit` job is reused
    instead of submitting a second audit.
  - `tests/test_training.py`: budget known-answer test, learning-curve point and validation-subset tests,
    interruption test rewritten for the new loop.
- Environment: `/pscratch/sd/i/iman/0_conda/spotiflow` (uv, Python 3.12.12, spotiflow 0.6.5, torch 2.14.1+cu130,
  CUDA 13.0); Jupyter kernel `spotiflow`; local `.vscode/settings.json` (git-ignored).
- Outcome: complete for this stage.

**Static validation**
- `ruff check src tests` (E, F, W, B, I, RUF, ISC; line length 120): passed.
- `bash -n` on `slurm/launch.sh`, `fit.sbatch`, `job.sbatch`: passed.
- `slurm/launch.sh all --dry-run`: tests passed on the login node (4 threads), then printed three chained `sbatch`
  lines: CPU audit 3 h → GPU `-q shared --gpus=1 -c 32 -t 03:00:00 --export=ALL,GPU_SECONDS=10800` (afterok) →
  CPU evaluation 12 h with `OMP_NUM_THREADS=32` (afterok). `train --dry-run` printed the GPU line alone.
  `resume 00:30:00` without a frozen budget, and `resume` without a time, both refused (exit 2).
- `sbatch --test-only` (creates no job) after the account fix: the GPU request without `-A` was rejected
  ("allocation failure"), with the GPU allocation account it was accepted; the CPU audit and evaluation requests
  were accepted. `launch.sh all --dry-run` reused the queued audit job and printed the GPU job (afterok on it) and
  the evaluation job. With a deliberately invalid GPU account the pre-flight stopped with exit 1 and nothing was
  submitted.
- GPU-job deadline logic with a stub `squeue`: a Slurm end time 5 h away was capped at the 3 h budget, 1 h away was
  used as is, and `N/A` or empty output fell back to the 3 h budget.

**Runtime testing** (login node, CPU only, dev root `…/20_spotiflow_runs/_dev3`; numbers are not evidence)
- `pytest -m "not slow and not gpu"`: 43 passed (60 s).
- `pytest -m slow`: passed. A fit paused at update 1 (mid-epoch) and at update 5 (after an epoch boundary), then
  resumed, has the same final state SHA-256, final validation-subset scores and history as the uninterrupted fit;
  the resume file is removed at completion.
- `smoke --device cpu`: 2 fits × 6 updates on real frames, learning-curve points at updates 0, 3, 6 (1 min 49 s).
- `smoke --chain --device cpu`, from a fresh root with the final code: 12 tiny fits with a frozen fixed budget →
  validation predictions → lock → test predictions → scoring → 50-draw bootstrap → report; 117 effect rows, exit 0,
  6 min 09 s.
- Budget path (scratch script on a copy of the chain caches; `train.updates: budget`): calibration 2.11 s/update and
  11.1 s/validation on CPU → freeze `U = 8` for a 600 s budget (predicted 47 s per fit) → `run_budget` trained all
  12 fits in order in 312 s → evaluation → report. The estimate was conservative because the validation time is
  measured with untrained weights (≈ 2,800 candidates per frame). With 480 s the freeze refused (`U = 0` < minimum)
  and nothing was trained, as intended.
- Bugs found and fixed by these runs: calibration drew all its batches from one epoch order and failed on a
  training split smaller than 45 batches (now continues into the next epoch's order); report cosmetics (empty
  training-loss panel with one point per fit, legend over data, truncated axis label, "on None" for CPU).
- Not run: the full audit of all 3,000 stacks and full caches; any GPU code path (calibration, training and the
  deadline pause on a GPU); CPU inference speed on a compute node (the 12 h evaluation limit rests on a login-node
  measurement of 5 frames/s at 8 threads); any production fit. No GPU tests exist.

**Scientific validation**
- Run on 2026-12-22 (evaluation job 63669013). Evidence: `reports/sf-bragg-v2/REPORT.md`, `effects.csv`,
  `fit_metrics.csv`; runs root `evaluation/{strata,shared_localization}.csv`. Test, 161 families, seed means, 95 %
  family-bootstrap intervals conditional on two seeds; exploratory.
- H1 rejected at this budget, in the opposite direction: random initialization has higher IR-AP in all four paired
  contrasts and both seeds (A1-C1 -0.083 [-0.092, -0.074]; B1-C1 -0.053 [-0.060, -0.046]; A2-C2 -0.084
  [-0.094, -0.074]; B2-C2 -0.056 [-0.063, -0.048]). It led at every learning-curve point after update 0. Cause unknown.
- H2: small gain in ranked detection, IR-AP +0.003 to +0.006 (all three intervals exclude 0), with MAE worse by
  0.004-0.009 px. AP is not resolved for B2-B1. The effect is about a tenth of the initialization effect.
- H3 not met in full: C2 has the highest weak recall at 4 mrad (0.092 of the lowest strength quartile; C1 0.088, A1
  0.025) and overlap recall (0.339), but with more FP/frame at 4 mrad than A1 (101.6 against 85.0).
- Localization: the lower MAE of pretrained fits at their own thresholds reflects which spots they find. On
  references found by both fits, random initialization is closer by 0.05-0.09 px (`shared_localization.csv`).
- Not established: ranking at convergence (validation-subset IR-AP still rose by about 0.01 over the last third in
  every configuration); any advantage over another detector (none was compared); experimental data. In the six
  overlay frames many false positives lie on regular rows between references, so some may be reflections missing from
  the A7 references; this is a visual impression, not measured.
- Known wording defects in REPORT.md (numbers unaffected): the Q1 answer opens with "No ... difference is resolved"
  although random is resolved as better; Limits says random may catch up although it already leads; the effects
  table reads the lower pretrained MAE as "better" without the shared-spot caveat.
- Known interpretation constraints, recorded before any result: (a) with σ = 1 Gaussian targets Soft Dice has a
  positive floor even at p = y (≈ 0.38 on a synthetic frame), so H2 effects mix detection with calibration; (b) at
  about one to two passes over the training frames, H1 compares initializations at a low budget, which favours
  pretrained weights relative to a converged comparison.

**PI approval**
- Given: the 3 GPU-hour cap for the whole experiment (2026-12-21, in conversation).
- Pending: (1) the split policy (reuse the 17_DINOexplora family split, withhold the 42 DINO V2 reserved holdout
  families, label all test results exploratory); (2) acceptance of the v2 changes above (final checkpoint instead of
  best-of-validation, budget-derived update count, CPU evaluation); (3) authorization to submit the chain: one CPU
  audit job, one 3:00:00 GPU job, one CPU evaluation job (shared QOS; CPU jobs on the default account, the GPU job
  on the project's GPU allocation account). Running `slurm/launch.sh all` gives (1)–(3) at once.
- 2026-12-21: the PI ran `slurm/launch.sh all`. Tests passed (43); CPU audit job 63636541 was submitted (shared QOS,
  default account); the GPU job was rejected by Slurm ("Job request does not match any supported policy") because
  it carried no GPU allocation account, so the evaluation job was not submitted either. No GPU time has been used.
  Claude has not submitted, changed or cancelled any job.
- 2026-12-21: the PI reran `slurm/launch.sh all` with the fixed launcher. Tests passed (43); all requests passed the
  pre-flight; the queued audit job was reused. Chain: audit 63636541 (CPU, 3:00:00) → training 63637936 (GPU
  allocation account, 3:00:00, `afterok:63636541`) → evaluation 63637937 (CPU, 12:00:00, `afterok:63637936`).
  (1)–(3) above are approved by this run. All three jobs were pending at the time of writing.
- 2026-12-21: audit 63636541 COMPLETED (exit 0) in 5 min 36 s on code revision `a7748a4` (the PI's commit of the
  v2 changes; training-path digest unchanged, `334359…`). 3,000 of 3,000 stacks passed; 950 families; split
  665 / 82 / 161 / 42 families (52,350 / 6,525 / 12,900 / 3,225 frames), as planned. Training labels: 23,205,891
  references, mean 443 per frame, 3 frames without references; validation 2,738,484 references, 59 frames without
  references (these carry no recall weight in IR-AP and their candidates still count in precision, as defined in
  `metrics.py`). Training maximum intensity 2.0196 equals the historical value; no pixels clipped. Outputs: inputs
  15 GB, labels 1.1 GB. The 1–2 h estimate was about 15× too pessimistic. Training job 63637936 became eligible.
- 2026-12-21: training 63637936 COMPLETED (exit 0) in 2:01:38 on `a7748a4`: 12 of 12 fits, 4,973 updates each (1.52
  passes over the training frames), one start per fit, finite losses.
- 2026-12-21/22: evaluation 63637937 ran 4:51:22 on `236f7e3` and was cancelled by the PI. All 24 prediction tables
  (12 fits x validation, test) and `lock/lock.json` were complete; scoring had finished 1 of 12 fits. Cause:
  `metrics.match_split` converted the whole split's candidate and reference tables inside its per-frame loop (cost
  ~ frames x candidates; the smoke runs were too small to show it). Projected end of scoring about 10:07, after the
  07:17 time limit.
- Fix, after the lock and after the test predictions: those two conversions moved out of the loop
  (`src/bragg_spotiflow/metrics.py`, uncommitted); no metric definition, threshold or ranking changed. For A1-s0 the
  fixed code reproduces the cancelled job's saved results exactly: the full validation event table (12,191,057 rows,
  18 columns) and the 2 px test matches (23,866,033 candidates, reference index and distance). Validation IR-AP
  agrees with the lock to 1e-16. Tests: 43 fast and 1 slow passed; ruff and `bash -n` passed.
- The restart (`launch.sh aggregate`) reuses the lock and all predictions (24 of 24 sidecars match the locked
  `final.pt` SHA-256).
- 2026-12-22: the PI submitted evaluation 63669013: COMPLETED (exit 0) in 2:06:48 on `236f7e3` plus the uncommitted
  `metrics.py` fix; scoring, 2,000-draw bootstrap and report finished for all 12 fits. PI decision on the results:
  pending.

## Resource estimates

| step | resources | estimate |
|---|---|---|
| audit + caches | 1 CPU job, shared QOS, 128 hw threads, ≤ 3 h | 1–2 h; reads ~60 GB; writes ~19 GB inputs + ~3 GB labels |
| training | 1 GPU job, shared QOS, 1 GPU + 32 hw threads, **3:00:00 hard limit** | ≤ 3 GPU-hours; likely ~2.5–2.8 h used (conservative estimate, unused time is not charged) |
| evaluation | 1 CPU job, shared QOS, 128 hw threads, ≤ 12 h | 4–7 h: CPU inference on 233,100 frames (19,425 × 12 fits), A7 test labels, scoring, 2,000-draw bootstrap |
| disk | `$SCRATCH` runs root | ≈ 25–30 GB |

## Artifact locations

- Runs root: `$BRAGG_SPOTIFLOW_RUNS/sf-bragg-v2/` (default `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs`):
  `audit/`, `manifest/{frames.parquet,split.json}`, `labels/`, `inputs/`, `benchmark/calibration_cuda.json`,
  `frozen.json`, `gpu_runs.jsonl`, `fits/<config>-s<seed>/{fit.json,starts.jsonl,history.csv,final.pt,done.json}`,
  `evaluation/candidates/*.{parquet,json}`, `lock/lock.json`, `evaluation/`, `report/REPORT.md`, `logs/`.
- Compact report copy: `reports/sf-bragg-v2/` (written by `report`).
- Checkpoint cache: `…/20_spotiflow_runs/cache/spotiflow/models/{general,synth_complex}` (spotiflow-models 0.6.0).
- Dev roots (safe to delete at the PI's discretion): `…/20_spotiflow_runs/_dev`, `_dev2` (v1 code), `_dev3` (v2
  checks, 1.5 GB).

## Source digest

- Code revision (`bragg_spotiflow.config.code_revision`): commit `6a5315e7d2ef7d9019fb97558ca39a6bd4f75175`;
  uncommitted changes to `README.md`, `configs/experiment.yaml`, `reports/STATUS.md`, `slurm/{fit.sbatch,launch.sh,
  site.env.example}`, `src/bragg_spotiflow/{__main__,benchmark,config,evaluate,report,train}.py`,
  `tests/test_training.py`; diff SHA-256 `5440778e3f38e372f41fcd85e8d4b0af99b0cfff474bc41442527b36889ba1c2`
  (computed before this record was rewritten; every run records its own value at start).
- Training path (`bragg_spotiflow.train.source_digest`, part of every fit signature):
  `334359943c7a1fcd8a13f991a36bc76d33e5cc0aa04ef500eb71e71f8e5ecaea` for all 12 fits and the lock. `metrics.py` is
  part of this digest, so after the scoring fix the working tree gives
  `a6197bf4828616f0455647d27e1645b73d386ed067fdac7cbb119854c6ddc313`. `freeze --check` and `resume` would
  therefore refuse; neither is needed because every fit is complete, and evaluation does not check it.

## Next authorized action

None for Claude. The PI reviews the results and decides whether to advance. No further run is planned or authorized.
