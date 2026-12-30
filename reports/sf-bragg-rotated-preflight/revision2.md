# Rotated study, revision 2: checks before the first launch (2026-12-29)

> **Historical.** This is the page of commit `844caf9`. Revision 2 never ran and is superseded by revision 3; the current page is
> `../sf-bragg-rotated-preflight.md`. Only this note, the title and the links were changed.

For the independent review of branch `round-b`. Both runs of the study are implemented and tested. **Nothing was submitted, no
production fit exists, and no head, test or withheld array was opened.** So this page shows that the code works. It says nothing about
which detector is better.

Brief: `prompts/Rotated_Bragg_Detector_Study.md`, revision 2. Status and open decisions: first section of `reports/STATUS.md`.

## Known problems, most important first

1. **FCU-Net will probably get no verdict.** With the declared `probe_angles` its input check passes with a probability of about 0.20 (95%:
   0.04 to 0.50). Its numbers are reported in any case. The PI decides whether to change the setting.
   [Measurements and calculation](fcunet_probe_check.md)
2. **The GPU price is an estimate.** The center detectors were never timed on a free production GPU. Run 1 is expected to take 2.3 to 2.5
   GPU-hours of the 3.36 left. If the estimate is far too low, the job stops after its own timing (about 0.1 h) without any fit.
   [Timing and budget](timing_and_budget.md)
3. **A file set of an earlier round was damaged** by a faulty test helper of this study: the A8 training cache. This study does not use
   it, and it can be rebuilt with the PI's approval. [Cause, files, prevention, recovery](a8_cache_incident.md)
4. **One Round 7 test fails in this checkout** because of the folder name; with the documented setting it passes.
   [Details](round7_miniature.md)
5. **The query attention runs in bfloat16** (not FP16). At equal weights this moves centers by less than 0.001 px.
   [Evidence and limits](attention_precision.md)

## Corrections of the first version of this page

| Earlier statement | Correct |
|---|---|
| All else than the attention stays in 32 bits | The convolutions use TF32, PyTorch's default, in all systems and all earlier rounds |
| Spotiflow costs 0.117 s, measured in job 64157938 | That was Spotiflow with Round B's extra convolution block. Plain Spotiflow: 0.113 s, job 64075300. The estimates are 3% too high |
| (not mentioned) | The end of a pass is assumed to take 6 s; about 12 s is more likely for the center detectors. Run 1 then costs 0.1 h more |

## Where to find what

| Topic | File |
|---|---|
| Settings; everything not named there comes from `configs/round7.yaml`, `round5.yaml`, `roundb.yaml`, `round3.yaml` | `configs/rotated.yaml` |
| Data access, only rotated Z and F views of open roles | `src/bragg_spotiflow/rotated/guard.py`, `census.py`, `integrity.py` |
| Labels, inputs, training order, scales, number of queries | `arrays.py`, `sampler.py`, `calibration.py`, `capacity.py` in `rotated/` |
| Architecture of the three center detectors | `src/bragg_spotiflow/roundb/setmodel.py`; diffusion process: `roundb/diffusion.py` |
| Matching and loss | `src/bragg_spotiflow/roundb/setloss.py`; contrastive task: `rotated/contrastive.py` |
| Spotiflow | `src/bragg_spotiflow/round6/` and `round5/`, used unchanged |
| Training step of every system, training loop | `rotated/arms.py`, `rotated/training.py` |
| Inference | `rotated/predict.py`, `roundb/infer.py`; FCU-Net: `rotated/fcunet.py`, `round3/fcunet_port.py` |
| Scoring, bootstrap, decision rules | `rotated/tables.py`, `scorecard.py`, `decide.py`, `evaluate.py` |
| Second implementation of the numbers | `rotated/recount.py` |
| Budget and schedule | `rotated/plan.py`, `gpu.py`, `launch.py` |
| Run 2 | `rotated/frozen.py` (manifest and its checks), same modules with mode `confirm` |
| Slurm | `slurm/launch_rotated.sh`, `slurm/rotated_cpu.sbatch`, `slurm/rotated_gpu.sbatch` |
| Tests | `tests/test_rotated_{rules,launcher,data,models,study}.py`, `tests/rotated_helpers.py` |

The only changed source file of an earlier round is `src/bragg_spotiflow/roundb/setmodel.py`. It also serves the stages `set` and
`diffusion` of Round B, which never ran.

## Tests

Final code, login node. Summary lines of all runs: `tests.txt`.

| Files | Passed | Note |
|---|---|---|
| `tests/test_rotated_{rules,launcher,data}.py` | 45 + 26 + 25 | CPU |
| `tests/test_rotated_models.py` | 23 | one of them needs a GPU |
| `tests/test_rotated_study.py` | 14 | both runs end to end on synthetic patterns, on the shared GPU |
| `tests/test_roundb_*.py` | 124 | |
| `tests/test_round7_*.py`, quick | 184 | Round 7 imports no changed file |
| `tests/test_round7_miniature.py` | 0 of 3; with the documented setting 3 of 3 | see problem 4 |

`ruff check` and `bash -n` pass. Tests of Rounds 1 to 6 and the A8 pipeline were not repeated; they import no changed file.

## Rehearsal on real zone and free views

Three training and three validation parents, 2,175 + 450 frames, one shared and one further pass, networks at full size, 1,500
queries. All output went to a scratch folder. Script: `as_run/rehearsal.py`; output: `rehearsal_log.txt`, both in the evidence folder.

- Preparation, GPU job (exit 0) and evaluation (299 s with 16 workers) ran through. The recount agreed.
- An earlier rehearsal was stopped with the job's signal in the middle of a fit: exit code 75, state saved.
- It found one fault that no synthetic run could show: with more than 256 training frames the timing phase crashed. Fixed, with a test.
- Largest GPU memory: 11.0 GB on the most crowded training frames (1,500 queries); 11.3 GB at 2,000 queries on usual frames.
- FCU-Net: the port agreed with the release (relative difference 1.3e-5). Of all input checks only the probe check at 4 mrad failed.
- Its scores mean nothing: each system had 24 updates.

## Speed changes

With the first version no schedule would have fitted the budget. Four changes, none of them in the objective or the design:

1. The gradient of the image sampling uses the fast kernel of the forward pass (`WeightedRows`).
2. The query attention runs in bfloat16 on a GPU, which allows the fast fused kernel.
3. The matching costs travel to the CPU beside the GPU work (`assign_beside`). `roundb/setloss.py` is unchanged.
4. The pairs of the contrastive task are drawn 12 times faster and in parallel.

An update of the center detectors became about twice as fast. Numerical checks: `attention_precision.md` in the evidence folder.

## Slurm

`bash slurm/launch_rotated.sh compare --preflight`: Slurm accepts all three requests (`--test-only`, no job created). `confirm` is refused as
long as Run 1 has no frozen manifest.

## Not checked

- Any update on a free production GPU, and a real Slurm time limit.
- The full data size: 214 training parents instead of 3. Projected from the rehearsal: preparation about 20 min, evaluation 16 to 21 min.
- Whether bfloat16 changes the scores of a full training.
- Any scientific hypothesis.
