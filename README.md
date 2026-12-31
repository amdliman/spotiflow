# spotiflow — Bragg-center detection on simulated 4D-STEM CBED with Spotiflow

Question: on noise-free pyprismatic CBED frames (300 kV; 1, 2, 4 mrad; 20–500 Å), does fine-tuning Spotiflow from
the official `general` or `synth_complex` weights beat random initialization at an equal training budget? Does
adding 0.5 Soft Dice to the upstream loss improve detection, or only move the precision–recall tradeoff? Which
configuration recovers weak and overlapping reflections best, especially at 4 mrad?

| config | initialization | loss |
|---|---|---|
| A1 / A2 | `general` | Spotiflow / Spotiflow + 0.5 Soft Dice |
| B1 / B2 | `synth_complex` | Spotiflow / Spotiflow + 0.5 Soft Dice |
| C1 / C2 | random | Spotiflow / Spotiflow + 0.5 Soft Dice |

Each configuration is trained with seeds 0 and 1 (12 fits). All layers are fine-tuned. For a given seed, all six
fits see the same example order; the two fits of a loss pair start from the same model state.

## Layout

```
configs/experiment.yaml     frozen protocol (data, split, labels, inputs, model, loss, training, decode, evaluation)
src/bragg_spotiflow/        package (python -m bragg_spotiflow ACTION)
  a7.py        reference detector (verbatim port of the earlier project's A7)
  data.py      catalog, stack audit, families, split, frame manifest
  labels.py    A7 labels per stack (cached), geometric mask, split label tables
  inputs.py    fixed log window, per-split input caches
  targets.py   upstream Spotiflow targets + validity masks per level
  model.py     official / random initializations, architecture comparison
  loss.py      masked upstream loss + Soft Dice
  decode.py    local maxima + 3 px NMS + flow refinement (all candidates kept)
  matching.py  ranked greedy matcher, set agreement S
  metrics.py   AP, frame-balanced IR-AP, thresholds, operating points, family bootstrap
  train.py     one fit (paired order, cosine AdamW over a fixed update count, learning-curve points, resume)
  evaluate.py  validation prediction, lock, test prediction, scoring, paired effects (CPU)
  report.py    REPORT.md + figures from saved outputs
  prepare.py   environment report, audit, A7 fixture parity, caches
  benchmark.py GPU calibration, budget freeze, the one-job runner of all fits, smoke runs
tests/                      CPU tests (pytest); `-m slow` runs the interruption test on real frames
slurm/                      launch.sh (single launcher), fit.sbatch, job.sbatch, site.env.example
notebooks/                  Spotiflow_Bragg_Detection.ipynb (reads saved outputs only)
reports/                    project record (STATUS.md) and compact per-run reports
scripts/setup_env.sh        builds the environment from uv.lock and registers the `spotiflow` kernel
```

Everything large lives under the scratch runs root (`$BRAGG_SPOTIFLOW_RUNS/<experiment_id>/`): audit, manifest
and split record, label and input caches, fits (`fits/<config>-s<seed>/`), lock, evaluation, report, logs. The
data root is read-only. No dataset, checkpoint, credential or account detail is committed.

## Environment

```bash
SPOTIFLOW_PREFIX=/pscratch/sd/<user>/0_conda/spotiflow scripts/setup_env.sh
```

Python 3.12.12, spotiflow 0.6.5, torch 2.14.1+cu130 (pinned in `pyproject.toml`, locked in `uv.lock`). The VS Code
interpreter and Jupyter kernel are both named `spotiflow`. `python -m bragg_spotiflow env` prints `sys.executable`,
`spotiflow.__file__`, package versions, GPUs and the CUDA runtime, and fails on a version mismatch. Every Slurm job
runs this check first.

## Running

The whole experiment uses at most **3 GPU-hours** (`budget.gpu_hours`): one 1-GPU job with a 3:00:00 time limit
trains all 12 fits; everything else runs on CPU. One command, from a Perlmutter login node:

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch.sh all
```

It runs the CPU tests on the login node (about 2 min) and submits nothing if any fails. It then submits three
Slurm jobs, each starting only after the previous one succeeded:

1. audit (CPU, ≤ 3 h): full data audit, split, A7 parity, train/validation label and input caches;
2. training (GPU, exactly the budget, never requeued): times 40 real updates on the allocated GPU, freezes the
   largest equal update count that lets all 12 fits finish inside the job (`frozen.json`), then trains A1..C2 for
   seed 0 and then seed 1. It stops before training if fewer than 1,000 updates per fit would fit;
3. evaluation (CPU, ≤ 12 h): predictions of every final checkpoint on validation, lock (thresholds and ranking
   from validation only), test predictions, scoring, 2,000-draw family bootstrap, report.

Expect roughly half a day plus queue waits. Running it is the PI's authorization of the split policy and of this
compute: at most 3 GPU-hours, plus roughly 5–9 CPU half-node-hours (extrapolated from a login-node measurement of
CPU inference; not yet measured on a compute node). If the evaluation job runs out of time, `aggregate` resumes it
and skips predictions already written. When it finishes, the report is at `reports/sf-bragg-v2/REPORT.md`.

```bash
bash slurm/launch.sh status             # every fit, the frozen budget and the lock; `squeue --me` shows the jobs
bash slurm/launch.sh resume 00:45:00    # only if training paused: continue in a new GPU job of exactly that length
```

`resume` is the only way to spend GPU time beyond the budget, and it needs the extra time spelled out. A failure
cancels the jobs after it. If the chain stopped before training (audit failed), fix the cause and run `all` again;
`all` refuses while `sfb-*` jobs are queued or once a budget is frozen. `aggregate` reruns the CPU evaluation alone.

No setup file is needed. CPU jobs are charged to your default NERSC project and the GPU job to that project's
`_g` account (NERSC charges GPU time only to `_g` accounts). Before submitting anything, `all` validates every
request with `sbatch --test-only`; if an audit job of an earlier attempt is still queued or running, it is reused.
`slurm/site.env` (copy `slurm/site.env.example`) is optional and overrides the accounts (`SBATCH_ACCOUNT`,
`GPU_ACCOUNT`), QOS, CPU time limits and paths; it cannot change the GPU budget. Add
`--dry-run` to print the `sbatch` commands without submitting. `audit --here` runs the audit in the current
allocation, e.g. after `salloc -C cpu -q interactive -N 1 -t 3:00:00`. Ten minutes before the GPU limit Slurm sends
USR1; the running fit saves `resume.pt` and the job ends. A resumed fit is bit-identical to an uninterrupted one
(tested).

Bounded checks without Slurm: `python -m bragg_spotiflow audit --full --subset-stacks 4` (a few stacks),
`python -m bragg_spotiflow smoke --device cpu` (two short fits in a separate `-smoke` root), and
`python -m bragg_spotiflow smoke --chain --device cpu` (12 tiny fits → lock → test → scoring → report in a `-chain`
root). The numbers from these runs mean nothing; they only exercise the code paths.

## Protocol (frozen in `configs/experiment.yaml`)

- **Data and split.** 3,000 stacks (1,000 specimens × 3 angles) × 25 thicknesses = 75,000 frames. Families are the
  transitive closure of formula, material ID, reduced composition, structure-file hash and orientation parents
  (950 families). The split reuses the earlier project's family split (17_DINOexplora). The 42 families reserved
  as fresh holdouts by the DINO V2 study are withheld entirely. The test families were evaluated in that earlier
  project, so test results are labelled exploratory. Disjointness is asserted, and the split hash is saved before
  any training.
- **Input.** One native `dataMeas` plane per frame through a fixed log window,
  `clip(log1p(I/7.55e-5)/log1p(2.02/7.55e-5), 0, 1)`; no RGB or ImageNet normalization, no augmentation.
- **Reference.** A7 detector on the paired `dataPots` plane. It reproduces the legacy fixtures exactly (P46204:
  278 peaks; P37236: 579 peaks; 0 ULP) and is bitwise identical to the source module. Targets use σ = 1 px. Beam,
  border and A7-ignored pixels are excluded from the loss at every level; centers are always kept.
- **Training.** AdamW (lr 1e-4, wd 0.01), effective batch 16, cosine decay to 1e-6 over a fixed number of updates
  that is identical for all 12 fits. The number is the largest that fits the 3 GPU-hour budget on the allocated GPU
  (expected: roughly one to two passes over the 52,350 training frames). It is measured and frozen before the first
  fit. The final checkpoint is evaluated. Learning-curve points (update 0, i.e. the initialization, and three evenly
  spaced points) are scored on a fixed 768-frame validation subset; they are not used for selection.
- **Decode and score.** Local maxima, 3 px NMS, flow refinement; all candidates are kept. Matching is ranked greedy
  at 2 px (1 and 4 px as sensitivity). Primary metric: frame-balanced linear IR-AP; AP is reported separately.
  Thresholds per fit come from validation: maximum F1, and maximum strength recall at ≤ 50 FP/frame. Also
  reported: the set agreement S, weak-miss reasons, anchor versus refined localization, and an overlap proxy.
  Intervals use 2,000 paired whole-family bootstrap draws.

## Round 2: weak reflections and false detections (`sf-bragg-round2`)

Round 2 compares two training recipes for v2's best configuration (C2: random initialization, Spotiflow loss + 0.5 Soft
Dice). **E1** is C2 trained longer. **E2** adds a joint peak-strength head, 1.5× weight on the centers of weak
reflections, and a second copy of the loss at confident false detections that are clearly not Bragg positions. Both
start from the same weights and see the same frames in the same order. The brief is
`prompts/Spotiflow_Bragg_Detection_Round_2.md`; every setting is in `configs/round2.yaml`. v2's run is only read.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round2.sh all
```

The command runs the CPU tests on the login node (about 4 min) and submits nothing if one fails. It then chains three
Slurm jobs, each starting only after the previous one succeeded: audit (CPU), training (one GPU, at most **3
GPU-hours** in total), evaluation and report (CPU). The training job measures its own speed, fixes the number of epochs
and seeds before the first fit, and stops without training if the cap cannot pay for a paired comparison longer than
v2.

```bash
bash slurm/launch_round2.sh status                 # stages, GPU time used, state of every fit
bash slurm/launch_round2.sh resume                 # after a pause; uses only what is left of the cap
bash slurm/launch_round2.sh resume --gpu-hours 5   # the only way to raise the cap (recorded)
bash slurm/launch_round2.sh evaluate               # repeat or finish the CPU evaluation
bash slurm/launch_round2.sh report                 # rebuild report, figures and notebook from saved outputs (~2 min)
bash slurm/launch_round2.sh smoke                  # isolated end-to-end run on 90 frames, no Slurm (~8 min)
bash slurm/launch_round2.sh all --dry-run          # print the sbatch commands
```

If the shared CPU queue is long, `CPU_QOS=regular CPU_CPUS=256` in front of the command requests whole CPU nodes (twice
the CPU charge).

Results: `reports/sf-bragg-round2/REPORT.md` (compact copy) and `<runs>/sf-bragg-round2/report/` (executed notebook,
epoch animations, blind review panels). `notebooks/Spotiflow_Bragg_Round_2.ipynb` reads the same saved outputs and
shows the status of an unfinished run.

The primary comparison is fixed before training: weak recall (weakest quarter of each frame's references) of E2 minus
E1 at the last epoch both completed, at each model's validation cutoff with at most 50 false detections per frame, on
the test families, with 95% whole-family bootstrap intervals. Cutoffs and the learned filter use validation only.

```
src/bragg_spotiflow/round2/   python -m bragg_spotiflow.round2 ACTION
  settings, sources, ledger   configuration, verification of the v2 caches, GPU cap and time ledger
  network, batches, objective strength head on shared features, weak and negative masks, the two objectives
  training, plan              one fit (resume, early stopping), calibration, frozen plan, the GPU job
  lineage, scoring            candidates traced through every decoding step, cutoffs, per-frame scores, intervals
  munshi, agreement           FCU-Net-style intensity accuracy, strength-aware agreement S_int
  verifier                    learned filter on confidence and predicted strength (E2, secondary)
  evidence, lattice, review   audit of the A7 labels, kinematic check against the structures, blind panels
  evaluate, strata            predictions, lock, scoring of all models
  figures, report             REPORT.md, figures, animations
  smoke                       isolated small copy of the chain
```

## A8 labels

A8 labels one specimen and thickness from the mean of its three `dataPots` maps (1, 2, 4 mrad) and sorts candidates into
peak, unresolved and background. A7 stays the production reference and is unchanged; v2 and Round 2 are only read. Brief:
`prompts/Spotiflow_A8_Implementation_and_Visual_Review.md`. Rule and case selection: `configs/a8.yaml`.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_a8.sh submit
```

One CPU job runs the A8 tests, labels all training and validation triplets, builds the training caches, compares with
the label study, locks the rule, and only then opens the six reviewed test frames and writes the review package.

```bash
bash slurm/launch_a8.sh status                 # finished stages, timing, state of the job
bash slurm/launch_a8.sh submit --test-only     # let Slurm validate the request, submit nothing
```

A repeated submission reuses finished specimens. `CPU_QOS`, `CPU_CPUS` and `A8_TIME` in front of the command change the
request.

| Output | Content |
|---|---|
| `reports/sf-bragg-a8/visual_review_data/` | portable CSV/JSON package; valid only with its `COMPLETE.json` |
| `<runs>/sf-bragg-a8-v1/sites`, `ignore`, `frames` | label cache per specimen |
| `<runs>/sf-bragg-a8-v1/training_cache/<split>/` | flat arrays for PyTorch, in the frame order of the v2 input caches |
| `<runs>/sf-bragg-a8-v1/labels.json`, `profile.json`, `checks/` | coverage, timing, results of every check |
| `<runs>/sf-bragg-a8-v1/commit_paths.txt` | files to commit |

Reading the labels for training (Round 3 does this in `round3/batches.py`):

```python
from torch.utils.data import DataLoader
from bragg_spotiflow.a8.training_cache import LabelCache, unpack_mask

cache = LabelCache(runs / "sf-bragg-a8-v1" / "training_cache" / "train")
frames = cache.array("has_labels").nonzero()[0].tolist()          # leaves out rejected triplets
loader = DataLoader(frames, batch_size=16, shuffle=True, collate_fn=cache.batch, num_workers=8, pin_memory=True)
batch = {k: v.cuda(non_blocking=True) for k, v in next(iter(loader)).items()}
supervised = unpack_mask(batch["geometry_bits"]) & ~unpack_mask(batch["ignore_bits"])      # on the GPU
points, strength, ignore_rc = cache.frame(0)                      # or: input of targets.build_targets
```

## Round 3: A8 training and the frozen FCU-Net benchmark (`sf-bragg-round3`)

Round 3 trains three detectors on the A8 labels, all from random initialization, without Dice, with seeds 0 and 1:
**E4** without extra weights, **E5** with more weight on strong peaks, **E6** with 1.5× weight on the weakest quarter of
each frame. The best one on validation is compared with the published FCU-Net (py4DSTEM release of 2022-04-11, never
retrained; five seeded passes averaged). Brief: `prompts/Spotiflow_Round_3_A8_and_FCU_Net.md`; settings:
`configs/round3.yaml`; code: `src/bragg_spotiflow/round3/`. The v2, Round 2 and A8 runs are only read.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round3.sh all
```

The command validates all requests with `sbatch --test-only` and then submits ten jobs, each waiting for the ones it
needs. Repeating it after a failure or a paused fit submits only what is missing.

| Stage | Node, limit | Work |
|---|---|---|
| `checks` | CPU 1:30 | Round 3 tests, input hashes, strength scale, diagnosis of missed peaks |
| `calibrate` | GPU 0:30 | update time, gradient comparison, one common number of epochs in `plan.json` |
| `train-s0`, `train-s1` | GPU 3:15 each | E4, E5, E6 of one seed and their validation maxima |
| `validate` | CPU 2:00 | Spotiflow settings on validation; needs nothing from FCU-Net |
| `fcunet-prepare` | CPU 1:00 | archive, provenance, released model on a fixed panel |
| `fcunet` | GPU 1:30 | acceptance of the PyTorch port, validation inference |
| `lock` | CPU 4:00 | FCU-Net settings on validation, choice of both systems, one shared lock |
| `test` | GPU 2:00 | test inference of both systems, timing comparison |
| `final` | CPU 8:00 | A8 labels of the test split, scoring, bootstrap, examples, figures, report folder |

Calibration and the six fits together use at most 7 GPU-hours. `calibrate` refuses to start training if fewer than five
common epochs fit; `--gpu-hours H` is the only way to change the ceiling. If the port fails its checks, the released
TensorFlow model runs on CPU instead (this is what the long CPU limits are for). If the input checks fail, the comparator
is blocked: lock, test and final wait, while Spotiflow training and validation finish.

```bash
bash slurm/launch_round3.sh status              # stages, GPU time, fits, choice, verdict
bash slurm/launch_round3.sh preflight           # let Slurm validate every request, submit nothing
bash slurm/launch_round3.sh smoke               # whole chain on a few train/validation frames, needs a GPU, ~11 min
```

| Output | Content |
|---|---|
| `reports/sf-bragg-round3/` | tables, `FIELDS.csv`, figures, aligned examples, metadata, `SHA256SUMS`; start with its `README.md` |
| `<runs>/sf-bragg-round3/fits/<arm>-s<seed>/` | checkpoints per epoch and `history.csv` |
| `<runs>/sf-bragg-round3/maxima/`, `fcunet/` | every raw maximum of every system; averaged FCU-Net maps and acceptance |
| `<runs>/sf-bragg-round3/lock/`, `evaluation/`, `evaluation_only/` | shared lock, scores, late A8 test labels |

Any change of the configuration or of the evaluation code after the lock stops the test stages.

## Round 4: conditioning, scale fusion, coverage and cross-angle agreement (`sf-bragg-round4-short`)

Round 4 asks whether a change to the Round 3 E4 detector raises weak-site recall at 50 false positives per frame: fewer
levels (M1), angle or angle-and-probe FiLM (M2, M3), a three-expert compact network with equal or gated fusion (M4,
M5), a coverage head (M6) or cross-angle agreement (M7). It is capped at 4 GPU-hours:

1. **Screen.** Every arm trains for 2 epochs with seed 0 on E4's unchanged 8-epoch schedule, and is compared on
   validation with E4's own checkpoint of epoch 2 (M0, no retraining).
2. **Confirm.** Only the winner of the screen trains on to 4 epochs with seeds 0 and 1. It and M0 (E4 at epoch 4) are
   locked and tested once. No other arm sees the test frames.

The brief is `prompts/Spotiflow_Round_4_Agent_Prompt.md`; it asked for 8 epochs and every arm on test, and also for an
interpolation check and a combined arm, which this shorter protocol drops. Settings: `configs/round4.yaml`; code:
`src/bragg_spotiflow/round4/`. Earlier runs are only read; the 3,225 withheld frames stay closed.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round4.sh all
```

The command validates both requests with `sbatch --test-only` and submits two jobs. Repeating it after a pause or a
failure runs only what is missing.

| Job | Node, limit | Work |
|---|---|---|
| `sfb4-gpu` | 1 shared A100, 4 h (about 3.3 h expected, 3.7 if M7 wins) | miniature run of the whole chain on that GPU, timing, M0 replay, screen, confirmation, lock, test pass |
| `sfb4-cpu` | 64 shared CPU threads, 2 h, after the GPU job succeeds | A8 test labels, matching, paired family bootstrap, decisions, export, independent recount |

All GPU time of the run stays within 4 GPU-hours; `--gpu-hours H` is the only way to change that. The GPU job stops
before any full fit if the miniature run fails, if E4 cannot be verified, or if the measured step time or the forecast
breaks a limit. The miniature run takes place once per version of the code, on development frames only (log:
`<run>/logs/gpu_smoke.log`).

```bash
bash slurm/launch_round4.sh status              # units, hours, decision; job accounting once the queue is empty
bash slurm/launch_round4.sh preflight           # let Slurm validate both requests, submit nothing
eval "$(python -m bragg_spotiflow.round4 make-smoke)"       # whole chain on a few train/validation frames (CPU)
python -m bragg_spotiflow.round4 run-gpu --device cpu && python -m bragg_spotiflow.round4 run-cpu
python -m bragg_spotiflow.round4 check-smoke
python -m pytest tests/test_round4_*.py         # ~1 min on CPU
```

| Output | Content |
|---|---|
| `reports/sf-bragg-round4-short/`, `.zip` | `round4_summary.json`, `tables/` (`screen.csv`: every arm), `metadata/`, `examples/`, `SHA256SUMS` |
| `<runs>/sf-bragg-round4-short/fits/<arm>-s<seed>/` | checkpoints, `history.csv`, development captures |
| `<runs>/sf-bragg-round4-short/lock/`, `evaluation/`, `maxima/` | the lock, scores, every raw maximum |

`round4_summary.json` has schema `spotiflow-round4-v2`: `screen` lists every arm on validation, while `arms`, `angles`,
`curves`, `history` and `primary` hold M0 and the winner only. **The present `reports/Spotiflow_Round_4.html` expects
version 1 (all arms with two seeds) and rejects this file until it is updated.** Results count only if the summary says
`verified: true`.

## Round 5: center formation, candidate ranking and bright false positives (`sf-bragg-round5`)

Round 5 asks three separate questions about a newly trained baseline (B0: four supervised levels, angle FiLM, E4 loss):

| Question | Change | Endpoint |
|---|---|---|
| A: are close centers separated better? | a narrower finest target: fixed 0.75 px (A1) or set by the neighbor distance (A2) | both members of pairs at 2.5–4 px found, at 50 FP per frame |
| C2: are weak sites ranked better? | a head on B0's frozen candidates: independent (R1) or with attention (R3) | weak recall at 50 FP per frame, R3 against R1 and B0 |
| B: are there fewer bright errors? | an extra cost on mined bright false positives (B1) and its permuted control (Bperm) | bright FP per frame at the same overall recall |

Eight-view averaging, the lattice head (R2) and the disrupted-context controls (R3x, R3self) are diagnostics.

The brief is `prompts/Spotiflow_Round_5_Agent_Prompt.md`; settings: `configs/round5.yaml`; code:
`src/bragg_spotiflow/round5/`. The detectors train on 598 of the 665 training families and the heads on the other 67.
Earlier runs are only read; the 3,225 withheld frames stay closed. All detectors train 4 epochs on a full cosine schedule,
half of what the brief planned, to stay within the PI's limit of 5 GPU-hours.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round5.sh all --gpu-hours 5
```

The command validates both requests with `sbatch --test-only` and submits two jobs. Repeating it after a pause or a
failure runs only what is missing.

| Job | Node, limit | Work |
|---|---|---|
| `sfb5-gpu` | 1 shared A100, 5 h in total (about 2.7 h, or 3.7 h with B1 and Bperm) | data checks, calibration, audits, all fits and heads, validation decisions, the lock, one test pass |
| `sfb5-cpu` | 64 shared CPU threads, 5 h (about 1.4 h expected), after the GPU job succeeds | test labels, scoring, paired family bootstrap, verdicts, data package, independent recount |

What runs is decided on validation or training data by rules frozen in the configuration:

- The better width of A1 and A2 gets a second seed only if it keeps AP and weak recall within 0.010 of B0.
- B1 and Bperm run only if the audit of B0 at epoch 2 finds enough bright errors that can be penalized safely.
- At most one combination runs, and only if both of its parts improved in both seeds.

`--gpu-hours H` limits all GPU time of the run, retries included. The core (B0, heads, A1, A2, second seed of the chosen
width, averaging, test) has priority. B1, Bperm and the combination start only if they fit together with the rest of the
core; this is checked again before every fit. What did not fit is recorded with its reason and stays out of the test. The
job stops before the first fit if the calibration shows that the core itself does not fit.

```bash
bash slurm/launch_round5.sh status              # units, hours, decisions; job accounting once the queue is empty
bash slurm/launch_round5.sh preflight           # let Slurm validate both requests, submit nothing
bash slurm/launch_round5.sh all --dry-run       # print the two sbatch commands
eval "$(python -m bragg_spotiflow.round5 make-smoke --variant context)"     # or penalty, skip, limit; about 15 min
python -m bragg_spotiflow.round5 run-gpu --device cpu && python -m bragg_spotiflow.round5 run-cpu
python -m bragg_spotiflow.round5 check-smoke
python -m pytest tests/test_round5_*.py         # ~4 min on CPU
```

| Output | Content |
|---|---|
| `reports/sf-bragg-round5/`, `.zip` | `round5_summary.json` (start here), `FIELDS.csv`, `tables/`, `metadata/`, `examples/`, `SHA256SUMS` |
| `<runs>/sf-bragg-round5/fits/`, `heads/`, `proposals/` | checkpoints, candidate heads, every candidate with its features |
| `<runs>/sf-bragg-round5/decisions/`, `lock/`, `evaluation/` | validation decisions, the lock, events and bootstrap draws |

The package holds data only; the report is written elsewhere. Results count only if the summary says `verified: true`.

## Round 6: more heatmap grids for close pairs (`sf-bragg-round6`)

Does supervising twelve extra intermediate heatmap grids recover more close pairs at the same false-positive cost?

| System | Supervised heatmaps | Rest |
|---|---|---|
| MS4 | 256, 128, 64, 32 (the Round 5 baseline B0) | same U-Net, flow, input, labels, order, optimizer and decoder |
| MS16 | the same four and 223, 194, 169, 147, 111, 97, 84, 74, 56, 49, 42, 37 | the same; no extra parameters, only the 256 map is decoded |

Both systems give the auxiliary heatmaps the same total loss weight. The endpoint is the share of A8 pairs at 2.5 to 4 px
with both centers found at 50 counted FP per frame on test, MS16 minus MS4, over three paired seeds.

The brief is `prompts/Spotiflow_Round_6_Agent_Prompt.md`; settings: `configs/round6.yaml`; code:
`src/bragg_spotiflow/round6/`. Earlier runs are only read; the 3,225 withheld frames stay closed.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round6.sh all --gpu-hours 4
```

The command finishes missing CPU checks on the login node, validates both requests with `sbatch --test-only` and submits
two jobs. Repeating it after a pause or failure runs only what is missing; nothing is requeued automatically.

| Job | Node, limit | Work |
|---|---|---|
| `sfb6-gpu-<token>` | 1 shared A100, 03:34:00 on a fresh budget (about 2.3 h expected) | reuse check of B0 on the GPU, timing, the schedule, all fits, validation, the lock, one test pass per fit |
| `sfb6-cpu` | 64 shared CPU threads, 3 h, after the GPU job succeeds | test labels, scoring, paired family bootstrap, decision, figures, data package, independent recount |

- **Budget.** `--gpu-hours` limits all GPU time of the round, failed and earlier jobs included, and can never exceed 4. The
  record is `<runs>/sf-bragg-round6-budget/`. A job without final accounting keeps its whole request reserved and blocks
  a new one. Do not delete this folder.
- **Baseline.** The Round 5 fits B0 seeds 0 and 1 stand for MS4 only if every reuse check passes on the CPU and on the GPU.
  Otherwise the seed is trained again.
- **Schedule.** The job times both systems and takes the first row that fits with a 20% margin: 3 seeds x 4 epochs, 2 x 4,
  2 x 3, 2 x 2. Results never enter this choice. If no row fits, no fit starts.

```bash
bash slurm/launch_round6.sh status              # units, schedule, GPU balance, verdict; changes nothing
bash slurm/launch_round6.sh prepare             # only the CPU checks, about 8 min on a login node
bash slurm/launch_round6.sh preflight           # forecast; let Slurm validate both requests, submit nothing
bash slurm/launch_round6.sh all --dry-run       # print the two sbatch commands
python -m pytest tests/test_round6_*.py         # CPU, about 6 min
eval "$(python -m bragg_spotiflow.round6 make-smoke)"      # miniature of the whole chain on the CPU, about 20 min
python -m bragg_spotiflow.round6 launch prepare && python -m bragg_spotiflow.round6 run-gpu --device cpu
python -m bragg_spotiflow.round6 run-cpu --workers 3 && python -m bragg_spotiflow.round6 check-smoke
```

| Output | Content |
|---|---|
| `reports/sf-bragg-round6/`, `.zip` | `round6_summary.json` (start here), `FIELDS.csv`, `tables/`, `figures/`, `examples/`, `metadata/`, `SHA256SUMS` |
| `<runs>/sf-bragg-round6/` | checkpoints, candidates, events, bootstrap draws, the lock, logs |

The package holds data and figures; the report is written elsewhere. Results count only if the summary says
`verified: true`.

## Round 7: native simulations at other orientations (`sf-bragg-round7`)

Does the detector find more weak sites if two of the four repeated views of a specimen are replaced by two native
simulations at other orientations, at the same number of updates and the same false-positive cost?

| Fit | One training slot (specimen, depth, angle) shows in four passes | Seeds |
|---|---|---|
| Original | the original view U four times | 0, 1 |
| Mixed | U twice, one stored zone view Z and one stored free view F once each | 0, 1 |

Network, targets, loss, optimizer and decoder are those of MS4 (Round 6), trained from random weights. Both fits of a
seed share the initial weights and the order of the slots. The endpoint is the recall of weak A8 sites at 50 counted FP
per frame, averaged over Z and F, Mixed minus Original, on validation families. A specimen with a distorted source cell
is excluded with all its views. Test, withheld and reserved families stay closed: no file of theirs is opened.

The brief is `prompts/Spotiflow_Round_7_Agent_Prompt.md`; settings: `configs/round7.yaml`; code:
`src/bragg_spotiflow/round7/`. Earlier runs are only read.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round7.sh all --gpu-hours 6
```

The command validates three requests with `sbatch --test-only` and submits them as one chain. Each job starts only if the
one before succeeded. Repeating the command after a pause or failure queues only what is missing; nothing is requeued
automatically.

| Job | Node, limit (expected) | Work |
|---|---|---|
| `sfb7-prep` | 128 shared CPU threads, 1 h (about 10 min) | cohort, exclusions, checks of every stack in use, A8 labels, inputs, calibration, training order, frozen protocol |
| `sfb7-gpu-<token>` | 1 shared A100, 55 min (about 43 min) | timing and forecast, four fits, all candidates on the validation views |
| `sfb7-post` | 128 shared CPU threads, 1 h (about 20 min) | scores, family bootstrap, sealed decision, other views, error analysis, package, independent recount |

- **Budget.** `--gpu-hours` limits all GPU time of the round, failed and earlier jobs included, and can never exceed 6. The
  record is `<runs>/sf-bragg-round7-budget/`. A job without final accounting keeps its whole request reserved and blocks
  a new one. Do not delete this folder.
- **No smaller comparison.** If the four fits and their inference do not fit the balance with a 20% margin, no fit starts;
  the forecast and an exploratory alternative are saved.
- **Conditional checks.** Mixed-wide (all valid views in turn) and Eight-pass (twice the schedule) never run by default.
  `extensions` runs them only if their trigger holds and they fit the rest of the balance, and otherwise says why not.
- **Code changes.** After the first fit a change to preparation, training or inference code needs a new `experiment_id`. A
  change to evaluation or export code only repeats those steps.

```bash
bash slurm/launch_round7.sh status              # finished steps, jobs, GPU balance, decision; changes nothing
bash slurm/launch_round7.sh preflight           # paths, versions, space, cohort size; let Slurm validate, submit nothing
bash slurm/launch_round7.sh all --dry-run       # print the plan and the three sbatch commands
bash slurm/launch_round7.sh extensions          # the conditional schedule checks, after a verified result
bash slurm/launch_round7.sh recount --radius 1.5 --budget 25        # one CPU job: other tolerance or FP budget
python -m pytest tests/test_round7_*.py -m "not slow"               # CPU, about 4 min
OMP_NUM_THREADS=12 python -m pytest tests/test_round7_miniature.py  # the whole chain on a synthetic archive, ~16 min
```

| Output | Content |
|---|---|
| `reports/sf-bragg-round7/`, `.zip` | `summary.md` (start here), `record.md`, `tables/`, `schema.csv`, `figures/`, `examples/`, `metadata/`, `SHA256SUMS` |
| `<runs>/sf-bragg-round7/` | protocol, manifests, calibration, checkpoints, every raw maximum, matches, scores, diagnostics, receipts, logs |

Results count only if `summary.md` begins with `Status: verified`.

## Round B: controlled follow-ups to Round 7 (`sf-bragg-roundb`)

Six stages that each change one thing about the Round 7 reference detector. Which of them run and the number of queries
come from the finished Round 7 (Round A). Data, exclusions, family roles, labels, order of the training frames, optimizer,
matching, budgets and decision rules are those of Round 7.

| Configuration | Reference arm | Outputs |
|---|---|---|
| `configs/roundb_mixed.yaml`, **in use** | Mixed, chosen by the PI on 2026-12-29 for an exploratory round, after the results were known | `<runs>/sf-bragg-roundb-mixed` |
| `configs/roundb.yaml`, default | the arm that Round 7 keeps by its declared rule: Original | `<runs>/sf-bragg-roundb` |

The decision of Round 7 does not change. For another arm than its own, Round B applies the rules of Round 7 again to the
saved tables of that arm, because the losses, and with them the supported stages, belong to an arm. Every mode of the
launcher names the reference in use and the decision of Round 7. The second file holds only what differs from the first.
A changed protocol needs a file of its own with a new `experiment_id`.

| Stage | Arms (seeds 0, 1) | Question | New fits |
|---|---|---|---|
| `ranking` | R1 (each candidate alone), R3 (sparse attention between candidates) | do neighbors help to rank frozen candidates? | small heads on 26 reserved families |
| `refine` | direct offset; stereographic flow with L1, chord or geodesic loss | are the centers of the same pairs closer? | small heads on 26 reserved families |
| `bright` | `targeted`, `shuffled` extra weight on bright errors | fewer bright errors at equal recall? | 4, from pass 2 of the reference |
| `context` | `attention`, `conv`: one extra encoder block at 32 x 32 of equal size | does global context form better candidates? | 4 |
| `set` | D0, D1: ordinary iterative set detector, without and with attention between queries | does communication between movable centers help? | 4 |
| `diffusion` | D2, D3: the same with denoising of centers | does denoising add to D0 and D1? | 4, only after `set` |

The brief is Sections 5 to 9 of `prompts/Spotiflow_Round_7_Agent_Prompt.md`; settings: `configs/roundb.yaml`; code:
`src/bragg_spotiflow/roundb/`. Round 7 files are only read.

```bash
C="--config configs/roundb_mixed.yaml"
bash slurm/launch_roundb.sh status $C                             # changes nothing
bash slurm/launch_roundb.sh preflight --stages context $C         # asks Slurm with --test-only; creates no job
bash slurm/launch_roundb.sh all --stages context $C --dry-run     # plan, forecast and the Slurm commands
bash slurm/launch_roundb.sh all --stages context $C               # runs two jobs: one GPU, one CPU
```

- **No waiting in the batch queue.** The jobs run one after another in the interactive QOS, so the terminal must stay open: start
  the command inside `tmux`. `GPU_QOS=shared CPU_QOS=regular` in front of it submits an unattended chain instead.
- **Before Round 7 is verified** every mode except `status` stops with the missing receipt.
- **A stage that the routes do not support** needs `--approve "<reason of the PI>"`; the text is stored in the plan. This
  always applies to `set` and `diffusion`, because Round 7 cannot support that route by itself. An approval is a
  permission and never replaces evidence: `diffusion` opens only after a verified D1 result that is competitive and leaves
  a coverage or localization problem, and both stay closed if the tables show no missing distinct candidates.
- **Stale results.** Every finished unit depends on the outputs of the units before it, from the fit to the decision. If
  one of them is repeated with another result, everything after it is done again. `status` and `report.md` show a decision
  only while its evaluation is current; otherwise the stage is `pending` or `stale`.
- **One GPU job for all requested stages.** It times every trained stage at full size first and starts no fit if the
  forecast with its 20% margin exceeds the balance. Repeating the command resumes; finished units are never repeated.
- **Budget.** `--gpu-hours` limits the whole round and can never exceed 4. The record is `<runs>/sf-bragg-roundb-budget/`
  for all configurations together, separate from that of Round 7.
- **Convergence angle.** Every detector keeps the angle conditioning (FiLM) of the Round 7 network at both encoder places and
  in the decoder. D0 to D3 take it over from the reference checkpoint and train it further. R1 and R3 rank the candidates
  of the frozen detector with its FiLM and get the angle again, both in the same way, through a learned embedding.
- **What decides.** The first comparison of a stage is the declared one. A stage replaces the reference only if its
  candidate also beats the unchanged reference; `status` and the report state both separately. A weak-site gain with more
  bright errors at 50 false positives per frame is held for review. The common recall targets are those that Round 7 froze
  from its Original fits, for every arm.
- **What the denoising stage can show.** D1 against D0 and D3 against D2 test communication between queries within a design.
  D3 against D1 also changes the starting centers, the training inputs, the time schedule and the boundary rule, so it
  measures all of that together. The method is inspired by DiffuDETR and does not reproduce it.
- **Start of the set detectors.** D0 to D3 of a seed start from the same trained U-Net of the reference detector and
  fine-tune it; all new parts start from random values. Comparisons among D0 to D3 are decided. Those against the
  reference are descriptive, because the set detectors train longer; they carry no recommendation.
- **No lattice in the method.** No model input, target, loss or inference step uses a fitted lattice or an assumed
  symmetry. The lattice feature R2 is refused by the configuration check. A lattice is fitted only after scoring, for the
  diagnostic table `decisions/ranking_lattice.parquet`, which no decision reads.
- **Number of queries.** `set.queries: auto` takes the smallest tabulated number that holds 99% of the accepted and
  unresolved sites with 50 slots to spare, in every view and angle of the training frames. A number overrides it.
- **This checkout must be used.** The job scripts put its `src` first on the Python path.

```bash
python -m pytest tests/test_roundb_*.py            # CPU, about 6 min; 3 min with one process per file
eval "$(python -m bragg_spotiflow.roundb make-smoke <empty folder> --config configs/roundb_mixed.yaml)"  # synthetic
```

Results: `<runs>/<experiment_id>/report.md` and `decisions/<stage>.json`. Beside the decisions the report lists all groups of
sites per view and angle with their numbers, at the threshold of the angle and at the one of the whole view.

## Rotated study: can a DETR replace the Spotiflow heatmap? (`sf-bragg-rotated-r4-seed0`)

Compares five systems on simulated zone (Z) and free (F) views only. Brief: `prompts/Rotated_Bragg_Detector_Study.md`, amended by
`prompts/Rotated_Bragg_Revision_4_Single_Seed.md` (one training seed, longer training). Revisions 2 and 3 (`sf-bragg-rotated-v1`, `-v2`) never
ran. Settings: `configs/rotated.yaml`; code: `src/bragg_spotiflow/rotated/`.

| System | Finds the center with | Final position |
|---|---|---|
| `spotiflow` | the heatmap of Spotiflow | flow |
| `ordinary` | a set of queries on an even grid (DETR) | flow |
| `diffusion` | queries that start at random and are denoised (after DiffuDETR) | flow |
| `advanced` | the same, with a contrastive training task (after DiffuDINO) | flow |
| `fcunet` | the released FCU-Net, not trained here | its own subpixel step |

| Run | What it does | Data | Jobs |
|---|---|---|---|
| `compare` (Run 1) | trains the four systems once (seed 0, five fits), scores all five, freezes everything | 214 training parents, 37 validation families | CPU, GPU, CPU |
| `confirm` (Run 2) | scores the frozen systems once; trains nothing | historical test families, closed until the PI gives the phrase | CPU, GPU, CPU |

```bash
bash slurm/launch_rotated.sh status                   # finished jobs, schedule, GPU balance; changes nothing
bash slurm/launch_rotated.sh compare --preflight      # all checks and Slurm's --test-only; creates no job
bash slurm/launch_rotated.sh compare --dry-run        # the Slurm commands
bash slurm/launch_rotated.sh compare                  # Run 1
bash slurm/launch_rotated.sh confirm --authorize "<confirmation.phrase of configs/rotated.yaml>"      # Run 2
```

- **No waiting in the batch queue.** The jobs run one after another in the interactive QOS, so the terminal must stay open: start
  the command inside `tmux`. One allocation lasts at most four hours there. If the training needs more, the same command
  opens the next GPU session by itself and goes on from the saved state. `GPU_QOS=shared CPU_QOS=regular` in front of the
  command submits an unattended chain with one GPU job instead.
- **One shared start.** All four trained systems share their first passes as a normal Spotiflow. Then the whole state is copied.
  The center detectors lose only the heatmap head; they keep the U-Net, the angle input and the **flow head**.
  All four then train independently on the same frames in the same order.
- **Two positions from one prediction.** `rotated/predict.py` stores every candidate at its raw position `q` and at its
  refined position `rint(q) + offset`. Score, order and the 2 px suppression come from the raw list, so the pair shows what the flow
  does at inference. Decisions use the refined position. If the flow is unusable at a candidate, the raw position stays, with the reason.
- **Common flow loss.** After the copy all four systems weight the flow loss by the target heatmap, `1 + 10·[Y >= 0.01]`. The native
  Spotiflow loss also weights it by the predicted heatmap, which a center detector does not have. The heatmap loss of `spotiflow` is unchanged.
- **Schedule.** The GPU job first times throwaway models on training frames. It then takes the first of 4+20, 4+19, …, 4+4,
  2+4 and 2+3 passes (shared + further) that fits the balance together with the projected Run 2, otherwise the first that completes
  Run 1. If none fits, it stops before any fit (exit 76). A system is never dropped, and the schedule never changes afterwards.
- **One training run per system.** All intervals describe the choice of families for these fitted weights. How much an independent
  training run would vary is unknown, and Run 2 cannot show it, because it scores the same weights. Both reports say so at the top.
- **Learning curves.** The report of Run 1 shows recall on a fixed panel and the train loss after further passes 7 and 8 and the last one, with
  the last two changes. They describe the training. The last scheduled weights are always the ones that count.
- **Budget.** 8 GPU-hours in total on the ledger of Round B, `<runs>/sf-bragg-roundb-budget/`, for both runs and everything charged
  before. 300 s of them are never requested; launcher, job and `budget.py` take the usable credit from the same function
  (`usable_credit` in `rotated/plan.py`). `--gpu-hours` sets a smaller limit. A CPU step gets at most 60 minutes on one node.
- **Resuming.** The same command continues. Finished units are skipped by their receipts; a finished run asks for no GPU time.
  A changed configuration, data file or source is refused once results exist. Nothing of an earlier revision is accepted.
- **Only rotated views.** `rotated/guard.py` opens nothing but listed Z and F stacks of the open roles below the rotated
  archive. A list with one wrong row is refused as a whole. Every access is logged in `accounting/access/`.
- **Main number.** Recall of all A8 sites at 50 counted false positives per frame, within 2 px. Z and F count equally. A useful gain
  needs 2 points, a lower bound above zero and all guardrails. Everything is also matched within 1 and 0.5 px. `dataPots` gives the strength
  of a site, `dataMeas` its brightness and visibility.
- **FCU-Net needs its input checks for a verdict.** The preparation repeats the Round 3 input and port checks on 36
  training frames. If one fails, comparisons with FCU-Net are reported as numbers with the decision `unresolved`; all other
  results stay as they are. `fcunet.probe_angles: [1, 2]` names the angles that decide whether maps profit from the frame's own
  probe. The result at 4 mrad is shown and decides nothing. Every scored frame gets its own probe at every angle.
- **Numerics.** Strict deterministic mode, so a repeated fit gives the same weights on the same GPU type and software. On a
  GPU the query attention runs in bfloat16 and convolutions use TF32, as in all earlier rounds; the rest is in 32 bits.
- **Recount.** A second implementation (`rotated/recount.py`, `recount_tables.py`) matches every list again and rebuilds the
  decisions and the detailed tables: which site each detection found and how far away, gains and losses of the flow, rescued
  sites and close pairs. Integers must be equal, distances and shares within 1e-9, intervals within 1e-8. Nothing is frozen or
  reported if one cell disagrees.
- **Run 2.** The launcher compares every weight, scale, cutoff, setting and each source file behind a number with the manifest
  of Run 1. The manifest also holds the decision: winner, claims, the full and the minimum list of comparisons, controls and
  the use of FCU-Net, all derived again from the effects of Run 1. The launcher locks one of the two lists by cost alone, and
  only then opens the test families. The lock stays when the run is resumed. A changed manifest or permission is refused and
  never replaced.
- **Fixed cutoffs.** Real operating thresholds come from the validation families of Run 1, one per deployed system and view.
  The raw list and all matching radii use the same ones. Run 2 applies them and the FCU-Net recipe of Run 1; it cannot look for others.

Results: `reports/sf-bragg-rotated-r4-seed0/report.md` with `tables/` and `figures/`; Run 2 in
`reports/sf-bragg-rotated-r4-seed0-confirmation/`.
Checks before the launch: `reports/sf-bragg-rotated-preflight.md`.

**Sources of the design.** Implemented are only the features named above; the center detectors predict points and no boxes.

| Part | Source |
|---|---|
| Heatmap, stereographic flow and its loss | [Spotiflow](https://github.com/weigertlab/spotiflow) |
| Denoising of random starts | [DiffuDETR and DiffuDINO](https://mbadran2000.github.io/DiffuDETR/) |
| Contrastive pairs of a near and a far noisy point | [DINO](https://arxiv.org/abs/2203.03605) |
| Prediction of a set with one-to-one matching | [DETR](https://arxiv.org/abs/2005.12872) |
| Attention that samples a few points per feature level | [Deformable DETR](https://arxiv.org/abs/2010.04159) |
| FCU-Net | [Munshi et al.](https://doi.org/10.1038/s41524-022-00939-9), weights of the py4DSTEM release of 2022-04-11 |

```bash
python -m pytest tests/test_rotated_*.py -m "not slow"     # CPU, some minutes; one process per file is faster
python -m pytest tests/test_rotated_study.py               # both runs end to end on synthetic patterns; wants a GPU
```

## HR Small study, 5 epochs per model (`sf-bragg-hr-small-5ep-s0-v1`)

The study of the next section with a longer common training, decided by the PI on 2026-12-31 before any fit existed: 5 epochs for every model, 4 frames at once, one batch job
per model on an 80 GB A100. Data, models, loss, learning-rate rule and decision rules are unchanged. Settings: `configs/hr_small_5_epochs.yaml`; code: `src/bragg_spotiflow/hr_small/epochs.py`.

```bash
python -m bragg_spotiflow.hr_small.epochs prepare        # once: links to the prepared data, locked plan, copy of the sources; no GPU
python -m bragg_spotiflow.hr_small.epochs check          # before submitting: copied sources, input hashes, space and quota; about 1 min
RUN=<runs>/sf-bragg-hr-small-5ep-s0-v1
sbatch -J unet-5ep     -t 04:00:00 $RUN/code/slurm/hr_small_train.sbatch spotiflow
sbatch -J hrformer-5ep -t 26:00:00 $RUN/code/slurm/hr_small_train.sbatch hrformer_s
sbatch -J hrvmamba-5ep -t 31:00:00 $RUN/code/slurm/hr_small_train.sbatch hrvmamba_s        # submit this line twice
python -m bragg_spotiflow.hr_small.epochs table          # the three models at equal epochs, from the saved results
python -m bragg_spotiflow.hr_small.epochs evaluate --workers 64      # after all jobs, from the repository on a CPU node: scores and report
```

- **Epoch.** 10 passes of 1,002 updates: 160,320 frames, of which 160,173 are different. The progress panel is measured after each pass, so ten times per epoch.
- **Saved weights.** `fits/<model>/seed-0/` holds the last state (every 500 updates), the final weights (`pass-50.pt`, with `normalization.pt` for predictions) and in `best/` the three checks with the
  highest share of found sites at 50 false positives per frame. Until a fit has finished, `best/` keeps the weights of every check (at most 2.8 GB per model) and `best.json` lists the best three so far, so
  an interrupted save loses none of them. The comparison uses the final weights only: the best ones were picked on validation frames that it counts as well.
- **Limits and restarts.** Jobs with the same name run one after another, so both HRVMamba jobs need exactly the same name. A job that reaches its limit saves and ends with exit code 75, and the next one
  continues. A killed job repeats at most 550 updates (34 min for HRVMamba). `scancel --name=hrvmamba-5ep` stops a model; without all three models there is no official result.
- **Input arrays.** Every job hashes labels, inputs and planes (48 GB, about 1 min) before its first update, also when it resumes, and again if a file was written since. A difference ends the job with exit
  code 76 and is recorded in `accounting/inputs_changed.json`. No job of the run goes on until someone has restored the inputs, decided about the saved states and removed this file.
- **Final check.** The job that finds the final weights of all three models measures the latency and compares batched with single-frame prediction. A lock lets one job at a time do it. A saved failure closes
  the run (exit 76) and is never repeated or overwritten; a check that was cut off is repeated.
- **GPU time.** Nothing adds up the GPU time of this run: every further submission costs more. The report lists every job with the time that Slurm charged.
- **Frozen sources.** The jobs run from `code/` in the folder of the run, so later changes of the repository do not reach them. The old 7 GPU-hour record of the study does not count these jobs.

## HR Small study: HRFormer-Small and HRVMamba-Small against the U-Net (`sf-bragg-hr-small-s0-v1`)

Asks whether a network that keeps the full 256 x 256 grid throughout finds Bragg centers better than the U-Net of Spotiflow. Brief:
`prompts/Spotiflow_HRFormer_Small_HRVMamba_Small_Agent_Prompt.md`, amended by `prompts/Spotiflow_HR_Small_Revision_2.md` (warm-up, new batch statistics, stricter
decision, 7 GPU-hours) and `prompts/Spotiflow_HR_Small_Revision_3.md` (binding batch check of the final models, joint local control, update of the BF16 comparison). Settings: `configs/hr_small.yaml`; code: `src/bragg_spotiflow/hr_small/`.

| System | Backbone | Everything else |
|---|---|---|
| `spotiflow` | the U-Net, trained anew | four heatmap heads, flow head, angle input at three places, labels, loss, optimizer, frame order: the same |
| `hrformer_s` | HRFormer-Small: four parallel resolutions, attention in 7 x 7 windows | |
| `hrvmamba_s` | HRVMamba-Small: four parallel resolutions, deformable convolutions and selective scans | |

```bash
bash slurm/launch_hr_small.sh status                   # finished steps, schedule, GPU balance; changes nothing
bash slurm/launch_hr_small.sh compare --preflight      # all checks and Slurm's --test-only; creates no job
bash slurm/launch_hr_small.sh compare --dry-run        # the Slurm commands
bash slurm/launch_hr_small.sh compare                  # the study: CPU, GPU, CPU; the same command resumes
```

- **Inside `tmux`.** The jobs run one after another in the interactive QOS, so the terminal must stay open. If the GPU work needs more than four hours, the
  command opens the next session by itself. `GPU_QOS=shared CPU_QOS=regular` in front of it submits an unattended chain instead.
- **Measure first, then train.** No update time of the two new networks is known. The GPU job first tests the compiled kernels, finds the largest batch that
  fits all three networks and times complete updates. It then takes the largest of 22, 21, …, 10 passes that all three can afford. If a check fails or 10 passes
  do not fit, it ends before the first fit (exit 76), stores the reason, and does not measure again until code or settings change.
- **Budget.** At most 7 GPU-hours (25,200 s) for everything together, failed and repeated sessions included, on a ledger of its own,
  `<runs>/sf-bragg-hr-small-budget/`. The ledger of Round B is only read. `--gpu-hours` sets a smaller limit, never a larger one.
  If the project has less left, its balance is the limit, also for the choice of the passes. The study then continues with the same command once the project has more.
- **Costs are visible.** `status` shows for each network the seconds per update, batch, memory and precision and the hours of the whole study for 10, 18 and 22
  passes, and how many hours are missing if 10 passes do not fit.
- **Learning rate.** Linear from 1e-5 to 1e-4 over the first 500 updates, then a cosine to 1e-6 at the last one. A flat end of a learning curve is what this schedule
  produces and does not show convergence.
- **A value that is not finite** in a loss or gradient stops the fit before the optimizer step. `nonfinite.json` beside the fit names it, and the study stays closed
  until someone decides.
- **BF16 needs evidence.** It is used only if FP32 does not reach 18 passes and a saved comparison with FP32 passes for all three networks. That comparison must come from
  the last update of the warm-up, index 499 at a learning rate of 1e-4. Both are derived from the frozen schedule and checked again on resuming.
- **The schedule is locked.** Once it is chosen, its record must agree with `schedule_choice.json` and `timing.json`. If a file is damaged or lost after a fit has begun, the study stops until it is restored.
- **Resuming a fit.** `resume.json` names the valid state `resume-<hash>.pt`. A save that was cut off leaves the last state valid. A damaged state is refused.
- **Physical batch.** Gradients of 16 frames make one update, but batch normalization sees only the frames that pass the network together. This number is the same
  for all three and stands in the report, with a warning if it is 1 or 2.
- **Final statistics.** After a fit, the running statistics of batch normalization are estimated again on 480 fixed training frames, on a copy of the final model.
  All final results use them. The checkpoint does not change, and nothing replaces damaged statistics silently. The report compares both versions on a small panel.
- **The final models must not depend on the batch.** After the fits, each final model predicts the same frames in batches and one by one. The root mean square
  difference of logits and of flow must be at most 0.005 for all three. Otherwise nothing is selected, frozen or reported. Fits and predictions stay,
  `accounting/batch_agreement.json` and `status` name the network, value and limit, and the unchanged command starts no further job.
- **Compiled operators.** DCNv4 and the selective scan are built from `hr_small/csrc/` into `operators.cache`, outside the environment. The preparation
  builds them if sources, compiler or PyTorch changed. On a GPU a missing kernel is an error; nothing falls back to a slow version. Unlike in the reference, a block of the
  DCNv4 kernel never runs across two images; the kernel would read the wrong image there.
- **Six lists from three predictions.** Every candidate is stored at its raw and at its refined position, as in the rotated study. Decisions use the refined one.
- **Main number.** Recall of all A8 sites at 50 counted false positives per frame, within 2 px, Z and F equal. A challenger replaces the U-Net only with at least
  2 points, a lower bound above zero and all four guards: visible, bright true-site and weak-site recall (lower bounds of at least −1 point) and bright false
  positives (upper bound of the change of at most 0). If only the bright false positives are uncertain, the gain is called promising but inconclusive. Otherwise the U-Net stays.
- **Where a gain comes from.** The report splits recall by disk contrast, adds up what each group contributes, repeats the comparison within 1 and 0.5 px and with
  ignored detections charged as errors, and shows every view and angle at the common cutoff.
- **Bright false positives.** After the decision, `unmatched.py` looks up what the A8 table holds there and whether other networks and angles see the same. Each
  agreement stands beside a *local control*: the same question at eight positions 6 px away, for several partners always at the same positions. This changes no label, score or
  decision, and it cannot establish the physical origin of a detection.
- **Only open data.** The readers of the rotated study admit rotated Z and F views of training and validation families. No command opens test families.
- **Recount.** `hr_small/recount.py` counts everything again from the saved candidates. One differing cell stops the run before anything is frozen or reported.

Results: `reports/sf-bragg-hr-small-s0-v1/report.md` with `tables/` and `figures/`. Checks before the launch, adaptations of the published networks and what is still
untested: `reports/sf-bragg-hr-small-preflight.md`.

```bash
python -m pytest tests/test_hr_small_*.py --ignore tests/test_hr_small_study.py      # CPU, some minutes; one process per file is faster
OMP_NUM_THREADS=10 python -m pytest tests/test_hr_small_study.py                     # the whole study on synthetic patterns, CPU, about 45 min
```

## Tests

```bash
python -m pytest -m "not slow and not gpu"        # v2, Round 2 and A8, ~4–5 min on CPU
python -m pytest tests/test_a8_*.py               # A8 with its end-to-end run on six specimens, ~3 min
bash slurm/launch_round3.sh check                 # environment and the Round 3 tests, ~4 min
python -m pytest -m gpu                           # Round 2 calibration, training, resume on synthetic frames
python -m pytest -m slow                          # interruption equivalence on real frames (needs the smoke root)
```

The tests cover target parity with upstream `SpotsDataset`, row/column conventions, mask downsampling with centers
kept, oracle decoding, tie and plateau rules, NMS strictness and geometry blocking, and decode parity with the
earlier project. They check the matcher and IR-AP/AP (point and bootstrap) against the earlier project's scorer.
They check S on known cases (0.8 and 0.5) and a case where greedy assignment is suboptimal. They check loss parity
with the upstream trainer, that Dice = 0 leaves the base gradients unchanged, that invalid outputs get zero
gradient, and that gradient accumulation matches a full batch. They also cover trainable layers, paired
initializations and order, the schedule, a tiny overfit, A7 fixture parity, and the guards that keep test and
withheld frames closed.
