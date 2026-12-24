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

Reading the labels for training (no training code uses them yet):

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

## Tests

```bash
python -m pytest -m "not slow and not gpu"        # v2, Round 2 and A8, ~4–5 min on CPU
python -m pytest tests/test_a8_*.py               # A8 with its end-to-end run on six specimens, ~3 min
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
