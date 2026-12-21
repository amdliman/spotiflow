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
  train.py     one fit (paired order, cosine AdamW, validation every 5 epochs, resume)
  evaluate.py  lock, test prediction, scoring, paired effects
  report.py    REPORT.md + figures from saved outputs
  prepare.py   environment report, audit, A7 fixture parity, caches
  benchmark.py training-only benchmark, smoke runs, budget freeze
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

Copy `slurm/site.env.example` to `slurm/site.env` and set the account, prefix and runs root. Then, in order (the
PI launches every compute step):

```bash
slurm/launch.sh check                 # env report + CPU tests (login node, ~1 min)
slurm/launch.sh audit                 # CPU job: full audit, split, A7 parity, train/validation caches
slurm/launch.sh benchmark             # GPU job: training-only benchmark + GPU smoke (no fit written)
# review <runs>/<id>/benchmark/benchmark_cuda.json, then:
slurm/launch.sh freeze                # records the frozen budget/signature; training refuses without it
slurm/launch.sh train                 # 12-task GPU array + dependent aggregation (lock, test, scoring, report)
slurm/launch.sh status                # progress
slurm/launch.sh resume                # after a failure: resubmits only incomplete fits, then aggregation
slurm/launch.sh report                # regenerate REPORT.md and figures from saved outputs
```

Add `--dry-run` to print the `sbatch` commands without submitting. `audit --here` runs the audit in the current
allocation, e.g. after `salloc -C cpu -q interactive -N 1 -t 3:00:00`. Fit jobs receive USR1 ten minutes before
their time limit. They then save `resume.pt`, exit with code 75 and requeue themselves. A resumed fit is
bit-identical to an uninterrupted one (tested).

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
- **Training.** AdamW (lr 1e-4, wd 0.01), effective batch 16, 50 epochs, cosine decay to 1e-6. Validation every 5
  epochs and at the end, with no early stopping. The checkpoint with the highest validation IR-AP is kept (ties go
  to the earlier epoch).
- **Decode and score.** Local maxima, 3 px NMS, flow refinement; all candidates are kept. Matching is ranked greedy
  at 2 px (1 and 4 px as sensitivity). Primary metric: frame-balanced linear IR-AP; AP is reported separately.
  Thresholds per fit come from validation: maximum F1, and maximum strength recall at ≤ 50 FP/frame. Also
  reported: the set agreement S, weak-miss reasons, anchor versus refined localization, and an overlap proxy.
  Intervals use 2,000 paired whole-family bootstrap draws.

## Tests

```bash
python -m pytest -m "not slow and not gpu"        # 41 tests, ~1 min on CPU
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
