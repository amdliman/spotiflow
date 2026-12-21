# Project record — Spotiflow Bragg detection (`sf-bragg-v1`)

Stage: **implementation and bounded checks complete; no production compute run.** No scientific result exists yet.

## Stage definition

- **Hypotheses (untested).** H1: at an equal budget, fine-tuning from `general` or `synth_complex` weights gives
  higher test IR-AP than random initialization. H2: adding 0.5 Soft Dice changes ranked detection (IR-AP/AP), as
  opposed to only moving the operating point. H3: one configuration recovers weak / overlapping 4 mrad reflections
  best without more FP/frame or worse MAE.
- **Physical assumptions and units.** 300 kV (λ = 0.019687 Å); detector 256 × 256 px at 0.02 Å⁻¹/px with the zero
  at pixel 128; disk radius α/(λ dq) = 2.54 / 5.08 / 10.16 px for 1 / 2 / 4 mrad; thickness 20–500 Å in 20 Å
  steps; coordinates are (row, col) detector pixels.
- **Baseline.** Random initialization (C1/C2) with the same loss, data order and budget.
- **Primary endpoint and acceptance.** Frame-balanced linear IR-AP at 2 px on test families. An effect counts as
  resolved when its 95 % whole-family bootstrap interval (2,000 draws, seed-mean paired difference) excludes 0. All
  test results are exploratory because the test families were evaluated in an earlier project.

## Handoff fields

**Implementation**
- Revision: uncommitted working tree on `fb61c26` (see *Source digest* below); nothing has been committed or pushed.
- Scope: `src/bragg_spotiflow/` (15 modules), `configs/experiment.yaml`, `tests/` (42 tests), `slurm/`
  (launcher + 2 job scripts + site template), `scripts/setup_env.sh`, `notebooks/Spotiflow_Bragg_Detection.ipynb`,
  `README.md`, `pyproject.toml` + `uv.lock`.
- Environment: `/pscratch/sd/i/iman/0_conda/spotiflow` (uv, Python 3.12.12, spotiflow 0.6.5,
  torch 2.14.1+cu130, CUDA 13.0); Jupyter kernel `spotiflow` registered in `~/.local/share/jupyter/kernels/`;
  local `.vscode/settings.json` (git-ignored) points VS Code at the same interpreter.
- Outcome: complete for this stage.

**Static validation**
- `ruff check src tests` (pinned rule set E, F, W, B, I, RUF, ISC; line length 120): all checks passed.
- `bash -n` on `slurm/launch.sh`, `fit.sbatch`, `job.sbatch`: passed. Launcher `--dry-run` for audit, benchmark
  and aggregate printed the expected `sbatch` lines. `train` correctly refused to submit without a frozen budget
  record.

**Runtime testing** (login node, CPU only, dev roots `…/20_spotiflow_runs/_dev*`; numbers are not evidence)
- `pytest -m "not slow and not gpu"`: 41 passed (48 s). This includes scorer, matcher and decode parity with the
  earlier project's modules, target parity with upstream `SpotsDataset`, loss parity with the upstream trainer
  (relative difference 0), S = 0.8 / 0.5 / greedy-suboptimal cases, and the access guards.
- `pytest -m slow` (interruption): passed. A fit paused at update 3 and resumed has the same final and best state
  SHA-256 and the same history as the uninterrupted fit.
- A7 on the original files (bounded 6-stack audit): P46204 → 278 and P37236 → 579 accepted peaks, 0 ULP against
  the legacy export, bitwise identical to the source module. Thicknesses 100 Å and 240 Å match.
- Families and split (whole catalog, metadata only): 950 families, 1:1 with the earlier family registries; train
  665 families / 52,350 frames, validation 82 / 6,525, test 161 / 12,900, withheld 42 / 3,225. Disjointness
  checks passed.
- CPU smoke: 2 fits × 20 updates on real frames: train → resume → validate → select → done.
- CPU chain smoke: 12 tiny fits → lock → test prediction → scoring → 50-draw bootstrap → report → notebook. It
  was rerun in a fresh root (`_dev2`) with the final code: 9 min 23 s, exit 0. The results notebook ran on the
  `spotiflow` kernel from saved outputs only. After the label-table refactor, the new tables were identical to the
  old ones on 8 split/table comparisons, with 3–18× less memory.
- Not run: full audit of all 3,000 stacks (plane digests, cross-split duplicate check over all frames, train-max
  window check); full label/input caches; GPU benchmark; any production fit; aggregation at full scale. No GPU
  tests exist.

**Scientific validation**
- Unrun. No production fit exists, so H1–H3 are untested. Smoke metrics come from 20 or fewer updates on a few
  frames and must not be read as results.
- Known interpretation constraint, recorded before any result: with σ = 1 Gaussian targets, Soft Dice has a
  positive floor even at p = y (≈ 0.38 measured on a synthetic frame). Dice therefore pushes probabilities toward
  1 inside target support, and H2 effects mix detection with calibration.

**PI approval**
- Pending. Decisions requested:
  1. Split policy: reuse the 17_DINOexplora family split, withhold the 42 DINO V2 reserved holdout families
     (fresh_test 28, fresh_validation 14), and label all test results exploratory (prior inspection).
  2. Authorization to submit the CPU audit/caches job, then the GPU benchmark + GPU smoke job.
  3. After reviewing the benchmark: accept the budget (50 epochs, effective batch 16, microbatch 16 or 8) and run
     `slurm/launch.sh freeze`. Then authorize the 12-fit array with dependent aggregation.
  4. QOS and account (`shared` by default; `holiday` at 0.5× is available until 2027-01-04).
- No approval has been given in this session. No Slurm job has been submitted.

## Resource estimates (preliminary; the GPU benchmark replaces them)

| step | resources | estimate |
|---|---|---|
| audit + caches | 1 CPU job, shared QOS, 128 hw threads | 1–2 h; reads ~60 GB; writes ~19 GB inputs + ~3 GB labels |
| benchmark + GPU smoke | 1 GPU, shared | < 1 h |
| one fit | 1 GPU, 32 hw threads, 64 GB | 163,550 updates + 10 validations ≈ 5–15 h (0.1–0.3 s/update assumed) |
| 12 fits | 12 GPUs concurrently (array) | 60–175 GPU-hours (≈ 15–44 GPU node-hours) |
| aggregation | 1 GPU, shared | 2–6 h (prediction on 19,425 frames × 12 fits, scoring, bootstrap on GPU) |
| disk | `$SCRATCH` runs root | ≈ 45–50 GB in total |

## Artifact locations

- Runs root: `$BRAGG_SPOTIFLOW_RUNS/sf-bragg-v1/` (default `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs`):
  `audit/`, `manifest/{frames.parquet,split.json}`, `labels/`, `inputs/`, `benchmark/`, `frozen.json`,
  `fits/<config>-s<seed>/{fit.json,starts.jsonl,history.csv,resume.pt,best.pt,last.pt,done.json}`,
  `lock/lock.json`, `evaluation/`, `report/REPORT.md`, `logs/`.
- Compact report copy: `reports/sf-bragg-v1/` (written by `report`).
- Checkpoint cache: `…/20_spotiflow_runs/cache/spotiflow/models/{general,synth_complex}` (spotiflow-models 0.6.0).
- Dev roots from this session (safe to delete at the PI's discretion): `…/20_spotiflow_runs/_dev`, `…/_dev2`.

## Source digest

- Working tree: SHA-256 over `sha256sum` of the 39 tracked-candidate files (configs, src, tests, slurm, scripts,
  notebooks, pyproject, uv.lock, README, .gitignore): `79a4f08468ab0ee03d291b330d297020e4c58fa53417d24ca33800bcedeb3ceb`.
- Training path (`bragg_spotiflow.train.source_digest`, part of every fit signature):
  `0237b996b71471f3bf8ad94c9c01ef34f138c49fc3b32ea99ad5970e94b220e5`.

## Next authorized action

None. The PI reviews this record and the split policy. If approved, the PI runs `slurm/launch.sh check` and then
`slurm/launch.sh audit`.
