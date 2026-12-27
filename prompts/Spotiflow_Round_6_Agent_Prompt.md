# Spotiflow Round 6 | Can 16 heatmap resolutions recover more neighboring Bragg spots?

**Implementation brief for the VS Code agent on NERSC Perlmutter**  
Repository `amdliman/spotiflow` · Reference implementation `2791e4de12e46eabcf1931aa45918957047992ae` · Run `sf-bragg-round6`

**Aim for 3 GPU-hours or less. The cumulative maximum for this entire round is 4 GPU-hours (14,400 GPU-seconds), including calibration, evaluation, idle allocation time, failed attempts and resumes. Use one shared A100.** No extra GPU allocation for diagnostics, benchmarking or recovery.

## 1. Assignment and scope

Implement and test a reproducible comparison of two detectors in the existing checkout. The hypothesis is that teaching the network to locate centers on intermediate grids helps it form separate peaks for nearby reflections. Decide whether that happens at a fixed false-positive cost. Also measure weak-reflection recall, bright false positives, localization and runtime. A negative or inconclusive result is useful.

| System | Training | Inference |
|---|---|---|
| **MS4** | Reproduce Round 5 B0 with its four supervised heatmaps | 256 × 256 heatmap and original flow |
| **MS16** | Same detector, adding twelve intermediate heatmap losses and redistributing the auxiliary weights | Identical to MS4 |

Use these names throughout. Round 5 A2 was a different experiment with adaptive Gaussian widths. Keep the Gaussian width fixed here. Only the two systems above receive training. No other ablations, learned widths, new encoders, candidate heads, hard-negative penalties, multi-scale fusion, test-time augmentation, extra intensity or z weighting, Dice, or adapted Munshi score. Use the comparison of feature and logit resizing below as a small diagnostic on identical weights.

**Iman will start production.** Implement the entire workflow now. Run lightweight CPU checks, the miniature pipeline and non-submitting Slurm validation where available. Do not request an allocation, submit jobs, run CUDA tests or production fits, or stage, commit or push changes. At handoff give Iman exactly one verified command to start the full workflow. Implement resume through that same command. ChatGPT will prepare the final HTML report separately. Produce the data, plots and aligned image assets in §8. Skip HTML, PDF, notebook and viewer development.

## 2. Start from the executed experiment

Read local instructions and inspect the checked-out code, the installed Spotiflow package, `README.md`, `configs/{experiment,a8,round3,round4,round5}.yaml` and the verified Round 5 metadata. Resolve discrepancies against the actual B0 run. Some old comments mention eight epochs and an earlier decoder used 3 px. B0 ran **four epochs with 2 px suppression**. Preserve unrelated changes and previous results. Never switch or reset the user's branch to the reference revision.

| Expected location | Purpose |
|---|---|
| `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow` | Existing checkout |
| `/pscratch/sd/i/iman/0_conda/spotiflow` | Existing environment, verify pinned Spotiflow 0.6.5 and package resolution |
| `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/unrotated_data/ml-ai-4dstem-main-unrotated` | Read-only simulated CBED data |
| `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_runs` | Read prior runs here. Put new scratch artifacts under `sf-bragg-round6` |

Honor existing site and path overrides. Add `configs/round6.yaml`, `src/bragg_spotiflow/round6/`, focused tests, `slurm/launch_round6.sh`, the necessary job scripts and a short README section. Keep previous rounds runnable. Prefer small adapters to copying the entire Round 5 pipeline. Check these paths in particular.

- `targets.py`, `loss.py`, `a8/{rule,training_cache,scoring}.py`, `round3/{frames,maxima}.py` and `round4/{models,froc}.py`
- `round5/{data,training,loss,predict,measure,scoring,evaluate,audit,lock,recount}.py`
- `round5/{accounting,gpu,settings}.py`, `round2/ledger.py`, `slurm/launch_round5.sh` and the Round 5 job scripts

### Data, labels and model

- Retain the exact family split, angle triplets, order and input caches. Expect 598 detector-training families (47,175 frames) from the 665 training families. Leave the other 67 reserved. Retain the complete 6,525 validation and 12,900 test frames, subject to manifest verification. Keep the separate 3,225 withheld frames closed throughout. Verify IDs, split disjointness, mean-map grouping, orientation, digests and row order. Resolve any mismatch before fitting.
- **Reuse the frozen A8 references.** Labels come solely from the mean of the three `dataPots` planes at the same specimen, orientation and thickness. Preserve subpixel coordinates, strengths, z scores, eligibility, unresolved regions, beam and border masks, and accepted anchors. The implemented A8 rule accepts z ≥ 5 subject to its prominence check against a brighter qualifying neighbor within 5 px. A failed shoulder and 3 ≤ z < 5 are unresolved. z < 3 is background. Reuse the code and recorded cache hashes, including the dip criterion. Never regenerate labels from `dataMeas`, apparent visibility, lattice symmetry or recalculated structure factors.
- Input is one native 256 × 256 `dataMeas` frame using B0's fixed log window and its own convergence semiangle (1, 2 or 4 mrad). Preserve angle-only FiLM, the existing feature modulation by convergence angle. Exclude thickness, probe, disk radius, beam distance, identity, other images and all label-derived inputs from the model. Geometry exclusions remain in decoding. Measured brightness and visibility are offline diagnostics only.
- Use B0's randomly initialized U-Net, heatmap heads, normalized stereographic flow, training order, augmentation policy and numerical conventions. Match initialization hashes, batch order and update sequence within each seed. Use AdamW with the executed settings, learning rate 1e−4 cosine to 1e−6 over the full selected horizon, effective batch 16, drop-last, FP32 and the same TF32 and determinism settings. Derive the actual steps from the loader (expected 2,948 per epoch). Prefer microbatch 16. If memory requires a smaller microbatch, change it for both arms before freezing the plan and preserve the effective-batch reductions. Do not mix incompatible normalization behavior across arms.

## 3. Implement the sixteen grids

Keep the four native prediction paths intact. Each row gives the spatial side in pixels. Read the sizes, routing and coefficients from a single validated configuration. The source of a prediction and its loss weight are separate mappings.

| Native U-Net feature grid | Native output | Additional MS16 outputs sourced here |
|---|---|---|
| 256 | 256 | 223, 194, 169, 147 |
| 128 | 128 | 111, 97, 84, 74 |
| 64 | 64 | 56, 49, 42, 37 |
| 32 | 32 | None |

### Predictions

1. Inspect `round4/models.py` and the installed `_post` modules. The current detector applies `heads.heads[i]` and `heads.last_convs[i]` to `pyramid[i]`. Examine the entire chain. Record kernel sizes, nonlinearities, normalization and mutable buffers. Keep the native forward computation. Do not call `supervised=16` on a four-head model.
2. For each extra output resize its specified source features to the requested size, then apply the corresponding shared prediction head. Use bilinear resampling with pixel-center registration (`align_corners=False`) and an explicit output size. Verify deterministic backward behavior on the pinned stack. Supply an equivalent deterministic implementation if required. Reuse weights and avoid additional trainable layers. Prevent extra calls from updating shared running statistics repeatedly, changing native outputs or consuming unrelated randomness. Document the implementation and test its effects.
3. Compare this path with resizing the source **raw logits** on identical inputs and model states. For a pointwise affine head and constant-preserving linear resize the two can coincide. Check logits, loss and gradients with respect to features and head parameters, including borders and odd sizes. Use cloned states and controlled random streams. If structurally and numerically equivalent, use the cheaper logit path and document the proof and tolerances. If different, retain feature-first MS16. Do not quietly substitute the cheaper path. Report what is actually shared. Equivalent predictions need not give identical gradients to training on only four targets.
4. Keep the original single-output inference call (`supervised=1`), including the same flow and peak extraction. Test that identical weights give identical inference between wrappers. For figures, obtain auxiliary outputs separately in evaluation mode on a small panel outside latency measurements.

### Targets and masks

- Build the four original heatmaps, masks and flow with the original `build_targets(..., levels=4, sigma=1.0)` and B0 inputs. Preserve maximum-combined Gaussians, native `multiscale_decimate` smoothing/clipping and the flow scale. Verify all four against the original tensors. Never ask the power-of-two target builder for 16 levels.
- Generate only the 12 extra targets directly from the full-resolution reference, without chaining resizes. Start with adaptive max pooling to each exact output size. Inspect the pinned native smoothing operation, specify how it extends to fractional scale factors and freeze that rule before training. Preserve the [0, 1] range. State any difference in smoothing between native and extra grids.
- For an extra grid of side R, map a full-resolution center coordinate x to `(x + 0.5) × R / 256 − 0.5` on each axis. Test offsets, phase, plateau formation and inverse alignment. Use the actual pooling footprints for validity. In one dimension bin j spans `[floor(j × 256/R), ceil((j+1) × 256/R))`. Require all contributing fine pixels valid or an eligible accepted anchor in the footprint, as in the native logic. Construct the anchor bitmap from eligible A8 coordinates with the original rounding. Do not infer anchors from heatmap intensity. Account for overlapping bins and guard against counting one site twice.
- Build extra targets and masks in bounded batches without gradients. Avoid a 16-map cache per frame for the full dataset. Keep denominator reductions on device where practical.

## 4. Loss and checks before training

Preserve the E4 objective. For each grid use the sum of masked binary cross-entropy with logits divided by the number of valid pixels over the **whole effective batch** at that grid. Use the existing fine-pixel weight `1 + 10 × I[y256 ≥ 0.01 OR detached_raw_logit256 ≥ 0.01]` on the 256 BCE and the masked flow L1. Preserve the flow denominator of three times the number of valid fine pixels. All other grids have unit pixel weights. An empty valid set contributes differentiable zero.

| Output side R | MS4 coefficient per output | MS16 coefficient per output | MS16 group sum |
|---|---:|---:|---:|
| 256 | 1 | 1 | 1 |
| 223, 194, 169, 147, 128 | 0.25 on 128 only | 0.05 | 0.25 |
| 111, 97, 84, 74, 64 | 0.0625 on 64 only | 0.0125 | 0.0625 |
| 56, 49, 42, 37, 32 | 0.015625 on 32 only | 0.003125 | 0.015625 |

Add the weighted heatmap terms and the unchanged flow term. Apply each coefficient once. The old loss divides by `4**lv` internally. Avoid double weighting and avoid using a sequential 16-level index in that formula. The auxiliary coefficients must sum to **0.328125** for each arm. Test that explicitly.

This preserves total nominal weight while moving supervision toward finer feature sources. The MS16 totals by **source** (256, 128, 64, 32) are 1.20, 0.10, 0.025, 0.003125. Measure actual loss contributions and gradient sizes. Attribute results to this complete supervision scheme. This comparison alone cannot separate the number of grids from the change in feature-level weighting.

### Diagnostics before fitting

1. Run a small deterministic target study on detector-training data covering all three angles, low and high density and the three Round 5 thickness bands. Reuse the Round 5 ideal-target audit panel where possible. Include synthetic isolated, subpixel, border, crowded and equal-height pairs at varying orientations, phases and spacings. Include the example of centers 3 px apart, whose projected separation at side R is `3R/256`.
2. Per grid save valid area, mean target, fractions ≥0.5 and ≥0.99, plateau counts and sizes, distinct maxima, retained single sites, retained pairs and valley depths. Freeze the peak and association definitions. For example use one representative per 8-connected plateau, positive maxima ≥0.5, and one-to-one matching to projected references within 1 grid pixel. Report counts, denominators and ambiguity. Label this a grid diagnostic. Separately decode the ideal native map and flow with production settings. A pooled maximum spanning several cells does not create multiple physical sites.
3. Use the same fixed training batches and identical initial weights for MS4 and MS16. Compare per-group gradient norms and cosine similarities on shared decoder parameters against the fine loss and native auxiliary losses. Include the change in the total gradient and handle zero norms. Repeat on a small fixed development sample at the final checkpoint if feasible, using CPU after training. No additional fits.
4. Write a compact diagnostic table and preview before the first full fit. Automate the review of correctness. Stop for invalid alignment, broken native parity, nonfinite values, missing gradient paths or forbidden test access. Record valid saturation or redundancy as scientific findings and continue the planned comparison. No manual pause on an allocated GPU.

## 5. Budget and execution

### One ceiling for the entire experiment

- Use **one GPU on one shared Perlmutter node**. Plan one resumable GPU job followed by one `afterok` CPU-only job for scoring, bootstraps, plots, packaging and verification. Reuse the existing site settings. Run small CPU checks before submitting. Overlap bounded input preparation, decoding and output writes with useful GPU work. Release the GPU promptly after final inference. No GPU for queue management, CPU-only scoring or report production. Avoid a separate job per arm, seed or diagnostic.
- The default and immutable upper bound is **4.0 GPU-hours**. The suggested `--gpu-hours 4` is a ceiling, never an instruction to consume the time. Reject any value above 4, nonfinite, zero or negative, including configuration and direct runner overrides. A smaller requested limit must be enforced. Old Round 5 authorization records cannot define this round's budget.
- Count elapsed **allocated** GPU time for every Round 6 attempt. Include loading, setup, calibration, validation, test passes, failures, interruptions and cleanup. Exclude queue wait and CPU-only allocations. Use one persistent Round 6 job record across restarts, code changes and run directories. Under an exclusive launch lock reconcile the job IDs, reservations, scheduler records and local ledger before calculating remaining time. Count each allocation once. Use Slurm top-level elapsed seconds × allocated GPUs and conservatively account for any longer observed usage. A last heartbeat alone can undercount an OOM kill. Reserve the full requested time for pending, active or unreconciled attempts until final accounting is available. Block duplicate submissions or uncertain balances. No reset by rerunning the launcher.
- For each request deduct charged time and outstanding reservations from the cap. Leave 300 s unrequested for safety and **round down** to whole Slurm minutes. With a fresh 4-hour budget the absolute maximum walltime is **03:55:00**. Request less when a conservative forecast permits. Use `--no-requeue`, a pre-timeout signal, a walltime bound and an independent runtime deadline from the earliest of the scheduler end, authorized duration from allocation start and cumulative balance. Reserve another 180 s inside that window for checkpointing and exit. Reject a production GPU runner with no valid allocation or budget record. Never extend the time or automatically retry. If the scheduler rejects the request, report why without increasing the budget.
- Track GPU peak allocated/reserved memory and host memory including workers. Round 5 job `63991858` ended out of memory after about 51 minutes. The shared job had about 56 GiB of host memory and the sampled GPU memory peak was much lower. Check the actual cgroup limits and leave room for worker processes and file caches. Stream outputs, cap workers, queued batches and pinned buffers, and avoid cloning complete caches per worker. Move heavy analyses to the CPU job. Preflight disk space and use bounded shards.

### Fit as many fully matched seeds as the measured budget allows

Target three paired seeds (0, 1, 2) at four epochs. Prefer two complete four-epoch pairs to three shortened pairs. The plan is decided on cost and compatibility alone, before evaluating model performance.

**Save computation by checking B0 first.** Round 5 already trained B0 seeds 0 and 1. Reuse an archived four-epoch fit as MS4 only after verifying the checkpoint and sidecar hashes, training code and configuration equivalence, A8 and split digests, training rows, seed, initialization, epoch orders, optimizer, horizon, numerical settings and final update. Compare the original B0 and MS4 implementations on identical development tensors for forward outputs, loss, gradients and an optimizer step. Check the loaded model against recorded validation predictions on a fixed subset with documented tolerances. Record reuse per seed and re-evaluate all arms under the Round 6 protocol. Never copy old test scores into the comparison or initialize MS16 from a trained B0. If evidence is missing or parity fails, forecast a fresh MS4 fit for that seed. A shorter schedule requires fresh matched training for both arms.

1. Give a prelaunch estimate using Round 5 measurements as a starting point. Its accounting code uses about 0.113 s per baseline update. At 2,948 updates per epoch this implies roughly 22 minutes of update time for one four-epoch MS4 fit. MS16 cost is unknown. Show a conservative range, fit counts and overhead. Include all live work and distinguish archived computation.
2. Inside the single GPU job, warm up and time both systems on disposable identical training batches (e.g. 40 complete timed optimizer updates each), measure inference, data movement, decoder throughput and peak memory. Synchronize timers and restore deterministic streams. Price each system separately. Include panel checks, I/O, validation, lock, test forward passes, expected CPU waits and shutdown. Use a conservative margin of at least 20% on estimated remaining work plus the exit reserve. Record measured and projected seconds per component.
3. Choose the first safe row below that fits the remaining requested walltime and cumulative budget. Aim to finish within three hours when feasible. Freeze the plan and its justification in machine-readable form before fitting. Use the final checkpoint, regardless of validation performance.

| Priority | Paired seeds | Full cosine schedule per arm | Interpretation |
|---|---|---|---|
| 1 | 0, 1, 2 | 4 epochs | Preferred comparison |
| 2 | 0, 1 | 4 epochs | Main fallback |
| 3 | 0, 1 | 3 epochs | Shorter exploratory comparison |
| 4 | 0, 1 | 2 epochs | Minimum exploratory comparison |

4. If no row is safe, finish the diagnostics, save the forecast and exit without starting fits. During execution check actual pace, balance and remaining inference reserve before each unit and periodically within fits. If a frozen plan no longer fits, save a resumable state and report incomplete work. Never shorten one arm, discard a slow seed, substitute a different schedule, reduce the evaluation population, use the test set early, or silently raise the cap. A completed diagnostic alone is not a completed comparison.
5. Keep atomic checkpoints every 500 updates and at epoch boundaries. Save model, optimizer, scheduler position, RNG states, batch order and cursor, partial metrics and fingerprints. Use per-unit receipts and checksums, guard against stale files and duplicate launchers, and allow safe continuation after partial job submission. A CPU-only retry must request zero GPUs. Make `status`, `preflight` and `--dry-run` non-submitting. Validate both requests with `sbatch --test-only` where available. Never submit during implementation.

## 6. Evaluate recovery at equal false-positive cost

**Primary endpoint.** Measure the fraction of eligible A8 pairs separated by **2.5 ≤ d < 4.0 native pixels** for which both centers are correctly recovered at **50 counted false positives per frame**. Report MS16 minus MS4, in percentage points as well as fractions. The motivating Round 5 test result was about 5.88% for B0 across two seeds. Use it only for historical context. This is a new comparison on a previously studied split.

### Lock and decoding

Freeze the design, code and data fingerprints, timing rule, selected schedule, audit samples, thresholds procedure, metrics and decision criteria. Public aggregate results from previous rounds and manifest identities may be read. Before opening any test images, labels, predictions or outcome-selected examples, finish validation and write a separate immutable evaluation lock with checkpoint hashes, systems, seeds, cutoffs and common recall target. Verify it on every test stage. Run one final test inference per locked model. Retain compact raw maxima, suppressors, flow offsets, scores and sample identities so all scoring variants can run on CPU. No test-driven adjustment.

- Use the B0 geometric mask, 8-connected maxima, plateau and tie rules, descending raw logits, anchor suppression at strictly less than 2 px, and unchanged flow refinement with its original fallback. Keep all candidates and suppression records. The primary decoder receives only the fine heatmap and flow.
- Match ranked predictions one-to-one to the nearest unclaimed eligible A8 site within 2 px inclusive. Then allow each still-unmatched prediction to claim at most one unclaimed unresolved site within 2 px as ignored. Count the remaining detections as FP and missing accepted centers as FN. Leave ignored predictions out of precision denominators. Retain frames with no accepted sites. Check a 1 px matching sensitivity separately.
- Enumerate every eligible unordered pair once. Credit recovery only for two distinct assignments, each with error ≤ min(2 px, d/2). The later matched member sets the first successful score prefix. Keep the entire reference denominator. Reuse Round 5 pair, matching and complete-tie-block logic. Record losses at raw maximum formation, suppression, refinement, association and ranking. Show separately how often two raw peaks existed and how often both survived.
- Use the Round 4/5 ranked curves, pooling frames within each evaluation scope and seed. At equal FP/frame use the best attained recall and interpolate only between bracketing distinct FP rates. Include the empty origin, retain whole ties and never extrapolate. Report 10, 25, 50, 100 and 200 FP/frame. Separately freeze each model's most permissive complete validation cutoff at ≤50 FP/frame and apply it unchanged on test. Report actual test FP/frame and flag rates outside 45–55. Keep this deployment result separate from the ranked endpoint.

### Secondary results

| Question | Required evidence |
|---|---|
| Are weak reflections recovered? | Recall for the bottom within-frame A8 reference-strength quartile at 50 FP/frame, all-reference recall, strongest quartile, visible-only diagnostics and 4 mrad weak recall |
| Are there trade-offs? | Count AP, existing IR-AP, precision, recall, F1, TP/FP/FN and ignored counts per frame, duplicate counts, curves and denominators |
| Do bright errors change? | Use the Round 5 offline intensity statistic (3 × 3 raw measured mean at the anchor, top 10% by training-derived angle-specific distribution). Compare bright FP/frame at common overall recall fixed to the mean MS4 validation recall at 50 FP/frame. Include total FP cost, bright-reference recall and unsupported measurements. Also give bright FP/frame at the transferred cutoff. Bright unmatched means unmatched to A8. No causal claim about dynamical diffraction. |
| Is localization better? | Native-pixel mean, median, RMSE, p90, p95 and fractions within 0.5, 1 and 2 px for all matches and the same references matched by both systems, before and after flow |
| When does it work? | Per angle, thickness band, reference-strength quartile, density and nearest-neighbor distance. Show pair bins <2, [2,2.5), [2.5,3), [3,4), [4,5] px. For the friend's wider density comparison also group each site's nearest-neighbor distance into <2, [2,3), [3,5), [5,10), ≥10 px and handle isolated sites explicitly. |
| Does physical overlap matter? | Separately group pairs by d divided by calibrated nominal disk diameter in pixels. Use verified simulation sampling and semiangle or a documented calibrated probe estimate. Report calibration, units and counts. Treat d/diameter < 1 as nominal overlap. If calibration is unavailable, mark this unsupported. Never supply diameter to the predictor. |
| What changed in the heatmaps? | Valid-area saturation, false and missed maxima, peak-to-background contrast, sharpness, inter-peak valley depths, pair retention and full-resolution loss on a fixed common panel. Use predicted probabilities for heatmap displays and raw logits for ranking. |

## 7. Scientific decision and uncertainty

Prespecify the following Round 5-style decision defaults. Use them as research thresholds and report all measured effects separately.

- Use 2,000 paired whole-family bootstrap draws, seed 0, with identical family multiplicities across arms, seeds, thicknesses and angles. Recompute ranked endpoints within each draw, preserving locked cutoffs and common recall targets. Average per-seed differences inside each draw. Report seed values, mean paired differences, 95% percentile intervals, counts and valid fractions. Require ≥99% valid draws for a supported decision. Explain that family intervals condition on the trained seeds.
- Support adoption for close pairs on the full schedule only when the mean gain is at least **+0.020 absolute** (two percentage points), every paired seed is favorable, the lower 95% bound exceeds zero, and the lower bounds for count AP and weak recall changes are each ≥−0.010. Flag a 4 mrad weak-recall decrease greater than one point. Explicitly report bright-FP, localization, compute and memory trade-offs.
- If the upper bound is below +0.020, report that the prespecified gain is excluded for the tested setup. Otherwise distinguish inconclusive results, mixed seeds and failed safeguards. Keep short schedules exploratory. Handle unsupported endpoints, numerical failure or incomplete work separately. Secondary gains do not replace the primary endpoint.

## 8. Deliverables for the final report

Write a portable `reports/sf-bragg-round6/` folder and matching `reports/sf-bragg-round6.zip`. Use relative paths. Keep full checkpoints, raw per-frame predictions, caches and large arrays on scratch. Preserve earlier outputs.

1. **Entry point.** `round6_summary.json` with schema `spotiflow-round6-v1`, verification status, method definitions in plain language, actual schedule and seeds, baseline reuse, primary and secondary estimates, interval bounds, decision reasons, limitations and links to supporting tables. Include the resolved configuration, lock, data and model provenance, `FIELDS.csv`, inventory and SHA-256 checksums. Encode undefined results as JSON null with a reason.
2. **Tables.** Export machine-readable CSV or JSON for all comparisons, paired counts, seed and family effects, FP budgets, transfer, localization, overlap, angle, thickness, density, weak and bright groups, loss stages and diagnostic checks. Include explicit units, denominators, scope, split, seed, arm and threshold type. Save per-epoch learning curves including raw and weighted grid losses, group sums, total auxiliary, fine, flow, total objective and a common four-grid reference loss for fair comparison. Keep archived baseline entries traceable.
3. **Figures.** Supply legible standalone PNGs with source tables. Include the architecture and loss routing, 16 target maps, native and intermediate prediction examples, close-pair crops, projected spacing for 1, 2, 3, 5 and 10 px pairs, precision–recall and FP curves, localization distributions, pair recovery by distance and nominal overlap, angle and thickness performance, saturation, learning curves and compute. MS4 has only four real outputs. Never display interpolated MS4 maps as trained predictions.
4. **Examples.** On fixed development frames, show progress at epochs 1, 2 and final, where available. After lock include four score-independent test examples per angle across families and thicknesses, and the historical 04/SO5 case (verify case 04, mp-1209240, 320 Å, 1 mrad against the Round 3 index). Respect split restrictions. If an example category is empty, say so. Include separately labeled examples of recovered and lost pairs, merged peaks, bright errors, weak sites and unresolved detections. For selected frames save aligned raw/log CBED, mean potential, A8 masks and sites, targets, predictions, flow, and separate overlay tables with TP/FP/FN/ignored status, subpixel coordinates and pair IDs. Preserve orientation and use shared display limits. Verify overlays against scored events.
5. **Efficiency.** Report parameters, training seconds per epoch and per update, peak GPU and host memory, checkpoint sizes, deployment latency on identical inputs with auxiliary computation disabled, projected versus actual costs, job IDs and statuses, elapsed GPU-hours including failures, remaining budget and CPU-hours. Give both per-fit comparisons and actual new allocation cost. Never treat archived training time as zero-cost training in the method comparison.

## 9. Verification and handoff

- Test all grid sizes, odd dimensions, mask/anchor collisions, smoothing, isolated and overlapping subpixel peaks, empty masks, all four native targets, unchanged flow and decode, exact coefficient sums, effective-batch accumulation, finite gradients from every active level and zero masked contributions. Verify MS4 parity against executed B0 and unchanged parameter count and inference interface. Check both possible outcomes of the resizing equivalence diagnostic.
- Verify family separation, sealed-test access, invalid lock rejection, failed baseline-reuse checks, score ties, unresolved claims, pair tolerances, FP-budget interpolation and bootstrap estimates against independent small examples. Exercise miniature paired training, interruption and resume, inference, scoring, export and recount end to end on CPU. Use fixture-specific output directories.
- Test the launcher with a fake scheduler. Cover over-cap requests, lower caps, exact minute rounding, calibration fallback, no feasible plan, concurrent calls, partial submission, OOM with missing heartbeat, stale accounting, a prior failed job, remaining-budget resumes, CPU-only restart and no requeue. Assert the sum of charged plus outstanding plus newly requested GPU-seconds can never exceed the authorized ceiling. Check script syntax and applicable regression tests. Report actual checks and any that require a production node.
- Independently recount primary and safeguard results from saved events or sufficient counts. Verify examples, checksums, links, archive integrity and decision logic. Set `verified=true` only after required results for the selected plan pass. A valid negative result can be verified.

**Return to Iman before production.** Summarize what was implemented, baseline reuse eligibility, tests, remaining hardware checks, expected and worst-case GPU-hours, job count, output locations and any deviation. End with exactly one copy-pasteable command, verified against the checkout. The intended line is below. Do not execute it yourself.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round6.sh all --gpu-hours 4
```
