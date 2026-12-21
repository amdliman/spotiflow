# Spotiflow for Bragg disk centers in unrotated CBED simulations

## Assignment for the VS Code agent on NERSC Perlmutter

Implement a complete, reproducible experiment in `amdliman/spotiflow`. The deliverable is a working pipeline, tests, one results notebook and a report generated from saved predictions. Build all six configurations in one workflow. Keep the previous DINO projects read-only.

Answer three questions in the first table of the report.

1. At equal training budgets, do `general` or `synth_complex` weights improve detection over random initialization?
2. Does adding Soft Dice improve detection or simply move the precision–recall tradeoff?
3. Which configuration recovers weak reflections and overlapping disks, especially at 4 mrad, without excessive false positives or worse localization?

Use direct supervised learning. Each example is one diffraction pattern paired with the reference centers at the same thickness. The experiment measures recovery of potential-derived reference peaks in simulated data. Explain the limits of extending those results to experimental CBED.

## 1. Fixed experimental matrix

| ID | Starting weights | Objective | Seeds |
| --- | --- | --- | --- |
| A1 | `general` | Spotiflow | 0, 1 |
| A2 | `general` | Spotiflow + Soft Dice | 0, 1 |
| B1 | `synth_complex` | Spotiflow | 0, 1 |
| B2 | `synth_complex` | Spotiflow + Soft Dice | 0, 1 |
| C1 | Random | Spotiflow | 0, 1 |
| C2 | Random | Spotiflow + Soft Dice | 0, 1 |

This is **12 independent fits**. Fine-tune all layers of both pretrained models. Train C1 and C2 from scratch. For each seed, pair the example order across all six fits and the exact initial model state within each loss pair. Use independent random streams for initialization and sampling. Reset optimizer, scheduler and any running training state for every fit.

- Instantiate the two official 2D checkpoints with `Spotiflow.from_pretrained`. Record weight hashes and compare architecture, parameter counts, input channels, grid, sigma, normalization, backbone, heads, flow and forward shapes. Validate strict weight loading. Cache weights before starting compute jobs.
- Use one common compatible architecture. Instantiate the random model from the same model configuration without loading trained parameters or buffers. Check that only initialization and the requested loss differ. If the checkpoints require incompatible architectures, report the specific difference before launching a confounded comparison. Never silently partially load a checkpoint.
- Keep both pretrained and random branches free of DINO, ExPLoRA and SSL. Do not use historical IMG scores as a numerical control on this different population.

## 2. Environment and repository

Name the environment, VS Code Python interpreter entry and Jupyter kernel **`spotiflow`**. Use a distinct local import name such as `bragg_spotiflow` so the checkout cannot shadow the upstream package. Report `sys.executable`, `spotiflow.__file__`, the package versions, GPU and CUDA runtime. Provide a reproducible environment specification and lock the verified dependency versions. Reuse a compatible environment of this name if present without deleting an existing installation.

Use the [upstream repository](https://github.com/weigertlab/spotiflow), [fine-tuning notebook](https://github.com/weigertlab/spotiflow/blob/main/examples/3_finetune.ipynb), [loss implementation](https://github.com/weigertlab/spotiflow/blob/main/spotiflow/model/trainer.py) and [target builder](https://github.com/weigertlab/spotiflow/blob/main/spotiflow/data/spots.py). Inspect the pinned installed implementation directly. Put adaptations in project code. Do not edit site-packages.

Keep configuration in `configs/`, Python code in `src/bragg_spotiflow/`, tests in `tests/`, launchers in `slurm/`, the notebook in `notebooks/` and compact summaries in `reports/`. Use scratch storage for caches, raw predictions, logs and checkpoints. This repository is public. Keep datasets, model binaries, credentials, account details and machine-specific logs out of version control.

## 3. Audit the requested data before fitting

Use this read-only dataset root exclusively for training, validation and test examples.

```text
/pscratch/sd/i/iman/1_datasets/simulated_Bragg/unrotated_data/ml-ai-4dstem-main-unrotated
```

Do not substitute a regenerated abTEM archive, rotated data or the small DINO pilot cohort. The prior catalog suggests about 1,000 specimens and angles of 1, 2 and 4 mrad. Verify the actual counts, usable files, depths, grid, units and storage layout. Distinguish catalog rows, specimens, material families, simulation stacks and individual frames.

1. Inspect `master_simulation.pkl` and actual shards. Resolve files by stable identifiers. Check for missing, duplicate, unreadable, nonfinite or mispaired entries. Identify the axes of `dataMeas` and `dataPots` from metadata and fixtures. Check origin, reciprocal spacing, handedness, shifts, transposition, energy, thickness indexing and semiangle. Verify several pairs visually. Record exclusions and reasons.
2. Write a deterministic frame manifest with source IDs, relative path, depth index, physical thickness, angle, family, split and pairing evidence. Use all eligible unrotated examples. Read stacks lazily and cache labels keyed by source identity, depth, geometry and labeling version.
3. Inspect the earlier `17_DINOexplora/outputs/manifest/v1/frames.parquet` and `19_DINOexploraNewDataset/configs/pilot_v2.yaml` for provenance and family aliases if available. Group linked compositions, specimen IDs, structure duplicates and aliases transitively. Keep every thickness and angle of one family together. Respect existing reserved holdouts and report prior exposure. Use a compatible prior split where available. Otherwise target **70% train, 15% validation, 15% test** by eligible family with deterministic seed 0, balancing crystal systems where possible. Report actual ratios and exceptions. Label previously inspected evaluation populations as exploratory.
4. Assert disjoint families and no cross-split duplicate examples. Save the split hash before training. Keep test labels, predictions and performance out of fitting, model selection and threshold tuning. Open test for the frozen evaluation once all choices are locked.

### Inputs and labels

- **Input** is a single native-resolution `dataMeas` plane. Use one fixed log-intensity window for every arm, without RGB replication or ImageNet normalization. Check the historical `views.log_window` scale on training data. If units differ, estimate the window on training families only, document the calculation and freeze it. Check clipping and disable duplicate upstream normalization. Use full frames with identical deterministic padding and unpadding if needed. Disable automatic crops, rotations, zooms, noise and intensity augmentation for this baseline.
- **Reference** is the corresponding native linear `dataPots` plane. Reuse the validated py4DSTEM [A7 detector](https://github.com/amdliman/DINOexploraNewDataset/blob/main/src/dinoexplora_pilot/a7.py), its settings and legacy regression fixtures. Record source revision and verify parity. Check the required 256 × 256 grid, 300 keV and reciprocal spacing against the files. Resolve discrepancies explicitly before applying A7. Avoid arbitrary resizing or axis swaps.
- Save floating-point `(row, col)`, significance, `I_G` and ignore mask. Here `I_G` is a background-subtracted potential peak height. It is a reference-strength proxy. Do not interpret it as measured integrated intensity. A7 can include weakly observable reflections.
- Use the official center-to-heatmap and stereographic flow targets, with the same sigma across arms, preferably 1 detector pixel if compatible. Keep a narrow center target independent of disk radius. Exclude direct beam, invalid borders, padding and A7 ignore pixels from supervision at every scale. Test mask downsampling and preservation of valid center targets. At inference use only geometry known from acquisition. Never feed `dataPots`, reference masks, peak strengths or family identity to the detector.

## 4. Training objective and budget

Use the same masked Spotiflow objective in every arm. Preserve the pinned trainer's weighting, target generation and reductions. In the upstream implementation reviewed for this design, heatmap outputs are logits, level 0 is the finest map, and a 2D flow target has three stereographic components.

$$
L_{\mathrm{base}} =
\sum_{\ell=0}^{L-1}4^{-\ell}
\operatorname{mean}_{V_\ell}\left[w_\ell\,\mathrm{BCEWithLogits}(z_\ell,y_\ell)\right]
+\operatorname{mean}_{V_0,c}\left[w_0\,|\hat f_c-f_c|\right].
$$

Here $V_\ell$ contains valid pixels. Use the upstream pixel mask for $w_0$ with default `pos_weight=10` and threshold 0.01, applied to both the finest heatmap and flow. In the reviewed code the mask uses the union of target and raw prediction threshold tests. Check the pinned code's tensor domain directly. Coarser levels have $w_\ell=1$. Average over valid entries, including the three flow channels for L1. Verify against upstream on an all-valid batch. Handle empty valid masks explicitly.

For A2, B2 and C2 only, add $0.5 L_{\mathrm{Dice}}$. Use $p=\mathrm{sigmoid}(z_0)$, the soft Gaussian center target $y_0$, and $\epsilon=10^{-6}$.

$$
L_{\mathrm{Dice}}=1-
\frac{2\sum_{V_0}p\,y_0+\epsilon}
{\sum_{V_0}p+\sum_{V_0}y_0+\epsilon}.
$$

Compute per frame in float32 and average across valid frames. Retain valid background supervision on frames with no centers. This is a pixel-overlap surrogate. It does not count discrete false spots. Verify that setting the coefficient to zero reproduces the baseline loss and gradients. Log each component independently. Keep hard peak matching outside backpropagation.

**Predeclared defaults** are AdamW, learning rate $10^{-4}$, weight decay 0.01, effective batch 16, 50 epochs, cosine decay to $10^{-6}$ and identical validation every five epochs including the final epoch. Use gradient accumulation if required. Freeze one common feasible budget after a short training-only resource benchmark and before any scored fit. Record GPU memory, throughput, estimated total GPU-hours and disk usage. Use one A100 per worker when available. Keep updates, schedules, data exposure and precision settings matched. No early stopping. Select each fit's checkpoint by maximum validation IR-AP, breaking ties by earlier epoch. Examine learning curves for undertraining, especially in the random arm.

## 5. Detection and evaluation

### Decode once, then score

1. Decode full-resolution local maxima and refine them using the upstream stereographic flow inverse. Save integer anchors, refined subpixel coordinates, confidence and rejection reasons. Replicate the prior deterministic 3-pixel nonmaximum suppression at the anchor stage across arms. Apply the common geometric mask before suppression. Check border, invalid offset and near-duplicate behavior. Preserve all eligible ranked candidates without an upstream probability cutoff or top-K cap.
2. For AP and IR-AP, process candidates within each frame in descending confidence, with stable row and column ties. Match each to the nearest unmatched A7 reference within **2 detector pixels**. Break equal distances deterministically. One detection can recover one reference. Extra detections are FP and missed references are FN. Pool equal confidence levels together for the curves. Apply the same matcher to score prefixes at fixed thresholds. Report 1 and 4 px sensitivity separately.
3. **Primary endpoint** is the existing [frame-balanced linear IR-AP](https://github.com/amdliman/DINOexploraNewDataset/blob/main/src/dinoexplora_pilot/v3/metrics.py). Use ordinary count precision and strength-weighted recall. Normalize `I_G` within each positive-mass frame, give those frames equal weight within family, then give eligible families equal total weight. Sum precision times the recall increment at each descending score level. Zero-mass frames contribute no reference weight and their predictions still affect precision. Test agreement with the previous scorer on fixtures. Report ordinary AP separately.
4. For each fit, select a single threshold maximizing validation count F1, taking the higher threshold on ties. Also choose a validation threshold giving maximum weighted recall at at most **50 FP/frame**, including all frames and an empty-prediction option. Freeze both before test. Report the actual test FP/frame, even if it exceeds 50. Use the F1 threshold for primary overlays and set agreement. Do not tune by test angle, material or thickness.
5. At each operating point report TP, FP, FN, precision, recall, F1, FP/frame, reference-strength recall, bottom-quartile and top-decile recall, and mean Euclidean distance (MAE) and root mean squared distance (RMSE) in pixels. Rank strengths within frame with stable ties and match all references before stratifying. Include denominators. Count undefined cases and give reasons. For localization comparisons also report errors on references recovered by both models.

### Colin Ophus-inspired agreement

Use the [earlier project's peak-set proposal](https://github.com/amdliman/DINOexploraNewDataset/blob/main/prompts/V4_DINOv3_Bragg_End_to_End.md) as context. Implement a **unit-strength adaptation** because the stock detector has no calibrated potential-strength output. Confidence and sampled detector brightness cannot replace `I_G`.

For each frame, let $N$ be the number of references and $K$ the number of predictions at the frozen threshold. Let $d_{ij}$ be Euclidean distance in pixels. Compute

$$
S=\frac{2}{N+K}\max_M
\sum_{(i,j)\in M}\max(0,1-d_{ij}/2).
$$

Use maximum-weight partial one-to-one assignment with unmatched points allowed. Solve sparse connected components exactly. This assignment is separate from the greedy AP matcher. A perfect match earns full credit, localization error reduces credit and both missing and extra spots increase the penalty. One empty set scores zero. Exclude and count both-empty frames. Average frames within family and then families equally. Label this as a project-specific evaluation metric. No strength head or extra loss term is required.

### Identify why weak spots are missed

Report the fraction of weak references with any candidate within 2 px before thresholding. Separate misses with no candidate, a candidate only below threshold, and competition for a nearby candidate. Compare anchor-only versus refined localization from the same predictions without additional fits. Report by angle, thickness, reference-strength bin and overlap. Use calibrated disk radius from the probe or from semiangle, wavelength and reciprocal spacing. Define the geometric overlap proxy by center separation below the sum of radii. Document assumptions and distinguish this proxy from observed visibility.

## 6. Comparisons, plots and decision

- Rank configurations on mean validation IR-AP over both seeds and freeze the choice before test. Show all 12 seed results and six means on the locked test set. Never pick a seed by test performance.
- Estimate paired initialization effects A1−C1, B1−C1, A2−C2 and B2−C2. Estimate Dice effects A2−A1, B2−B1 and C2−C1. Report General versus Synth Complex within each loss. Include absolute changes in IR-AP, ordinary AP, weak recall, set agreement, FP/frame and localization error.
- Use 2,000 paired whole-family bootstrap draws with common indices across fits. Retain linked frames and recompute nonlinear metrics with family multiplicity, then average paired seed effects. Show 95% intervals, both seed effects and family counts. State that uncertainty is conditional on these two seeds. Treat secondary comparisons as exploratory. If evidence is mixed, say so. Never describe AP as the percentage of spots found.
- Generate training and validation curves, precision–recall and precision–strength-recall curves, and panels by convergence angle, thickness, reference strength and overlap. Include a six-configuration comparison with intervals and a localization error distribution.
- For identical examples across arms, show the measured image, A7 references, predicted heatmap, refined detections and overlays. Use green circles for TP, red crosses for FP and blue squares for FN. Include a scale, legend, angle, thickness and counts. Select representative frames deterministically and label separately any post hoc failure examples. Keep reference-derived information strictly on the evaluation side.
- End with a concise recommendation for initialization and loss, the remaining limitation at 4 mrad and whether differences reflect candidate coverage, ranking or localization. Separate observations from hypotheses. Historical DINO results cannot establish superiority on this dataset.

## 7. Verification and handoff

Implement a single documented launcher with modes for CPU checks, data audit, training-only smoke test, all 12 fits, safe resume, and report regeneration from saved predictions. A Slurm array with dependent aggregation is suitable. Support disconnected compute nodes, bounded workers and wall-time recovery. Validate the pinned environment in every worker. Keep the Slurm account and machine-specific settings configurable.

Before full training, verify the following.

- Reproduce the historical A7 fixtures from the original files where available. The [legacy fixture records](https://github.com/amdliman/DINOexploraNewDataset/blob/main/configs/pilot.yaml) include P46204 at 1 mrad and 100 Å with 278 accepted peaks and P37236 at 2 mrad and 240 Å with 579. Investigate any differences before using their labels.
- Test asymmetric subpixel coordinates, row/column conventions, direct-beam masking, borders, empty frames, merged peaks, duplicate predictions, score ties, known geometric overlap, and full frame-to-label alignment. Render an oracle heatmap and flow from known points and quantify decoding error.
- Verify that loss masks remove gradients on invalid outputs, both heads receive finite gradients, all intended layers train, and a tiny training subset can be overfit. Check paired initial state hashes, reproducible batches and interrupted-versus-uninterrupted training.
- Independently check hand-computable metrics. Two exact unit matches plus one extra prediction give $S=0.8$. A single 1 px displacement with one reference and one prediction gives $S=0.5$. Include a case where greedy matching is suboptimal for $S$. Verify no test-derived threshold or data-dependent preprocessing enters training.

Save the resolved configuration, code revision, data and split hashes, package and checkpoint identities, fit histories, best checkpoints, resume state, thresholds, prediction and matching tables, per-family results, figures and a machine-readable summary. Provide `notebooks/Spotiflow_Bragg_Detection.ipynb` and a concise `REPORT.md` per run. Ensure reports can be regenerated without retraining, and missing runs cannot be mistaken for a complete comparison.

When invoked to implement, write the working code and run available checks. Submit production jobs only when the invoking request authorizes compute. If authorized, monitor through verification and recover ordinary failures without changing the scientific design. Otherwise provide the exact one-command launch and resume instructions. Report completed versus unexecuted work, estimated or actual resource use, artifact locations and any concrete blocker. Do not fabricate results or change unrelated files.
