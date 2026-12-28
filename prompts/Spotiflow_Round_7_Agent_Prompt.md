# Spotiflow Round 7 | Do additional simulated orientations improve weak Bragg disk detection?

**Implementation brief for the NERSC coding agent** · `sf-bragg-round7` · Reference code [6c3d2e3](https://github.com/amdliman/spotiflow/tree/6c3d2e3edddccca98b4bed9d3f408970b3955c22)

**Primary question.** On crystal families held out of detector training, how much weak-site recall do we gain by replacing two repeated views with two native simulations at the same number of optimizer updates and the same false-positive cost? Is the gain present on both archive categories, and what happens on the original images?

[Data eligibility](#2-verify-identity-and-access-before-opening-arrays) · [Training](#4-train-four-controlled-models-from-scratch) · [Scoring](#5-score-the-paired-comparison) · [Error analysis](#6-find-where-detection-fails-without-fitting-another-detector) · [Execution](#10-nersc-execution-and-recovery) · [Handoff](#11-acceptance-tests-and-handoff)

**Assignment.** Build and test the complete Round A workflow in this repository. One launch must produce the eligibility audit, four fresh fits, validation results, all diagnostic comparisons below, a decision table, and the evidence needed to choose or reject extra work. Include the two conditional data-schedule comparisons in §8 as runnable options. Implement the evidence checks and handoff for Round B in §9. Expensive new architectures are conditional research, outside the default allocation. A negative or inconclusive answer is a valid result.

**Iman starts production.** Work in the existing checkout, read local instructions, preserve edits and prior results. Run lightweight CPU checks, synthetic end-to-end tests, launcher dry runs and non-submitting Slurm validation where available. Leave allocations, production data processing, GPU runs and job submissions to Iman's launch. Do not stage, commit or push implementation changes in this task. Return one verified launch command at the end. No HTML, PDF, viewer or notebook work.

## 1. Study design at a glance

| Stage | Deliverable | Question it settles |
|---|---|---|
| 1 · CPU eligibility | Immutable manifest, provenance, exclusions, split checks, A8 labels and calibration | Which families, native views and sites can legitimately be compared? |
| 2 · Paired training | Original and Mixed, each at seeds 0 and 1 | Does replacing repeats help on Z and F without materially hurting U? |
| 3 · Error analysis | Saved raw peaks, suppression, flow, ranks, matches, uncertainty and matched controls | Where are weak disks lost? Which bright errors and mergers could be addressed? |
| 4–7 · Conditional research | Evidence, cost and a specific controlled comparison for each supported hypothesis | Which intervention has room to matter? Which tests can we skip? |

```mermaid
flowchart TD
    A["Frozen family assignments and parent audit"] --> B["Eligible native U, Z and F views"]
    B --> C["Same parent, depth and semiangle slots"]
    C --> D["Original · U four times"]
    C --> E["Mixed · U twice, Z once, F once"]
    D --> F["Identical validation frames"]
    E --> F
    F --> G["Weak recall at 50 FP per frame"]
    F --> H["Trace each error from peak to final match"]
    G --> I["Decision with uncertainty and safeguards"]
    H --> I
```

- **U** is the original simulation. **Z** is a stored `zone` view with a requested direction. **F** is a stored `free` view with recorded orientation parameters. Z and F share source structures with U. The number of independent families stays the same.
- Keep native pixels. No synthetic rotations, flips, detector-plane robustness experiments, resampling, blur controls or transformed-view averaging. No new simulations, relabeling from measured intensity, recalculating structure factors, lattice-based acceptance, ensembling, pretrained initialization or teacher predictions.
- Four presentations of the same training slots control exposure count. Mixed sees more distinct images and fewer U repeats. Interpret the effect as the practical value of that substitution. It cannot identify the effect of rotation geometry alone.

### Code and site anchors

Read [the dataset audit](../ROTATED_DATASET_AUDIT.md), [the project record](../reports/STATUS.md), [the previous brief](Spotiflow_Round_6_Agent_Prompt.md), `README.md`, `configs/{experiment,a8,round3,round4,round5,round6}.yaml` and the executed run metadata. Check the installed Spotiflow version and actual defaults. Keep prior configs and artifacts read-only. Add `configs/round7.yaml`, `src/bragg_spotiflow/round7/`, focused tests, `slurm/launch_round7.sh`, job scripts and short README usage. Support the repository's site overrides. Use the following default aliases.

```text
P    /pscratch/sd/i/iman/5_4DSTEM
S    P/20_spotiflow
W    P/20_spotiflow_runs
OUT  W/sf-bragg-round7
ENV  /pscratch/sd/i/iman/0_conda/spotiflow
B    /pscratch/sd/i/iman/1_datasets/simulated_Bragg
U    B/unrotated_data/ml-ai-4dstem-main-unrotated
R    B/rotated_data/ml-ai-4dstem-main-rotated
V    B/dinov3_explora_physical_views_v2
```

| Reuse proven logic inside `src/bragg_spotiflow/` | Round 7 changes |
|---|---|
| `data.py`, `a8/{cohort,rule,training_cache,scoring}.py`, `inputs.py`, `targets.py` | Add a two-root adapter, explicit access guard and a new dataset namespace. Existing catalogs and caches assume U. |
| `round4/models.py`, `round5/{predict,measure,loss}.py`, `round6/{network,loss,training}.py`, `train.py` | Reproduce B0 / MS4 with a paired slot sampler and fresh model state. Recompute measurement assets on eligible U training data. |
| `round3/{maxima,scoring}.py`, `decode.py`, `round4/froc.py`, `round5/{curves,lattice}.py`, `round6/{predict,diagnostics,recount}.py` | Preserve ranking and geometry, retain pre-suppression events and allow a full offline replay by view. |
| `round6/{prepare,launch,budget,plan,gpu,lock}.py`, Round 6 Slurm scripts | Reuse patterns for atomic writes, memory limits and accounting. Remove old fit adoption, hardcoded cohorts, test opening, test examples, old budget and fallback schedules. |

Resolve differences with executed code and pin the resolved values, versions, source hashes and any deviations. Keep prior rounds runnable. Never invoke an older end-to-end launcher as a shortcut.

## 2. Verify identity and access before opening arrays

### 2.1 Metadata census

1. Enumerate only the named roots. R has no root simulation master. Ignore its sibling `rotate/`, locks and archives. Use the trusted local tables. Match `U/1625776961_master_rotation_dataframe.pkl` on string `uuid` to actual R directories and `<uuid>/simulation_dataframe.pkl`. Its index is `sim_id`. Check historical `/data/<uuid>/<sim_id>_prismatic.h5` paths, then resolve the actual `<uuid>/<sim_id>_training.h5`. Filename suffixes never assign a split.
2. Map each present Z/F child by the catalog **column** `row_id` to its unique unrotated parent row. Check identity, material, formula, atomic numbers and space-group fields against `U/master_simulation.pkl` and `U/unrotated_rotation_dataframe.pkl`. Join U to itself as parent. Reconcile `V/registry/entities_v2-cohort-v1.csv` where available. Its material-based parent list can contain two candidates. Require the row-based match to be among them. Do not join many-to-many on material or use seeds as identities.
3. Map the **parent UUID** through `W/sf-bragg-v2/audit/families.csv`. Cross-check `W/sf-bragg-v2/manifest/frames.parquet`, the frozen split record and `W/sf-bragg-{round5,round6}/inner_split.csv`. Compare fingerprints to audit Appendix B. Use the saved inner assignment. Rerunning the inner split on filtered families changes their roles. Neither hash children into the family ID nor refill missing families.
4. Read `P/18_GenerateData/lattice_audit/{README.md,lattice_audit.csv}` and the producing code. Reconstruct the documented **distorted original cell** criterion per parent UUID, checking `scripts/e1_review_parents.py` for the source/written metric interpretation. A row/column transpose with unchanged fractional coordinates can alter lengths and angles even if the crystal system stays the same. A transpose fit alone can also occur without distortion. Never substitute a crystal-system change, a transpose fit flag alone, or a threshold tuned to reproduce the totals.
5. Exclude each flagged parent and **all** its descendants from training, preprocessing estimates, calibration, selection, scoring and examples. Keep an unflagged sibling parent in its original family and role. Store the exact criterion, code version, exclusion list hash, join validation and counts. Quarantine ambiguous or unknown records. If the audit definition cannot be established, or identity or split conflicts remain, finish safe diagnostics, flag the blocker and prevent training. Never guess a mapping. The older audit reports 482 crystal-system changes among 654 distorted parents. Restricting exclusion to the 482 would miss 172 flagged parents.

| Reconciliation targets for the audited snapshot | Expected before further integrity and pairing filters |
|---|---:|
| U parents / frozen families | 1,000 / 950 |
| Families by detector training / reserved scorer training / validation / historical test / withheld | 598 / 67 / 82 / 161 / 42 |
| Present Z / F directories | 5,000 / 4,998 |
| Complete Z / F groups with 3 distinct files and `probeSemiangle` exactly 1, 2, 4 mrad | 4,989 / 4,989 |
| Exclude extra unrotated directories in R / partial Z or F groups | 103 / 20 |
| Flagged original parents / complete linked Z and F groups | 654 / 6,522 |
| Remaining U / complete Z and F groups across **all** roles | 346 / 3,456 |
| Upper bounds at 75 frames per group | 25,950 U + 259,200 Z and F = **285,150** |

These are reconciliation checks, never quotas. Distinguish catalog-only rows, missing files, incomplete triplets and repeated records. Explain mismatches against the snapshot with a manifest diff. Stop before training on unexplained changes to the cohort or exclusion rule. The rotated structures themselves were unavailable in the audit. Descendant exclusion is a precaution. Do not assert that every excluded view is physically wrong or that every survivor is verified.

### 2.2 Enforce roles in code

- Permit model training and all learned or sampled calibration statistics only on retained detector-training families. Reserve head families for §9 scorer fitting. Leave them out of the first detector comparison. Validation is for prespecified evaluation and diagnostics. Read only minimal metadata for historical test and withheld assignments. **No test or withheld arrays, labels, caches, proposals, plots or example files** in this run, including old case panels. Guard resolved paths before reads in every worker and subprocess. Reject aliases and mixed-role joins. Log the access ledger.
- Produce one row per frame with dataset version, source root key, relative path, child `uuid`, `parent_uuid`, `row_id`, `family_id`, frozen role, U/Z/F, orientation fields, `sim_id`, `alpha_mrad`, `depth_index`, thickness, crystal system, file and content fingerprints where allowed, eligibility, exclusion reasons and panel membership. Use `<namespace>/<child>/<sim_id>/tNN`. A label triplet key is `(namespace, child, depth_index)`. Never aggregate siblings.
- Check role intersections by family, parent, UUID, simulation ID, material, formula, reduced composition and available alias or structure links. Assert each included identity stays in its frozen role. Report families, parents, views, stacks, triplets, frames and attrition by reason, role, crystal system and category before and after filtering. Show unique total families separately because systems may overlap. Restrict any inference to adequately represented surviving groups.

### 2.3 Integrity and provenance

Start with a deterministic detector-training pilot spanning available systems, U/Z/F, parallel direction labels, thin/thick and crowded/low-contrast frames. Validate all subsequently used stacks before admitting them. Scan all retained open detector and validation views needed for duplicate screening before selecting children. Cache input tensors and dense targets only as needed.

- Check `dataMeas` and `dataPots` float32 shape `(256,256,25)`, `dataProbe` float32 `(256,256)`, finite values, nonnegativity, empties, probe center and angle agreement. Use `[:,:,t]` without a detector transpose. Verify `qx` on rows, `qy` on columns, −2.56 to +2.54 Å⁻¹ in 0.02 steps, origin (128,128), and `thicknesses = 20,40,…,500` Å. The 250-point `qz` array is unrelated to depth. Use `probeSemiangle`, never `alphaBeamMax`. Values above one can be valid. Check recipe fields against audit §§4–5.
- Verify off-center alignment between the three `dataPots` planes using masked shift estimates and nearest strong-peak displacement distributions. Compare with retained U and overlaid contours on native pixels. Lock any numerical QC cutoffs from training-only calibration before inspecting validation. Report by angle pair, view and depth. A central maximum or high whole-image correlation alone is insufficient. Distinguish low contrast from corruption. Quarantine failed technical records with reasons, never easy or hard examples based on model outcomes. Investigate coherent grid, center or registration shifts before fitting. Do not warp data to make them pass.
- Digest raw measured planes and whole views on open roles, compare U against Z/F and siblings. Resolve exact duplicate copies deterministically, preferring U then stable UUID order within the same role. Handle exact repeated frame inputs with conflicting labels or cross-role copies as conflicts. Recheck triplet completeness after exclusions. Flag candidate near-duplicates and parallel requests such as [110] and [220], report a sensitivity excluding suspect repeated views. Parallel indices alone do not establish identical arrays.
- Where legacy generator records and actual written structures exist, verify cell lengths, angles and atom arrangements on representative Z/F cases. Record missing evidence and systematic discrepancies. Do not attach later corrected structures to earlier simulations. Without geometry, describe archive categories only. Avoid claims of known axes, uniform random orientations, specific mechanisms or real-data transfer.

## 3. Freeze the paired panels, calibration and A8

### 3.1 Panel selection before looking at outcomes

- Require a complete, technically eligible U view and at least one complete view each of Z and F per paired parent. Require all 25 depths and all three angles per selected view. Keep unmatched parents in the attrition report. Do not backfill from another role. Maintain a secondary all-eligible report for additional valid views.
- Use a documented stable ordering, e.g. ascending SHA-256 of UTF-8 `r7-view-v1|parent_uuid|kind|child_uuid`, then UUID. Pick the first Z and F independently per parent. Store the full ordering. The chosen children are fixed over depths, angles, seeds, fits and resumes. Use the same procedure independently in detector training and validation.
- **Primary validation panel** consists of U, one Z and one F per matched validation parent, all depths and angles. **Additional panel** consists of other eligible Z/F views from these same parents. Freeze membership now. To keep the GPU busy, inference on additional views can be cached in the same job using the frozen final weights. Read those predictions for scoring only after sealing primary results, cutoffs and analysis settings. Show remaining views separately, then all eligible views with balanced parent and family summaries. Keep any unmatched-parent results descriptive and separate. Reused families do not constitute independent confirmation.
- Freeze a small, family-spread progress panel from primary validation by hash, at most 64 frames per view × angle, covering depth ranges. Use it to track learning only. Assert shared panel manifests and frame order across all models.

### 3.2 A8 is the supervised reference

- Call the pinned `a8.rule` functions. At **one child and depth**, average the 1, 2, 4 mrad `dataPots` planes in float64, then cast to float32. Never substitute a missing plane or mix orientations. Use the existing candidate finder, σ = 0.5 px, 1 px spacing, polynomial subpixel refinement, 2 px border, 3–7 px ring score and strength `I_G`. Preserve the exact flat-ring handling and site ordinal.
- Accept z ≥ 5 if there is no strictly brighter z ≥ 5 neighbor within 5 px or the dip exceeds 2. The remaining z ≥ 5 shoulders and 3 ≤ z < 5 are unresolved. z < 3 is background. Retain discovery geometry and the subsequent angle-specific direct-beam and border exclusions. Save shared site coordinates, label, z, strength, dip, nearest brighter neighbor, reason and eligibility per angle.
- Apply the existing unresolved mask within 2 px where an unresolved site is strictly closer than any accepted peak. Keep the accepted anchors and coarse-mask overrides in `targets.build_targets`. No unresolved site receives positive supervision. Never use A8 masks to hide predictions before scoring.
- Compare the new path against pinned U code on eligible detector examples from the three angles. Require identical site order, classes, coordinates, ignore pixels and targets within documented numerical tolerances. Check empty and crowded frames. Report density, nearest-neighbor spacing, unresolved share, z distribution and per-angle stability against the three-plane mean for each category, depth band and angle. Measure off-center peak agreement and displacement using the same finder per plane as a diagnostic only. Never replace A8 with that diagnostic.
- `dataMeas` cannot create, delete or move reference sites. Keep labels fixed even below the measured visibility cutoff. A8 agreement is the scope of the score.

### 3.3 Independent measured brightness, contrast and disk size

Use `round5/measure.py` with new inputs. Freeze once from the retained, paired **U detector-training** rows, with each frame counted once irrespective of repeats. No use of Z/F, head families, validation, model predictions or excluded rows to fit these quantities.

| Quantity | Definition |
|---|---|
| Network input window | Keep the fixed `inputs.log_window` recipe, float32 `clip(log1p(I / 7.55e-5) / log1p(2.02 / 7.55e-5), 0, 1)`. These two literals are historical constants. Report that provenance. Verify the distribution, clipping counts and fraction by category and angle. Never normalize each frame by its own maximum. |
| Nominal disk | Per angle, one normalized `dataProbe` per distinct file, take their median and the central connected half-maximum footprint. Verify centering, pixel sampling and consistency across views. Report equivalent-area radius `r = sqrt(area_px / π)`, footprint variation and calibration validity. Keep the existing beam exclusion geometry separate. |
| Measured brightness I | Mean **linear** `dataMeas` in the 3 × 3 neighborhood of an integer anchor with nine valid pixels. For a reference use its nearest pixel. For a detection use its original anchor. Never substitute A8 strength, the heatmap score or a predicted intensity. |
| Contrast C | Mean linear intensity inside the probe footprint minus the mean in its 2 px surrounding rim. Require at least 80% valid support in each. Use geometric beam and border validity. |
| Bright and very bright | Sample up to 512 reproducible pixels per training frame valid for I and C. Freeze per-angle I percentiles 90 and 99 using the Round 5 quantile convention. Use ≥ for both. Also report the C-based bright sensitivity. |
| Visible | From the same samples at least 3 px from **all accepted and unresolved** sites, give each contributing frame equal total weight. Freeze the angle-specific 99th percentile of control C. A reference is visible when C is strictly greater. Retain below-cutoff and undefined as different groups. |
| Weak and strong | Within each frame rank eligible accepted sites by descending `I_G`, ties by ordinal. Use zero-based `p = (rank + 0.5) / n`. Weak is p > 0.75, strong is p ≤ 0.25. Also report p ≤ 0.10. These groups are independent of the measured-bright definition. |

Read raw linear values whenever the window clips or contains insufficient precision. Verify inverse-window agreement on unclipped samples. Keep missing support as missing, with counts. Record training source IDs, sample seeds, quantile tables, controls per frame and calibration hashes. If probe calibration fails, flag radius and affected metrics as unavailable and investigate the mismatch. Never invent a per-site radius. Report how many families contribute weak, visible weak, bright true and close-pair sites in each open evaluation stratum.

## 4. Train four controlled models from scratch

### 4.1 Match every exposure and update

| Name | Per matched parent, depth and angle over four passes | Seeds |
|---|---|---|
| Original | U, U, U, U | 0, 1 |
| Mixed | Two U, one Z and one F in balanced order | 0, 1 |

A pass traverses the paired slot list once. Never take four epochs over the expanded archive. Implement a sampler with the following properties and export its schedule digest.

1. Form `D = 25 × matched_detector_parents` parent-depth triplets. To keep full batches and exact proportions, retain `M = D - (D mod 16)` triplets. Drop the smallest possible tail under this whole-triplet rule once, by fixed hash and spread across parents, before either arm or seed. Preserve each parent. Log every dropped triplet. No validation drops. Abort the fit if the planned comparison cannot be formed.
2. In a stable hash order of parents and randomized depth order within parent, assign consecutive triplets phases `0,1,2,3` cyclically. Carry the counter across parent boundaries. Use one phase per triplet for all three angles. Freeze the retained triplets and phases across seeds. For pass `j = 0…3`, Mixed uses `[U,Z,U,F][(phase+j) mod 4]`, Original always U. This gives exactly 50%, 25%, 25% per Mixed pass and angle. Every retained slot sees the promised four exposures. No one view is systematically last.
3. Expand each triplet to three frame slots. For each seed and pass, use an identical seeded permutation of `(parent,depth,angle)` in both arms, independent of child choice and loader workers. Hash and verify the realized stream. Each fit has `3M/16` updates per pass and `4 × 3M/16` total. For example, 16 matched parents give 400 triplets, 1,200 frames per pass and 300 total updates per fit.
4. For each seed generate a fresh random initialization and verify identical initial tensors including buffers across arms. Reset optimizer, RNG streams and loader state per fit. No legacy B0 checkpoint, previous calibration, archived proposal, pseudo-label or reused optimizer state. Save unique exposures, repeated exposures, slot/key counts and update traces. Use the fixed fourth-pass checkpoint for the primary comparison, even if an earlier validation score looks better.

### 4.2 Architecture and objective

```mermaid
flowchart TD
    X["One native 256 × 256 CBED frame"] --> N["Random Spotiflow U-Net"]
    A["Semiangle in mrad"] --> M["Angle embedding and FiLM"]
    M --> N
    N --> H["Center heatmaps at 256, 128, 64, 32"]
    N --> V["Three-component flow at 256"]
    H --> P["Finest map only · ranked maxima"]
    P --> S["2 px anchor suppression"]
    S --> C["Subpixel centers"]
    V --> C
    C --> O["Disk list with score"]
    R["Calibrated radius by angle"] --> O
```

- Use `round5.predict.detector_model` or its exact equivalent, random U-Net, angle-only FiLM initialized to identity, no coverage head. Reproduce `log2(alpha_mrad / 2)` conditioning, the 16-unit hidden layer and 32-dimensional angle embedding. Retain the zero probe branch and identity FiLM at encoder levels 0 and 1 and the finest decoder block. For a batch of N the image shape is `(N,1,256,256)`, the scalar angle vector has shape `(N,)`, the four training logits have shapes `(N,1,H,H)` and the flow has shape `(N,3,256,256)`. Exclude probe images, thickness, orientation, family, beam distance, disk radius, sibling frames and `dataPots` from model inputs. Print the actual shapes, channels, parameter count and supervised levels from a forward pass.
- Use existing Spotiflow Gaussian **center** targets with σ = 1 native px and multiscale decimation, plus the native stereographic flow field. The center-target width is distinct from the physical disk radius. Four training grids share one network. Only the finest logits and flow are required at inference. No MS16, Dice, extra intensity or z weighting, auxiliary detector or learned radius target.
- Reproduce `round6.loss.grid_loss` for MS4, with no extra grids. For level l use target Y, validity V and raw logit Z. Use elementwise BCE with logits. At level zero set `w = 1 + 10 × 1[(Y0 ≥ 0.01) OR (detach(Z0) ≥ 0.01)]`. This is a **raw logit** comparison. At coarser levels use unit pixel weights.

```text
B_l     = sum(V_l × w_l × BCEWithLogits(Z_l, Y_l)) / sum(V_l)
L_heat  = B_0 + B_1/4 + B_2/16 + B_3/64
L_flow  = sum_pixels(V_0 × w × sum_channels(abs(flow_pred − flow_target))) / (3 × sum(V_0))
L_total = L_heat + L_flow
```

Compute denominators over the whole effective batch. Return a differentiable zero for an empty valid set. Verify equivalence of outputs, masks, losses, gradients and a complete optimizer step to the existing MS4 path on the same small batch and state. Check both active threshold branches. Keep component logs.

- AdamW, betas (0.9, 0.999), weight decay 0.01, cosine learning rate 1e−4 to 1e−6 using `train.lr_at`, no warmup, effective batch 16, prefer microbatch 16. Fix the same numerical settings and batch composition for both arms. Use deterministic FP32 and record TF32, CUDA, cuDNN, device, package and environment versions. If memory requires accumulation, choose and lock one divisor of 16 **before** the fits. Report the effect of changed BatchNorm statistics. Never silently change batch size between arms.
- Record training losses, per-grid terms, flow, LR, throughput and progress-panel loss, recall and FP at initialization and each pass. Use eval mode without BatchNorm updates. Preserve pass 2 full state for controlled continuations, final state and periodic recovery checkpoints. Capture fixed example maps over time.

### 4.3 Decode once and keep the evidence

1. Follow `round6.predict` and `round3.maxima.spotiflow_maxima`. Apply the label-free geometric mask before finding 8-connected maxima of the finest raw logit map. One representative per plateau in row-major order. Rank by decreasing float32 logit, then anchor row and column. Save **every** raw maximum. No probability floor or top-K. Greedy suppression removes anchors strictly closer than 2 px to an earlier survivor. Record the suppressor ID. Test the exact 2 px boundary. Never inherit the older 3 px decoder default.
2. Use the existing `decode.flow_offsets` on the same anchors. For channels `(z, y, x)`, add `σ × (y,x) / (1+z+1e-20)` to (row,column). Fall back to the anchor for a nonfinite correction, norm above √2 px or an out-of-grid refined center. Record reason, offset and near-duplicates. Neither filter nor re-rank by flow validity. Use the same implementation for raw-stage diagnostics.
3. Return a variable-length list with frame and proposal IDs, `x=column`, `y=row`, `r_px`, raw logit and sigmoid score. The score is a ranking confidence, without a claim of probability calibration. Keep detector array indices and reciprocal-space coordinates explicit. Preserve the original integer anchor, flow vector, offset, refinement status, suppression linkage, I, C and validity flags. Retain unrounded scores for curves. No second suppression after refinement.

## 5. Score the paired comparison

### 5.1 Match once per frame for each ranking and coordinate choice

- Use `a8.scoring.match_three_classes` and the existing nearest-free matcher. In rank order assign each detection to the nearest unclaimed eligible accepted site at distance ≤2 px, ties by existing site order. In a second pass let still-unmatched predictions claim at most one free unresolved site each within 2 px. Each unresolved site absorbs at most one detection. These detections are ignored without credit. All other unmatched eligible detections are counted FP, including duplicates. Report duplicate and ignored-near-claimed counts. Unmatched eligible accepted sites are FN.
- Repeat with a **1 px** accepted radius, keeping the unresolved radius at 2 px. Recompute matches whenever score order or positions change. Use local integer frame, reference and family indices consistently after any subsetting. Preserve global IDs alongside them.
- Check `TP + FN = eligible accepted` and `TP + FP + ignored = selected proposals`. Include zero-reference and zero-prediction frames in the FP/frame denominator. A denominator of zero gives NA with a reason. Weak recall uses matches from the full competition among accepted sites, never weak-only matching.

### 5.2 One primary endpoint

For each arm and seed, separately pool **all** primary Z frames and **all** primary F frames over 1, 2, 4 mrad and depth. Use counted FP divided by number of frames on the horizontal axis and recovered weak references divided by eligible weak references on the vertical axis. Evaluate at 50 FP/frame using 2 px matching. U is a separate safeguard.

```text
R(arm,seed) = [weak_recall_Z@50 + weak_recall_F@50] / 2
gain(seed)  = R(Mixed,seed) − R(Original,seed)
primary_pp  = 100 × [gain(0) + gain(1)] / 2
```

Take differences within seed. Never pool predictions across seeds or weight Z more because it has more sites. Report both seed effects and both category effects. Show the actual U, Z and F values beside every difference.

- For equal-cost curves use `round5.curves.Curves.at_budget` semantics. Pool ranked events within scope, start empty, process whole equal-score blocks, retain the largest prefix at each FP plateau and linearly interpolate between bracketing distinct FP rates. Record the bracketing scores, counts, rates and fraction. No extrapolation. If the budget cannot be reached, report unsupported. Use the interpolated values for the curve comparison and real prefixes for individual detections.
- **Actual fixed cutoffs.** Per model and seed choose one pooled U+Z+F primary-panel score threshold from complete score blocks, the longest prefix with ≤50 FP/frame, using `score >= cutoff`. Freeze it before additional-view scoring. Apply unchanged to each group, angle and the remaining views. Report achieved FP/frame, precision, recall and integer counts. Do the same starting from U alone to quantify threshold transfer from U to Z/F. Never silently recalibrate on extra views.
- **Bright errors at equal overall recall.** For each primary category set the target to the lower of the two Original seeds' all-site recalls at 50 FP/frame. Freeze this reference target for both arms, bootstrap draws and corresponding extra views. Use `Curves.at_recall`, first complete block on each recall plateau and interpolation only within support. Report actual target, bright and very bright FP/frame, all FP/frame, bright true-site recall, undefined brightness share and absolute differences. Also report relative reduction `1 − rate_new / rate_reference` per seed, NA for zero reference. No credit for merely lowering recall.
- **Secondary table.** Per U/Z/F and per angle show weak, visible weak, below-cutoff weak, visible, strong, top-decile, bright true, all-site and close-pair recalls at 10, 25 and 50 FP/frame. Add 1 px sensitivity and count precision–recall curves. Use `round4.froc.Ranking.ap`, summing precision at each complete score block times its increment in all-site recall. Report performance by thickness (20–100, 120–300, 320–500 Å), crowding, family and available crystal system. Include supports, all raw counts at real cutoffs, clipping, fallbacks and missing measures. Treat subgroups and extra views as diagnostics.
- Also report **family-balanced** results. As a sensitivity at the same operating points, compute recall within each family at the paired bracketing prefixes, interpolate with the corresponding pooled fraction, then average supported families equally. For the expanded panel also average within view, then parent, then family, listing empty denominators. Include effective family count from site weights `1 / sum(weight²)`, largest contributions and leave-one-family-out primary gains with curves recomputed.

### 5.3 Uncertainty and decisions

Use 2,000 paired bootstrap draws (seed 0) sampling **whole matched validation families** with replacement. Keep all children, parents, angles, sites and depths of a family together. Reuse the same multiplicities across arms, views, seeds and endpoints. Recompute pooled ranked curves under each draw, including interpolation and seed averaging. Keep locked transfer cutoffs and common recall targets fixed. Report 2.5th and 97.5th percentiles, the number of contributing families, both seed estimates, support fraction and a leave-one-family-out range. This measures family sampling variability conditional on two fits per arm. Two seeds cannot characterize general training variability.

| Intended benefit declared before a comparison | Minimum useful mean effect |
|---|---:|
| Mixed or a weak-detection intervention | +3 percentage points of weak recall |
| Bright-error intervention | 15% relative reduction in bright FP/frame at matched overall recall |
| Close-pair intervention | +5 percentage points of both-site recovery |
| Localization intervention | 10% relative reduction in median error with no p90 worsening |

The table defines the study’s decision thresholds. Actual gains remain unknown. All performance changes below use **new minus reference**, except positive relative reductions. Use fractions internally. For later comparisons average Z/F equally within seed before averaging seeds. For ratios, compute each supported category/seed reduction before averaging.

1. **Support adoption** only on the complete protocol, mean benefit ≥ the declared minimum, both seeds favorable and lower 95% bound > 0. Require lower 95% bounds ≥ −1 percentage point for visible-site and bright true-site recall changes at 50 FP/frame on the Z/F mean. Report each domain too. For a bright intervention check these safeguards at common recall as well. For localization require the upper bound on p90 error change ≤ 0.
2. **Flag trade-offs.** Hold adoption for review if U weak recall drops by more than 3 points, if one of Z/F loses more than 3 points, or if gains for one mask a material loss in a protected group. Show direction disagreements even below this alert. Report U safeguards and 4 mrad separately. Do not let a win in an exploratory subgroup replace the primary comparison.
3. **Useful gain excluded** when the valid upper bound is below the minimum. Keep the simpler reference. **Inconclusive** for unresolved benefit or safeguards, inconsistent seeds, insufficient independent support, incomplete paired fits, or <99% valid draws for a required comparison. Require at least two contributing families to compute a family interval. Flag single-family dependence explicitly. Report a fragile result if omitting one family flips the direction or the practical decision. A conclusively failed safeguard blocks adoption even with a gain. Keep a separate status for invalid inputs or a blocked run. Report the reason for every decision. Keep separate fields for data validity, effect, support, safeguards and recommendation, so a failed check cannot be hidden by a single label. Do not call an unsupported value zero.
4. The primary conclusion is developmental. No new test run is authorized. A later locked evaluation must freeze the pipeline, thresholds and contrasts before reading retained historical test families, with prior exposure disclosed. Withheld families and their descendants remain closed.

## 6. Find where detection fails without fitting another detector

Run all of the following for both final fits of each seed on identical native frames. Save the exact IDs for every comparison. Use the real within-category prefix just below or at 50 FP/frame for integer error tables, and record the achieved rate. Repeat at the pooled frozen cutoff. Keep the distinction from interpolated endpoints visible in captions. Report by view and angle, plus separate weak, visible weak and all-site results where applicable.

### 6.1 From ideal centers to final decisions

- Build ground-truth-only ideal heatmaps and flow from A8 with `round3.diagnosis.ideal_maxima`. Exclude the zero plateau. Decode using the identical mask and suppression. Compare ideal peaks with predicted raw anchors, post-suppression anchors, refined detections before the cutoff, above-cutoff proposals and final assignments. Include the number of proposals per frame. Show both **any-neighbor** coverage and **distinct** one-to-one coverage at 1 and 2 px.
- For an optimistic distinct ceiling use a sparse bipartite graph within the tolerance and maximum-cardinality matching. Resolve ties deterministically. Report the all-site bound, plus a separate weak-only optimistic bound clearly labeled as ignoring strong-site competition. Include the weak share under a specified full-site assignment. A ceiling cannot demonstrate that a scorer can reach it. Compare it with actual confidence-ordered matching.
- Give every eligible accepted site one outcome, following the `round3.diagnosis` precedence. Check success first. Otherwise classify as competition if a retained above-cutoff refined candidate in reach went to a different site, below cutoff if an unthresholded surviving refined candidate is in reach, suppressed if only suppressed refined candidates reach it, moved away if only raw anchors reach it, and no raw candidate otherwise. Reconcile exactly to total sites and misses. Separately count gains by movement into range, invalid fallbacks, multiple possible assignments and duplicate FPs. With 8-connected integer maxima and strict <2 px suppression, zero removals are plausible. Verify this rather than presuming suppression explains merges.
- **Chance control.** On the fixed diagnostic panel below, use the same frames and exact candidate counts at each stage. Draw unique uniform integer points from the valid geometric mask with fixed seeds and repeat distinct and any-neighbor coverage under the same tolerances. For refined stages also shuffle observed subpixel offsets onto sampled anchors and recheck validity and count. Show observed, null mean, spread and excess. Use a separate spacing-matched sensitivity for survivors if feasible. Do not subtract this null from the headline score.
- For expensive nulls, manual overlays and geometry fits, fix a family-spread hash panel before fitting, up to 32 primary frames per category × angle balanced across depths, with 20 null draws per frame. Use all if fewer. Keep full-panel endpoint, stage and pair counts. Declare any panel-only analysis and show paired support and Monte Carlo variability.

### 6.2 Are nearby disks separable?

- Generate each unordered pair of eligible A8 sites once. Primary range **2.5 ≤ d < 4.0 px**. Report finer bins around both edges, nearest-neighbor-only sensitivity and separation divided by calibrated diameter `2r`. Include all background references in the actual ranked match. Require two distinct correct matches each within `min(match_radius,d/2)`. Credit the pair at the later detection's score block. Check boundary inclusivity and sites in several pairs.
- For each pair compare two distinct maxima on ideal targets, raw predicted anchors, survivors, refined points, the selected prefix and final ranked matches. Use the same half-separation tolerance. Separate cases with one peak, two peaks competing for a site, and disappearance below cutoff. Record peak-to-valley depth for a fixed panel. Stratify by weaker member's strength, overlap, local crowding and angle. Two nearby candidates can still compete for the same reference. Distinguish candidate existence from assigned recovery.
- Test known isolated fractional centers and two-center targets through the actual target generator and inverse. Cover five subpixel phases per axis and separations spanning 2.5–4 px, including both boundaries. These are coordinate unit tests on analytic points only. No transformations of measured frames.

### 6.3 Does weak-site detection exceed local background?

- Freeze ten C bands from eligible U training weak references per angle. Retain tails, tied cutoffs and a separate missing bin. Plot recall and proposal rate against C, including below the visibility cutoff, with sensitivity at training control percentiles 95, 99 and 99.5. Report A8 strength and crowding distributions within the bands.
- Match weak references to background locations in the **same** frame, 4–8 px away, geometrically valid, with valid support and ≥3 px from accepted and unresolved sites. Match radial position and neighboring-site density, excluding the target itself when counting its neighbors. Use fixed radial bins (8 px) and neighbor-count bins (0, 1, 2–3, ≥4 within 10 px). Choose deterministically without replacement. Use the same control locations for all arms and seeds. Report unmatched fraction, covariate balance and a sensitivity matching C band when possible. No extrapolation to unmatched sites.
- For this control apply the same within-radius hit statistic to real and control locations, at both tolerances, with identical candidate stages and budgets. Compare strongest nearby logit, hit rates and C distributions. Keep official TP recall separate from this proximity statistic. Evidence below the cutoff may reflect weak contrast, context or crowding. Avoid a claim that these sites have no local signal.

### 6.4 Does the detector complete a lattice where A8 disagrees?

Use the label-free `round5.lattice.fit_lattice` settings. Record fit rate, held-out support, residuals, second-domain and failure reasons. Use held-out or cross-fitted distances for contributing anchors. For a controlled comparison use one fixed mapping per frame from Original seed 0 for both arms, with a sensitivity using each model's own fit. Avoid scoring a site against a fit it determined. For the panel, leave out its local neighborhood and refit or flag it unassessable. A failed fit is never an off-grid example.

- Compare accepted near-node and off-node recall (1.5 px primary, 1 and 2 px sensitivity), controlling for brightness, crowding and angle. Count predictions at geometrically eligible lattice nodes outside accepted and unresolved neighborhoods, and matched off-node controls. Report node denominators and uncertain neighborhoods separately.
- Treat this as a pattern-completion diagnostic. No perfect-symmetry rule, model input, extra positive target or FP veto. Real exceptions to a fitted pattern must remain detectable.

### 6.5 Which bright detections are wrong?

- At equal overall recall split measured-bright predictions into TP, counted FP, duplicate FP and ignored, with mutually exclusive subcounts. Split true bright A8 sites into detected and missed. Report I and C, radial position, disk texture (e.g. within-footprint standard deviation), local neighbor count, score, nearest accepted and unresolved distances, thickness, view type and angle.
- Pair bright FP with bright TP in the same view category, angle, thickness band and training I-percentile bin, nearest I first without replacement, preferring the same frame or family. Show match balance and unmatched counts. Inspect matched crops of linear/log CBED and mean `dataPots`. Separate geometric or labeling ambiguity from confident disagreements. If tracking the same coordinates through depth, keep orientation and semiangle fixed. A8 disagreement alone cannot identify forbidden reflections or dynamical scattering.
- Estimate the fraction of bright FP eligible for a protected negative penalty and the fraction already rejected by ranking. Quantify the true bright recall at risk. Reject a proposed penalty if its eligible pool cannot plausibly account for the desired reduction.

### 6.6 Is flow buying precision?

1. Hold candidate IDs, confidence, suppression and selection fixed. Compare integer anchors with the current stereographic correction. For a paired error comparison establish one-to-one anchor-to-reference IDs before refinement within 2 px and retain them even if the refined point leaves range. Include fallback cases. Repeat on common identities and report rescues, losses, assignment switches and selection bias separately.
2. Re-run full matching before and after refinement at 1 and 2 px without changing score order. Report localization median, p90, signed row/column bias, fractions within 0.25, 0.5 and 1 px, both among fixed matches and relative to all eligible sites. Add stratification by fractional phase, original offset, visibility, angle, multiplicity and separation. Report changes in recall and bright FP at measured operating points.
3. Verify sign, scale, axis order, singular behavior and fallback using known coordinates. Report the detector-pixel accuracy relative to A8. Absolute physical subpixel accuracy would require an independent standard.

### 6.7 Can a fixed set of queries cover these frames?

Compute the following on retained detector training **before** recommending DETR. Tabulate distributions of accepted counts, accepted plus unresolved counts, raw proposals and duplicates by U/Z/F, angle and density. For Q in 300, 500, 900, 1,300, 1,500, 2,000 and 2,400, and any proposed decoder cap K, report

```text
effective_slots = min(Q, K)                 [Q if there is no top-K limit]
ceiling         = sum_i min(n_i, effective_slots) / sum_i n_i
overflow        = fraction of frames with n_i > effective_slots
```

Use the actual per-frame counts. Show accepted-only and accepted-plus-unresolved stress cases. The stress case measures capacity pressure. Unresolved sites remain outside the prediction target. Inspect hidden proposal truncation, frame-wise tails and competition from unmatched queries. Benchmark representative sparse, median and dense matching costs with synthetic coordinates. Estimate memory for attention, features and assignment, avoiding dense Q × 256 × 256 disk masks. Reuse this table to reject infeasible designs before training.

## 7. Make the answer reproducible from saved predictions

Use a new immutable run ID beneath `OUT`. Keep large arrays, raw records, training checkpoints and granular data on scratch. Generate a small portable `reports/sf-bragg-round7/` and matching ZIP with relative paths, compressed aggregate tables, PNGs and a concise Markdown summary. Keep the detailed scientific record separate from the reader summary. Never package private datasets, credentials or legacy outputs.

| Required scratch output or equivalent | Minimum contents |
|---|---|
| `protocol.json`, `manifest/`, `calibration/` | Resolved scientific config, code and environment identity, access ledger, audit provenance, failures, panel assignments, exposure order, counts, frozen calibration tables, units and digests |
| `fits/<arm>/seed-<s>/` | Initial-state digest, progress logs, checkpoints, RNG/cursor, numerical settings, resource measurements and fixed-panel snapshots |
| `references/`, `pairs/` | Site ID, coordinates, eligibility, ambiguity, strength, I/C groups, neighbor and pair IDs, distances, confidence-independent denominators |
| `proposals/`, `matches/` | Frame/seed/arm and candidate IDs, raw and refined coordinates, unchanged logits, suppression graph, fallback, measured statistics, 1 and 2 px matches, ignored/duplicate reasons and distances |
| `scores/`, `diagnostics/` | Family-level sufficient statistics, curve block endpoints, actual cutoffs, score transfer, support, paired bootstrap indices and effects, error transitions, matched controls, query ceilings and all figure source tables |
| `decisions.json`, `branches.json`, `checks.json` | Each question, evidence, effect, interval, safeguards, support, status, skipped reason, limitations, reuse artifact paths and next eligible comparison |
| `accounting/`, `receipts/` | Stage IDs, hashes, job IDs, GPU seconds charged and reserved, memory, timings, attempts, completion and independent verification |

Store sharded, compressed columnar tables with globally stable IDs, offset maps and a schema dictionary. Do not keep every full-resolution feature map. Retain maps for fixed examples and the exact checkpoints and extraction code for future feature replay without refitting. Provide a CPU-only `recount` mode that recomputes scores, alternate tolerances, thresholds, diagnostics and decisions from saved tables. It must require no network inference or access to closed splits.

**Start the summary with answers.** Give one row per question, full names for both methods, numerical effect, uncertainty, denominators and a plain-language conclusion. Distinguish measured results, limitations and proposed tests. Always show unfavorable and unsupported results.

- Include the eligibility waterfall, crystal-system retention, coverage by role, U/Z/F results and differences, training curves, recall vs FP/frame with marked real cutoffs, per-family differences, error-stage counts, close-pair transitions, bright FP vs recall and center-error distributions.
- Show aligned native linear CBED, fixed log CBED, mean `dataPots`, Original and Mixed overlays, and before/after flow arrows at the same crop and scale. Include TP, FN, FP, ignored predictions, unresolved references, calibrated outlines, beam mask and a legend. Avoid hiding faint peaks beneath opaque markers.
- Preselect ordinary cases by hash. Separately choose diagnostic cases with a deterministic rule on primary validation (dense 4 mrad, 2.5–4 px pair, bright FP, weak rescue and regression where present). Label these outcome-selected examples and give eligible counts. Show full frame, enlarged crop, IDs, angle, thickness, view, seed and actual cutoff. No historical test example.
- Include GPU-hours, CPU time, scratch use, forward and end-to-end latency, throughput and peak host/device memory. Verify relative links, ZIP integrity and checksums. Leave HTML generation to ChatGPT.

## 8. Two conditional training-schedule checks

Implement these as resumable options with the same launcher, existing manifest and inference/scoring code. Keep all four main fits and analyses first. Never replace the primary comparison with a favorable extension. Resolve eligibility from a sealed result, write an explicit run/skip decision and estimated incremental cost. No blind sweep.

| Trigger | Comparison and controls |
|---|---|
| Mixed meets the §5 adoption rule and additional valid views exist | **Mixed-wide vs Mixed.** Two seeds, same initialization, slots, orders, U exposures, Z/F counts and update horizon. Only the child choice changes. Cycle through the frozen distinct Z or F list in deterministic depth order per parent and kind. Keep all angles of a depth together. Report actual distinct coverage and parents with one choice. Compare both to Original descriptively. |
| Both recipes are still improving | **Eight-pass Original vs eight-pass Mixed.** Require primary-panel progress-subset Z/F mean weak recall to improve from pass 3 to 4 in both arms and both seeds, with declining held-out total loss over the same interval. If unsupported, mark this trigger unknown. Repeat complete balanced four-pass cycles twice. Restart both arms from the paired initial states with a common eight-pass cosine horizon. A continuation from an already decayed LR answers a different question. |

These are separate secondary studies. The default launch should finish the four fits and all offline analyses. Provide a guarded `extensions` mode that runs only supported, fully paired comparisons fitting the **remaining** cumulative allowance, in table order. It must reuse sealed results and never retrain a completed control. Do not allocate GPUs just to poll for a CPU decision. If a trigger is absent, support is uncertain or the budget is insufficient, report the reason and the additional cost. No extension changes the primary decision.

## 9. Round B routing from actual failures

Implement the **diagnostics, decision logic, configuration records and reusable inputs** for these routes now. Do not start speculative architecture training. Use Mixed as the reference only if adopted, otherwise retain Original. If the result is unresolved, say so. Keep the chosen reference, data policy, seed pairing, evaluation and thresholds fixed for each controlled comparison. Show the largest recoverable losses in percentage points, the plausible benefit after accounting for random proximity, and the visibility and bright-site risks. Mark each route supported, unsupported or unresolved. Recommend at most one smallest next comparison, or none. A diagnostic association does not establish a model benefit.

### Stage 4 · Improve candidate formation

When missing raw peaks or merged pairs persist above the intended benefit threshold, compare one **32 × 32 global self-attention block** inspired by H2-DETR with a parameter-matched convolutional block at that same resolution. Keep high-resolution skip features, decoder, targets, order and optimizer fixed. Declare weak or close-pair recall as the sole primary benefit based on the dominant error. Require distinct candidate coverage and final recall to improve at equal FP cost. If ideal targets already merge most relevant pairs, report the representation limitation before recommending extra context.

### Stage 5 · Improve ranking or reject bright errors

- **Existing candidates rank too low.** Check that the distinct coverage gap could support the intended recall improvement. Freeze the detector and proposal IDs. Compare its original score, an independent per-candidate MLP and a sparse candidate-attention scorer. Reuse `round5/heads.py` R1 and R3 with common local features, logit, allowed measurements and angle, no lattice input. Train the two heads only on reserved head families unseen by the detector. Use identical proposal pools, matched capacity, masked BCE averaged per frame, identical exposure and final rematching after reranking. Compare attention against the MLP to isolate candidate interaction. Assess off-grid true sites and near-node negatives.
- **Bright errors remain actionable.** Use `round5/{mining,loss}.py` for a protected negative-peak test only if sufficient measured-bright FP are eligible. Compare unchanged training, targeted extra finest-grid BCE and a within-frame shuffled control with identical extra weight mass. Use the same parent state at pass 2 and remaining training slots. Mine only detector-training examples. Protect accepted neighborhoods and unresolved sites, mask invalid geometry, detach mining decisions and verify zero effect on protected pixels. Audit training-only eligibility and permutability first. Require the bright improvement versus baseline, favorable direction versus shuffled weight and intact true-bright safeguards. Keep it separate from scorer changes.

### Stage 6 · Movable centers and the diffusion hypothesis

Consider a set detector only if missing **distinct** candidates still dominate, the capacity table supports dense frames and measured implementation costs are feasible. A fixed scorer cannot move or split peaks. Use one high-resolution image encoder with multiscale features and a single list of movable center queries. No parallel Spotiflow detector and no learned box or radius labels.

| ID | Center update | Query self-attention | Purpose |
|---|---|---|---|
| D0 | Ordinary iterative regression | Off, matched feed-forward control | Baseline for interactions |
| D1 | Ordinary iterative regression | On | D1 vs D0 isolates candidate communication |
| D3 | Noisy center denoising | On | D3 vs D1 tests diffusion at equal passes |
| D2 | Noisy center denoising | Off | Only needed for an interaction claim or explicit diffusion control |

- Start with D0/D1. Require competitive weak recall and a concrete residual coverage or localization problem before D3. For a claimed interaction use all four arms and the paired difference `(D3−D2)−(D1−D0)`. Match query budgets, image features, capacity, training slots and **three decoder evaluations** each. Cache image features across passes. Report any memory/compute mismatch.
- Predict confidence logit and continuous center per query. Use Hungarian assignment based on class cost and center distance on matched coordinate scales, distinct from the evaluation matcher. Optimize masked BCE for valid queries and matched-only Smooth L1 on centers. Normalize by valid and matched counts respectively with safe empty cases. Preserve accepted precedence, ignored uncertainty, geometric masks and duplicate penalties. Log overflow and final top-K. Specify assignment units, loss coefficients, empty frames and unresolved handling before fitting.
- A diffusion adaptation must prescribe the normalized coordinate transform, forward noise schedule, time conditioning, noisy-slot padding, clean-center prediction, three reverse steps, boundary behavior and random-seed control. Compare to ordinary refinement with the same number of evaluations. A rendered disk is a display of the center, confidence and calibrated radius. Avoid dense per-query masks and claims of independent size estimation.

### Stage 7 · Subpixel refinement

Use §6.6 first. If center error remains limiting, freeze the detector, proposal locations and confidences. Fit only on reserved families. Compare the unrefined continuous center, a direct two-coordinate residual with Smooth L1 and stereographic flow with componentwise L1, using the same local high-resolution features, capacity and matching identities. Center patches on predictions, never the reference. Track shared anchors, corrections beyond the patch and fallbacks.

For a residual `(dx,dy)` in units of 1 px, `r² = dx²+dy²`, the project order is `(1−r², 2dy, 2dx)/(1+r²)`. Normalize a new vector head safely, guard the inverse near the pole and fall back to the original proposal for invalid or excessive corrections. Keep this distinct from the baseline dense flow implementation. **Defer geodesic loss.** Its local angular scale is `2/(1+r²)` per pixel, so equal angular errors need not mean equal pixel errors. Only if residual analysis identifies a specific failure compare componentwise L1 with chord length and stable `atan2(norm(cross), dot)` angle on identical proposals. Judge all by paired pixel errors, coverage and p90.

## 10. NERSC execution and recovery

**One user command.** Prefer one CPU preparation job, one shared 40 GB A100 job and one CPU postprocessing job. Use `afterok` dependencies, cancel invalid dependencies, and retain receipts so successful stages never need to queue twice. Reuse the site's working Perlmutter settings. Resolve account, constraints, environment and filesystem at the site. Keep full scans, labeling, bootstrapping, large plotting and packaging off the login node and outside the GPU allocation. Use idle CPU cores during inference only if the GPU keeps up.

1. **Preflight and CPU preparation.** Check manifests, permissions and environment. Estimate bytes and time from actual retained counts and a measured sample, including shard expansion, temporary files, proposal tables, masks, compressed output and available scratch quota. At float32 each input plane is 262,144 bytes. Size for actual retained views, without multiplying cache bytes by exposures or seeds. Stop writes before exceeding space. Stream HDF5 stacks, bound worker memory, set BLAS threads appropriately and cache only needed rows. Complete the first eligibility report before GPU work. Stop the chain on an unsafe join, failed parity or invalid protocol. Provide a specific error and preserve safe outputs.
2. **Freeze the protocol.** Hash scientific settings, resolved paths, source snapshot including relevant uncommitted edits, eligible IDs, exclusions, calibration, panel assignments, sampler, model, scoring and decision rules. Check hashes again on workers. Keep runtime-only knobs separate. Do not overwrite or silently reuse a changed run. Use atomic writes, locks and verified receipts.
3. **Measure rather than assume.** Use Round 6 timings only for a prelaunch estimate. Inside the GPU job time 200 representative training updates after warmup, both input paths and representative validation/inference/decode batches. Include I/O, checkpointing and transfer. Use throwaway state, then reset all RNGs, initialization and optimizer state. Profile host cgroup memory, file cache, pinned buffers and peak GPU memory. Keep bounded queues and shard outputs as they finish.
4. **Planning budget.** The provisional 4–6 GPU-hour estimate becomes a **default upper limit of 6 cumulative GPU-hours** for this launcher, including optional schedule checks, with a lower user cap allowed. It is neither an expected runtime nor a request to consume six hours. Use one GPU, a right-sized walltime, measured forecasts plus 20% margin, an exit reserve and minute rounding down. Log total elapsed allocated GPU time including startup, trials, inference, failed and resumed attempts and cleanup. Exclude queue wait and pure CPU allocations. Use a separate persistent Round 7 ledger. Account for running, reserved and previous attempts before submission. Avoid double charging. Fail closed on uncertain prior charges. Never share the Round 6 ledger, reset spent time or auto-requeue.
5. **Protect the comparison.** Forecast all four fits, inference on both validation panels and checkpoint reserve before the first full fit. If needed reduce worker contention, optional repeated profiling and map snapshots first. Never drop a seed, shorten only one fit, change view proportions, choose an easier subset or exceed the cap to force an answer. If the required comparison will not fit, preserve the audit, timings, estimated shortfall and an explicitly exploratory paired alternative. Do not silently substitute a smaller experiment.
6. **Resume.** Check pace and memory periodically. Save every 500 updates and at pass boundaries with model, optimizer, LR position, RNGs, exact sampler cursor, partial metrics and hashes. Keep pass 2 independently. On preemption or resource pressure checkpoint and exit safely. Resume completed fits, inference shards and CPU analyses by verified ID. The same launch command must be idempotent under concurrent calls, failed dependencies and partial submission. Report status, remaining budget and any action required. No open-ended polling on a GPU.
7. Provide `--dry-run`, `status`, CPU-only preflight, `all`, `recount` and guarded `extensions` modes. Show planned allocations, worst-case and expected costs, dependencies, output paths and projected free space. Use a fake scheduler in tests. Avoid any production side effect during dry runs.

## 11. Acceptance tests and handoff

Use small, generated fixtures on CPU. Run existing relevant regression tests too. Separate tests run locally from checks that require production files or CUDA. Do not claim a measurement or pass without running it.

| Test area | Minimum cases that must pass |
|---|---|
| Identity and split | Repeated material IDs, wrong row index, missing angle, extra U directory, two descendants at the same depth, flagged and clean parents in one family, unknown flag, changed audit, path alias, duplicate image, closed-role read trap and worker propagation |
| A8 and calibration | Known mean precision, z at 3 and 5, dip exactly 2, accepted and unresolved ties, beam and border, coarse-mask anchor override, no accepted sites, clipping, raw I/C support, zero controls, known probe area, changed validation distribution cannot affect training constants |
| Paired training | Non-divisible tail, equal slots and LR, one child per type per parent fixed across seeds, 2:1:1 exposures per Mixed slot, balanced passes, correct labels for each child, deterministic resume, same initialization and fresh MS4 step equivalence |
| Decoder | Plateaus, ties, masked stronger neighbor, strict 2 px boundary, two maxima and one merged pair, sign and row/column, known subpixel offsets, long and invalid vectors, fallback, no hidden top-K |
| Evaluation | Competing references, duplicate and one-use unresolved matches, 1 vs 2 px, half-separation boundary, empty frames, unequal family sizes, unequal Z/F counts, tied blocks, zero-FP plateau, unattainable budget/recall, frozen cutoff transfer, support loss, paired seed averaging and whole-family bootstrap |
| Diagnostics | Each error class, flow rescues and assignment switches, chance count/mask equality, photometric matching failures, invalid lattice fit, pair overlap, query overflow, absence of a supported extension and budget refusal |
| Execution | No GPU on CPU-only stages, no test dispatch, cold and resumed miniature pipeline, stale hashes, minute rounding, concurrent launches, lost heartbeat, prior failure, CPU failure, partial dependency chain, zero remaining budget and no submission in dry run |

**Independent checks.** A second small reference implementation should enumerate every whole-score prefix and recompute matches, FP/frame, recall, matched-recall bright errors, pair credit and the primary gain on tiny fixtures. Compare optimized outputs and bootstrap multiplicities to explicit replicated families. Independently recount final published effects and decisions from saved event tables. Verify that independent replay needs neither a model nor the original training process.

Use these arithmetic checks in addition to the code tests.

- If Z improves by 4 points and F by 2, that seed gains 3 points even if Z has ten times the sites. A second seed gain of 1 point gives a primary gain of 2 points, below the useful margin.
- If counts are 1 and 9 and Q = 5, at most 6 of 10 can be detected. Spare queries in one frame cannot cover another.
- A 2.5 px pair requires two distinct matches within 1.25 px each under the 2 px metric. Under the 1 px sensitivity each must be within 1 px.
- If a control has 10 bright FP/frame and the alternative 8.5 at equal overall recall, the relative reduction is 15%. A zero control rate gives an undefined ratio.

**Before returning to Iman**, summarize implemented scope, changed paths, tests and failures, outstanding production checks, data and budget assumptions, expected job count, run locations and any deviations. State explicitly which comparisons run on the default command and which are conditional. Verify the command resolves against the actual checkout and passes non-submitting preflight. End with exactly one copyable production command in this form.

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow/slurm/launch_round7.sh all --gpu-hours 6
```
