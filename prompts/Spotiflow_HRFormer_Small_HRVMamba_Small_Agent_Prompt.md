# Bragg spot detection with Spotiflow, HRFormer-Small and HRVMamba-Small

**Implementation brief for the VS Code coding agent · Iman Ghamarian · Reviewed 30 December 2026**

Build, test and document a three-model comparison for simulated convergent-beam electron diffraction (CBED) on NERSC Perlmutter. Deliver one resumable command for Iman to launch manually. Finish the implementation and the checks you can run without an allocation. Leave all Slurm submissions, GPU allocations and production runs to Iman.

> **Study at a glance**  
> Three independent fits • seed 0 • native rotated zone-axis (Z) and free-orientation (F) frames at 1, 2 and 4 mrad • four heatmap losses and one flow loss.  
> Compare refined recall within 2 px at 50 counted false positives (FP) per frame. Use the same peaks before and after flow to measure what it changes at 2, 1 and 0.5 px.  
> One A100, up to 8 GPU-hours total. Target 18–22 matched passes. If even 10 passes cannot fit, report the measured shortfall and keep both Small architectures intact.

## 1. Scientific question and fixed decisions

**Does replacing the entire Spotiflow U-Net with a full-resolution HRFormer-Small or HRVMamba-Small improve Bragg center detection, especially for weak and closely spaced sites, without increasing bright false detections?** Separate the quality of the initial heatmap peaks from the improvement obtained by applying flow.

| Run key | Feature extractor | Heatmaps | Flow | Initialization |
|---|---|---|---|---|
| `spotiflow` | Project Spotiflow U-Net | Four Spotiflow heads | Spotiflow | Random, seed 0 |
| `hrformer_s` | HRFormer-Small, full resolution | Same four head designs | Same flow design | Random, seed 0 |
| `hrvmamba_s` | HRVMamba-Small, full resolution | Same four head designs | Same flow design | Random, seed 0 |

- Train exactly these three systems independently, end to end. Both new backbones consume the one-channel log-windowed CBED image directly. Remove the U-Net completely from both challengers. Never cascade either model after a U-Net, run a second U-Net to obtain flow, or ensemble predictions.
- **Small is fixed.** Small preserves comparable branch widths and depth across both challengers. The full-resolution stem is a CBED adaptation that protects fine spatial information and increases compute. This study does not establish the optimal size. Exclude Tiny, Nano, Base and reduced-width substitutes, including during timing. If Small exceeds the budget, report the measured shortfall under Section 7. Preserve the requested architecture.
- Keep four supervised heatmap levels, a single full-resolution flow field, convergence-angle FiLM, the native weighted BCE and L1 objective, identical sampling and one training seed. Exclude extra detectors, loss sweeps, query decoders, rerankers, multigrid experiments, pretraining and common warm-up checkpoints.
- The comparison is between three fitted CBED systems. Parameter counts and internal operations differ. Attribute results to the complete tested backbones and adapters. A difference alone cannot establish a causal benefit from attention, recurrence or deformation individually.

**How to read the results.** Compare the raw lists to learn which backbone places peaks more accurately before refinement. Compare each list with its own refined version at a fixed cutoff to isolate the effect of moving the same candidates. Use the refined lists at the same FP rate for the detector choice. All three fits learn flow jointly with heatmaps.

### What to deliver now

Work from [`amdliman/spotiflow` at the reviewed revision](https://github.com/amdliman/spotiflow/tree/bc9f73bfba78c06104a1bf0faad9def69b561538) on `round-b` or a compatible descendant. Inspect local instructions, Git status, branch, environment, jobs and existing results before editing. The expected project checkout is `/pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb`. Verify the actual path.

Create an isolated study, suggested ID `sf-bragg-hr-small-s0-v1`, with a dedicated configuration, package, launch script, outputs, receipts, caches and GPU accounting. A suitable layout is `configs/hr_small.yaml`, `src/bragg_spotiflow/hr_small/` and `slurm/launch_hr_small.sh`. Preserve previous studies, branches, ledgers, checkpoints, held-out permissions and the frozen rotated results. Protect unrelated working changes. Implement in the project’s normal code and test structure. Do not merge to `main` or publish results during development.

Use synthetic fixtures, local CPU tests and non-submitting checks during development. Do not open real validation, historical test, reserved head or withheld arrays during development. Put all GPU-dependent tests and real data processing behind the manual launcher. Distinguish pending hardware checks from completed tests in the handoff.

## 2. Sources and implementation boundaries

| Source | How to use it |
|---|---|
| [Rotated Run 1 protocol](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/reports/sf-bragg-rotated-r4-seed0-records/records/protocol.json) and [configuration](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/configs/rotated.yaml) | Reuse the verified data roles, exclusions, geometry, A8 labels, sampling algorithm, calibration, scoring, figures and checks. Replace the hard-coded study design. |
| [Run 1 report](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/reports/sf-bragg-rotated-r4-seed0/report.md) and [training cost](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/reports/sf-bragg-rotated-r4-seed0/tables/training_cost.csv) | Historical context only. The new reference is the freshly trained U-Net. |
| [HRFormer paper, v3](https://arxiv.org/abs/2110.09408v3), [Small configuration](https://github.com/HRNet/HRFormer/blob/1245b88b5824fbd8cdb358b5ee909a4e537a2ef5/pose/configs/top_down/hrt/coco/hrt_small_coco_256x192.py) and [backbone](https://github.com/HRNet/HRFormer/blob/1245b88b5824fbd8cdb358b5ee909a4e537a2ef5/pose/mmpose/models/backbones/hrt.py) | Check the multibranch architecture, local attention, feed-forward blocks and fusion. |
| [PeymanAudioML backbone](https://github.com/PeymanAudioML/spotiflow/blob/cec6b56e3c1f56fba83af0cda5e733aa865e6466/src/bragg_spotiflow/hrformer.py) and [training script](https://github.com/PeymanAudioML/spotiflow/blob/cec6b56e3c1f56fba83af0cda5e733aa865e6466/launch/a8hrf_fits.py) | Use the full-resolution backbone replacement and output adapter idea. The example fit uses Tiny. Apply the Small configuration and the rotation, FiLM, mask and batch rules in Sections 3–7. |
| [HRVMamba paper, v2](https://arxiv.org/pdf/2410.03174v2), [Small configuration](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/configs/cocofinal/td-hm_hrvmamba_small_8xb32-210e_coco-256x192.py) and [backbone](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/mmpose/models/backbones/hrvmamba.py) | Follow the Small pose backbone for the DVSS blocks and selective scan. Retain the defining deformable operation. |
| [DCNv4](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/DCNv4_op/DCNv4/modules/dcnv4.py), [selective scan](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/mmpose/models/backbones/csms6s_new.py) and [cross scan](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/mmpose/models/backbones/csm_triton_new.py) | Verify tensor contracts, numerical behavior, installed kernel selection and backward passes. |

Pin exact source revisions and record implementation differences. Respect licenses and attribution when reusing code. Prefer small, auditable PyTorch modules and the needed operators. Avoid installing entire pose-estimation training stacks or replacing the working Spotiflow environment. Build extensions from compatible source in an isolated environment or cache. Record exact Python, Spotiflow, PyTorch, CUDA, driver, compiler, GPU and extension versions.

**Check the actual execution path.** The current [four-grid forward path](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round6/network.py) directly calls `model._unet(...)`. Changing `net._backbone` alone is insufficient. Implement a common method such as `features(image, angle)`. Route training, evaluation, progress panels, visualization, checkpoint reloads, timing and inference through the same method. Audit code that assumes U-Net decoder modules, old detector names, shared weights, FCU-Net, queries, multiple seeds or a training fork. The new preparation and launch paths must work without a query-count calculation, a shared detector checkpoint, or FCU-Net weights. Preserve historical behavior for the old launchers.

Before loading real arrays, freeze the three-model specification, data roles, exclusions, endpoints, decision rule, example selection procedure and resource policy. Record the executable code and configuration hashes. The hardware measurements in Section 7 can set only the prespecified runtime choices. Keep new results in a separate namespace even when the model key is `spotiflow`.

## 3. Native rotated data and reference labels

### Data access

Read arrays only from the following archive.

```text
/pscratch/sd/i/iman/1_datasets/simulated_Bragg/rotated_data/ml-ai-4dstem-main-rotated
```

Use [the rotated guard](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/guard.py), census, integrity, arrays and role checks. Resolve paths and validate the catalog before opening arrays, including in workers, calibration, timing, cache reads and resume. Only physically simulated zone-axis (Z) and free-orientation (F) children qualify. The rotated archive also contains unrotated entries. Reject them. Metadata needed for split and exclusion checks is permissible.

- Preserve the family split, parent links, distortion exclusions, descendant exclusions, completeness, registration and duplicate checks. Keep all sibling orientations, depths and angles of a material family together. Run `compare` on detector-training and validation families only. Keep historical test, head and withheld families closed. Reserve independent confirmation for a separate PI decision. Never reuse another study’s authorization.
- Preserve the native 256 × 256 grid, beam origin (128, 128), row/column convention, and aligned 1, 2 and 4 mrad triplets from `probeSemiangle` for the same child and depth. Reject mismatched planes and record all exclusions before comparing models.
- **No artificial rotations, quarter turns, mirrors, flips, random crops, resizing, image warping, synthetic views or test-time augmentation.** No original or mixed training images. Internal feature fusion, attention padding and state-space scan permutations operate on features only.
- Each example contains one `dataMeas` frame and its true semiangle. Reuse the fixed `inputs.log_window` in float32. With `o = 7.55e-5` and `L = 2.02`, it computes `clip(log1p(I/o) / log1p(L/o), 0, 1)`. Check sample tensors against original frame IDs and source digests. No per-frame scaling or extra image processing. Verify the effective input at each first convolution on a fixture, including the U-Net’s `_bg_remover` path. Resolve any unexpected transformation before training.
- No thickness, crystal identity, symmetry, lattice, distance from the transmitted beam, derived disk radius, reference counts, other-angle images, `dataPots` or `dataProbe` as network inputs. Keep geometric masks and evaluation calibration separate from conditioning. Use `dataProbe` only for the established visibility calibration.

### Reconcile the cohort before fitting

| Quantity | Expected value from the rotated protocol |
|---|---:|
| Detector-training families / parents | 210 / 214 |
| Eligible training views / frames | 2,138 / 160,350 |
| Validation families / primary views | 37 / 74 |
| Validation frames | 2,775 Z + 2,775 F = 5,550 |
| Accepted / unresolved validation sites | 3,184,116 / 1,244,992 |
| Depths per primary view / angles per depth | 25 / 3 |
| Training triplets per pass | 5,344 |
| Delivered images per pass / updates at batch 16 | 16,032 / 1,002 |

Compare cohort manifests, frame identities and cache order against the pinned protocol. Reuse the primary `r7-view-v1` ordering and verify the selected child IDs against the hashed Round 7 primary manifest. Investigate discrepancies before training. Never change the cohort to fit the numbers. Rebuild data from guarded native sources if matching cache provenance cannot be established.

Use [the sibling sampler](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/sampler.py). Use the [Round 7 tail rule](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round7/sampler.py) once to drop six of 214 × 25 parent-depth slots. Alternate Z and F with balanced starting phases. Cycle deterministically shuffled eligible siblings within each parent, depth and kind before reuse. Take all three angles of a slot from one child, then apply the same frame permutation across models. Triplets need not occupy adjacent batch positions. The three models start from pass zero and receive exactly the same frame IDs, order, batch partitions and angles in each pass. The sampler keys its shuffle by experiment ID. Use the new ID for all three fits, save expected per-pass hashes before fitting and verify actual delivery including after resume. Expect a different shuffle from the historical run. Report unique frames, distinct children and repeats. A pass samples part of the available pool.

### A8 labels and supervision masks

Reuse [A8](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/a8/rule.py) on the mean of the three aligned `dataPots` planes. Preserve the pinned candidate finder, refinement, smoothing, local 3–7 px ring statistics, one-pixel candidate spacing, angle-specific eligibility and prominence calculation. Never infer references from `dataMeas` or recompute structure factors.

| Reference classification | Exact rule |
|---|---|
| Background | `z < 3` |
| Unresolved by score | `3 ≤ z < 5` |
| Unresolved shoulder | `z ≥ 5` with nearest strictly brighter `z ≥ 5` neighbor at distance ≤ 5 px and dip ≤ 2 |
| Accepted | `z ≥ 5` with no such nearby neighbor or dip > 2 |

Use the existing [target builder](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/targets.py) with the [A8 strict ignore mask](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/a8/rule.py). Protect pixels within 2 px of an eligible unresolved site when it is strictly closer than the nearest accepted site. Retain direct-beam and two-pixel edge exclusions and the accepted-anchor override. For a coarse cell, require **all** underlying fine pixels to be valid, or at least one accepted anchor. Reject any-valid-pixel pooling because it changes supervision near mask boundaries. Unresolved sites supply no positive targets.

## 4. Model architecture

### Common feature and prediction interface

Return feature maps from finest to coarsest in `B,C,H,W` order. The U-Net uses its existing decoder outputs directly. For both new backbones, use separate learned 1 × 1 projections with BatchNorm and ReLU on the four final fused branches, including the 32-to-32 projection at level 0. Count these adapters as part of the backbone. Match the head input shapes exactly.

| Level | Spatial size | Small branch channels | Channels delivered to Spotiflow | Supervised output |
|---|---|---:|---:|---|
| 0 | 256 × 256 | 32 | 32 | One heatmap logit and a three-channel flow vector per pixel |
| 1 | 128 × 128 | 64 | 32 | One heatmap logit per pixel |
| 2 | 64 × 64 | 128 | 64 | One heatmap logit per pixel |
| 3 | 32 × 32 | 256 | 128 | One heatmap logit per pixel |

Use the four corresponding Spotiflow `_post` heads and the original `_flow` module. Supervise exactly four maps even if the baseline exposes an unused fifth map. Keep the same kernels, nonlinearities and channel conventions. Preserve [the project’s forward semantics](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round4/models.py). Remove unused trainable modules from the new wrappers. Keep the four head pairs registered in the same order as their input features.

```python
# Training interface. The project grid loss reads "extra" even for native grids.
import torch

def predict(model, image, alpha_mrad):
    features = model.features(image, alpha_mrad)  # one backbone evaluation
    post = model.net._post
    logits = [post.last_convs[k](post.heads[k](features[k])).float() for k in range(4)]
    field = torch.nn.functional.normalize(model.net._flow(features[0]).float(), dim=1)
    return {"heatmaps": logits, "flow": field, "extra": {}}
```

Heatmap 0 and flow read the **same adapted finest feature tensor** in parallel. Flow never receives heatmap logits, peak locations, ground truth, or a separate U-Net. Levels 1–3 supervise shared features during training. Their logits are neither averaged into level 0 nor used to propose peaks at inference. Distinguish the HR backbones’ internal feature fusion from auxiliary heatmap supervision. For deployment timing, skip the three auxiliary head evaluations in every model. Verify that this yields the same finest logits and flow in evaluation mode as the four-head path.

### Common geometry for both Small backbones

- Use one input channel and two padded 3 × 3 convolutions with 64 channels, **both at stride 1**, each followed by BatchNorm and ReLU. Keep stage 1’s two bottlenecks at 256 × 256 with 64 inner and 256 output channels. A 64 × 64 stem followed by upsampling would lose the native fine branch.
- Use stage module counts `(1, 1, 4, 2)` and two blocks per branch per module. Stage 1 is convolutional. Stages 2, 3 and 4 retain existing branches and add one coarser branch at a time. Widths progress through `(32, 64)`, `(32, 64, 128)` and `(32, 64, 128, 256)`. Return all four branches after the last fusion. Audit for a pose default that returns only the finest branch. Check the executed graph in evaluation mode. Expect seven fusion modules and `2 × (1×2 + 4×3 + 2×4) = 44` branch blocks in stages 2–4, distributed as 14, 14, 12 and 4 by resolution. Count each block once per forward, excluding backward recomputation.
- Fuse every multibranch module. Keep the same-scale path, use 1 × 1 projection and BatchNorm before coarse-to-fine bilinear resizing (`align_corners=False`), and use the reference stride-2 depthwise 3 × 3 and pointwise 1 × 1 paths with BatchNorm for downsampling. Preserve the reference intermediate activations and sum followed by ReLU. Resize directly to the target grid. Repeated 2× interpolation can change the result at 4× and 8×. Check forward and backward alignment on ramps and impulses.
- In each Small model assign DropPath rates linearly from 0 to 0.1 over the 14 successive block positions of stages 2–4. Parallel branches at a given position use the same rate. Use the pinned Small pose defaults for remaining architecture-specific settings. Preserve special initializers when attaching the heads. Document each deliberate adaptation and actual regularization in a paper-to-code table. Exclude image pretraining, pose heads, augmentations, pose losses and test-time flipping.

### HRFormer-Small

Use 7 × 7 non-overlapping local windows with relative position bias, `(1, 2, 4, 8)` heads by branch, 32 channels per head and pre-LayerNorm residual blocks. Follow [the actual transformer block](https://github.com/HRNet/HRFormer/blob/1245b88b5824fbd8cdb358b5ee909a4e537a2ef5/pose/mmpose/models/backbones/modules/transformer_block.py). Its `MlpDWBN` expands 4× with a 1 × 1 convolution, runs a 3 × 3 depthwise convolution **on the reassembled grid**, then projects with 1 × 1. Each convolution has BatchNorm and GELU, including the final projection. Preserve communication across windows. Exclude global attention and shifted windows.

Use [centered window padding](https://github.com/HRNet/HRFormer/blob/1245b88b5824fbd8cdb358b5ee909a4e537a2ef5/pose/mmpose/models/backbones/modules/multihead_isa_attention.py) with the smaller half on top and left for odd padding. Mask padded keys before softmax, then crop to the original coordinates. Record masking as a CBED adaptation to the [reference attention call](https://github.com/HRNet/HRFormer/blob/1245b88b5824fbd8cdb358b5ee909a4e537a2ef5/pose/mmpose/models/backbones/modules/multihead_isa_pool_attention.py). Test all four sizes, corners, partition/merge identity, scaling, relative indexing, no all-masked real queries and agreement with an explicit masked attention calculation. If porting the PeymanAudioML implementation, set `variant="small"` explicitly and apply Section 5.

### HRVMamba-Small

Use the published Small dynamic visual state-space (DVSS) blocks. Match the Small pose configuration and source. Exclude the Nano/Tiny-specific LPU and SE variant.

1. **Local features.** In ESInB use channel-wise LayerNorm at each pixel, split into four channel groups, apply depthwise kernels 3, 5, 7 and 9, concatenate, shuffle channels, apply GELU and add the input. Follow the pre-normalized residual paths for the state-space and MLP sublayers.
2. **Adaptive sampling.** For branch width `C` use `2C` inner channels and `ceil(C/16)` DCNv4 groups. This gives 2, 4, 8 and 16 groups, each with 32 channels. Use 3 × 3 sampling with center included, stride, dilation, padding and offset scale all 1. Preserve the pointwise projections and the learned offsets and unnormalized modulation weights. The [operator wrapper](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/DCNv4_op/DCNv4/functions/dcnv4_func.py) disables softmax. None of these four widths triggers the optional offset depthwise filter. Check the packed output layout and zero initialization of `offset_mask` after all initialization code has run.
3. **State propagation.** Apply SiLU after DCNv4. Use four directional scans with input-dependent state parameters, inverse permutations and the reference sum merge. Set `ssm_d_state=1`, `ssm_ratio=2`, automatic time-step rank, `ssm_init="v0"`, `forward_type="v05_noz"`, MLP ratio 2, GELU, and SSM and MLP dropout 0.1. Verify forward and reverse row and column orders on a non-square fixture. Merging an unmodified four-way scan should give four times the input.
4. **Resolve the DCNv4 interface.** The published backbone passes `[B,H,W,C]` to a call where the bundled module unpacks `[B,L,C]`. Inspect the operator actually imported. For the bundled contract, make the channel-last tensor contiguous, flatten the spatial axes in row-major order to `[B,H*W,C]`, pass `shape=(H,W)` explicitly, then restore the original grid and channel layout. Test both rectangular and square inputs. Avoid inferring geometry from the square root of token count.
5. **Verification.** Compare forward values and input and parameter gradients with independent small reference calculations. Set nonzero modulation and fractional offsets for a test that probes interpolation, boundaries, channel packing and x/y conventions. Zero modulation at initialization can hide incorrect sampling or give zero initial offset gradients. Separately check that real updates train modulation, offsets and the scan. Trace all 44 DVSS blocks and their DCNv4 calls, including 65,536 positions on the finest branch. Record which scan and merge kernels actually run. Detect silent Python fallback. Cache verified shape-specific launch parameters if profiling shows repeated specification searches.

Build from source, excluding committed binaries and build products. The bundled [CUDA backward code](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/DCNv4_op/src/cuda/common.h) uses atomic additions. Repeat a fixed-input backward test with RNG, model state and stochastic layers controlled. Record the maximum discrepancies against a numerical reference and across repeats. Predeclare tolerances by precision. A fixed seed alone cannot guarantee bitwise reproducibility. If necessary, isolate dependencies or use a verified equivalent implementation. If correctness or budget feasibility remains unresolved, stop before production fits and report the blocker. Never substitute ordinary convolution for DCNv4.

## 5. FiLM, normalization and fair initialization

### Convergence angle

Use the existing [angle-only conditioner and FiLM modules](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round4/models.py). Compute `a = log2(alpha_mrad / 2)`, giving −1, 0 and +1 for 1, 2 and 4 mrad. Preserve the 1 → 16 → 32 angle MLP with SiLU and a 32-element zero probe slot, giving a 64-element conditioning vector. For each site, independently project the conditioning vector to channel-wise `gamma` and `beta`. Apply `(1 + gamma) * feature + beta` after normalization and before activation. Zero-initialize each FiLM projection’s weights and bias.

| Site | Spotiflow U-Net | HRFormer-Small and HRVMamba-Small | Channels |
|---|---|---|---:|
| Early full resolution | Last convolutional block of encoder level 0 | Transition into the first 256 × 256 branch before stage 2 | 32 |
| Early half resolution | Last convolutional block of encoder level 1 | Transition into the first 128 × 128 branch before stage 2 | 64 |
| Final full resolution | Last finest decoder block | Final 256 × 256 output adapter before both heads | 32 |

Use exactly three sites per model. Pass the per-image angle explicitly through splits, reordering, checkpoint recomputation and inference. Exclude radius-based conditioning and hooks on every normalization layer. A synthetic test must show the specified angle mapping, exact identity at initialization and correct per-example broadcasting at each site. Inspect gradients of the projections on the first update. The angle MLP can initially receive zero gradient because the projections start at zero. Check the MLP again after a nonzero projection update and test the effect of each site independently.

After fitting, repeat inference once on preselected complete validation-panel triplets using `1 → 2, 2 → 4, 4 → 1` mrad for **FiLM only**. Select a stable-ID subset before seeing results if the panel lacks complete triplets. Hold images, masks, labels, calibration, true evaluation angles and the original validation cutoffs fixed. Report changes in logits, flow, recall and FP/frame against the correctly conditioned panel. Never use the diagnostic to select weights or thresholds. A small effect can be a valid finding if the wiring tests pass.

### Normalization and initialization

- Keep the baseline’s convolutional BatchNorm, including the flow head. Use BatchNorm for the HR convolutional paths where the references use BN or single-GPU SyncBN, including transitions, fusion and output adapters. Preserve native LayerNorm in attention and state-space blocks. Document BatchNorm epsilon and momentum. Exclude unilateral GroupNorm substitutions.
- Use the same actual number of images per forward pass and the same microbatch boundaries across all models. Accumulating gradients to 16 images does not combine their BatchNorm statistics. Test running mean, variance and update counts in training, evaluation, checkpoint reloads and resumed runs. Prevent duplicate BatchNorm updates during activation recomputation. Compare one update and all running buffers against an uncheckpointed copy with identical RNG. Keep training statistics for each microbatch. Never switch BN to evaluation mode to save memory.
- Use one training seed, `0`. Derive documented, independent random streams for model-specific layers, matched components, data order and diagnostics. Initialize corresponding four heatmap heads, flow head, angle encoder and FiLM projections from identical initial tensors with separate storage. Verify hashes before training, including after any global initializer and after profiling. Never share live parameters, gradients, optimizer state or mutable buffers between fits.
- Every backbone and head is trainable from its own initial state. Check optimizer coverage, duplicate parameters, expected gradient paths and independence. Report trainable parameter counts by component, the subset active in deployment and any excluded legacy modules.

## 6. Targets, loss and optimization

### One objective throughout training

Use the project’s native [MS4 loss](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round6/loss.py) and [effective-batch reduction](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round6/training.py) for **every update of all three fits**. All models predict a finest heatmap. The target-only flow override in [the former `MapArm`](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/arms.py) was introduced for the previous comparison with query detectors. Bypass that override here. Pass empty extra targets and `out["extra"] = {}` to `grid_loss`. Use the same level-0 weight for BCE and flow. There is no four-pass fork, optimizer reset or loss change at pass four.

Make the level-0 Gaussian target with `points_to_prob`, `mode="max"`, fixed `sigma=1.0` pixel and accepted subpixel sites. Build levels 1–3 through the existing `multiscale_decimate` function. Build the three-channel stereographic flow target with `points_to_flow` at the same scale. Preserve the project’s Spotiflow 0.6.5 target semantics and channel order `(z′, y′, x′)`. Use the masks in Section 3.

In the equations below, `S` is a raw logit, `Y` is a target, `V` is a valid-pixel mask, `P` is the normalized predicted flow and `T` is its target. The sums and counts cover one entire 16-image effective batch.

```text
N[l] = sum(V[l])
W    = 1 + 10 * indicator(Y[0] >= 0.01 OR stop_gradient(S[0]) >= 0.01)

B[l] = BCEWithLogits(S[l], Y[l], reduction="none")
H[0] = sum(V[0] * W * B[0]) / N[0]
H[l] = sum(V[l] * B[l]) / N[l]                         for l = 1, 2, 3

L_heatmap = H[0] + H[1]/4 + H[2]/16 + H[3]/64
L_flow    = sum_pixels(V[0] * W * sum_channels(abs(P - T))) / (3 * N[0])
L_total   = L_heatmap + L_flow
```

- Apply the threshold to the **raw logit** and target. Weight the entire elementwise BCE by either 1 or 11 at level 0. The `pos_weight` argument of a BCE library function alone would weight only the positive class. Levels 1–3 receive their scale factor once.
- Cast logits and flow-head output to FP32 before normalization or loss calculations as applicable. Run the objective outside autocast. Keep the targets, masks used in arithmetic and reductions in FP32. Divide by valid element counts, never by the sum of pixel weights. Return differentiable zero for an empty denominator. Across microbatches sum numerators using [full effective-batch denominators](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/loss.py). Backpropagate each contribution and take one optimizer step with no further averaging.
- This is spatial weighting. Exclude extra intensity or z weighting, Dice, focal, geodesic, learnable sigma, dilated labels and any losses beyond the four heatmaps and one flow term. Log all four unscaled and scaled BCE terms, flow, total and periodic gradient norms.
- Numerical checks must cover `Y=0, S=-1` giving weight 1, `Y=0, S=0.01` giving 11, `Y=0.01, S=-1` giving 11, and both conditions true still giving 11. Test `Y=0, S=0` giving 1 to catch accidental sigmoid thresholding. Verify zero direct gradient on masked logits and flow outputs. Compare values, gradients and one update to native MS4 on fixed fixtures. Include a background pixel with a high logit and nonzero flow error so a target-only flow weight fails the test. Test unequal mask counts and empty levels. Compare split versus unsplit gradients with BatchNorm statistics and stochastic layers fixed, then test actual train-mode BatchNorm behavior separately.

For every model, follow `GridArm` and apply AdamW to all trainable parameters with `betas=(0.9,0.999)` and weight decay `0.01`. Use the project’s single cosine schedule from `1e-4` at the first update to `1e-6` at the last. Log actual optimizer groups and learning rates. Advance the scheduler once per optimizer update. Set the common horizon before training. Use the final scheduled checkpoint for each model. Progress curves are diagnostic only. No validation-selected epoch, per-model tuning or extra training for the leader.

## 7. Perlmutter execution and budget

**Use one 40 GB A100 at a time and at most 8 GPU-hours (28,800 allocated GPU-seconds) for the whole comparison.** This is a planning ceiling. Check the actual user and project limits, available balance and active allocations before requesting time. Apply the lowest applicable limit. Record study costs separately and honor any shared accounting requirement. Never reset the previous Round B ledger or use a new study ID to bypass a cumulative cap. Include setup, compilation on GPU nodes, diagnostics, profiling, all fits, validation, prediction, latency, interruptions, failures and retries. Track CPU node-hours and queue waits separately.

### Establish feasibility inside the manual launch

1. Prepare guarded data, caches and dependencies on CPU where practical. Reconcile the cohort and calibrate measurements. Use detector-training frames for all hardware decisions, including a typical sample and the 32 most crowded training frames. Keep validation predictions and scores unavailable until settings are locked.
2. Test full-resolution forward, backward and optimizer state for all three models. Check the actual HRVMamba kernels and finite gradients at every scale. For each precision policy choose the largest common physical training batch in `16, 8, 4, 2, 1` with a documented memory reserve. Accumulate `16 / physical_batch` microbatches. Use safe probes and clean up after memory failures. Report the BN limitation if the selected batch is small.
3. Start with the pinned FP32/TF32 settings. If memory or runtime would prevent the target range, also test one common BF16 autocast policy, retaining FP32 master weights, reductions, flow normalization, loss and numerically sensitive scan operations. Check representative outputs, gradients and an update against FP32. Permit checkpointing only with equivalent RNG and BN behavior. Keep strict deterministic settings where supported. Record operator precision and any residual nondeterminism. Reject a policy that fails numerical checks.
4. **Measure inference separately.** The older `round7/predict.py` fixes `BATCH = 32` in its batching and shared-memory logic. Select a common safe prediction batch from `32, 16, 8, 4, 2, 1`. Propagate it to the study’s reader, buffers, workers and panel code. Test incomplete final batches. Verify the same frame IDs and numerical agreement with batch 1. Never pad results with stale rows or drop a frame.
5. For each viable policy under consideration, time five disposable warm-up updates followed by at least 20 synchronized, complete optimizer updates per model, including loading, transfer and accumulation. Time setup, progress panels, diagnostics, prediction, latency tests and checkpoints. Track peak allocated and reserved memory. Account for profiling itself. Restore verified initial weights, buffers, optimizers, RNG and data streams before production.
6. Try **22, 21, …, 10 matched passes**, aiming for 18–22. Keep FP32 if it supports the target range. Otherwise choose the validated policy giving the longest affordable horizon, preferring FP32 on a tie. Use timing and memory only. Freeze precision, batch sizes, pass count and the common learning-rate horizon before the first production update. Flag 10–17 passes as limited training evidence. At 22 passes each model gets 22,044 updates, or 66,132 overall.

```text
updates_per_model = passes * 1002
training_seconds  = updates_per_model * (t_unet + t_hrformer_s + t_hrvmamba_s)
remaining_work    = training_seconds + all remaining measured overhead
```

Here `t` is mean wall time per complete 16-image update. Budget the fixed progress panel of 64 frames per view and angle (384 frames per pass per model), 5,550 final frames per model and the extra FiLM check. Select the panel by `rotated-progress-v1` and record its frame IDs. Both coordinate lists use the same final forward passes. Apply a 20% planning margin to remaining work. Include a 180-second exit reserve per GPU session, setup on later sessions, whole-minute scheduling and 300 seconds left unrequested once. Include elapsed and committed GPU time exactly once. Adapt the [existing planner](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/plan.py) and test boundary cases. Save the measured forecast and the reasons for the selected schedule.

The historical 22-pass U-Net used about 0.72 GPU-hours of training at physical batch 16, including its shared first four passes. The Small adaptations have **no verified A100 timing yet**. Use the measured complete update times for scheduling. As a dimensional check, 18 passes give 18,036 updates per model. Even before overhead and reserves, the sum of the three update times would have to stay below about 1.33 seconds to fit 8 GPU-hours with the 20% margin. If even 10 matched passes cannot fit, exit before production training. If a model cannot fit even one frame, report the memory failure and leave its time estimate undefined. Where measurable, give costs, peak memory, affordable passes and additional hours needed for 10, 18 and 22. Avoid repeated calibration on an unchanged no-fit plan.

### Scheduling and recovery

Adapt [the rotated launcher](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/slurm/launch_rotated.sh). Implement one manual command coordinating CPU preparation, a single GPU phase with automatic resumable sessions if necessary, and CPU scoring, recount and figures. Keep CPU-heavy work off the GPU allocation. Use the eligible short-queue route when available. Check actual Slurm constraints with non-submitting tests. Prefer one GPU session if allowed, else use the minimum feasible number under the chosen queue limits. Avoid one submission per model.

Save atomic recovery state at completed optimizer boundaries every 500 updates, at pass ends and before planned exits. Include weights, BN buffers, optimizer, LR position, RNG states, sample cursor, frame hashes, timing, progress and configuration identity. Check pace at least every 100 updates. If the locked schedule risks overrunning the cap, checkpoint and report the shortfall. Never shorten one fit or declare a winner from incomplete work.

On resume reconcile actual charges with Slurm, including interrupted work. Reject stale state. Resume at the next update following the last **committed** checkpoint. An abrupt failure may require replay of uncommitted work. Roll back partial logs and count that GPU time. Verify no duplicate committed updates, missing frames or duplicate live jobs. A completed rerun should need zero new GPU time.

## 8. Decode once and evaluate before and after flow

Use [the native decoder](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round7/predict.py) and [rotated position rules](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/positions.py). Use `model.eval()` and `torch.inference_mode()` with only the image and true angle. Require exactly one final prediction per validation frame per model. Keep ground truth separate until scoring. Use `rotated.positions.map_table` or its verified equivalent to apply the additional beam/border check.

1. Find 8-connected local maxima in the finest raw logits with the project geometry and tie order. Apply non-maximum suppression once at **strictly less than 2 px** between raw anchors. Keep all survivors with their original scores for ranked curves. Retain the pre-suppression maxima, their stable frame-local IDs and `suppressor_2` on scratch for error analysis. Check the effective path because the legacy general configuration also contains a 3 px setting.
2. Record integer anchor `q = (row, col)`. Read the normalized flow there once. In row/column order use `delta = sigma * (y′, x′) / (1 + z′ + 1e-20)` with `sigma=1` and `q_refined = q + delta`. Follow the native fallback for nonfinite, out-of-grid, beam/border-invalid or longer-than-√2 px corrections. Check the geometry at the rounded moved pixel as in `positions.refine`. Count each fallback reason. Test zero offset, near-pole and invalid vectors against the pinned decoder. Keep the offset status in a separate column from the TP, FP or ignored status.
3. Preserve candidate ID, score, rank, suppression and brightness anchor exactly. Assert identity of those columns before computing metrics. Flow can move a candidate. It cannot create, delete, re-score or re-suppress candidates. Save **six primary prediction lists** comprising raw and refined coordinates for each model. A single table with both coordinates per candidate is sufficient.
4. Rematch each coordinate version independently at inclusive radii **2, 1 and 0.5 px**. Follow [the A8 scorer](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round3/scoring.py). Within a frame, greedily assign ranked candidates to the nearest free accepted reference within the radius, resolving equal distances by the earlier label. Then let remaining candidates claim one free unresolved site each within 2 px, even when scoring a tighter accepted-site radius. Ignore such assignments without credit. Any remaining candidate is an FP. Log ignored predictions separately. Flag duplicate FPs as a subset of FP and never count them twice. Form all subgroups from the same matches.

### Primary endpoint and operating points

**Primary endpoint — refined all-site recall within 2 px at 50 counted false positives per frame, averaged equally over Z and F.** Within each view pool the three angles, divide matched accepted sites by all eligible accepted sites, and divide counted FP by all frames including empty frames. Build separate ranked curves for each view. A budget of 50 is a mean FP rate, never a top-50 detections limit. Compute `R = (R_Z + R_F) / 2`. If either view lacks support, the mean is unavailable. Use the same equal-view rule for guardrails.

| Operating point | Required procedure |
|---|---|
| Matched FP | Include the origin, process complete tied-score blocks, take the last block at each repeated FP rate and interpolate only between bracketing rates at 10, 25 and 50 FP/frame. Mark unreachable points unsupported. |
| Real cutoff | For each model and view maximize refined 2 px validation all-site recall at ≤50 FP/frame. Break ties by fewer FP and then higher cutoff. Apply the identical cutoff to that model’s raw and refined lists at all radii. Report realized rates and integer counts. |
| Equal recall | Freeze the freshly fitted U-Net’s refined validation recall at 50 FP/frame separately for Z and F. Compare total and bright FP/frame at those targets, using first blocks at repeated recall and no extrapolation. |

Matched FP rates can require different score cutoffs before and after flow. Use these curves for comparisons at the same error budget. **Use the real cutoff to isolate coordinate refinement**, because it retains exactly the same candidate IDs at every radius. Report both calculations separately. Show each Z/F × 1/2/4 mrad cell at its own matched rates and at its view’s frozen cutoff. Include strength, density, separation and thickness strata, denominators and sparse-group flags. Thickness is for analysis only.

### What must appear in the comparison

Reuse [the calibrated measurements](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/round5/measure.py), [ranked tables](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/tables.py) and [scorecard](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/scorecard.py). Fit [calibration thresholds](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/calibration.py) once per angle using unique rotated detector-training frames pooled across Z and F. Preserve the fixed pixel sampling and background controls. Verify that inverting the cached log window recovers linear measurements within the project tolerance. Flag clipping or provenance errors. Freeze these scales before validation scoring.

| Quantity | Definition and interpretation |
|---|---|
| Count metrics | TP, FP, FN, ignored and duplicate totals and rates, precision, recall and F1 at real cutoffs. Count AP integrates ordinary count precision against increments of count recall over all score blocks. |
| Weak sites | Use the bottom within-frame quarter of accepted A8 `I_G` strength. For descending zero-based ordinal rank use `p=(rank+0.5)/n` and `p>0.75`. Show all quarters and the top decile. |
| Strength-weighted recall | Use nonnegative A8 peak height above the local ring median in the smoothed mean `dataPots`. Divide matched by total reference strength per positive-strength frame, average within family, then across eligible families. Recompute weights for each scope. |
| IR-AP | Sum count precision times the increment in strength-weighted recall at each complete score block. Keep ordinary precision and FP budgets unweighted. Zero-strength frames still contribute counted predictions. |
| Bright errors and bright true sites | Measure the 3 × 3 mean of linear `dataMeas` at the original candidate anchor or nearest reference pixel. Require all nine valid pixels. Report FP/frame at or above the training 90th and 99th percentiles and true-site recall at the 90th. Preserve ties-to-even rounding. Report undefined counts separately. |
| Visible and visible weak | Compare disk footprint mean with its 2 px rim using the calibrated half-maximum footprint of the median normalized training probe. Require ≥80% valid support in both. Visible contrast must exceed the training background-control 99th percentile. Report visible weak, below-threshold weak and undefined weak separately. |
| Localization and crowding | At real cutoffs show which reference sites flow gains, loses or retains, and which candidates switch references. On identical candidate–reference matches report paired errors before and after flow, with counts, mean Euclidean distance, RMSE, median and 90th percentile. For pairs through 5 px, especially `2.5 ≤ separation < 4`, require two distinct hits within the smaller of the matching radius and half the separation. |
| Cost | Parameters, peak memory, GPU-hours, throughput and synchronized latency with and without decoding at batch 1 and the common inference batch. Use identical frame IDs, warm-up and timing boundaries. Give median and 90th percentile in milliseconds per frame. |

Measured brightness affects diagnostics only. Never alter A8 labels from measured intensity, assign invented reference strengths to false positives or use the adapted Munshi accuracy. A bright FP means unmatched under the chosen A8 rules. It does not prove a physically forbidden reflection.

**Account for missed sites at the real 2 px cutoff.** For each raw false negative, assign the first applicable reason using the same 2 px neighborhood. Check first for absence of an eligible local maximum, then for suppression of all nearby maxima, then for surviving scores below cutoff, and finally for competition with other references. The four counts must sum to raw FN. For the transition to refined results, count reference IDs gained and lost. Check `TP_refined − TP_raw = gained − lost` and `TP + FP + ignored = retained candidate count` in each list. A location change can switch the matched reference without changing TP count.

## 9. Statistical interpretation and decision

Compare **HRFormer-Small minus U-Net**, **HRVMamba-Small minus U-Net**, and **HRVMamba-Small minus HRFormer-Small**. For each radius and each model also compute `flow gain = refined recall − raw recall` at that model’s fixed validation cutoff. Compare these gains between models within the same bootstrap draw. Report matched-FP differences in their own columns. The fixed-cutoff change measures the effect of moving existing candidates. All three detectors learned with flow supervision, so the study cannot measure the effect of removing flow from training.

Use 2,000 paired whole-material-family bootstrap draws with seed 0. Sample 37 validation families with replacement from the original 37, retaining multiplicities, both views, all depths, angles and models together. Recompute denominators, ranked curves and interpolated operating points per draw. Hold real cutoffs, calibration and equal-recall targets fixed. Use pointwise 95% percentile intervals for the exploratory decision. Require at least 1,980 valid paired draws and the existing subgroup support checks. Mark unsupported contrasts unresolved.

As a sensitivity check, use `rotated.decide.simultaneous` for a joint 95% interval set over the three prespecified refined primary contrasts. Report whether the direction is robust to accounting for all three comparisons. Label this separately from the pointwise decision and avoid treating the many diagnostic subgroups as independent confirmation.

Apply the [previous practical decision rule](https://github.com/amdliman/spotiflow/blob/bc9f73bfba78c06104a1bf0faad9def69b561538/src/bragg_spotiflow/rotated/decide.py) to full-precision values. Evaluate these four conditions on refined coordinates, within 2 px, at 50 counted FP/frame, using the mean of Z and F. A useful gain requires all four.

1. Primary mean recall improves by at least **2 percentage points**.
2. The lower 95% bound on that improvement is above zero.
3. Lower bounds for changes in visible-site recall and bright true-site recall (90th percentile) each reach at least **−1 percentage point**.
4. The estimated change in bright FP/frame (90th percentile) is ≤ 0. Report its interval alongside this point-estimate rule.

Show smaller gains, trade-offs, demonstrated losses, excluded useful gains and uncertainty separately. Flag deterioration in weak-site recall, strength recall, IR-AP or bright FP at equal recall. Retain the U-Net if neither challenger qualifies. Prefer the sole qualifier if there is one. If both qualify, apply the same rule to their direct contrast in both directions, reversing interval endpoints correctly. If neither has a clear practical advantage over the other, report both as viable. For deployment prefer the lower median batch-1 latency including decoding, leaving a tie unresolved. Report the numerical leader separately.

State prominently that these are results on previously used simulated validation families from **one training seed**. Intervals cover family sampling conditional on the fitted weights. Training variability and experimental-data generalization remain unknown. If the schedule is limited or the final panel curves are still improving, restrict conclusions to the tested training horizon. Freeze the comparison for any separately authorized future confirmation.

## 10. Acceptance tests and handoff

### Tests required before claiming completion

Use synthetic data and temporary output roots. Make tests fail safely if a synthetic fixture could resolve to a real archive, production ledger or active study. Run existing relevant regression tests alongside the new tests.

| Test | Evidence to provide |
|---|---|
| Backbone and head routing | Trace each backbone once. No U-Net in either challenger. Verify both stride-1 stems, seven fusions, all 44 branch blocks and native finest features. Check four feature/logit shapes, a three-channel unit flow field and the same tensor entering both finest heads. On a nondegenerate fixture, backpropagate level 0 and flow separately into shared features. Verify auxiliary losses reach shared features while perturbing auxiliary logits leaves decoded peaks unchanged. |
| Numerical correctness | Compare the baseline with the original native four-grid path on identical tensors. Run the forward example through `grid_loss` and backward. Check loss and mask fixtures, the three FiLM sites, BN training and evaluation buffers, split batches, checkpoint recomputation and HR-specific operator tests. Overfit a small synthetic point-pattern fixture and discard its state. |
| Data and leakage | Reject unrotated entries, disallowed roles, path escapes, duplicate families across roles, missing angles, corrupt caches and transformed input frames. Test A8 at z = 3 and 5, dip = 2, distance = 5 px, mask precedence and half-pixel rounding. |
| Decoding and scoring | Test a unit vector `(z′, y′, x′) = (0.6, 0.48, −0.64)` at `(30, 50)`. With σ = 1 it must move to `(30.3, 49.6)` before matching. Include invalid flow, equal scores, empty frames, one-use unresolved sites, duplicate FP, exact 0.5/1/2 px boundaries, missing brightness, pairs, unsupported rates and real versus interpolated cutoffs. Changing brightness annotations alone must preserve AP and IR-AP. |
| Metric arithmetic | For two references of strengths 9 and 1 with ranked events hit-9, FP, hit-1, the first two detections give precision 0.5, recall 0.5 and strength recall 0.9. Full AP is 5/6 and IR-AP is 29/30. Inserting an ignored detection must preserve them. Test unequal family sizes, decision boundaries, all three contrasts and reverse signs. |
| Launcher and recovery | Test feasible and no-fit plans, exact time boundaries, lower caps, interrupted fits, stale inputs or weights, replay from the last checkpoint and a completed rerun. Force prediction batches below 32 and an incomplete final batch. Verify three models, six coordinate lists, one training seed and exactly one committed result per frame and model. |
| Independent recount | On CPU, reconstruct scores from saved candidate and reference tables through a separate counting path. Verify identities, masks, raw/refined events, all three radii, operating points, confidence intervals, guardrails and recommendation. A deliberately corrupted fixture must fail. Freeze only after agreement. |

### Outputs after Iman launches the study

Write a short, plain-language Markdown report, machine-readable tables, publication-quality figures, checksums and a run manifest. Keep large data, raw maps, checkpoints, per-candidate records and build products on scratch. Preserve enough information for an independent recount without rerunning a network. No HTML report is required. Save exact identifiers, counts and unrounded thresholds and rates in the machine-readable outputs. Round only displayed results.

- Start with one row per model. Group all-site, weak and visible recall and bright FP/frame at 50 FP/frame together. Identify precision and F1 at the actual cutoff, strength recall at 50, and AP and IR-AP over the full curves. Include latency, memory and training cost in a separate table if needed. Identify the numerical leader and explain whether replacement is justified.
- Show direct paired differences with intervals, the effect of flow at all three radii, six view-by-angle cells, close pairs and errors at equal recall. At real cutoffs count sites uniquely rescued or lost relative to the new U-Net and reconcile missed sites using Section 8.
- Plot per-pass training losses by component and validation-panel recall for the same fixed frames. Show the change near the end and flag undertraining or instability. Plot recall against FP/frame for all, weak and visible sites.
- Preselect examples by stable ID before viewing results. Select the crowded example by reference count with stable tie-breaking. Include both orientations and all three angles. On identical frames show linear and log CBED with TP, FP, FN and ignored detections, all four heatmaps with matched scales, and magnified raw-to-refined displacements. Include a crowded example. For HRVMamba add one small diagnostic showing actual learned sampling locations for a documented layer, branch, group and pixel. Label it as a sampling diagnostic. Do not infer physical causality from it.
- Record the code revision, environment, data and stream digests, selected batch and schedule, actual job IDs, GPU accounting, checkpoint hashes, timing, calibration, fixed cutoffs, draw support and independent recount. Keep historical results separate. Freeze the fitted artifacts and prohibit automatic test access.

### Reply to Iman after implementation

Give a concise **READY FOR MANUAL LAUNCH** or **HOLD** assessment. State files changed, branch and commit if created, tests passed, failed or pending, dependency status and remaining risks. READY means CPU checks passed and the manual launcher can safely test GPU feasibility before spending time on fits. Explicitly mark unrun hardware checks pending. Use HOLD for known unresolved defects. Report the applicable ceiling and which timings remain unmeasured. Never invent a forecast or a result.

Support `status`, `compare --dry-run`, `compare --preflight` and resumable `compare`. The first three must work without submissions, GPU allocation, production writes or reading real arrays. Use synthetic fixtures for local preflight. Only a manual `compare` starts real preparation, the in-allocation GPU checks and the conditional fits. Give Iman one copyable launch line with the verified checkout path, for use inside `tmux`. Print the command and leave it unexecuted.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb && bash slurm/launch_hr_small.sh compare
```

The same command must resume verified unfinished work. Include the location of the compact report and the commands for checking status and resuming. Do not submit jobs, start a GPU allocation, open a test array or authorize confirmation on Iman’s behalf.
