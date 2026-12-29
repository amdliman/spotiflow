# Spotiflow Round B review and implementation handoff

**Recommendation to the PI** — Use Mixed for a new exploratory Round B. Prepare only the first comparison between the attention block and the convolution block. Leave submission to the PI. Do not merge, launch jobs, open held-out data or change the Round A record.

Reviewed [Round B code](https://github.com/amdliman/spotiflow/tree/6530815c670823ccaa550c88187ea145837dc139) and [Round A evidence](https://github.com/amdliman/spotiflow/tree/4502c78c7c99762ce5bfe00b966dc8d410be03d9/reports/sf-bragg-round7). The following changes are recommendations for the branch after PI agreement.

## 1. Keep the two decisions separate

- **Round A keeps Original under the declared rule.** Mixed gained 1.4 percentage points on weak sites in zone and free views. The 95% family interval was +0.8 to +1.9 points, below the required +3. Original-view weak recall fell 8.7 points.
- **Round B should test Mixed** because its training includes the native orientations where the new detector will be judged. Its schedule uses two original views (U), one zone view (Z) and one free view (F) per matched slot across four passes. Mixed reduced the observed axis alignment of false detections on F. That check was retrospective. This is a change decided after inspecting validation results.
- **Keep the label definition fixed.** A8 reference sites come from dataPots. Measured brightness and visibility from dataMeas describe subgroups, never a reason to create, move or remove a reference. Use the existing detector input and angle conditioning. No artificial rotations, lattice scoring (R2), symmetry assumptions or extra detector ensemble.

## 2. Implement and test before the first run

| Code to check | Required behavior |
|---|---|
| [Reference selection](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/roundb/parents.py#L110-L178) | Preserve the default Round A selection. Add an explicit Mixed option in a new Round B configuration with a distinct experiment ID, rationale and configuration fingerprint. Record both the original decision and the effective arm. Preserve the cumulative 4 GPU-hour limit across attempts. |
| [Route calculation](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/round7/routing.py#L165-L293) | Reuse the read-only Round A tables for the selected arm. Recompute routes, reasons, primary benefit and automatic suggestion in Round B. A change to the checkpoint name alone leaves stale decisions. Verify status, dry run, launch, resume and report agree. |
| [Training](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/roundb/training.py#L80-L94) | Both context arms start fresh. Check shared U-Net tensors and initial outputs, then identical Mixed exposures, order, optimizer, passes and seeds 0 and 1. Match the shared feed-forward initialization across block types. Later use the matching Mixed checkpoint, proposals and scores wherever required. Refuse stale artifacts. |
| [Scoring](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/roundb/evaluate.py#L392-L421) | Keep Round A’s frozen overall-recall targets for historical comparisons. These came from Original. Use them consistently for every model, including Mixed. Label the target source. If adding a Mixed operating point, calculate both sides from events under one new target and store the results separately. Report unreachable targets. |
| [Stage eligibility](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/roundb/work.py#L110-L123) | The same unresolved route is used for set and diffusion. Without approval, resolution rejects diffusion. With approval, the current code skips the D1 check. Separate permission to run a stage from evidence that D1 qualified. Always require a verified eligible D1 result before diffusion. Test both launcher and GPU worker with missing, stale, failing and passing D1 results, including approval text. |

**Reproduction check.** Using the saved aggregate tables and the existing route functions, I obtained the following statuses. These describe eligibility for testing. No model improvement is implied.

| Route | Original | Mixed |
|---|---|---|
| Candidate formation | Supported, first | Supported, first |
| Candidate ranking | Supported | Supported |
| Bright-error training | Supported | Supported |
| Ordinary set detector | Unresolved | Unresolved |
| Subpixel correction | Unsupported | Supported |

The localization screen uses the gap in recall between 2 px and 1 px matching. With Mixed this was 3.41 and 3.31 points across seeds, compared with 2.55 and 2.31 for Original. The 3-point screen says there is room to investigate. It does not predict the attainable reduction in center error.

## 3. First experiment and decision

**Question** — Does access to distant parts of the pattern help the detector propose and recover weak A8 sites?

- Compare a single global attention block at 32 × 32 with two local 3 × 3 convolutions of nearly equal parameter count at the same level. Preserve high-resolution skip features, heatmap and flow heads, the loss and training budget. The attention block also has an explicit position code. Report this as a comparison of the two blocks. A null result would apply only to this design.
- **Primary comparison** — Attention minus matched convolution. Keep all weak A8 recall at 50 counted false detections per frame, matched within 2 px, averaged equally over Z and F. Retain the original +3 percentage point minimum, both seeds favorable, 95% lower bound above zero and 2,000 paired family draws. Keep existing safeguards, trade-off checks and the requirement for improved distinct coverage at equal candidate counts.
- **Practical check** — Compare both blocks with unchanged Mixed. A win against a worse convolution block alone cannot justify replacing Mixed. Report visible, visible-weak, below-cutoff weak, unmeasurable weak and true-bright recall. Keep U separate. Show 1, 2 and 4 mrad separately with denominators, family counts and a shared-threshold sensitivity. Check axes descriptively on F.
- **Interpretation** — Only 5,619 of 687,942 weak Z/F sites with measurable contrast exceeded the cutoff. Another 107,316 lacked measurable contrast. A primary gain mainly tests recovery of low-contrast or unmeasurable labels. It cannot by itself establish an improvement in visibly weak disk detection. Of the 5,619 visible weak sites, 5,180 were at 1 mrad, 319 at 2 and 120 at 4. A pooled visible-weak metric would be dominated by 1 mrad.
- **Bright errors** — Report bright false detections per frame at the same overall recall and at the same total false-positive budget. Hold any apparent win for review if it worsens bright errors at the intended operating point. In Round A the two comparisons went in opposite directions.

| Round A validation on Z/F, averaged over seeds and views | Original | Mixed |
|---|---:|---:|
| All visible recall at 50 total FP/frame | 64.3% | 84.3% |
| Visible weak recall at 50 total FP/frame | 67.1% | 84.4% |
| Bright false detections/frame at equal overall recall | 4.08 | 3.09 |
| Bright false detections/frame at 50 total FP/frame | 4.26 | 7.50 |

## 4. Later stages, conditional on results and budget

- **Ranking.** In Mixed, 554 of 898 and 574 of 904 missed visible weak sites had a nearby candidate below the cutoff on the Z/F primary panel. These are integer counts at the complete-score prefix. This motivates checking ranking, especially if attention improves coverage without improving detection. Compare the unchanged score, independent scorer R1 and neighbor-aware scorer R3 on identical frozen candidates. A nearby candidate may be a coincidence. Verify distinct coverage and chance controls first.
- **Refinement.** Freeze Mixed proposals and confidences. Compare uncorrected centers, direct offsets, stereographic L1, chord and geodesic loss on the same pairs. Keep the prespecified primary. Add direct paired geodesic versus chord and geodesic versus offset contrasts from saved outputs. No extra training is needed for those contrasts. Report median and 90th-percentile pixel errors, invalid corrections and rematched 1/2 px recall. Verify the near-pole and zero-vector cases.
- **Bright penalty.** Proceed only after the training-panel eligibility audit. Compare the targeted penalty with unchanged Mixed and shuffled weights. Require the declared 15% reduction in bright errors at common recall and the existing safeguards.
- **Set detector.** Require evidence that distinct candidates remain missing, explicit PI approval and measured memory and speed. The automatic rule selects 2,000 slots per frame, with one Bragg class. Unresolved sites enter only the capacity stress test and ignore policy. Each query predicts confidence and center. Nominal radius comes from probe calibration. Start D0 and D1 from the same seed’s trained Mixed encoder and fine-tune. The reference comparison is descriptive because the set detectors train longer.

## 5. Resolve before any diffusion run

1. **Interpret the comparisons correctly.** D1 versus D0 and D3 versus D2 test query communication within their respective designs. D3 versus D1 also changes starting positions, training inputs, time schedule and boundary handling. Describe the combined effect. A denoising-only claim would require a control that matches the other changes. Do not add an expensive control by default.
2. **Correct the noise description.** The [configuration](https://github.com/amdliman/spotiflow/blob/6530815/configs/roundb.yaml#L61-L66) and [noise function](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/roundb/diffusion.py#L70-L102) specify a 1–64 px training range. The three inference calls use nominal input scales of 64, 16 and 4 px, then return the predicted clean centers. Those scales do not measure residual errors. Log and unit-test the actual levels. If a 1 px final input is intended, times [1, 0.5, 0] yield 64, 8 and 1. Freeze the timing choice before D0/D1 because they also use it.
3. **Check the initial distribution.** The [uniform start](https://github.com/amdliman/spotiflow/blob/6530815/src/bragg_spotiflow/roundb/diffusion.py#L145-L162) is an assumption. At the maximum pixel noise, the clean coefficient is still one. Reflected noise need not erase the original center. In a 1D numerical check, the chance of falling below 64 px was about 62% for a clean center at 32 px and 16% at 127.5 px. A uniform start gives 25%. This disproves guaranteed independence. The actual aggregate mismatch on the archive remains unknown. Check terminal training samples against inference starts on training frames, including spatial density, edge mass and nearest-neighbor spacing after padding. Resolve material differences without label access at inference.
4. **Describe this as DiffuDETR-inspired.** The [authors’ method](https://mbadran2000.github.io/DiffuDETR/) uses a Gaussian starting distribution. A continuous cosine option alone does not establish reproduction. Avoid interpreting a nominal last input scale as a measured localization error.

## 6. Return to the PI

- Run CPU regression tests, a Mixed data check and a no-submission forecast for the context stage. Confirm both arms see 2 U, 1 Z and 1 F per slot across four passes and that the paired initial outputs agree. Verify the Round A checksums remain unchanged and that no test or withheld arrays were accessed.
- Return the changed files, test results, reference and routes, time estimate with margin, expected job count and one exact launch command. Do not submit. Keep the full-size timing and memory check inside the first authorized GPU allocation.
- Results remain exploratory on reused validation families. The training archive cannot establish generalization to low-symmetry or amorphous material.

**Review scope** — Source inspection, checksum verification of 12 published Round A tables, recomputation of both route decisions, an isolated approval-path check with simulated dependencies and numerical noise checks. The full test suite, NERSC archive and GPU training were outside this review. [Round A tables](https://github.com/amdliman/spotiflow/tree/4502c78/reports/sf-bragg-round7/tables) · [Round B verification](https://github.com/amdliman/spotiflow/blob/6530815/reports/sf-bragg-roundb/verification.md) · [Original brief](https://github.com/amdliman/spotiflow/blob/6530815/prompts/Spotiflow_Round_7_Agent_Prompt.md#L324-L356)
