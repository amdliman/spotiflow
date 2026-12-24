# Review of the Round 3 plan (A8 labels, close reflections, FCU-Net benchmark)

Reviewed: `Spotiflow_Round_3_A8_and_FCU_Net.md` at commit `395007b`, on 2026-12-24. No code was written and no job was
submitted.

**Verdict: issues found.** The plan is careful and most of it matches the repository. I would not implement it yet. Seven
issues (A1–A7) can change the conclusion or block the run and need your decision. The others are corrections I can make
while implementing.

Numbers marked † are my own quick, read-only measurements on random **validation** frames (360 frames for labels, pairs
and masks; 150 for loss weights). They show the size of an effect and are not results.

## Decisions I need from you

| # | Question | My recommendation |
|---|---|---|
| A1 | How do we read the FCU-Net comparison, given that FCU-Net has almost certainly seen the test materials? | Keep it, label it "in-domain for FCU-Net", and fix the asymmetric reading in advance |
| A2 | Is A8 approved for training and as the only reference? | Approve explicitly, and also score on A7 and by label group |
| A3 | Keep E5 and E6 as defined? | Drop both and use the GPU time for more E3/E4 seeds, or make the weighting much stronger |
| A4 | One unattended chain, or stages? | Three stages with your go/no-go between them |
| A5 | What is the GPU cap? | About 5 GPU-hours for E3 and E4 with three seeds, or about 6–7 for the full plan |
| A6 | What counts as success? | One primary contrast and metric, with a numerical margin |
| A7 | How is FCU-Net run (stochastic or deterministic, CPU or GPU)? | Mean of 5 seeded passes, after its input check passes |

---

## A. Issues that need a decision

### A1. FCU-Net has almost certainly been trained on our test materials (§4)

The plan treats exposure as something to look up, with "unknown" as the fallback. Local evidence is stronger than that:

- Our dataset folder contains the parent library, `1625776961_master_rotation_dataframe.pkl`: 11,425 structures, of which
  5,425 are zone-axis, 5,000 randomly oriented and 1,000 unrotated. The unrotated ones are our dataset.
- **All 170 of our test materials** (and all 87 validation materials) are in it, in both zone-axis and random
  orientations. I checked this by material ID.
- The paper describes the same design: 1,000 crystals, 5 zone axes and 5 random orientations, 1/2/4 mrad, 2–50 nm, giving
  750,000 patterns. About 200,000 training patterns were drawn **at random** from it. That is about 200 per material on
  average, and no split by material is described.

That this file is the paper's library is an inference, but a strong one. The exact training list is not published.

**Consequences.** The planned "verified disjoint" group will be empty. Spotiflow is tested on unseen families while
FCU-Net is tested on familiar materials in a different orientation, so the comparison favors FCU-Net:

- If Spotiflow is equal or better, that is strong evidence for Spotiflow.
- If FCU-Net is better, the cause is ambiguous: a better method, or familiar materials.

**Suggested change.** Write this asymmetric reading into §5 before any result exists. The sentence "If FCU-Net is
consistently as good or better at similar cost, say so" needs this caveat.

### A2. A8 is not yet approved, and using it as the only judge favors E4 (§1, §5)

- `reports/STATUS.md` says the A8 visual review is pending and "No training or scoring with A8 is authorized". The plan
  implies approval but does not record it or the review's outcome.
- E4 is trained with the same rule that scores it, and E3 is not. E4 − E3 therefore measures **agreement with the A8
  rule**. E4 can win even if the added A8 labels are wrong.
- A8 adds many weak labels: 3,742,089 validation peaks against 2,738,484 for A7 (+37%). The "weakest quarter" therefore
  becomes a different, fainter set, so weak recall is not comparable with Round 2.
- Round 2 found that 25% of missed references show no visible disk in `dataMeas`. It recommended settling visibility first.

**Suggested change** (post-processing only, no GPU time):

1. Score E3 and E4 against both A7 and A8.
2. Report recall separately for peaks in both label sets, only in A8, and only in A7.
3. Report recall on lattice-supported peaks (`round2/lattice.py`), which do not depend on either rule.
4. Report weak recall separately for references with a visible disk (`round2/evidence.py`).

### A3. E5 and E6 are too weak to give a clear answer (§3)

- The weights apply only within 1 px of a center, about 11% of the positive-pixel weight†. After the normalization, E5
  redistributes about **1%** of the total heatmap weight and E6 about **2%**†.
- In the Round 2 calibration, the same 1.5× term had a gradient of 0.00009, against 0.0010 for the heatmap loss and 0.0084
  for the flow loss.
- Round 2's E2 already used this 1.5× boost, together with hard negatives and a joint strength loss. Weak recall changed by
  only +0.5 points [−0.0, +1.1].

With two seeds, the likely outcome is "not clearly different", which would not show that weighting is useless.

**Suggested change.** Preferred: drop E5 and E6 and train E3 and E4 with three seeds. Alternative: apply the weight to the
whole positive region of each peak, use a larger ratio (for example 3×), and require a minimum gradient share in the
calibration before training.

### A4. One unattended command removes the decision points (§2, §4, §6)

The plan asks for one command that runs everything, but several steps need judgment first:

- §2 is titled "before spending a training allocation" but defines no result that would stop the training.
- §4 asks to inspect FCU-Net maps for "sensible peak positions". A batch job cannot do that.
- The same chain then opens the test split without your review. This also conflicts with your standing rule to advance one
  stage at a time.

There is also an ordering conflict. §4.5 lets FCU-Net finish later on its own, while §5 requires every model to be locked
before the test split opens. If FCU-Net is late, either Spotiflow waits or FCU-Net is tuned after test results exist.

**Suggested change.** Use three commands, each resumable:

1. **Checks (mostly CPU).** Close-pair decoding, FCU-Net validation test, GPU timing.
2. **Training and validation.** Fits, validation sweeps, the FCU-Net validation sweep, then one shared lock.
3. **Test.** A8 test labels, test predictions, scoring.

If FCU-Net is blocked at step 2, lock it later in a separate file from validation data only, and state that the Spotiflow
test results already existed.

### A5. No GPU cap is given (§3)

The v2 run and Round 2 each had a hard cap of 3 GPU-hours. This plan has none. Round 2 cost about 0.11 GPU-hours per epoch (17 epochs in
1.88 h), and E1 stopped improving after about epoch 5.

| Option | Fits | Epochs each | Estimated GPU-hours |
|---|---|---|---|
| Full plan, two seeds | 8 | 7 | 6.2 |
| Full plan, two seeds | 8 | 5 | 4.4 |
| Full plan under the old 3 h cap | 8 | about 3 | 3 (too short) |
| E3 and E4 only, three seeds | 6 | 7 | 4.6 |

FCU-Net inference and timing are extra. CPU evaluation will also grow: I estimate about 9 hours before FCU-Net, close to the
12-hour limit used so far, so it should be split into parallel jobs.

### A6. There is no numerical success criterion (§5)

"Materially more weak or close peaks" and "without harming overall quality" are not defined. The plan lists five contrasts
and several primary outputs, including weak recall at four FP budgets, so some differences will look significant by chance.

Model selection also works against the goal. IR-AP weights recall by strength, so it rewards strong peaks. Round 2 noted
that strength-weighted scores "barely see faint false alarms".

**Suggested change.**

- Primary contrast for the labels: E4 − E3. Primary contrast for the decision: selected Spotiflow − FCU-Net.
- Primary metric: weak recall at the 50 FP/frame validation cutoff. Everything else is secondary.
- Example margin, for you to set: at least +3 points, a 95% interval above 0, realized FP/frame within 10%, and count AP not
  lower by more than 0.01.
- Select the Spotiflow model by that same metric, with count AP as a guard. Keep IR-AP as a reported score.

### A7. How FCU-Net is run is not settled, and its input is unverified (§4)

Your earlier project `16_ModelComparison` already did much of this work. The plan should start from it:

- **Checkpoint: verified.** The local zip has the size and SHA-256 given in the plan. No download is needed.
- **Dropout is always on.** The released model is random by construction, and py4DSTEM averages 5 passes. A deterministic
  version exists, but it is not equivalent: internal features of single random passes had a cosine of only 0.54–0.83 with it.
- **Input check not passed.** The earlier report ends with `input_contract: UNVERIFIED`. The correct probe beat a wrong probe
  in only 4 of 6 patterns, all at 20 Å. Over 198 patterns, the median correlation with `dataPots` was 0.65 (0.56 at 4 mrad).
  If this is not explained, a poor FCU-Net result could be our own error.
- **No GPU version exists here.** The working environment is CPU-only TensorFlow 2.4.4. Its GPU build needs CUDA 11, and
  Perlmutter's `cudatoolkit` modules start at 12.2. The plan's GPU timing needs a port to the `tensorflow/2.15.0` module or
  a container. I have tested neither.
- **CPU cost.** The deterministic model took 0.69 s per pattern on a login node. For 19,425 validation and test frames that
  is about 4 hours for one pass and 19 hours for five.

**Suggested change.** Primary: mean of 5 seeded passes, as released. Sensitivity: deterministic. Before any scoring, repeat
the wrong-probe test on validation frames at all angles and several thicknesses, and require a clear pass. If a GPU port does
not reproduce the CPU outputs, report CPU timing for both models and drop the GPU comparison.

---

## B. Scientific and technical corrections

**B1. FCU-Net ranking needs a fair score (§4.3, §5).** FCU-Net would be ranked by predicted peak strength, while Spotiflow is
ranked by detection confidence. Weak peaks are then last by construction, which penalizes FCU-Net on the main metric.
Predicted strength also grows with thickness, so one global cutoff favors thick samples. *Fix:* choose on validation among
map height, height relative to the frame maximum, and local contrast.

**B2. NMS radii 1 and 2 px are the same setting (§2, §5).** Two separate local maxima can never be neighboring pixels, so
strict suppression below 2 px removes nothing. The results were identical in 360 of 360 frames†. "2 px" therefore means no
suppression. *Fix:* compare 2 and 3 px only, and keep one test that documents the equality.

**B3. NMS is probably not the main close-pair problem.** On ideal targets, 2 px loses no A8 peak, while 3 px loses 1.8% of
them and breaks about a third of the pairs 2.5–4 px apart†. The target width is therefore not a limit. On E1's real maps,
however, 3 px suppression removed only 1% of the local maxima. In Round 2, 0.4% of weak references were lost to suppression,
against 26% without any local maximum and 53% below the cutoff. *Fix:*
first rescore E1's saved validation maxima against A8. This needs no GPU and shows whether the sweep matters.

**B4. The close-pair bins and tolerance need adjusting (§2, §5).**

- A8 peak pairs closer than 2 px are almost absent: 0.2% of pairs within 5 px†. The rule turns most of them into unresolved
  sites. Synthetic 1 px tests are fine, but real-data bins should start near 2 px.
- With a 2 px tolerance, two detections around **one** peak can count as finding both members of a 2–3 px pair. *Fix:* for
  pairs, use the smaller of 2 px and half the separation as the primary tolerance.

**B5. E4 − E3 also changes the coarse-level training signal (§1, §3).** A7's scattered ignore pixels disable many coarse
blocks, and A8's do not:

| Share of valid pixels† | Level 0 | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| A7 (E3) | 0.93 | 0.81 | 0.42 | 0.38 |
| A8 (E4) | 0.94 | 0.92 | 0.85 | 0.80 |

The plan does say that this contrast combines labels and masks. This shift is large, so it should be reported and the gain
should not be credited to the labels alone.

**B6. D03 and D19 are training cases (§6).** The plan asks for "diverse validation cases including D03 and D19", but both are
in the training split. §2 uses them correctly. *Fix:* label them as training examples and use D07, D14, D15 and D18 for
validation.

**B7. Strength units differ between models.** E3's strength head learns A7 strengths from single maps, E4's learns A8
strengths from the mean map, and FCU-Net predicts map amplitude. The Munshi-style score does not depend on scale, so it can
be compared. Round 2's S_int does depend on scale and should not be used for FCU-Net or for E3 against E4.

**B8. Small points to fix in the text**

- "Resolve overlaps by nearest center" differs from Round 2, which merged overlapping zones. State that this is new.
- Frames with one or two peaks have no weakest quarter under p > 0.75. State that they get weight 1 and do not count in weak
  recall.
- E3 differs from E1 by more than Dice (schedule, seeds, 2 px NMS). Include E1, rescored on A8, as a descriptive row only.
- These test families were already used in an earlier project, in v2 and in Round 2. Even a clear result stays exploratory. If the decision depends on
  it, plan a separate, single use of the reserved families later.

---

## C. Checked and found correct

- Frame counts, the A8 rule, the ignore-mask tie rule and the rank definition match the code and configurations.
- The Round 2 loss code already supports zero Dice, the detached strength head and weight-preserving normalization.
- The A7 and A8 caches, E1 checkpoints and pre-NMS candidate tables are still on scratch.
- The py4DSTEM defaults quoted in the plan (70 peaks, 60 px spacing, 20 px border) are correct and must be bypassed.
- `dataProbe` is one identical, centered image per angle in all 3,000 files, so probe pairing is simple.

## D. Smallest revision that would make the plan ready

1. Record your approval of A8, and add A7 and label-group scoring (A2).
2. Replace E5 and E6 with a third seed, or strengthen them (A3).
3. Split the single command into three stages with one shared lock (A4).
4. State the GPU cap, primary contrasts, primary metric and margin (A5, A6).
5. Fix the FCU-Net policy, require its input check to pass, and state the training overlap (A1, A7).
6. Apply corrections B1–B8.

## Evidence

- Repository: `reports/STATUS.md`, `reports/sf-bragg-round2/REPORT.md`, `reports/sf-bragg-a8/visual_review_data/cases.csv`,
  `configs/`, `src/bragg_spotiflow/`, and the Round 2 `plan.json` in the runs root.
- Earlier FCU-Net work, in `/pscratch/sd/i/iman/5_4DSTEM/16_ModelComparison`: `reports/02_dataset_and_model_audit.md` and
  `results/pilot_alpha_triplets_N200_seed0/fcunet/fcunet_report_2022-04-11.json`.
- Paper: Munshi et al., read as arXiv:2202.00204 because the journal page was unavailable. The published version may differ.
- py4DSTEM: `diskdetection_aiml.py` on the `main` branch, read on 2026-12-24.
