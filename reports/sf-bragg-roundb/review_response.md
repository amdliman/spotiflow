# Round B: answer to the independent review (2026-12-29)

For the PI and the reviewer of `prompts/Spotiflow_Round_B_Review.md`. Every point of the review was checked against the code
and the saved Round A files before anything was changed. **No job was submitted, no GPU time was used and no Round B model
is trained**, so nothing here says whether a method helps.

**Result.** All numbers of the review reproduce and all its code findings are confirmed; they are fixed. Two points need a
qualification (start distribution, recall targets). Four further defects were found and fixed, one of which would have
reset the GPU budget. Every detector that Round B trains, D0 to D3 included, has the angle conditioning (FiLM) and trains it.
The ranking heads R1 and R3 use the frozen detector with its FiLM and an angle embedding of their own.

## Decision of the PI, as implemented

Mixed is the reference of a new exploratory experiment, `sf-bragg-roundb-mixed` (`configs/roundb_mixed.yaml`). Round A keeps
Original; its files are only read and `configs/roundb.yaml` still follows it. The plan records both arms, the rationale, who
chose it, the configuration file and its fingerprint. R2, artificial rotations and lattice assumptions stay excluded: the
configuration check refuses R2, no file of the round rotates an image, and only the evaluation module may import a lattice
fit, for one descriptive table.

## Point by point

| Point of the review | Check | Verdict | What changed |
|---|---|---|---|
| No way to choose Mixed | `parents.py` took the arm from Round A | confirmed | `reference.arm` with its own `experiment_id` and rationale; anything else is refused |
| Routes must follow the arm | both arms computed again (`evidence/routes_check.txt`); the routes of Original equal `branches.json` | confirmed, all ten statuses as in the review | routes, reasons, benefit and suggestion come from the saved tables of the arm in use; status, preflight, dry run, launch, job log and report read the same source |
| Stale artifacts | the code compared only the bright parent (pass 2) with the plan | confirmed | the final checkpoint for D0 to D3, scorers and refiners is compared too; every unit now depends on the outputs of the units before it |
| Feed-forward start differs between the blocks | the two blocks drew it from different random streams | confirmed | the shared part starts from equal values; the mixing parts keep streams of their own |
| Exposures, order, optimizer, passes, seeds | real schedule and a small run on CPU | already correct | tests added: 2 U, 1 Z, 1 F for each of the 16,032 slots in both seeds; same frames in the same order |
| Recall targets come from Original | sealed Round A record: U 51.9%, Z 14.6%, F 5.3% | **partly**: they were already used for every arm | source and targets that are not reached are now named. Mixed and Original reach all three |
| Approval skips the D1 check | with an approval, `closed_stages` returned nothing | confirmed | an approval is a permission only. Missing, stale, failing and passing D1 results are tested in the launcher and in the GPU job, with approval text |
| Practical check against unchanged Mixed | the comparison existed, but nothing combined the two | confirmed | `conclusion`: replacing the reference needs a win over the control and over the reference |
| Site groups, angles, denominators, shared threshold, axes on F | partly missing | confirmed | new tables in the report. On the Round A files they return the published values |
| Bright errors at the operating point | no condition | confirmed | a weak-site gain with more bright errors at 50 false positives per frame is held for review. As the review asks, any increase counts, even one within noise, so "held" means that the PI looks at it, not that the gain is refuted |
| Contrasts between refiners | geodesic against chord and offset were missing | confirmed | added as secondary comparisons; no extra training |
| Near-pole and zero vectors | zero, 1e-20, the far pole, next to it, beyond the limit | no defect | loss and gradients stay finite, unusable corrections fall back to the frozen center; test added |
| Noise levels | the inference inputs have 64, 16 and 4 px, training uses 1 to 64 px | confirmed | comments corrected, levels logged per update and stored with each fit, test added |
| "Folded noise forgets the center" | 62.5% and 15.9% of the draws fall below 64 px, uniform 25.1% | confirmed, the comment was wrong | comment corrected |
| Mismatch of the start distribution | measured on the training labels, limits fixed beforehand | **no material difference**, see below | none |
| D3 against D1 is not denoising alone | also other starts, inputs, times and boundary rule | confirmed | stated in code, report and README |
| "DiffuDETR-inspired" | network, loss, prediction target and schedule differ | confirmed | wording corrected |

**Start distribution.** The single-center argument of the review is right. Over whole frames the effect is small, because
about three quarters of the 2,000 slots are uniform padding. For every view and angle the training inputs at the highest noise
differ from the inference starts by at most 4.3% in edge mass and 0.7% in nearest-neighbor spacing, and their density in an
8 x 8 grid deviates at most 9% from uniform (3.8 to 5.2% for the starts themselves). The limits were 10%, 5% and 10%. The
uniform start stays; it reads no label. Output: `evidence/start_distribution.txt`.

## Found beyond the review, all fixed

1. **The budget followed the experiment ID.** A new ID for Mixed would have started a second record with four fresh GPU-hours.
   All Round B experiments now share `<runs>/sf-bragg-roundb-budget`.
2. **Finished units ignored their inputs.** After a repeated fit, old proposals, scores and an old D1 decision still counted as
   valid, so the denoising gate could open on a stale result.
3. **The jobs did not name their configuration.** They would have read whatever the environment held. The launcher now passes
   the file explicitly.
4. **`set` with an approval ignored an unsupported route.** It now stays closed if the tables show no missing candidates.

## Convergence-angle conditioning

*Corrected after the second review: the first version said that FiLM is the only way the angle enters any network. That
holds for the detectors, not for the ranking heads.*

**Detectors.** log2(angle / 2 mrad) passes a small network and scales and shifts the features at two encoder places and in
the decoder (FiLM). No detector has another angle input.

**Ranking heads R1 and R3.** They get the angle by three routes, all of them the same for both heads: the logit and features of
the frozen detector, which contains FiLM; the measured contrast, whose disk has the size that belongs to the angle; and a
separate learned angle embedding, which the head concatenates with these inputs. So FiLM set to zero would not remove the
angle from them.

| Network | FiLM weights | FiLM trained further | Other angle input | Effect of a wrong angle, seeds 0 / 1 |
|---|---|---|---|---|
| `attention`, `conv` | fresh, identity at the start, like the reference | yes | none | 0.42 / 0.35 |
| D0, D1, D2, D3 | from the Mixed checkpoint of the seed | yes | none | 1.51 to 1.53 / 0.59 to 0.60 |
| `targeted`, `shuffled` | from pass 2 of the reference | yes | none | not measured on real frames |
| R1, R3 | in the frozen detector | no | contrast and learned embedding | not measured |
| Refiners | in the frozen detector | no | none; they read its features, its logit and the image | not measured |

The last column is the root mean square change relative to the logits, on one real training frame per angle. For the context
arms the trained Mixed weights were inserted, since they have none yet; for D0 to D3 the new confidence layer is random. So
it shows that the path is in use, not how much accuracy it brings.

**What the checks with FiLM set to zero covered.** In each case the output became identical for different angles:

| Check | Networks | Output |
|---|---|---|
| Real frames, Mixed weights, both seeds (`evidence/film_check.txt`) | `attention`, `conv` | logit of the finest heatmap |
| The same | D0 to D3 | query confidences of one decoder evaluation from the even grid |
| Unit test on synthetic frames after two updates | `attention`, `conv`, `targeted` | logit of the finest heatmap |
| The same | D0 to D3 | query confidences after all three evaluations |

Not covered: flow, coarser heatmaps, predicted centers, `shuffled`, R1, R3 and the refiners. The same unit test shows for
`attention`, `conv`, `targeted` and D0 to D3 that every FiLM part is in the optimizer, gets a gradient and changes. Apart from
the networks, the decoding of every arm leaves out the direct beam, whose size follows from the angle. No model was changed.

## Second review: status and report (2026-12-29)

`prompts/Spotiflow_Round_B_Reporting_Followup.md` found that `status` printed the first comparison of a stage as its decision, also
with an unfinished or outdated evaluation. Confirmed and fixed; no threshold, rule, model or setting changed, and the
fingerprint of the configuration is the same (`48874c0239a4`).

- **Two statements instead of one.** `status` and `report.md` show the declared comparison with its recommendation, and
  apart from it the saved conclusion: candidate, effective baseline (Mixed), `replace_reference` and the reason.
- **Only current results.** A decision appears only with a valid plan and a current `evaluated-<stage>` receipt. Otherwise
  the stage is `pending` (no evaluation recorded) or `stale` (something behind it changed), without any old
  recommendation. Both outputs take their results from one function, so they cannot disagree.
- **Denoising.** The report asks for the eligibility again instead of reading its old file, and only with a current `set`
  evaluation. The eligibility rules are the same.
- **Tests.** Six new ones: a win over the matched CNN only, a win over both, a missing receipt, a changed upstream output, an
  invalid plan, and the eligibility. Each compares status and report; status must leave every file unchanged. All 124
  Round B tests pass on the CPU.
- **Preflight repeated** without a submission (`evidence/preflight_followup.txt`): Mixed, seeds 0 and 1, the fits `attention`
  and `conv` only, one shared GPU job and one dependent CPU job, no active job, 4.00 of 4 GPU-hours left.

## Tests and preflight

State of commit `62850c8`, on a login node without a GPU. The Round B tests ran on the final code. The others ran before the last edits, which
touched Round B files only:

| Tests | Passed | Not run |
|---|---|---|
| Round B | 118 of 118 (86 before) | |
| Round 7, with its slow chain on a synthetic archive | 187 of 187 | |
| Earlier rounds and A8 labels, with the slow A8 pipeline | 688 | 1 needs its own smoke data, 1 needs a GPU |
| **All 995** | **993** | **2** |

`ruff check` and `bash -n` pass.

**Whole chain on a synthetic archive**, with Mixed as reference while its Round A keeps Original: all six stages trained with
both seeds, inferred, scored, decided and reported. `set` and `diffusion` were first refused by the real rules, although an
approval was given (exit code 76), because the synthetic tables show no missing candidates. To run D0 to D3 as well, that check
was then switched off by a script outside the repository. A second call of the finished `context` job trained nothing. The
numbers of this run mean nothing.

**Known answers.** On the saved Round A scores the new tables return the published values of both arms: visible 64.3 and
84.3%, visible weak 67.1 and 84.4%, bright errors 4.08 and 3.09 at common recall and 4.26 and 7.50 at 50 false positives per
frame, axis share on F 79 to 80% and 22 to 24%.

**Preflight** (`evidence/preflight_context_mixed.txt`): Slurm accepts both requests with `--test-only`; no job exists, nothing
was written and 4.00 of 4 GPU-hours are left.

**Round A unchanged**: the SHA-256 of all 2,743 files under `<runs>/sf-bragg-round7`, taken before the first command and again
at the end, agree. **No test or withheld array was opened** by the real-data checks. They record every file that Python opens:
training arrays, and Round A result files for their checksums (`evidence/real_data_check_mixed.txt`).

**Not tested**: anything on a GPU (speed, memory, repeatability), and the reserved head families on the real archive.

## First experiment and its cost

`attention` against `conv` (stage `context`), two seeds each, four passes, Mixed as reference.

| | |
|---|---|
| Jobs | 2: one shared A100, then one CPU job for scores and decision |
| GPU time | 0.67 h expected, 0.85 h with 20% margin and exit reserve; the job requests 52 minutes |
| Left of the 4 h afterwards | about 3.3 h |
| Basis | Round 7 job 64075300: 0.113 s per update, 4,008 updates per fit. **Assumed:** 10% more for the extra block |

The job first measures speed and memory at full size and starts no fit if the forecast does not fit the balance. Command,
**not approved yet** at that commit; the PI starts every job in person:

```bash
bash /pscratch/sd/i/iman/5_4DSTEM/20_spotiflow_roundb/slurm/launch_roundb.sh all --stages context --config configs/roundb_mixed.yaml --gpu-hours 4
```

## Remaining scientific concerns

1. **The primary endpoint is hard to move and hardly measures visible disks.** Mixed finds 5.0% of the weak Z and F sites at 50
   false positives per frame, so +3 points means 60% more. Only 5,619 of 687,942 measurable weak sites lie above the
   visibility cutoff; finding all of them would add about 0.1 points. A success would mean recovery of sites with
   low or unmeasurable contrast. The precision is sufficient: the Round A interval of this endpoint was 1.1 points wide.
2. **Exploratory only.** Mixed was chosen after the results, on 37 validation families that earlier rounds have seen, with two
   seeds. A gain is a lead for one locked test.
3. **The two blocks differ in more than reach.** Attention also has a position code. A null result excludes this one block at
   32 x 32, not global context.
4. **Nothing can be said about visible weak sites at 4 mrad:** 87 sites on Z and 33 on F, each in 7 families. At the threshold
   of the view Mixed finds about 4 of the 87 and none of the 33.
5. **Mixed gives up weak sites on U** (19.0% against 27.8%) and makes more bright errors at 50 false positives per frame (7.50
   against 4.26), although fewer at common recall (3.09 against 4.08).
6. **The archive holds right-angled crystals almost only.** No claim about low-symmetry or amorphous material is possible.
7. **Open choice before `set`, not before `context`:** the times of the decoder evaluations. [1, 2/3, 1/3], the current value,
   gives inputs of 64, 16 and 4 px; at 4 px 58% of the noisy points are still closest to their own site. [1, 0.5, 0] gives 64,
   8 and 1 px, and 99% at the last step. D0 and D1 use the same clock, so it has to be fixed before them.
