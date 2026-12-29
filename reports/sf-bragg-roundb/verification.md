# Round B: what was checked before any training (2026-12-29)

> This page describes commit `6530815`, the state before the independent review, and is kept as it was. The review, what was
> confirmed and what changed: [review_response.md](review_response.md).

For the independent review of branch `round-b`. No Round B model has been trained, no job was submitted and no GPU time was
used. So this page shows that the code works on a CPU. It says nothing about whether any of the methods helps.

## Where things are

| What | Where |
|---|---|
| Brief | `prompts/Spotiflow_Round_7_Agent_Prompt.md`, Sections 5 to 9 |
| Use and stages | `README.md`, *Round B* |
| Hypotheses, acceptance rules, PI decisions, all concerns | `reports/STATUS.md`, first section |
| Settings | `configs/roundb.yaml`; everything else comes from `configs/round7.yaml` and `configs/round5.yaml` |
| Models | `src/bragg_spotiflow/roundb/`: `context.py` (attention, conv), `setmodel.py`, `setloss.py`, `diffusion.py` (D0 to D3), `refine.py` (offsets and flows), `frozen.py` (scorers R1 and R3), `arms.py` (bright penalty, decoding) |
| Training, jobs, decisions | `training.py`, `work.py`, `evaluate.py`; choices taken from Round A: `parents.py` |
| Launcher | `slurm/launch_roundb.sh`, `slurm/roundb_{cpu,gpu}.sbatch` |
| Round A results | branch `round7-results`, commit `4502c78`, `reports/sf-bragg-round7/`. On `round-b` the Round 7 section of `STATUS.md` still shows the state before that run |

## Tests

On a login node without a GPU, with the code of commit `462738c`; the commit that adds this page changes documentation only.

| Tests | Passed | Not run |
|---|---|---|
| Round B | 86 of 86 | |
| Round 7, quick | 184 of 184 | |
| Round 7, whole chain on a synthetic archive with interruptions (slow) | 3 of 3 | |
| Earlier rounds and A8 labels, quick | 678 of 678 | |
| A8 pipeline, slow | 10 of 10 | |
| First detector version, slow | | 1 skipped: needs its own smoke data; Round B does not use this code |
| Round 2 on CUDA | | 1: needs a GPU |
| **All 963** | **961** | **2** |

`ruff check src tests` and `bash -n` on the Slurm scripts pass.

The slow Round 7 chain failed in the first attempt and passed in the second. Training, scoring and decisions were fine; the
last check of the package refused an absolute path, that of the shared cache with the layout of the official model. Round 7
shortens such paths by the name of the project folder. That works in the folder `20_spotiflow`, because
`20_spotiflow_runs` starts with the same letters, but not in a checkout with another name. Only this synthetic test is
affected; the real Round 7 package holds `<runs>/cache/...`. The code was not changed, because a change would invalidate
the receipts of Round A. In another checkout the test needs a cache path that starts with the project folder:

```bash
SPOTIFLOW_CACHE_DIR=$PWD/../20_spotiflow_runs/cache/spotiflow python -m pytest tests/test_round7_miniature.py   # 20 min
python -m pytest -m "not gpu" tests --ignore tests/test_round7_miniature.py                      # 25 min in one process
```

## Checks against the real Round A

- **Plan and requests.** The launcher accepts the verified Round A and suggests `context`. Slurm accepts both requests with
  `sbatch --test-only`, which creates no job (`evidence/preflight_context.txt`).
- **Models on real frames** (`evidence/real_data_check.py`, output beside it). `conv`, `attention`, D0 and D1 took two CPU
  updates; D0 and D1 started from the real Round A checkpoint. All losses are finite and both arms of a pair start at the same
  loss. Seven tensors of the context models get no gradient: the output head of a fifth grid that the network of Rounds 6
  and 7 carries but does not use.
- **Orientation of false positives** (`evidence/false_positive_axes.py`, output beside it). See concern 1.

## Not tested

- Anything on a GPU: speed, memory, mixed precision, exact repetition. The GPU job measures time and memory first and
  starts no fit if the forecast does not fit the budget.
- The preparation of the reserved head families (`ranking`, `refine`) on the real archive.
- D2, D3, the bright penalty, the scorers and the refiners on real data. They ran on the synthetic archive only.
- The scoring job at full size. Its new coverage step was timed on real tables (about 18 core-seconds per comparison and
  seed).

## Outstanding concerns, most important first

1. **The reference arm is not decided, and it changes every stage.** The declared rule keeps Original, so all arms would
   train on original views (U) only and be judged on zone (Z) and free (F) views. On F views 79 to 80% of the false
   positives of Original line up with the image axes. True sites: 11%, which is chance. Mixed: 22 to 24%. Original seems to
   repeat the orientation it was trained on. Mixed finds 20 points more visible sites on Z and F and has 31% fewer bright
   errors there, but loses 8.7 points of weak recall on U. The implementer recommends Mixed. That would be a
   deviation decided after the result, and the axis check was not declared beforehand. The code has no switch: `parents.py`
   takes the arm from Round A. After the first fit, another arm needs its own `experiment_id`.
2. **The primary endpoint hardly measures visible disks.** Of the weak Z and F sites with a measured contrast, 0.8% lie above
   the visibility cutoff. Finding all of them would add 0.2 to 0.3 points to Original, while adoption needs 3 points. A
   success would have to come from sites whose contrast is below the cutoff or not measurable, that is from context.
   Visible and bright sites are only safeguards.
3. **The data hold right-angled crystals almost only.** All 214 training specimens are cubic, orthorhombic or tetragonal.
   No result can support a claim about low-symmetry, disordered or amorphous material.
4. **One attention block at 32 x 32 is a weak test of H2-DETR.** A null result excludes this block, not global context.
5. **D2 and D3 depend on a comparison that is otherwise only descriptive.** The brief opens them if D1 is competitive with
   the reference, although D1 trains longer. This decides GPU time, not a result.
6. **The published DiffuDETR schedule was replaced.** Its last step still has about 37 px of noise, five times the disk spacing. The
   default is 64 to 1 px; `schedule: cosine` restores the published one.
7. **`ranking` has little data:** 26 reserved families, and Round 5 excluded a useful gain of R3 over R1 with 67.
8. **`refine` is not supported by Round A with Original** (plausible benefit 2.5 and 2.3 points, minimum 3), and `set` is
   unresolved until `context` was tested. Both need `--approve` with a written reason.
9. **Costs per stage use assumed factors** (1.1 for `context`, 1.5 for `bright`, 2.5 for the set detectors) until the GPU
   job has measured them.
10. **Two seeds, 37 validation families that earlier rounds have seen, and up to six comparisons.** A gain is a lead for one
    locked test, not a final result.

## Questions for the reviewer

- Should Round B start from Original (declared rule) or Mixed (reasons in concern 1)?
- Is weak recall on Z and F still the right primary endpoint, or should visible sites or bright errors decide?
- Are D0 to D3 matched closely enough to separate query communication from denoising?
- Is the change to the noise schedule justified?
