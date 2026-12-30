# Revision 4: GPU time, schedule and training frames

**Result.** With one training seed the likely schedule is **4 shared + 17 further passes** or **4 + 15**: 5.7 GPU-hours expected for Run 1, 6.9
hours with margin and reserve, in two sessions of at most 4 hours. A full Run 2 still fits in every case below. **All hours are estimates.**
The center detectors were never timed on a free production GPU, so the job times every system before its first fit and chooses from these
times alone.

## Budget

Unchanged against revision 3: 28,800 s in total, 2,288 s charged (job 64157938; ledger read again on 2026-12-30, no reservation, no active job),
300 s never requested. Of the remaining 26,212 s the setup (122 s) and the timing phase (300 s) take an estimated 422 s. **25,790 s are left when the job
chooses.**

Later requests are whole minutes. "Needed" holds the 20% margin, 180 s of exit reserve per allocation and the setup of a second session.

## Which schedule fits

The prices are those of [revision 3](../revision3/timing.md); no new measurement was made. `budget.py` uses the code of the job itself, its complete
output is `budget.txt`.

| Prices of ordinary / diffusion / advanced, s per update | Revision 3 | **Chosen** | Further updates per system | All updates | Run 1 expected | Run 1 needed | With full Run 2 | Left |
|---|---|---|---|---|---|---|---|---|
| 0.32 / 0.30 / 0.34, replay scaled | 4 + 8 | **4 + 17** | 17,034 | 72,144 | 5.56 h | 24,538 s | 25,318 s | 472 s |
| 0.35 / 0.35 / 0.40, assumed in `configs/rotated.yaml` | 4 + 7 | **4 + 15** | 15,030 | 64,128 | 5.52 h | 24,358 s | 25,138 s | 652 s |
| 0.46 / 0.43 / 0.49, replay not scaled | 4 + 5 | **4 + 12** | 12,024 | 52,104 | 5.41 h | 23,878 s | 24,658 s | 1,132 s |
| 0.60 / 0.64 / 0.66, cautious replay | 4 + 4 | 4 + 9 | 9,018 | 40,080 | 5.42 h | 23,938 s | 24,718 s | 1,072 s |
| 0.75 / 0.75 / 0.80, much slower | 2 + 3 | 4 + 7 | 7,014 | 32,064 | 5.06 h | 22,378 s | 23,158 s | 2,632 s |

- The hours of Run 1 in this table start after the timing phase; setup and timing add 0.12 h.
- The first three rows are the fixed regression cases of the brief and are tested.
- **Run 2:** about 485 s expected, 762 s with margin and reserve, so 780 s in whole minutes. It never enters a training decision.
- **Both runs together:** about 6.5 of 8.0 GPU-hours expected on the ledger, with everything charged before. The ceiling cannot be passed.

| If the three center detectors cost the same | 4 + 17 up to | 4 + 15 up to | 4 + 12 up to | 4 + 9 up to | 4 + 4 up to | 2 + 3 with Run 2 up to | Nothing fits from |
|---|---|---|---|---|---|---|---|
| 12 s per pass end, assumed | 0.34 s | 0.39 s | 0.50 s | 0.68 s | 1.59 s | 2.17 s | 2.24 s |
| 30 s per pass end | 0.31 s | 0.36 s | 0.47 s | 0.65 s | 1.55 s | 2.12 s | 2.19 s |

## What longer training shows

Every parent has five Z views and, with two exceptions, five F views. The passes alternate between Z and F, so after **10 passes every sibling view was used once** and
the frames repeat. All four systems see the same frames in the same order. `exposure.py` uses the sampler of the study; the complete list is
`exposure.txt`. The preparation of Run 1 computes the same record again and the report states it.

| Schedule | Frames shown per system | Distinct frames | Repeats | How often a frame is shown |
|---|---|---|---|---|
| 4 + 17 | 336,672 | 160,173 | 176,499 | 2 to 3 times |
| 4 + 15 | 304,608 | 160,173 | 144,435 | mostly 2 times |
| 4 + 12 | 256,512 | 160,173 | 96,339 | 1 to 2 times |
| 4 + 8, longest of revision 3 | 192,384 | 160,173 | 32,211 | 1 to 2 times |

So the saved time buys more updates on the same specimens, not more specimens.

## Sessions

One interactive allocation lasts at most four hours. The launcher waits for the final charge of the ended session and starts the next one, which goes on
from the saved state. Such a change costs about 5 min. All likely schedules need two sessions.

## CPU steps

| Step, one CPU node, limit 60 min | Projection | Basis |
|---|---|---|
| Preparation | 10 to 20 min | as in revision 3; the same frames, checks and panels |
| Evaluation of Run 1 | 8 to 18 min | revision 3 projected 10 to 25 min for 17 final lists of 9 models; now 9 lists of 5 models |

- **What shrinks.** Scores, resamples and recount grow with the number of lists. In the rehearsal of revision 3 they took 359 of 552 s. The FCU-Net list (182 s)
  and the report stay as they were.
- **Memory.** About 3 GB per bootstrap process at full size, as before; at most 370 of 512 GB.
- **Scratch.** Up to 60 GB, of which 43.5 GB are prepared inputs. The preparation checks the free space first.

Both steps are projections. Neither was run at full size.

## Reproduce

```bash
export PYTHONPATH=src
python reports/sf-bragg-rotated-preflight/revision4/budget.py          # CPU, some seconds
python reports/sf-bragg-rotated-preflight/revision4/exposure.py        # CPU, half a minute; reads the view table of Round 7
```
