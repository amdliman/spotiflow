# Revision 3: GPU time, budget and schedule

**Result.** The likely schedule is **4 shared + 8 further passes** or **4 + 7**: 5 to 6 GPU-hours expected, about 7 with margin and reserve, in two
sessions of at most 4 hours. **All numbers for a production GPU are estimates.** The center detectors were never timed on a free one. The
job therefore times every system before its first fit and chooses the schedule from these times alone.

## Budget

| Item | Seconds | Hours |
|---|---|---|
| Ceiling of the study on the Round B ledger, both runs | 28,800 | 8.00 |
| Charged so far (job 64157938; ledger read again on 2026-12-29, no reservation, no active job) | 2,288 | 0.64 |
| Never requested | 300 | 0.08 |
| **Available for both runs** | **26,212** | **7.28** |
| Setup and timing of the first session, estimate | 422 | 0.12 |
| Left when the job chooses its schedule | 25,790 | 7.16 |
| Run 2 with margin and reserve, all five systems, 9,000 frames | 1,030 | 0.29 |

## Price of an update

Batch 16, 2,000 queries, real rotated training frames, shared login GPU (A100-PCIE-40GB). Another program used that GPU all the time.
`as_run/price.py` therefore rebuilds the undisturbed time: every GPU operation and every stretch of CPU work gets its shortest duration
over 8 repeats, and the sequence is replayed. The method and its limits are described in `../timing_and_budget.md`.

| System | Revision 2, no flow head | **Revision 3, with flow head** | Cautious replay (25% quantile) | Estimate for production |
|---|---|---|---|---|
| Spotiflow | 0.150 s | 0.164 s | 0.291 s | 0.113 s, measured in Round 7 (job 64075300) |
| Ordinary DETR | 0.396 s | **0.460 s** | 0.596 s | 0.32 to 0.35 s |
| DiffuDETR-inspired | 0.405 s | **0.428 s** | 0.638 s | 0.30 to 0.32 s |
| DiffuDINO-inspired | 0.465 s | **0.490 s** | 0.660 s | 0.34 to 0.37 s |

- **Scaling.** The production GPU is faster. The factor is 0.113 / 0.164 or, with the Spotiflow time of revision 2, 0.113 / 0.150. That gives the range.
- **Uncertainty.** One price is uncertain by some 20%: the diffusion detector does more work than the ordinary one and still came out cheaper.
- **What the flow head costs.** Between 0.02 and 0.06 s per update, about as much as this uncertainty.

## Which schedule fits

`budget.py` uses the forecast code of the job. GPU-hours after the timing phase, expected / with 20% margin, exit reserve and the setup
of a second session. Complete output: `budget.txt`.

| Prices of the three center detectors | 4 + 8 | 4 + 7 | 4 + 5 | 4 + 4 | 2 + 3 | Chosen |
|---|---|---|---|---|---|---|
| 0.32 / 0.30 / 0.34 s, replay scaled | 5.5 / 6.7 | 4.8 / 6.0 | 3.6 / 4.5 | 3.0 / 3.6 | 2.2 / 2.7 | **4 + 8** |
| 0.35 / 0.35 / 0.40 s, assumed in `configs/rotated.yaml` | 6.1 / 7.4 | 5.4 / 6.6 | 4.0 / 4.9 | 3.3 / 4.1 | 2.4 / 3.0 | **4 + 7** |
| 0.46 / 0.43 / 0.49 s, replay not scaled | 7.3 / 9.0 | 6.5 / 8.0 | 4.8 / 5.9 | 3.9 / 4.8 | 2.9 / 3.5 | 4 + 5 |
| 0.60 / 0.64 / 0.66 s, cautious replay | 9.7 / 11.8 | 8.5 / 10.4 | 6.2 / 7.6 | 5.1 / 6.2 | 3.8 / 4.7 | 4 + 4 |
| 0.75 / 0.75 / 0.80 s, much slower | 11.4 / 14.0 | 10.1 / 12.4 | 7.3 / 9.0 | 6.0 / 7.3 | 4.5 / 5.5 | 2 + 3 |

In every row Run 2 is still covered. If the three detectors cost the same, the choice changes at these prices:

| End of a pass | 4 + 8 up to | 4 + 7 up to | 4 + 6 up to | 4 + 5 up to | 4 + 4 up to | 2 + 4 up to | 2 + 3 with Run 2 up to | Nothing fits from |
|---|---|---|---|---|---|---|---|---|
| 12 s (assumed) | 0.34 s | 0.39 s | 0.47 s | 0.57 s | 0.73 s | 0.75 s | 1.01 s | 1.07 s |
| 30 s | 0.30 s | 0.36 s | 0.43 s | 0.53 s | 0.68 s | 0.70 s | 0.96 s | 1.02 s |

## Updates per schedule

1,002 updates per pass (214 × 25 slots of three angles, batch 16), two seeds, one shared and four further fits per seed:

| 4 + 8 | 4 + 7 | 4 + 6 | 4 + 5 | 4 + 4 | 2 + 4 | 2 + 3 |
|---|---|---|---|---|---|---|
| 72,144 | 64,128 | 56,112 | 48,096 | 40,080 | 36,072 | 28,056 |

2 + 4 and 2 + 3 are marked as limited training evidence in the plan and in the report.

## Sessions

An interactive allocation lasts at most four hours. If the schedule needs more, the launcher waits for the final charge of the ended
session and starts the next one, which goes on from the saved state. A second session costs its setup and exit reserve, about 5 min.

## What the job measures before it chooses

The timing phase ran on real training frames in the rehearsal (six training parents, 1,500 queries, full network). The shared GPU made
everything about four times slower, so only the proportions and the memory mean something.

| Seconds on the shared GPU | Shared fit | Spotiflow | Ordinary | Diffusion | Contrastive |
|---|---|---|---|---|---|
| Update, mean of 20 | 0.488 | 0.487 | 1.885 | 2.006 | 2.082 |
| Update, 90% quantile / slowest | 0.493 / 0.494 | 0.492 / 0.494 | 1.965 / 2.190 | 2.064 / 2.310 | 2.085 / 2.141 |
| Update on the most crowded frames | 0.491 | 0.494 | 2.110 | 2.022 | 2.101 |
| Measuring the gradient norms, every 250 updates | – | 0.549 | 0.870 | 0.949 | 1.293 |
| of an update: flow head forward / flow backward | 0.026 / 0.269 | 0.026 / 0.269 | 0.026 / 0.272 | 0.026 / 0.274 | 0.026 / 0.271 |
| of an update: matching after the decoder | – | – | 0.661 | 0.659 | 0.664 |
| of an update: contrastive task forward / backward | – | – | – | – | 0.037 / 0.316 |
| End of a pass with checkpoints, × 1.25 | 5.0 | 4.7 | 12.6 | 12.8 | 13.1 |
| Predicted frame | – | 0.0098 | 0.0169 | 0.0177 | 0.0180 |
| Peak GPU memory, allocated / reserved, GB | 7.0 / 7.4 | 7.0 / 8.7 | 11.2 / 12.2 | 11.2 / 12.2 | 11.2 / 12.3 |

- The backward passes are timed one loss at a time. Each runs through the whole U-Net, so they add up to more than one update.
- FCU-Net: 0.041 s per frame. With 2,000 queries the peak was 11.5 GB; the production GPU has 40 GB.
- The phase took 476 s here. The forecast assumes 300 s in production; the time counts against the budget.
- Beside the prices the record holds the median, the slow values and the parts. The only allowance is the factor 1.25 on the end of a pass.

## CPU steps

**Projection.** Preparation 10 to 20 min, evaluation 10 to 25 min, each on one CPU node with a limit of 60 min. Both keep finished parts, so a
step that hits the limit goes on where it stopped. Neither was run at full size.

| Step in the rehearsal, 8 processes on a login node | Seconds | Grows with |
|---|---|---|
| Preparation: integrity / labels / inputs | 11 / 46 / 2 | frames: 2,700 here, 166,050 at full size |
| Preparation: calibration / references | 3 / 2 | frames |
| Preparation: FCU-Net input checks on training frames | 172 | panel frames: 6 here in one process, 36 on a node with one process per 8 threads |
| Evaluation: FCU-Net list | 182 | validation frames: 450 here, 5,550 at full size |
| Evaluation: scores of 9 lists | 107 | validation frames |
| Evaluation: resamples and decisions | 36 | validation frames, draws (200 here, 2,000 at full size) |
| Evaluation: recount | 216 | validation frames, draws |
| Evaluation: manifest and report | 11 | – |

- **Recount.** At 2,000 draws its first version would have spent some 74,000 CPU-seconds on repeated values. It now drops the end of each ranking
  that no draw can reach, which leaves about 6,000, plus some 13,000 for the matching. Old and new values are bit-identical in 18 rankings of the
  rehearsal. The final version also agrees with the report on all 17 rehearsal lists (242 s with 6 processes, other tests running beside it).
- **Memory.** One bootstrap process needed 1.6 GB at 450 frames and 2.0 GB at four times the frames with 2,000 draws. That gives about 3 GB at full
  size, or at most 370 GB for 128 processes; a CPU node has 512 GB.
- **Scratch.** About 55 to 60 GB, of which 43.5 GB are prepared inputs. The preparation starts only with 60 GB free beyond the inputs.

## Reproduce

The scripts write only below `S`.

```bash
export PYTHONPATH=src S=/some/scratch
python reports/sf-bragg-rotated-preflight/revision3/budget.py                         # CPU, some seconds
python reports/sf-bragg-rotated-preflight/revision3/rehearsal.py prep                 # CPU; then `gpu 0.33`, then `post`
CHUNK=16 python reports/sf-bragg-rotated-preflight/as_run/price.py 0.33 8 2000        # GPU, after `prep`
```
