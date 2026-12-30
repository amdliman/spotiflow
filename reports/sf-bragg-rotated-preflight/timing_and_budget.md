# GPU time: measurements and budget

> **Written for revision 2** (4 GPU-hours, center detectors without a flow head). Current numbers: `revision3/timing.md`.

**Result.** The likely schedule is 2 shared + 3 further passes: 2.3 GPU-hours expected, 2.8 with margin and reserve. 3.36 of 4 GPU-hours are
left, so Run 2 (0.20, with margin 0.29) still fits. **No center detector was ever timed on a free production GPU.** The forecast rests on
a reconstruction on a shared login GPU, scaled with Spotiflow. Therefore the GPU job times every system before its first fit, chooses the
schedule from these times alone, and stops after about 0.1 h (exit code 76) if none fits.

## Price of an update

Batch 16, 2,000 queries, real rotated training frames.

| System | First version of this study | Final code | Final / Spotiflow | Estimate for production |
|---|---|---|---|---|
| Spotiflow | 0.157 s | 0.150 s | 1 | 0.117 s (see below) |
| Ordinary DETR | 0.860 s | 0.396 s | 2.6 | 0.31 s |
| DiffuDETR-inspired | 0.804 s | 0.405 s | 2.7 | 0.32 s |
| DiffuDINO-inspired | not measured | 0.465 s | 3.1 | 0.36 s |

All runs, also the ones between: `price_log.txt`.

**Method** (`as_run/price.py`). Another program used the login GPU (A100-PCIE-40GB) all the time, so the wall time of an update is three to five times too
long and varies. Instead:

1. The same update runs 8 to 20 times under the PyTorch profiler, which records every GPU operation and every CUDA call of the CPU.
2. Every GPU operation gets its shortest duration over the repeats. So does every stretch of CPU work between two calls.
3. The sequence is replayed: the CPU issues the work, the GPU does it in order, and a synchronization waits. With parallel matching,
   the loss waits for the costs plus 20 ms.
4. Operations longer than the time slice of a shared GPU never run undisturbed. For the later runs the longest ones were split into 16
   pieces (`CHUNK=16`), for the measurement only.

**How reliable is it?**

- The same Spotiflow code gave 0.150 to 0.211 s in five runs. A single price is therefore uncertain by some 20%.
- The replay with the 25% quantile instead of the minimum is 0.55, 0.55 and 0.62 s for the center detectors. That is a cautious upper estimate.
- Scaling assumes that all kernels gain as much on the production GPU (A100-SXM4) as those of Spotiflow. Kernels limited by memory
  bandwidth gain less. The range 0.36, 0.37 and 0.41 s allows for that.

**Correction of the earlier report.** It called 0.117 s "Spotiflow, measured in job 64157938". That job timed Spotiflow **with the
additional convolution block of Round B**. Plain Spotiflow took 0.113 s in job 64075300 (Round 7, same GPU type, 200 updates). With 0.113
the center estimates become 0.30, 0.31 and 0.35 s. The forecast keeps the slightly higher prices.

## Fixed costs

| Item | Assumed | Basis |
|---|---|---|
| Setup | 122 s | Round 7, job 64075300 |
| Timing phase | 150 s | estimate; 253 s in the rehearsal on the shared GPU |
| Prediction per frame, Spotiflow | 0.0028 s | Round 7 |
| Prediction per frame, center detectors | 0.007 s | estimate; 0.017 s in the rehearsal |
| FCU-Net per frame | 0.0102 s | estimate; 0.041 s in the rehearsal |
| End of a pass (losses and rankings of 384 fixed validation frames) | 6 s | **probably too low for the center detectors** |
| Latency test, end of job | 60 s, 30 s | estimate |

The rehearsal needed up to 50 s for the end of a pass. The matching itself is quick (96 frames in 0.15 s with 8 threads), so most of this was
waiting for the shared GPU. Spotiflow updates were slowed 4.3 times in the same job (0.48 against 0.113 s); the same factor gives about 12 s.
That adds 0.1 h to a run:

| End of a pass | 2 + 3 expected | With margin and reserve | Run 2 still covered |
|---|---|---|---|
| 6 s (forecast) | 2.26 h | 2.77 h | yes |
| 12 s (likely) | 2.35 h | 2.87 h | yes |
| 20 s | 2.46 h | 3.00 h | yes |
| 30 s | 2.60 h | 3.17 h | no |

## Budget

`budget.py` calls the functions `forecast` and `choose_schedule` of `src/bragg_spotiflow/rotated/plan.py`, which the job uses too. Output:
`budget.txt`.

- **Counts** (catalog): 1,002 updates per pass, 5,550 validation frames, about 9,000 test frames.
- **Two seeds.** Per seed: one shared fit and four continued fits. With 2 + 3 passes a shared fit has 2,004 updates and each other fit 3,006.
- **With margin and reserve** = 1.2 × expected + 180 s.
- **Available.** Ceiling 14,400 s, minus 2,288 s charged (job 64157938, Slurm: 38:08), minus 300 s never requested, leaves 11,812 s for the
  request. After about 270 s of setup and timing, 11,542 s remain when the job chooses.
- **Choice.** The first of 4 + 4, 2 + 4 and 2 + 3 that fits together with Run 2 (0.29 h), otherwise the first that fits alone.

Expected hours, and with margin and reserve:

| Prices of the three center detectors | 4 + 4 | 2 + 4 | 2 + 3 | Chosen | Run 2 covered |
|---|---|---|---|---|---|
| 0.31, 0.32, 0.36 s (estimate) | 3.03 / 3.69 | 2.89 / 3.52 | 2.26 / 2.77 | 2 + 3 | yes |
| 0.35, 0.35, 0.40 s (`assumed` in `configs/rotated.yaml`) | 3.27 / 3.98 | 3.14 / 3.81 | 2.45 / 2.99 | 2 + 3 | yes |
| 0.36, 0.37, 0.41 s (kernels gain less) | 3.36 / 4.09 | 3.23 / 3.92 | 2.51 / 3.07 | 2 + 3 | no |
| 0.396, 0.405, 0.465 s (no gain at all) | 3.64 / 4.42 | 3.51 / 4.26 | 2.72 / 3.32 | **none** | no |

**The last row matters.** If the production GPU were no faster than the replay on the login GPU, nothing would fit and the job would stop after its
timing. Spotiflow itself is 1.3 times faster there, so this is unlikely, but it is not excluded.

If all three center detectors cost the same, 2 + 3 covers Run 2 up to 0.37 s and Run 1 alone up to 0.415 s. With 12 s per pass end
these limits are 0.35 and 0.40 s.

## Reproduce

```bash
PYTHONPATH=src python reports/sf-bragg-rotated-preflight/budget.py                                  # CPU, some seconds
CHUNK=16 python reports/sf-bragg-rotated-preflight/as_run/price.py 0.31 8 2000                      # GPU, rehearsal folder in $S
```
