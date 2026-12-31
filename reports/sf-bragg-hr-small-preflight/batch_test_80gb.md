# Batches on an 80 GB A100 (`debug` jobs 64280450 and 64280452, 2026-12-31)

20 timed updates of 16 frames each, FP32, throwaway weights; `slurm/hr_small_probe.sbatch`. "Fits" leaves at least 4 GB
of the GPU free. The hours leave out the checks after a pass. 10 passes are one epoch. The U-Net was not part of this test:
its 0.167 s per update come from job 64276327, also 20 timed updates, with batch 2 on a 40 GB A100.

| Model | Batch | Blocks recomputed | Result | GPU memory (GB) | s per update | min per pass | h for 22 passes | Passes in 10 h |
|---|---|---|---|---|---|---|---|---|
| HRFormer-Small | 2 | no | fits | 18.2 of 85.1 | 1.66 | 27.8 | 10.2 | 21.6 |
| HRFormer-Small | 4 | no | fits | 35.3 of 85.1 | 1.49 | 24.8 | 9.1 | 24.2 |
| HRFormer-Small | 8 | no | fits | 69.5 of 85.1 | 1.36 | 22.6 | 8.3 | 26.5 |
| HRFormer-Small | 16 | no | out of memory | – | – | – | – | – |
| HRFormer-Small | 16 | yes | fits | 26.3 of 85.1 | 1.78 | 29.8 | 10.9 | 20.1 |
| HRVMamba-Small | 2 | no | fits | 21.0 of 85.1 | 4.02 | 67.2 | 24.6 | 8.9 |
| HRVMamba-Small | 4 | no | fits | 41.3 of 85.1 | 3.70 | 61.8 | 22.7 | 9.7 |
| HRVMamba-Small | 8 | no | runs, but too little memory is left | 82.0 of 85.1 | 3.49 | 58.2 | 21.3 | 10.3 |
| HRVMamba-Small | 8 | yes | fits | 14.2 of 85.1 | 4.58 | 76.5 | 28.0 | 7.8 |
| HRVMamba-Small | 16 | no | out of memory | – | – | – | – | – |
| HRVMamba-Small | 16 | yes | fits | 28.5 of 85.1 | 4.52 | 75.4 | 27.7 | 8.0 |
