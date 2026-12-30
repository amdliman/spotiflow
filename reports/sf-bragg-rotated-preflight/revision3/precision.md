# Revision 3: number formats of a GPU job against 32-bit floats

**Result.** At equal weights the formats of a GPU job move a refined center by at most 0.011 px and 99% of them by less than 0.003 px. Losses
agree to 1 part in 100,000. The gradient of the flow head differs by 1 to 2%, that of the U-Net by 5% (Spotiflow) and 12% (center
detectors), and the weight change of one update by 2 to 3%. This is a check of single updates after 40 updates. **It does not prove
that a full training ends with the same scores.**

## What a job really uses

| Part | Format on the GPU |
|---|---|
| Weights, optimizer, losses, matching costs, positions | 32-bit floats |
| Attention between queries (three center detectors) | bfloat16: 8 significant bits |
| Convolutions of the U-Net and of the flow and heatmap heads, all four systems | TF32: inputs with 11 significant bits, 32-bit sums. PyTorch's default; the same in all earlier rounds |
| Matrix products | 32-bit floats |
| Gradient accumulation | none: one batch of 16 frames per update, no autocast, no loss scaling |
| CPU, so all CPU tests | 32-bit floats |

`rotated/training.py` stores these settings, read from PyTorch, with every fit, and the report prints them. The wrong text of revision 2 ("all else
in 32 bits") is gone.

## Comparison at full size

`precision_check.py`: real rotated training frames of the rehearsal, full networks, 1,500 queries. Every system starts from the shared fit and
makes 40 updates of 16 frames. Then the same update of 8 frames is made from the same state in three ways, for two batches:

1. as in a job;
2. as reference: no TF32, the attention written out in 32-bit floats, matching without the parallel path;
3. the reference with every input pixel changed by one part in a million. It shows how far rounding alone moves a number.

Largest value of both batches, job against reference; in brackets the changed input against the reference:

| Quantity | Spotiflow | Ordinary | Diffusion | Contrastive |
|---|---|---|---|---|
| Logit, absolute | 1.2e-2 (4e-5) | 8.8e-4 (2e-6) | 3.9e-4 (1e-6) | 3.3e-4 (2e-6) |
| Raw center, px | 0 (0) | 5.1e-3 (5e-5) | 3.1e-3 (5e-5) | 1.2e-3 (5e-5) |
| Refined center, px, 99% | 0 (0) | 2.4e-3 (2e-5) | 1.2e-3 (2e-5) | 5.5e-4 (2e-5) |
| Refined center, px, largest | 4.7e-3 (3e-5) | 6.3e-3 (5e-5) | 1.0e-2 (5e-5) | 1.1e-2 (5e-5) |
| Candidates with another flow status | 0 | 8e-5 | 0 | 0 |
| Loss terms, relative, worst | 3.6e-6 | 7.9e-6 | 3.5e-6 | 1.3e-6 |
| Gradient of the flow head, relative | 0.010 (2e-4) | 0.016 (5e-4) | 0.017 (3e-4) | 0.013 (1e-3) |
| Gradient of the U-Net, relative | 0.049 (3e-3) | 0.12 (7e-3) | 0.12 (8e-3) | 0.12 (8e-3) |
| Gradient of the decoder, relative | – | 5.6e-3 (3e-6) | 1.5e-3 (1e-6) | 1.7e-3 (4e-6) |
| Weight change of the update, relative | 0.032 (2e-3) | 0.024 (1e-3) | 0.019 (1e-3) | 0.023 (1e-3) |

"Relative" for gradients and weights: norm of the difference divided by the norm of the reference. All numbers: `precision.txt`.

- **The U-Net gradient is the largest difference.** The reference differs from a job in TF32 and in the attention. Spotiflow has no such attention
  and shows 5%, so TF32 alone moves this gradient by some percent. A change of the input by 1e-6 already moves it by almost 1%.
- **The flow at a query** can differ by up to 0.7 (`precision.txt`). This happens if a query lies almost exactly between two pixels and the
  formats choose different ones. In these batches the refined center stayed within 0.011 px even then, unless the flow status changed.
- After so few updates the flow is weakly trained and many candidates keep their raw position, so the refined numbers above are partly
  those of the raw ones. The test below covers the flow with a small network.

## Tolerances in the tests

`test_the_number_formats_of_a_gpu_job_agree_with_32_bit_floats` in `tests/test_rotated_models.py` repeats this with a small network for all four systems
and fails above these limits: logit and raw center 0.05, flow 0.1, refined center 0.05 px (99%), another flow status 1%, losses 1e-3, flow
head gradient 5%, cosine of all gradients 0.999, weight change 20%. `test_a_gpu_step_repeats_exactly` proves that the same step gives the same bits.

## Reproduce

```bash
export S=/some/scratch PYTHONPATH=src:tests          # after `rehearsal.py prep` and `rehearsal.py gpu 0.33`
python reports/sf-bragg-rotated-preflight/revision3/precision_check.py 0.36 spotiflow ordinary diffusion advanced
```
