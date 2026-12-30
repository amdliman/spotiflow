# Attention in bfloat16: what changed and what it does to the numbers

> **Written for revision 2,** whose center detectors had no flow head. The code now records the real number formats with every fit. The same
> comparison with the flow head, at full size: `revision3/precision.md`.

**Result.** The query attention of the three center detectors runs in 16 bits on a GPU. The format is **bfloat16, not FP16**. At equal weights
this moves the predicted centers by less than 0.001 px, the loss by about one part in a million, and the gradient of the decoder by
0.03% to 0.12% (0.55% in one of nine batches). After 120 updates the losses agree as well as those of two 32-bit runs whose
start differs by one part in a million. By the forecast, the study would not fit
the budget without it.

This is a numerical check on short trainings. It does not prove that a full training ends with the same scores.

## What runs in which format

| Part | Format on the GPU |
|---|---|
| Query attention, i.e. the product of queries, keys and values (`QueryAttention`, `src/bragg_spotiflow/roundb/setmodel.py`) | **bfloat16**; inputs are rounded before, the result returns to 32 bits |
| Linear layers, norms, image sampling, losses, weights, optimizer | 32 bits |
| Convolutions of the U-Net, in **all** trained systems including Spotiflow | TF32, PyTorch's default on this GPU; as in all earlier rounds |
| Everything on a CPU, so all CPU tests | 32 bits |

**bfloat16 and FP16.** bfloat16 has the exponent range of 32-bit numbers and 8 significant bits. FP16 has 11 significant bits, but overflows above
65,504 and needs loss scaling. No loss scaling is used here, and none is needed.

**Correction.** The earlier report said "all else stays in 32 bits". That is not true for the convolutions: they accept TF32 (11
significant bits), a default that no round of this project has switched off. The same wording is in one text field that the code
stores with each fit (`src/bragg_spotiflow/rotated/training.py:73`). The field `cudnn_allow_tf32: true` of the same record is right.
The code was left as it is, as requested. The text should be corrected before the launch.

## Why

PyTorch has a fast fused attention kernel (flash) for 16-bit numbers only. Kernel times for 4 frames, 2,000 queries, 4 heads of 32 channels
(`as_run/attention_times.py`, output `attention_times.txt`):

| Kernel | Forward | Forward and backward | Value, relative difference | Gradients, relative difference |
|---|---|---|---|---|
| Fused, 32 bits (reference) | 0.79 ms | 7.99 ms | 0 | 0 |
| **Fused flash, bfloat16** (used) | 0.14 ms | **0.44 ms** | 3.9e-3 | 4.0e-3 to 4.8e-3 |
| Explicit softmax, 32 bits (as in `8125dc7`) | 7.24 ms | 25.04 ms | 1.2e-6 | 1.2e-6 to 1.4e-6 |
| Explicit softmax, TF32 | 1.18 ms | 8.60 ms | 4.5e-4 | 4.6e-4 to 5.6e-4 |

These inputs are random numbers. The differences are what 8 significant bits give for one attention call.

An update of 16 frames needs the work of 24 such calls: three decoder evaluations, two layers, four times the frames. In 32 bits that is
about 0.19 s, half of a whole update of the final code.

## Check 1: equal weights, one training step

`attention_check.py same`. The detector trains for 40 updates on real rotated training frames (batch 8, 1,500 queries). Then the same weights
and the same batch go through different implementations, for three new batches. Output: `attention_check.txt`.

| Detector | Compared with the final code in 32 bits | Loss, relative | Centers, median / largest shift | Gradient of the decoder | Gradient of the U-Net | Changed assignments |
|---|---|---|---|---|---|---|
| Ordinary | **bfloat16** | 1e-6 | 9e-5 / 7.4e-4 px | 2.7e-4 to 3.3e-4 | 1.2e-3 to 1.3e-3 | none |
| | committed `8125dc7` | below 1e-6 | 0 / 3.1e-5 px | 5e-7 | 1.0e-3 to 1.1e-3 | none |
| | the same code again | 0 | 0 | 0 | 0 | none |
| Diffusion | **bfloat16** | below 1e-6 | 6e-5 / 4.6e-4 px | 3.7e-4, **5.5e-3**, 4.9e-4 | 1.2e-3, **1.6e-2**, 1.3e-3 | none, **0.01%**, none |
| | committed `8125dc7` | below 1e-6 | 0 / 1.5e-5 px | 5e-7 to 7e-7 | 1.0e-3 to 1.1e-3 | none |
| | the same code again | 0 | 0 | 0 | 0 | none |
| Advanced | **bfloat16** | below 1e-6 | 3e-5 / 1.4e-4 px | 1.1e-3 to 1.2e-3 | 1.7e-3 to 1.8e-3 | none |
| | the same code again | 0 | 0 | 0 | 0 | none |

Gradients: norm of the difference divided by the norm. The cosine is at least 0.99987 everywhere.

- "32 bits" is the final code with the attention left in 32 bits. "Committed" is `8125dc7`, the code before this study, with explicit
  softmax attention and the old image sampling.
- **Most of the U-Net difference comes from TF32, not from bfloat16.** Two mathematically equal 32-bit versions differ by the same 0.1%,
  although their decoder gradients agree to 5e-7: the 11-bit inputs of the convolutions amplify any tiny change. With full 32-bit
  convolutions (`TF32=0`, ordinary detector, same three batches) this difference falls from 1.1e-3 to 4e-6. bfloat16 then changes the
  U-Net gradient by 2.8e-4 to 3.1e-4. That is its real effect.
- **One batch stands out** (diffusion, batch 41: U-Net 1.6%, decoder 0.55%). There an assignment between queries and sites changed, most
  likely because two costs were almost equal. The loss is the same to six digits. Any other rounding can flip such ties too.
- The `advanced` detector has no counterpart in `8125dc7`, so it is compared with the 32-bit version only.

## Check 2: whole trainings from the same start

`attention_check.py learn`. The ordinary detector trains four times for 120 updates on the same batches. Two 32-bit runs start from
weights that are changed by one part in a million; they show how far rounding alone drives trainings apart.

| Run | Training loss, last 30 updates | Loss on 6 new batches | Rms difference of the loss to run 1, last 30 updates |
|---|---|---|---|
| 1. 32 bits | 1.9790 | 1.9654 | 0 |
| 2. 32 bits, start changed by +1e-6 | 1.9783 | 1.9640 | 0.0030 |
| 3. 32 bits, start changed by -1e-6 | 1.9785 | 1.9643 | 0.0029 |
| **4. bfloat16** | **1.9785** | **1.9638** | 0.0044 |

The mean losses of the bfloat16 run lie within 0.001 of the 32-bit runs 2 and 3. Update by update it departs a little more from run 1 than
they do (0.0044 against 0.0030, or 0.2% of the loss). One run per setting is too little to tell whether this is chance.

## Check 3: repeatability

`attention_check.py repeat`: two trainings of 40 updates end with bit-identical weights, for the ordinary, the diffusion and the advanced detector.

The strict deterministic mode of PyTorch is needed for this. In its warning mode, which the earlier rounds use, the flash kernel adds
its gradient in no fixed order.

## Other speed changes, for completeness

| Change | Where | Check |
|---|---|---|
| Gradient of the image sampling computed by the fast forward kernel | `WeightedRows` in `roundb/setmodel.py` | equal to autograd in 64 bits (`tests/test_rotated_models.py`); check 1, rows "committed `8125dc7`" |
| Matching costs travel to the CPU beside the GPU work | `assign_beside` in `rotated/arms.py` | same assignments as the old route in the tests and in check 1 |
| Pairs of the contrastive task drawn faster, in a thread | `rotated/contrastive.py` | 30 of 30 updates identical to an earlier version that was never committed, so this cannot be repeated from the repository |

## Limits

- Batch 8 and 1,500 queries instead of 16 and about 2,000, because the login GPU is shared.
- Trainings of 40 to 120 updates; a production fit has 3,006 after its shared part.
- All three center detectors use the same precision, so comparisons among them are treated alike. Spotiflow and FCU-Net contain no such
  attention; a loss through bfloat16, if there is one, would count against the center detectors.

## Reproduce

Needs a GPU, the rotated archive and a rehearsal folder (`as_run/rehearsal.py prep`) in `$S`:

```bash
export S=/some/scratch PYTHONPATH=src
for x in ordinary diffusion advanced; do
  python reports/sf-bragg-rotated-preflight/attention_check.py same $x 1500
  python reports/sf-bragg-rotated-preflight/attention_check.py repeat $x 1500
done
TF32=0 python reports/sf-bragg-rotated-preflight/attention_check.py same ordinary 1500
python reports/sf-bragg-rotated-preflight/attention_check.py learn ordinary 1500 120
python reports/sf-bragg-rotated-preflight/as_run/attention_times.py 4 60
```
