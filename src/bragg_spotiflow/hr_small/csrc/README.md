# Compiled operators of HRVMamba-Small

Two CUDA extensions, built from these sources by `bragg_spotiflow.hr_small.operators` into an isolated cache
(`operators.cache` in `configs/hr_small.yaml`). No binary is committed, and the Spotiflow environment is not changed.

## Origin and licenses

| Folder | Origin | License |
|---|---|---|
| `dcnv4/` | `DCNv4_op/src` of OpenGVLab/DCNv4 at `4b848f7dd7da74ff03f7d278f902c6fd05b391b5`. The copy in zhanghao5201/HRVMamba at `7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2` (`pose_estimation/DCNv4_op/src`) has the same seven files, byte for byte | MIT, Copyright (c) 2022 OpenGVLab: `dcnv4/LICENSE-OpenGVLab`. The files marked below come from Deformable DETR, Copyright (c) 2020 SenseTime, Apache 2.0: `LICENSE-APACHE-2.0` |
| `scan/` | `kernels/selective_scan/csrc/selective_scan` of MzeroMiko/VMamba at `2ed52ead062a51a64521ed3871d52914bf532876`; HRVMamba imports this kernel but does not ship it | MIT, Copyright (c) 2024 MzeroMiko: `scan/LICENSE-VMamba`. Derived from state-spaces/mamba, Copyright 2023 Tri Dao, Albert Gu, Apache 2.0: `LICENSE-APACHE-2.0` |

## Files

"Unchanged" means equal to the file of the pinned origin, byte for byte (compared on 2026-12-30). Every changed file says so in
its first lines, as section 4(b) of the Apache License asks. All copyright notices of the originals are kept.

| File | Notice in the file | State |
|---|---|---|
| `dcnv4/dcnv4.h` | SenseTime, Apache 2.0 | **changed**: the unused `flash_deform_attn_*` functions and their header are removed |
| `dcnv4/vision.cpp` | SenseTime, Apache 2.0 | **changed**: the bindings of these two functions are removed |
| `dcnv4/cuda/dcnv4_cuda.cu`, `dcnv4/cuda/dcnv4_cuda.h` | SenseTime, Apache 2.0 | unchanged |
| `dcnv4/cuda/common.h`, `dcnv4_col2im_cuda.cuh`, `dcnv4_im2col_cuda.cuh` | none | unchanged |
| `scan/cub_extra.cuh` | names CUB of NVIDIA as the source of two helpers | **changed**: `LaneId` is added, because CUDA 13 no longer has `cub::LaneId` |
| `scan/reverse_scan.cuh` | Tri Dao | **changed**: calls `LaneId` and `__syncthreads` instead of `cub::LaneId` and `cub::CTA_SYNC` |
| `scan/uninitialized_copy.cuh` | NVIDIA, BSD 3-clause, full text in the file | unchanged |
| `scan/selective_scan.h`, `selective_scan_common.h`, all of `scan/cusoflex/` | Tri Dao | unchanged |
| `scan/static_switch.h` | names DALI and PyTorch as inspiration | unchanged |

The headers of Deformable DETR also name chengdazhi/Deformable-Convolution-V2-PyTorch as their own origin.

**NOTICE files.** None of OpenGVLab/DCNv4, zhanghao5201/HRVMamba and MzeroMiko/VMamba at the pinned commits, and of state-spaces/mamba
and fundamentalvision/Deformable-DETR on 2026-12-30, contains a NOTICE file, so section 4(d) of the Apache License adds nothing.
The HRVMamba repository has no license file of its own. No file in this folder is taken from it alone. The Python module
`hr_small/hrvmamba.py` names its pose code as the reference of the architecture.

`LICENSE-APACHE-2.0` is the text of https://www.apache.org/licenses/LICENSE-2.0.txt.

## Use

`operators.py` holds the Python side: the autograd functions, the launch parameters of DCNv4 and plain PyTorch versions
for the CPU. On a GPU only the compiled kernels are used; a missing kernel is an error. Sources, license texts included, are part of
the key of the cache: after any change the preparation builds both extensions again.
