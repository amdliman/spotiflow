# Compiled operators of HRVMamba-Small

Two CUDA extensions, built from these sources by `bragg_spotiflow.hr_small.operators` into an isolated cache
(`operators.cache` in `configs/hr_small.yaml`). No binary is committed, and the Spotiflow environment is not changed.

| Folder | Origin | License | Changes |
|---|---|---|---|
| `dcnv4/` | `pose_estimation/DCNv4_op/src` of zhanghao5201/HRVMamba at `7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2`, a copy of DCNv4 of OpenGVLab | MIT (OpenGVLab) and Apache 2.0 (SenseTime, `vision.cpp`), as in the file headers | the unused `flash_deform_attn_*` functions were removed from `dcnv4.h` and `vision.cpp` |
| `scan/` | `kernels/selective_scan/csrc/selective_scan` of MzeroMiko/VMamba at `2ed52ead062a51a64521ed3871d52914bf532876`; HRVMamba imports this kernel but does not ship it | MIT (`LICENSE-VMamba`); derived from state-spaces/mamba (Tri Dao, Albert Gu), Apache 2.0 | `cub::LaneId` and `cub::CTA_SYNC`, which CUDA 13 no longer has, are replaced by the same instruction and by `__syncthreads` |

`operators.py` holds the Python side: the autograd functions, the launch parameters of DCNv4 and plain PyTorch versions
for the CPU. On a GPU only the compiled kernels are used; a missing kernel is an error.
