"""DCNv4 and the selective scan of HRVMamba: compiled kernels on a GPU, plain PyTorch on the CPU.

Both kernels are built from the sources in ``csrc`` into an isolated cache, one folder per digest of sources, compiler
and PyTorch. On a GPU a missing kernel raises; nothing falls back silently. The CPU versions compute the same formulas
with ordinary tensor operations. They serve the tests and give the 64-bit reference of the kernel checks.

Both operators run in 32-bit floats, also under autocast: the backward pass of the published DCNv4 kernel allocates its
gradients in the type of the input and writes them as 32-bit floats, which is wrong for bfloat16.

.. code-block:: python

    build(s); load(s)
    deform(value, packed, groups=2).shape, scan(u, delta, a, b, c, d, bias).shape
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.rotated.settings import Study

SOURCES = Path(__file__).parent / "csrc"
NAMES = ("dcnv4_ext", "scan_ext")
NVCC = ("-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda", "--threads", "4")
IM2COL_STEP = 256                       # images per call of the DCNv4 kernel, as in the reference
CALLS: Counter[str] = Counter()         # which implementation ran how often; the checks reset and read it
_LOADED: dict[str, ModuleType] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Build and load
# ---------------------------------------------------------------------------------------------------------------------


def recipe(s: Study) -> dict[str, Any]:
    """Everything that decides the binaries: sources, compiler, CUDA toolkit, PyTorch and Python.

    .. code-block:: python

        recipe(s)["torch"]        # '2.14.1+cu130'
    """
    files = sorted(p for p in SOURCES.rglob("*") if p.is_file() and p.suffix != ".md")
    return {"sources": {str(p.relative_to(SOURCES)): sha256_file(p) for p in files}, "nvcc": list(NVCC),
            "toolkit": s.cfg["operators"]["toolkit"], "compiler": s.cfg["operators"]["compiler"],
            "torch": torch.__version__, "python": sys.version.split()[0]}


def folder(s: Study) -> Path:
    """The cache folder of the present recipe.

    .. code-block:: python

        folder(s).name        # first 16 digits of the digest
    """
    return Path(os.environ.get("BRAGG_HR_OPERATORS") or s.cfg["operators"]["cache"]) / json_sha256(recipe(s))[:16]


def built(s: Study) -> dict[str, Any] | None:
    """The record of the finished build, or ``None`` if it is missing or a binary changed.

    .. code-block:: python

        built(s)["binaries"]
    """
    path = folder(s) / "build.json"
    if not path.is_file():
        return None
    record = read_json(path)
    same = all((path.parent / k).is_file() and sha256_file(path.parent / k) == v for k, v in
               record["binaries"].items())
    return record if same and len(record["binaries"]) == len(NAMES) else None


def build(s: Study) -> dict[str, Any]:
    """Compile both extensions unless they exist; about four minutes on a login node, without a GPU.

    Raises
    ------
    RuntimeError
        With the end of the compiler output if a build fails.

    .. code-block:: python

        build(s)["toolkit"]
    """
    done = built(s)
    if done is not None:
        return done
    out, own = folder(s), s.cfg["operators"]
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".build-", dir=out.parent))
    try:
        shutil.copytree(SOURCES, work / "csrc")
        cxx = own["compiler"].replace("gcc", "g++")
        # A login shell knows `module`. Nothing of the environment of the project is changed.
        script = "\n".join([
            f"module load {own['toolkit']} >/dev/null 2>&1", f"export CC={own['compiler']} CXX={cxx}",
            'export NVCC_PREPEND_FLAGS="-ccbin $CXX" TORCH_CUDA_ARCH_LIST=8.0 CUDA_VISIBLE_DEVICES="" MAX_JOBS=6',
            "set -e", 'nvcc --version | tail -n 2 > versions.txt; "$CXX" --version | head -n 1 >> versions.txt',
            *(f'nice "{sys.executable}" -c "from bragg_spotiflow.hr_small.operators import _setup; _setup(\'{n}\')" '
              f"> {n}.txt 2>&1 &" for n in NAMES), "wait -n", "wait"])
        environment = {k: v for k, v in os.environ.items() if k != "BASH_ENV"} | {
            "PYTHONPATH": str(SOURCES.parents[2]), "PYTHONNOUSERSITE": "1"}
        done_ = subprocess.run(["bash", "-lc", script], cwd=work, env=environment, capture_output=True, text=True)
        found = {n: next(iter((work / "out").glob(f"{n}.*.so")), None) for n in NAMES}
        if done_.returncode or None in found.values():
            logs = "\n".join((work / f"{n}.txt").read_text()[-1500:] for n in NAMES if (work / f"{n}.txt").is_file())
            raise RuntimeError(f"the operators were not built: {done_.stderr[-500:]}\n{logs}")
        for p in found.values():
            subprocess.run(["strip", "--strip-debug", str(p)], check=False)
        record = recipe(s) | {"binaries": {p.name: sha256_file(p) for p in found.values()},
                              "versions": (work / "versions.txt").read_text().splitlines()}
        fresh = work / "result"
        fresh.mkdir()
        for p in found.values():
            shutil.move(p, fresh / p.name)
        write_json(fresh / "build.json", record)
        if out.exists():                                        # a damaged earlier result of this very recipe
            shutil.rmtree(out)
        os.replace(fresh, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return record


def _setup(name: str) -> None:
    """Run one setuptools build in the present folder; called in a process of its own by :func:`build`."""
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    root = Path.cwd() / "csrc"
    if name == "scan_ext":
        extension = CUDAExtension(name, [str(root / "scan" / "cusoflex" / f) for f in (
            "selective_scan_oflex.cpp", "selective_scan_core_fwd.cu", "selective_scan_core_bwd.cu")],
            include_dirs=[str(root / "scan")],
            # Fast math as in the published build of this kernel.
            extra_compile_args={"cxx": ["-O3", "-std=c++20"], "nvcc": [*NVCC, "--use_fast_math"]})
    else:
        extension = CUDAExtension(name, [str(root / "dcnv4" / f) for f in ("vision.cpp", "cuda/dcnv4_cuda.cu")],
                                  include_dirs=[str(root / "dcnv4")], define_macros=[("WITH_CUDA", None)],
                                  extra_compile_args={"cxx": ["-O3", "-std=c++20"], "nvcc": list(NVCC)})
    setup(name=name, ext_modules=[extension], cmdclass={"build_ext": BuildExtension},
          script_args=["build_ext", "--build-lib", "out", "--build-temp", f"objects-{name}"])


def load(s: Study) -> dict[str, Any]:
    """Import both verified extensions into this process; they work only on a CUDA device.

    Raises
    ------
    RuntimeError
        If they were not built or changed.

    .. code-block:: python

        load(s)["binaries"]
    """
    record = built(s)
    if record is None:
        raise RuntimeError(f"the compiled operators are missing in {folder(s)}; slurm/launch_hr_small.sh builds them")
    for file in record["binaries"]:
        name = file.split(".")[0]
        if name not in _LOADED:
            spec = importlib.util.spec_from_file_location(name, folder(s) / file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _LOADED[name] = module
    return record


def _kernel(name: str) -> ModuleType:
    if name not in _LOADED:
        raise RuntimeError(f"{name} is not loaded: call operators.load(s) before running HRVMamba on a GPU")
    return _LOADED[name]


# ---------------------------------------------------------------------------------------------------------------------
# DCNv4
# ---------------------------------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def launch_parameters(positions: int, channels: int, stride: int, most: int) -> tuple[int, int]:
    """Stride and block size of a DCNv4 kernel for images of ``positions`` output pixels each.

    A block covers the largest divisor of ``positions`` up to 64 for which it has at most ``most`` threads. The
    reference searches with the pixels of the whole batch. A block can then run across two images, but the kernel takes
    the image from the first pixel of the block and reads the wrong one for the rest.

    .. code-block:: python

        launch_parameters(65536, 64, 8, 512)        # (8, 512)
    """
    fitting = [m for m in range(1, 65) if positions % m == 0 and m * channels // stride <= most]
    return stride, max(fitting or [1]) * channels // stride


class _Deform(torch.autograd.Function):
    """The compiled 3 x 3 DCNv4 operator with stride, padding, dilation and offset scale 1 and without softmax."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, packed: torch.Tensor, groups: int) -> torch.Tensor:
        _, h, w, c = value.shape
        ctx.save_for_backward(value, packed)
        ctx.groups = groups
        return _kernel("dcnv4_ext").dcnv4_forward(
            value, packed, 3, 3, 1, 1, 1, 1, 1, 1, groups, c // groups, 1.0, IM2COL_STEP, 0,
            *launch_parameters(h * w, c, 8, 512), False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        value, packed = ctx.saved_tensors
        _, h, w, c = value.shape
        own = c // ctx.groups
        found = _kernel("dcnv4_ext").dcnv4_backward(
            value, packed, 3, 3, 1, 1, 1, 1, 1, 1, ctx.groups, own, 1.0, IM2COL_STEP, grad.contiguous(), 0,
            *launch_parameters(h * w, c, 2 if own >= 64 else 1, 256), False)
        return found[0], found[1], None


def deform(value: torch.Tensor, packed: torch.Tensor, groups: int) -> torch.Tensor:
    """Sum of nine bilinear samples per group, each times its modulation weight; ``(B, H, W, C)`` in and out.

    ``packed`` ``(B, H, W, >= 27 G)`` holds for every group nine pairs of offsets, first along the columns ``x`` and
    then along the rows ``y``, followed by nine weights. Sample ``k = 3 i + j`` starts at ``(x + i - 1, y + j - 1)``.
    Pixels outside the grid count as zero. The weights are used as they are, without a softmax.

    .. code-block:: python

        deform(torch.randn(1, 8, 6, 64), torch.zeros(1, 8, 6, 56), 2)        # zero weights give zeros
    """
    if value.is_cuda:
        CALLS["dcnv4:compiled"] += 1
        with torch.autocast("cuda", enabled=False):
            return _Deform.apply(value.float().contiguous(), packed.float().contiguous(), int(groups))
    CALLS["dcnv4:python"] += 1
    return deform_cpu(value, packed, groups)


def deform_cpu(value: torch.Tensor, packed: torch.Tensor, groups: int) -> torch.Tensor:
    """The operator of :func:`deform` from ``grid_sample``, for the CPU and any float type.

    .. code-block:: python

        deform_cpu(value.double(), packed.double(), 2)
    """
    b, h, w, c = value.shape
    layers = value.permute(0, 3, 1, 2).reshape(b * groups, c // groups, h, w)
    own = packed[..., :27 * groups].reshape(b, h, w, groups, 27).permute(0, 3, 1, 2, 4).reshape(b * groups, h, w, 27)
    y, x = torch.meshgrid(torch.arange(h, dtype=value.dtype), torch.arange(w, dtype=value.dtype), indexing="ij")
    out = torch.zeros_like(layers)
    for k in range(9):
        column = x + (k // 3 - 1) + own[..., 2 * k]
        row = y + (k % 3 - 1) + own[..., 2 * k + 1]
        # Pixel p of n lies at (2 p + 1) / n - 1 with align_corners=False.
        place = torch.stack([(2 * column + 1) / w - 1, (2 * row + 1) / h - 1], dim=-1)
        out = out + own[..., 18 + k][:, None] * F.grid_sample(layers, place, "bilinear", "zeros", align_corners=False)
    return out.reshape(b, c, h, w).permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------------------------------------------------
# Selective scan
# ---------------------------------------------------------------------------------------------------------------------


class _Scan(torch.autograd.Function):
    """The compiled selective scan of VMamba ("oflex")."""

    @staticmethod
    def forward(ctx: Any, *tensors: torch.Tensor) -> torch.Tensor:
        out, last = _kernel("scan_ext").fwd(*tensors, True, 1, True)
        ctx.save_for_backward(*tensors, last)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, ...]:
        *tensors, last = ctx.saved_tensors
        return tuple(_kernel("scan_ext").bwd(*tensors, grad.contiguous(), last, True, 1)[:7])


def scan(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor,
         bias: torch.Tensor) -> torch.Tensor:
    """State-space recurrence along the last axis with input-dependent parameters, in 32-bit floats on a GPU.

    With ``t = softplus(delta + bias)``: ``x[l] = exp(t a) x[l-1] + t b[l] u[l]`` and ``y[l] = c[l] x[l] + d u[l]``.

    Parameters
    ----------
    u, delta : torch.Tensor
        ``(B, K D, L)`` for ``K`` directions with ``D`` channels each.
    a : torch.Tensor
        ``(K D, N)``, negative.
    b, c : torch.Tensor
        ``(B, K, N, L)``.
    d, bias : torch.Tensor
        ``(K D,)``.

    .. code-block:: python

        scan(u, delta, -torch.ones(256, 1), b, c, torch.ones(256), bias).shape
    """
    tensors = (u, delta, a, b, c, d, bias)
    if u.is_cuda:
        CALLS["scan:compiled"] += 1
        with torch.autocast("cuda", enabled=False):
            return _Scan.apply(*(v.float().contiguous() for v in tensors))
    CALLS["scan:python"] += 1
    return scan_cpu(*tensors)


def _accumulate(keep: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """``x[l] = keep[l] x[l-1] + source[l]``, in about ``2 sqrt(L)`` steps instead of ``L``.

    The sequence is cut into rows. First every row runs from zero, all rows at once; then each row receives the last
    state of the row before, reduced by the product of its factors so far.
    """
    *batch, length = source.shape
    size = math.isqrt(length - 1) + 1
    rows = -(-length // size)
    # (position in the row, row, everything else): each step then works on one block of memory.
    k, x = (F.pad(v, (0, rows * size - length)).reshape(-1, rows, size).permute(2, 1, 0).contiguous()
            for v in (keep, source))
    product = k.clone()
    for m in range(1, size):
        x[m] += k[m] * x[m - 1]
        product[m] *= product[m - 1]
    last = torch.zeros_like(x[0, 0])
    carried = torch.empty_like(x[0])
    for r in range(rows):
        carried[r] = last
        last = x[-1, r] + product[-1, r] * last
    return (x + product * carried).permute(2, 1, 0).reshape(*batch, -1)[..., :length]


class _Recurrence(torch.autograd.Function):
    """The recurrence with its adjoint, the same recurrence read backwards. Autograd would store every doubling."""

    @staticmethod
    def forward(ctx: Any, keep: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        state = _accumulate(keep, source)
        ctx.save_for_backward(keep, state)
        return state

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        keep, state = ctx.saved_tensors
        # The state at l acts on the state at l + 1 with the factor keep[l + 1].
        after = F.pad(keep[..., 1:], (0, 1))
        found = _accumulate(after.flip(-1), grad.flip(-1)).flip(-1)
        return found * F.pad(state[..., :-1], (1, 0)), found


def scan_cpu(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
             d: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The operator of :func:`scan` for the CPU and any float type.

    .. code-block:: python

        scan_cpu(*(v.double() for v in tensors))
    """
    n, channels, length = u.shape
    k = b.shape[1]
    t = F.softplus(delta + bias[:, None])
    per = [v[:, :, None].expand(-1, -1, channels // k, -1, -1).reshape(n, channels, -1, length) for v in (b, c)]
    keep = torch.exp(t[:, :, None] * a[None, :, :, None])
    state = _Recurrence.apply(keep, t[:, :, None] * per[0] * u[:, :, None])
    return (per[1] * state).sum(dim=2) + d[:, None] * u


def describe() -> str:
    """The calls since the last reset as one line of JSON.

    .. code-block:: python

        describe()        # '{"dcnv4:compiled": 44, "scan:compiled": 44}'
    """
    return json.dumps(dict(sorted(CALLS.items())))


__all__ = ["CALLS", "NAMES", "build", "built", "deform", "deform_cpu", "describe", "folder", "launch_parameters",
           "load", "recipe", "scan", "scan_cpu"]
