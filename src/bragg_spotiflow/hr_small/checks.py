"""Numerical checks at the start of the GPU job. If one fails, nothing is timed or trained.

The compiled kernels are compared with 64-bit calculations on the CPU, on every grid and channel count that occurs, with
fractional offsets, samples outside the grid and weights that are not zero. Their backward passes are repeated, because
the DCNv4 kernel adds in an order that no seed controls. Then all three networks run on the GPU and on the CPU, make a
few updates, and the executed graph is counted. The tolerances stand in ``checks`` of the configuration.

Every tensor must be finite before an error is calculated from it: ``max(0.0, nan)`` is 0.0 in Python, so a single NaN
could otherwise disappear behind a finite value.

.. code-block:: python

    run_checks(s, "cuda")["passed"]
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small.hrformer import WindowAttention
from bragg_spotiflow.hr_small.hrvmamba import DeformableConv, StateSpace
from bragg_spotiflow.hr_small.layers import DropPath, upsample
from bragg_spotiflow.hr_small.models import build_model, trace
from bragg_spotiflow.hr_small.settings import LEVELS, SYSTEMS, HRStudy
from bragg_spotiflow.model import stream_seed

GRIDS = ((256, 0), (128, 1), (64, 2), (32, 3))                   # side of a branch and its place in `widths`


@contextmanager
def exact_products() -> Any:
    """Full 32-bit factors in all matrix products and convolutions while the block runs.

    .. code-block:: python

        with exact_products(): model(x, angle)
    """
    flags = torch.backends.cuda.matmul, torch.backends.cudnn
    before = [f.allow_tf32 for f in flags]
    try:
        for f in flags:
            f.allow_tf32 = False
        yield
    finally:
        for f, was in zip(flags, before, strict=True):
            f.allow_tf32 = was


def quiet(model: nn.Module) -> nn.Module:
    """Switch dropout and drop path off without leaving the training mode of the normalizations.

    .. code-block:: python

        quiet(build_model(s, "hrvmamba_s"))
    """
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        elif isinstance(m, DropPath):
            m.rate = 0.0
    return model


def nonfinite(name: str, value: torch.Tensor) -> list[str]:
    """One line with name, shape and count if a tensor holds NaN or infinity, else nothing.

    .. code-block:: python

        nonfinite("flow", torch.tensor([1.0, float("nan")]))        # ['flow (2,): 1 of 2 values not finite']
    """
    bad = int((~torch.isfinite(value)).sum())
    return [f"{name} {tuple(value.shape)}: {bad} of {value.numel()} values not finite"] if bad else []


def gradient_problems(model: nn.Module) -> list[str]:
    """The parameters whose present gradient holds NaN or infinity; asked before an optimizer uses it.

    .. code-block:: python

        loss.backward(); gradient_problems(model)        # []
    """
    own = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
    fine = torch.stack([torch.isfinite(g).all() for _, g in own]).tolist()                # one transfer from the GPU
    return [x for (n, g), ok in zip(own, fine, strict=True) if not ok for x in nonfinite(f"gradient of {n}", g)]


def distance(found: torch.Tensor, wanted: torch.Tensor, order: float = np.inf) -> float:
    """Norm of the difference over the norm of the reference, or the plain difference if the reference is exactly zero.

    The default takes the largest values, ``order=2`` the root of the sum of squares.

    .. code-block:: python

        distance(torch.tensor([1.1]), torch.tensor([1.0])), distance(torch.zeros(3), torch.zeros(3))        # (0.1, 0.0)
    """
    size = [float(torch.linalg.vector_norm(v, order)) for v in (found - wanted, wanted)]
    return size[0] / (size[1] or 1.0)


def largest(errors: Sequence[float]) -> float:
    """The largest error, or NaN if one of them is NaN.

    .. code-block:: python

        largest([0.0, float("nan")])        # nan, where max() gives 0.0
    """
    return float(torch.tensor(errors, dtype=torch.float64).max())


def _generator(s: HRStudy, name: str) -> torch.Generator:
    return torch.Generator().manual_seed(stream_seed(s.cfg["experiment_id"], 0, "checks", name) % 2**63)


def deform_case(g: torch.Generator, b: int, h: int, w: int, groups: int) -> list[torch.Tensor]:
    """Values and packed offsets with fractions up to 3 px and weights of both signs, in 64-bit floats.

    The gradient of an offset jumps where a sample crosses the center of a pixel. All samples keep 0.01 px distance from
    these lines, so that the rounding of a 32-bit coordinate cannot put one of them on the other side.

    .. code-block:: python

        value, packed = deform_case(generator, 1, 7, 5, 2)
    """
    value = torch.randn(b, h, w, 32 * groups, generator=g, dtype=torch.float64)
    packed = torch.randn(b, h, w, -(-27 * groups // 8) * 8, generator=g, dtype=torch.float64)
    own = packed[..., :27 * groups].reshape(b, h, w, groups, 27)
    whole = torch.randint(-3, 3, own[..., :18].shape, generator=g)
    own[..., :18] = whole + 0.01 + 0.98 * torch.rand(whole.shape, generator=g, dtype=torch.float64)
    packed[..., :27 * groups] = own.reshape(b, h, w, -1)
    return [value, packed]


def scan_case(g: torch.Generator, b: int, channels: int, length: int) -> list[torch.Tensor]:
    """Inputs of the selective scan with the ranges of a freshly initialized and of a trained layer.

    .. code-block:: python

        u, delta, a, into, out, skip, bias = scan_case(generator, 1, 64, 35)
    """
    k, wide = 4, 4 * channels
    step = torch.exp(torch.rand(wide, generator=g, dtype=torch.float64) * np.log(100.0) + np.log(0.001))
    return [torch.randn(b, wide, length, generator=g, dtype=torch.float64),
            torch.randn(b, wide, length, generator=g, dtype=torch.float64),
            -torch.exp(0.5 * torch.randn(wide, 1, generator=g, dtype=torch.float64)),
            *(torch.randn(b, k, 1, length, generator=g, dtype=torch.float64) for _ in range(2)),
            1.0 + 0.1 * torch.randn(wide, generator=g, dtype=torch.float64), step + torch.log(-torch.expm1(-step))]


def compare(name: str, run: Callable[..., torch.Tensor], reference: Callable[..., torch.Tensor],
            inputs: Sequence[torch.Tensor], device: str, g: torch.Generator, labels: Sequence[str] = ()
            ) -> dict[str, Any]:
    """Largest relative differences of outputs and input gradients from a 64-bit reference, and between two repeats.

    ``labels`` names the inputs. If any value is not finite, the row has no errors but lists the places in
    ``nonfinite``.

    .. code-block:: python

        compare("scan 5x7", O.scan, O.scan_cpu, inputs, "cuda", generator)["backward"]
    """
    exact = [v.clone().requires_grad_() for v in inputs]
    wanted = reference(*exact)
    weight = torch.randn(wanted.shape, generator=g, dtype=torch.float64)
    truth = [wanted.detach(), *torch.autograd.grad((wanted * weight).sum(), exact)]
    found = []
    for _ in range(2):
        own = [v.to(device, torch.float32).requires_grad_() for v in inputs]
        out = run(*own)
        found.append([out.detach(), *torch.autograd.grad((out * weight.to(device, torch.float32)).sum(), own)])
    first, second = ([v.cpu().double() for v in f] for f in found)
    names = ["output", *(f"gradient of {k}" for k in labels or [f"input {i}" for i in range(len(inputs))])]
    bad = [x for source, tensors in (("reference", truth), ("trial 1", first), ("trial 2", second))
           for n, v in zip(names, tensors, strict=True) for x in nonfinite(f"{source}, {n}", v)]
    if bad:
        return {"check": name, "nonfinite": bad}
    return {"check": name, "forward": distance(first[0], truth[0]),
            "backward": largest([distance(a, b) for a, b in zip(first[1:], truth[1:], strict=True)]),
            "repeat": largest([distance(a, b) for a, b in zip(first, second, strict=True)])}


def operator_rows(s: HRStudy, device: str, small: bool = False) -> list[dict[str, Any]]:
    """The two compiled kernels on odd small grids and on all four branches at full size.

    .. code-block:: python

        operator_rows(s, "cuda")[0]
    """
    widths, rows = s.cfg["backbone"]["widths"], []
    shapes = [(1, 7, 5, 2), (3, 9, 16, 4)] + ([] if small else [
        (b, side, side, widths[k] // 16) for side, k in GRIDS for b in ((1,) if side == 256 else (1, 3))])
    for b, h, w, groups in shapes:
        name, g = f"{b}x{h}x{w}, {32 * groups} channels", _generator(s, f"operators-{b}-{h}-{w}-{groups}")
        rows.append(compare(f"DCNv4 {name}", lambda v, p, n=groups: O.deform(v, p, n),
                            lambda v, p, n=groups: O.deform_cpu(v, p, n), deform_case(g, b, h, w, groups), device, g,
                            ("value", "offsets and weights")))
        rows.append(compare(f"selective scan {name}", O.scan, O.scan_cpu, scan_case(g, b, 32 * groups, h * w), device,
                            g, ("u", "delta", "a", "b", "c", "d", "bias")))
    return rows


def layer_rows(s: HRStudy, device: str, small: bool = False) -> list[dict[str, Any]]:
    """Window attention with masked padding and the resizing of the fusions against their 64-bit calculation.

    .. code-block:: python

        layer_rows(s, "cuda")
    """
    b, rows = s.cfg["backbone"], []
    window, heads = int(b["hrformer_s"]["window"]), b["hrformer_s"]["heads"]
    for side, k in GRIDS[-1:] if small else GRIDS:
        g = _generator(s, f"attention-{side}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(side)
            exact, own = (WindowAttention(b["widths"][k], heads[k], window) for _ in range(2))
        exact = exact.double()
        own.load_state_dict(exact.state_dict())
        own.to(device)
        x = torch.randn(1 if side == 256 else 2, side, side, b["widths"][k], generator=g, dtype=torch.float64)
        rows.append(compare(f"window attention {side} px", own, exact, [x], device, g))
    for size, target in ((32, 256),) if small else ((32, 64), (32, 256), (128, 256)):
        g = _generator(s, f"upsample-{size}-{target}")
        x = torch.randn(1, 8, size, size, generator=g, dtype=torch.float64)
        to = (target, target)
        rows.append(compare(f"resizing {size} to {target} px", lambda v, to=to: upsample(v, to), lambda v, to=to:
                            F.interpolate(v, size=to, mode="bilinear", align_corners=False), [x], device, g))
    return rows


def network_row(s: HRStudy, system: str, device: str, side: int = 128) -> dict[str, Any]:
    """The whole network on the device and on the CPU with equal weights, in training mode without dropout.

    The predicted offsets and weights of DCNv4 start at zero and would hide its sampling, so they get random values.

    .. code-block:: python

        network_row(s, "hrvmamba_s", "cuda")["forward"]        # relative L2 distance of logits and flow
    """
    g, model = _generator(s, f"network-{system}"), quiet(build_model(s, system)).float()
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, DeformableConv):
                m.offsets.weight.copy_(0.02 * torch.randn(m.offsets.weight.shape, generator=g))
                m.offsets.bias.copy_(0.5 * torch.randn(m.offsets.bias.shape, generator=g))
        x, angle = torch.rand(2, 1, side, side, generator=g), torch.tensor([1.0, 4.0])
        state = {k: v.clone() for k, v in model.state_dict().items()}
        wanted = model(x, angle)
        model.load_state_dict(state)                           # the running statistics have moved
        model.to(device)
        with exact_products():
            found = model(x.to(device), angle.to(device))
    heads = [*(f"heatmap {k}" for k in range(LEVELS)), "flow"]
    pairs = [(a.cpu().double(), b.double()) for a, b in zip([*found["heatmaps"], found["flow"]],
                                                            [*wanted["heatmaps"], wanted["flow"]], strict=True)]
    bad = [x for head, (a, b) in zip(heads, pairs, strict=True)
           for x in [*nonfinite(f"device, {head}", a), *nonfinite(f"CPU, {head}", b)]]
    if bad:
        return {"check": f"network {system}", "nonfinite": bad}
    return {"check": f"network {system}", "forward": largest([distance(a, b, 2) for a, b in pairs])}


def sampling_parts(model: nn.Module) -> dict[str, torch.Tensor]:
    """What DCNv4 and the selective scans learn: offsets, modulation weights and scan parameters of every block.

    .. code-block:: python

        len(sampling_parts(build_model(s, "hrvmamba_s")))        # 7 parts of 44 blocks
    """
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, StateSpace):
            for part, own in (("offsets", range(18)), ("modulation weights", range(18, 27))):
                rows = [27 * k + i for k in range(m.sample.groups) for i in own]
                out[f"{name}: {part}"] = torch.cat([m.sample.offsets.weight[rows].flatten(),
                                                    m.sample.offsets.bias[rows]]).detach().cpu()
            for part in ("parameters_of", "step_weight", "step_bias", "decay", "skip"):
                out[f"{name}: {part}"] = getattr(m, part).detach().cpu().clone()
    return out


def learning_row(s: HRStudy, system: str, device: str, side: int = 128, updates: int = 4) -> dict[str, Any]:
    """A few updates towards random targets: all gradients must be finite, and DCNv4 and the scans must learn.

    There is no weight decay, so a value moves only if it had a gradient. DCNv4 starts with zero weights: they get a
    gradient in the first update, its offsets and the scans behind it only later. ``unmoved`` is judged at the end.

    .. code-block:: python

        learning_row(s, "hrvmamba_s", "cuda")["unmoved"]        # []
    """
    g, model, row = _generator(s, f"learning-{system}"), quiet(build_model(s, system)), {"check": f"learning {system}"}
    x, angle = torch.rand(2, 1, side, side, generator=g).to(device), torch.tensor([1.0, 4.0], device=device)
    before, model = sampling_parts(model), model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    targets: list[torch.Tensor] = []
    for k in range(updates):
        optimizer.zero_grad(set_to_none=True)
        out = model(x, angle)
        maps = [*out["heatmaps"], out["flow"]]
        targets = targets or [torch.rand(m.shape, generator=g).to(device) for m in maps]
        sum((m - t).square().mean() for m, t in zip(maps, targets, strict=True)).backward()
        bad = gradient_problems(model)
        if bad:
            return row | {"nonfinite": [f"update {k + 1}, {x}" for x in bad]}
        optimizer.step()
    return row | {"updates": updates, "unmoved": [n for n, v in sampling_parts(model).items()
                                                  if torch.equal(v, before[n])]}


def strict_problem(s: HRStudy, device: str, side: int) -> str | None:
    """The message of the first operation that has no deterministic version, or ``None``.

    .. code-block:: python

        strict_problem(s, "cuda", 256)
    """
    for system in SYSTEMS:
        model = build_model(s, system).to(device)
        try:
            out = model(torch.rand(2, 1, side, side, device=device), torch.tensor([1.0, 4.0], device=device))
            (sum(z.square().mean() for z in out["heatmaps"]) + out["flow"][:, 0].mean()).backward()
        except RuntimeError as err:
            if "deterministic" not in str(err):
                raise
            return f"{system}: {str(err).splitlines()[0]}"
    return None


def run_checks(s: HRStudy, device: str, small: bool = False) -> dict[str, Any]:
    """Run all checks; ``passed`` says whether the study may go on, ``failed`` names what is outside its tolerance.

    Strict deterministic settings must be on. An operation without a deterministic version is no failure: the setting is
    then relaxed for all systems and recorded.
    ``small`` leaves out the large grids, for a run on the CPU.

    .. code-block:: python

        run_checks(s, "cuda")["failed"]        # []
    """
    limits, cuda, failed = s.cfg["checks"], device.startswith("cuda"), []
    built = O.load(s) if cuda else O.built(s)
    problem = strict_problem(s, device, 32 if small else 128)
    if problem:
        torch.use_deterministic_algorithms(True, warn_only=True)
    O.CALLS.clear()
    with exact_products():
        rows = operator_rows(s, device, small) + layer_rows(s, device, small)
    kernels = dict(O.CALLS)
    rows += [check(s, system, device, 32 if small else 128) for check in (network_row, learning_row)
             for system in SYSTEMS]
    for row in rows:
        failed += [f"{row['check']}: {x}" for x in row.get("nonfinite", [])]
        failed += [f"{row['check']}: no update moved {x}" for x in row.get("unmoved", [])]
        most = limits["network"] if row["check"].startswith("network") else None
        for key in ("forward", "backward", "repeat"):
            if key in row and not row[key] <= (most or limits[key]):
                failed.append(f"{row['check']}: {key} {row[key]:.2e}")
    graphs, b = {}, s.cfg["backbone"]
    side = 32 if small else 256
    # Branch k exists in stages 2 to 4 from stage max(k + 1, 2) on.
    expected = {f"{side >> k}x{side >> k}": b["blocks"] * sum(b["modules"][max(k - 1, 0):]) for k in range(4)}
    for system in SYSTEMS:
        model = build_model(s, system).to(device).eval()
        graphs[system] = trace(model, torch.rand(1, 1, side, side, device=device), torch.tensor([2.0], device=device))
        if system != SYSTEMS[0] and (graphs[system]["blocks"] != expected
                                     or graphs[system]["fusions"] != sum(b["modules"])):
            failed.append(f"{system}: executed blocks {graphs[system]['blocks']}, expected {expected}")
        python = [k for k in graphs[system]["kernels"] if k.endswith(":python")]
        if cuda and python:
            failed.append(f"{system}: {python} ran instead of the compiled kernels")
    blocks = sum(expected.values())
    if graphs["hrvmamba_s"]["dcnv4"] != blocks:
        failed.append(f"hrvmamba_s: {graphs['hrvmamba_s']['dcnv4']} calls of DCNv4, expected {blocks}")
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return {"passed": not failed, "failed": failed, "rows": rows, "graphs": graphs,
            "kernels_in_operator_checks": kernels, "tolerances": dict(limits), "strict": problem is None,
            "not_deterministic": problem,
            "device": torch.cuda.get_device_name() if cuda else "cpu", "operators": (built or {}).get("binaries")}


__all__ = ["compare", "deform_case", "distance", "exact_products", "gradient_problems", "largest", "layer_rows",
           "learning_row", "network_row", "nonfinite", "operator_rows", "quiet", "run_checks", "sampling_parts",
           "scan_case", "strict_problem"]
