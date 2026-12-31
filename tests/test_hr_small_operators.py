"""DCNv4, selective scan, cross scan, window attention and resizing against references that share no code with them."""

from __future__ import annotations

import math
import re

import pytest
import torch
import torch.nn.functional as F

from bragg_spotiflow.config import PROJECT_ROOT, json_sha256
from bragg_spotiflow.hr_small import checks as C
from bragg_spotiflow.hr_small import hrformer as H
from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small.hrvmamba import cross_merge, cross_scan
from bragg_spotiflow.hr_small.layers import upsample
from bragg_spotiflow.hr_small.settings import load_study

SIZES = [(5, 7), (6, 6), (1, 9)]


def random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


# --------------------------------------------------------------------------------------------------------------- DCNv4


def deform_by_hand(value: torch.Tensor, packed: torch.Tensor, groups: int) -> torch.Tensor:
    """Every output pixel, group and sample in plain loops, from the published definition."""
    b, h, w, c = value.shape
    own, out = c // groups, torch.zeros_like(value)
    for n, y, x, g in ((n, y, x, g) for n in range(b) for y in range(h) for x in range(w) for g in range(groups)):
        p = packed[n, y, x, 27 * g:27 * (g + 1)]
        for k, (i, j) in enumerate((i, j) for i in range(3) for j in range(3)):
            column, row = x + i - 1 + float(p[2 * k]), y + j - 1 + float(p[2 * k + 1])
            for r in (math.floor(row), math.floor(row) + 1):
                for q in (math.floor(column), math.floor(column) + 1):
                    if 0 <= r < h and 0 <= q < w:
                        share = (1 - abs(row - r)) * (1 - abs(column - q))
                        out[n, y, x, g * own:(g + 1) * own] += share * p[18 + k] * value[n, r, q, g * own:(g + 1) * own]
    return out


@pytest.mark.parametrize(("h", "w"), SIZES)
def test_dcnv4_reads_fractional_positions_with_its_weights(h: int, w: int) -> None:
    groups = 2
    value, packed = random(2, h, w, 8), 1.7 * random(2, h, w, 56, seed=1)
    assert torch.allclose(O.deform_cpu(value, packed, groups), deform_by_hand(value, packed, groups), atol=1e-12)
    # The two spare numbers per pixel do nothing, and the first offset of a pair moves along the columns.
    assert torch.equal(O.deform_cpu(value, packed.index_fill(3, torch.tensor([54, 55]), 9.0), groups),
                       O.deform_cpu(value, packed, groups))
    one = torch.zeros(1, 5, 7, 32, dtype=torch.float64)
    one[..., 8], one[..., 18 + 4] = 2.0, 1.0                                  # the central sample moves two columns on
    grid = random(1, 5, 7, 4, seed=2)
    assert torch.allclose(O.deform_cpu(grid, one, 1)[:, :, :5], grid[:, :, 2:])


def test_dcnv4_gradients() -> None:
    value, packed = random(1, 3, 4, 4).requires_grad_(), (0.8 * random(1, 3, 4, 32, seed=1)).requires_grad_()
    assert torch.autograd.gradcheck(lambda v, p: O.deform_cpu(v, p, 1), (value, packed))


# ----------------------------------------------------------------------------------------------------------------- scan


def scan_by_hand(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
                 d: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The recurrence step by step, one channel at a time."""
    n, channels, length = u.shape
    own, out = channels // b.shape[1], torch.zeros_like(u)
    for i in range(n):
        for k in range(channels):
            state = torch.zeros(a.shape[1], dtype=u.dtype)
            for x in range(length):
                t = F.softplus(delta[i, k, x] + bias[k])
                state = torch.exp(t * a[k]) * state + t * b[i, k // own, :, x] * u[i, k, x]
                out[i, k, x] = (c[i, k // own, :, x] * state).sum() + d[k] * u[i, k, x]
    return out


def scan_inputs(length: int, states: int) -> list[torch.Tensor]:
    n, k, own = 2, 4, 3
    return [random(n, k * own, length), random(n, k * own, length, seed=1), -torch.exp(random(k * own, states, seed=2)),
            random(n, k, states, length, seed=3), random(n, k, states, length, seed=4), random(k * own, seed=5),
            random(k * own, seed=6)]


@pytest.mark.parametrize(("length", "states"), [(1, 1), (2, 1), (15, 1), (16, 1), (17, 2), (35, 1)])
def test_the_scan_is_the_recurrence(length: int, states: int) -> None:
    tensors = scan_inputs(length, states)
    assert torch.allclose(O.scan_cpu(*tensors), scan_by_hand(*tensors), atol=1e-12)


def test_scan_gradients() -> None:
    assert torch.autograd.gradcheck(O.scan_cpu, [v.requires_grad_() for v in scan_inputs(11, 2)])


def test_the_scan_forgets_nothing_over_a_full_grid() -> None:
    """With a decay of almost zero the last of 65,536 positions still holds the first one."""
    length = 65536
    u = torch.zeros(1, 4, length, dtype=torch.float64)
    u[..., 0] = 1.0
    one = torch.ones(1, 4, 1, length, dtype=torch.float64)
    step = math.log(math.expm1(1e-3))                                           # softplus of this is 0.001
    y = O.scan_cpu(u, torch.zeros_like(u), -torch.ones(4, 1, dtype=torch.float64), one, one,
                   torch.zeros(4, dtype=torch.float64), torch.full((4,), step, dtype=torch.float64))
    at = torch.tensor([0, 1, 255, 256, 257, 5000])
    assert torch.allclose(y[0, 0, at], 1e-3 * torch.exp(-1e-3 * at.double()), rtol=1e-9)


@pytest.mark.parametrize(("h", "w"), SIZES)
def test_four_directions_visit_every_pixel_once_and_merge_to_four_times_the_input(h: int, w: int) -> None:
    x = torch.arange(float(2 * 3 * h * w)).reshape(2, 3, h, w)
    y = cross_scan(x)
    assert torch.equal(cross_merge(y, h, w), 4 * x)
    assert all(torch.equal(y[:, k].sort(-1).values, x.flatten(2)) for k in range(4))
    assert torch.equal(y[0, 1, 0, :h], x[0, 0, :, 0]) and torch.equal(y[:, 2], y[:, 0].flip(-1))
    assert torch.equal(y[:, 3], y[:, 1].flip(-1))


# ------------------------------------------------------------------------------------------------------------- compiled


def test_the_checks_notice_a_wrong_operator() -> None:
    g = torch.Generator().manual_seed(0)
    case = C.deform_case(g, 1, 8, 6, 2)

    def swapped(value: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        return O.deform_cpu(value.transpose(1, 2), packed.transpose(1, 2), 2).transpose(1, 2)

    right = C.compare("dcnv4", lambda v, p: O.deform_cpu(v, p, 2), lambda v, p: O.deform_cpu(v, p, 2), case, "cpu", g)
    wrong = C.compare("dcnv4", swapped, lambda v, p: O.deform_cpu(v, p, 2), case, "cpu", g)
    limits = load_study().cfg["checks"]
    assert right["forward"] < limits["forward"] and right["backward"] < limits["backward"]
    assert wrong["forward"] > 100 * limits["forward"]


def test_correct_32_bit_operators_pass_the_checks_at_full_size() -> None:
    """Among a million samples some would lie so close to a pixel center that rounding changes their gradient."""
    s = load_study()
    limits, widths = s.cfg["checks"], s.cfg["backbone"]["widths"]
    for side, k in C.GRIDS:
        g, groups = torch.Generator().manual_seed(side), widths[k] // 16
        case = C.deform_case(g, 1, side, side, groups)
        offsets = case[1][..., :27 * groups].reshape(1, side, side, groups, 27)[..., :18]
        assert (offsets - offsets.round()).abs().min() >= 0.0099 and 2.5 < offsets.abs().max() < 3.0
        row = C.compare("DCNv4", lambda v, p, n=groups: O.deform(v, p, n), lambda v, p, n=groups: O.deform_cpu(v, p, n),
                        case, "cpu", g)
        assert all(row[x] <= 0.2 * limits[x] for x in ("forward", "backward", "repeat")), row


def test_the_sources_carry_their_licenses_and_name_every_local_change() -> None:
    folder = PROJECT_ROOT / "src" / "bragg_spotiflow" / "hr_small" / "csrc"
    for name, holder, text in (("dcnv4/LICENSE-OpenGVLab", "Copyright (c) 2022 OpenGVLab", "MIT License"),
                               ("scan/LICENSE-VMamba", "MzeroMiko", "MIT License"),
                               ("LICENSE-APACHE-2.0", "END OF TERMS AND CONDITIONS", "Apache License")):
        found = (folder / name).read_text()
        assert holder in found and text in found and name in (folder / "README.md").read_text()
    changed = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.suffix in (".cu", ".cuh", ".h", ".cpp")
               and "MODIFIED" in "".join(p.read_text().splitlines(keepends=True)[:12])}
    assert changed == {"dcnv4/dcnv4.h", "dcnv4/vision.cpp", "scan/cub_extra.cuh", "scan/reverse_scan.cuh"}
    rows = [x for x in (folder / "README.md").read_text().splitlines() if "**changed**" in x]
    assert {re.search("`(.+?)`", x)[1] for x in rows} == changed


def test_the_kernels_belong_to_their_sources() -> None:
    s = load_study()
    record = O.built(s)
    if record is None:
        pytest.skip("the kernels are not built here")
    assert O.folder(s).name == json_sha256(O.recipe(s))[:16]
    assert {k.split(".")[0] for k in record["binaries"]} == {"dcnv4_ext", "scan_ext"}


@pytest.mark.parametrize(("positions", "channels", "stride", "most"), [(65536, 64, 8, 512), (4 * 65536, 512, 1, 256),
                                                                      (49, 64, 8, 512), (13, 1024, 2, 256)])
def test_a_block_of_a_kernel_covers_whole_pixels(positions: int, channels: int, stride: int, most: int) -> None:
    step, block = O.launch_parameters(positions, channels, stride, most)
    pixels = block * step // channels
    assert step == stride and positions % pixels == 0 and (block <= most or pixels == 1)


@pytest.mark.parametrize(("b", "h", "w", "groups"), [(3, 9, 16, 4), (2, 7, 5, 2), (5, 3, 3, 2), (3, 64, 64, 8),
                                                     (3, 32, 32, 16)])
def test_no_block_of_a_kernel_runs_across_two_images(b: int, h: int, w: int, groups: int,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel takes the image from the first pixel of a block. GPU job 64265332 stopped at the first shape."""
    pixels = {}

    class Kernel:
        @staticmethod
        def dcnv4_forward(value: torch.Tensor, packed: torch.Tensor, *rest: float) -> torch.Tensor:
            pixels["forward"] = rest[-2] * rest[-3] // value.shape[3]
            return value.clone()

        @staticmethod
        def dcnv4_backward(value: torch.Tensor, packed: torch.Tensor, *rest: float) -> list[torch.Tensor]:
            pixels["backward"] = rest[-2] * rest[-3] // value.shape[3]
            return [torch.zeros_like(value), torch.zeros_like(packed)]

    monkeypatch.setattr(O, "_kernel", lambda name: Kernel)
    value = torch.zeros(b, h, w, 32 * groups, requires_grad=True)
    O._Deform.apply(value, torch.zeros(b, h, w, -(-27 * groups // 8) * 8), groups).sum().backward()
    assert pixels.keys() == {"forward", "backward"}
    for size in pixels.values():
        first = torch.arange(b * h * w) // size * size                        # first pixel of the block of each pixel
        assert size > 0 and torch.equal(first // (h * w), torch.arange(b * h * w) // (h * w))


def test_the_blocks_on_the_grids_of_the_networks_do_not_depend_on_the_batch() -> None:
    # Input sides 256 (study), 128 and 32 (checks). The search over the whole batch gave the same blocks here.
    widths = load_study().cfg["backbone"]["widths"]
    for side, (k, width) in ((s >> k, (k, c)) for s in (256, 128, 32) for k, c in enumerate(widths)):
        for stride, most in ((8, 512), (1, 256)):
            assert {O.launch_parameters(b * side * side, 2 * width, stride, most) for b in range(1, 65)} == {
                O.launch_parameters(side * side, 2 * width, stride, most)}, (side, k)


# ----------------------------------------------------------------------------------------------------------- attention


@pytest.mark.parametrize("size", [256, 128, 64, 32, 7, 10])
def test_windows_cover_the_grid_and_can_be_put_back(size: int) -> None:
    before, after = H.padding(size, 7)
    assert (size + before + after) % 7 == 0 and 0 <= after - before <= 1 and before + after < 7
    x = random(1, size + before + after, 14, 2)
    tokens = H.partition(x, 7)
    assert torch.equal(H.merge(tokens, 7, size + before + after, 14), x)
    assert torch.equal(tokens[0, 1, 8], x[0, 1, 7 + 1])                           # second window, second row and column


def test_the_position_bias_has_one_row_per_displacement() -> None:
    index = H.relative_index(7)
    assert index.min() == 0 and index.max() == 168 and len(index.unique()) == 169
    assert (index.diagonal() == 84).all()
    # Query (3, 2) and key (1, 5): two rows up, three columns to the right.
    assert index[3 * 7 + 2, 1 * 7 + 5] == (2 + 6) * 13 + (-3 + 6)


def attention_by_hand(m: H.WindowAttention, x: torch.Tensor) -> torch.Tensor:
    """Every pixel attends to the real pixels of its own window, one query at a time."""
    _, h, w, c = x.shape
    top, left, out = H.padding(h, 7)[0], H.padding(w, 7)[0], torch.zeros_like(x)
    own = c // m.heads
    for r, q in ((r, q) for r in range(h) for q in range(w)):
        rows, columns = ([k for k in range(n) if (k + off) // 7 == (at + off) // 7] for n, off, at in (
            (h, top, r), (w, left, q)))
        keys = [(i, j) for i in rows for j in columns]
        there = torch.stack([x[:, i, j] for i, j in keys], 1)
        for k in range(m.heads):
            part = slice(k * own, (k + 1) * own)
            bias = torch.stack([m.bias[(r - i + 6) * 13 + (q - j + 6), k] for i, j in keys])
            score = (m.key(there)[..., part] @ m.query(x[:, r, q])[:, part, None])[..., 0] / math.sqrt(own) + bias
            out[:, r, q, part] = (score.softmax(-1)[..., None] * m.value(there)[..., part]).sum(1)
    return m.project(out)


@pytest.mark.parametrize(("h", "w"), [(8, 10), (7, 14), (4, 9)])
def test_attention_ignores_padded_pixels(h: int, w: int) -> None:
    torch.manual_seed(0)
    m = H.WindowAttention(8, heads=2, window=7).double()
    torch.nn.init.normal_(m.bias)
    x = random(2, h, w, 8)
    assert torch.allclose(m(x), attention_by_hand(m, x), atol=1e-12)


@pytest.mark.parametrize("size", [256, 128, 64, 32])
def test_every_real_query_has_a_key(size: int) -> None:
    allowed = torch.isfinite(H._excluded(size, size, 7, torch.device("cpu")))[:, 0, 0]
    assert allowed.any(1).all() and int(allowed.sum()) == size * size


def test_attention_is_finite_in_the_corners_and_trains_its_bias() -> None:
    torch.manual_seed(0)
    m = H.WindowAttention(32, heads=1, window=7)
    x = torch.randn(1, 32, 32, 32, requires_grad=True)
    out = m(x)
    out[:, [0, 0, -1, -1], [0, -1, 0, -1]].square().sum().backward()
    assert out.isfinite().all() and x.grad.isfinite().all() and m.bias.grad.abs().sum() > 0
    # A corner pixel depends on its own window only.
    assert x.grad[0, 0, 0].any() and not x.grad[0, 10:22, 10:22].any()


# ------------------------------------------------------------------------------------------------------------ resizing


@pytest.mark.parametrize(("n", "target"), [(128, 256), (64, 256), (32, 256), (32, 64), (8, 24)])
def test_resizing_is_bilinear_with_its_gradient(n: int, target: int) -> None:
    ramp = torch.arange(float(n), dtype=torch.float64)
    x = (ramp[:, None] + 100 * ramp).expand(1, 2, n, n).clone().requires_grad_()
    y = upsample(x, (target, target))
    centers = ((torch.arange(target, dtype=torch.float64) + 0.5) * n / target - 0.5).clamp(0, n - 1)
    assert torch.allclose(y[0, 0], centers[:, None] + 100 * centers, atol=1e-9)
    impulse = torch.zeros(1, 1, target, target, dtype=torch.float64)
    impulse[0, 0, 3, target - 2] = 1.0
    ours, = torch.autograd.grad((y * impulse).sum(), x)
    theirs, = torch.autograd.grad((F.interpolate(x, size=(target, target), mode="bilinear") * impulse).sum(), x)
    assert torch.allclose(ours, theirs, atol=1e-12) and float(ours.sum()) == pytest.approx(2.0)     # both channels
