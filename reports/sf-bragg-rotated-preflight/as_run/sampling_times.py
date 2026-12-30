# ruff: noqa
# As it ran on 2026-12-29; only the line breaks were changed. Kernel times of the image sampling and its gradient. Arguments: frames, repeats.
# $S is a scratch folder.
import torch, sys, torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(0.28)
B, Q, G, L, P, d = int(sys.argv[1]), 2000, 4, 4, 4, 32
n = int(sys.argv[2])
g = torch.Generator("cuda").manual_seed(0)
cells = 65536 + 16384 + 4096 + 1024
M = B * cells * G
bags = B * Q * G
k = L * P * 4
mem = torch.randn(M, d, device="cuda", generator=g, requires_grad=True)
side = torch.tensor([256, 128, 64, 32], device="cuda")
first = torch.tensor([0, 65536, 81920, 86016], device="cuda")
fr = torch.arange(B, device="cuda")[:, None, None, None, None]
r = (torch.rand(B, Q, G, L, P, device="cuda", generator=g) * (side[:, None] - 1)).long()
c = (torch.rand(B, Q, G, L, P, device="cuda", generator=g) * (side[:, None] - 1)).long()
corner = fr * cells + first[:, None] + r * side[:, None] + c
rows = (
    (
        torch.stack([corner, corner + 1, corner + side[:, None], corner + side[:, None] + 1], -1) * G
        + torch.arange(G, device="cuda")[:, None, None, None]
    )
    .flatten(3)
    .flatten(0, 2)
)
share = torch.rand(bags, k, device="cuda", generator=g, requires_grad=True)
up = torch.randn(bags, d, device="cuda", generator=g)


def best(f):
    ev = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        x = f()
        b.record()
        torch.cuda.synchronize()
        ev.append(a.elapsed_time(b))
        del x
    return min(ev)


def old():
    return F.embedding_bag(rows, mem, mode="sum", per_sample_weights=share)


def share_bmm():
    return torch.bmm(mem.detach().index_select(0, rows.flatten()).view(bags, k, d), up[:, :, None])[:, :, 0]


def share_sum():
    return (mem.detach().index_select(0, rows.flatten()).view(bags, k, d) * up[:, None]).sum(-1)


def by_sort():
    order = torch.sort(rows.flatten().int(), stable=True)
    counts = torch.searchsorted(order.values, torch.arange(M, device="cuda", dtype=torch.int32))
    return F.embedding_bag(
        torch.div(order.indices, k, rounding_mode="floor"),
        up,
        counts,
        mode="sum",
        per_sample_weights=share.detach().flatten()[order.indices],
    )


def by_csr():
    ptr = torch.arange(0, bags * k + 1, k, device="cuda")
    w = torch.sparse_csr_tensor(ptr, rows.flatten(), share.detach().flatten(), (bags, M), check_invariants=False)
    return w.transpose(0, 1) @ up


def by_add():
    return torch.zeros(M, d, device="cuda").index_add_(
        0, rows.flatten(), (share.detach()[:, :, None] * up[:, None]).view(-1, d)
    )


gm, gs = torch.autograd.grad(old(), (mem, share), up)
rel = lambda a, b: float((a - b).norm() / b.norm())
print(
    f"B={B} old forward {best(old):.2f} ms; forward+backward {best(lambda: torch.autograd.grad(old(), (mem, share), up)):.2f} ms",
    flush=True,
)
for f, ref in ((share_bmm, gs), (share_sum, gs), (by_sort, gm), (by_add, gm), (by_csr, gm)):
    try:
        print(f"{f.__name__:10s} {best(f):7.2f} ms, relative difference {rel(f(), ref):.1e}", flush=True)
    except Exception as e:
        print(f.__name__, type(e).__name__, str(e)[:150], flush=True)
    torch.cuda.empty_cache()
