# ruff: noqa
# As it ran on 2026-12-29; only the line breaks were changed. Kernel times of the query attention. Arguments: frames, repeats.
# $S is a scratch folder.
import torch, sys, math, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend as K

torch.cuda.set_per_process_memory_fraction(0.28)
B, Q, H, D = int(sys.argv[1]), 2000, 4, 32
n = int(sys.argv[2])
g = torch.Generator("cuda").manual_seed(0)


def best(f):
    ev = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        r = f()
        b.record()
        torch.cuda.synchronize()
        ev.append(a.elapsed_time(b))
        del r
    return min(ev)


q, k, v = (torch.randn(B, H, Q, D, device="cuda", generator=g, requires_grad=True) for _ in range(3))
up = torch.randn(B, H, Q, D, device="cuda", generator=g)


def memeff():
    with sdpa_kernel(K.EFFICIENT_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v)


def flash():
    with sdpa_kernel(K.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16()).float()


def explicit():
    return (q @ k.transpose(2, 3) / math.sqrt(D)).softmax(-1) @ v


ref = torch.autograd.grad(memeff(), (q, k, v), up)
o = memeff()
for name, f in (
    ("memory-efficient fp32", memeff),
    ("flash bf16", flash),
    ("explicit fp32", explicit),
    ("explicit tf32", explicit),
):
    torch.backends.cuda.matmul.allow_tf32 = name.endswith("tf32")
    try:
        t0 = best(f)
        t1 = best(lambda: torch.autograd.grad(f(), (q, k, v), up))
        gr = torch.autograd.grad(f(), (q, k, v), up)
        x = f()
        print(
            f"{name:24s} B={B}: forward {t0:6.2f} ms, forward+backward {t1:6.2f} ms, rel. diff value {float((x - o).norm() / o.norm()):.1e} grads {[f'{float((a - b).norm() / b.norm()):.1e}' for a, b in zip(gr, ref)]}",
            flush=True,
        )
        del gr, x
    except torch.OutOfMemoryError:
        print(name, "does not fit here", flush=True)
    torch.cuda.empty_cache()
