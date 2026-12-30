# ruff: noqa
# As it ran on 2026-12-29; only the line breaks were changed. Price of an update, see ../timing_and_budget.md. Arguments: share of the GPU memory, repeats, queries.
# $S is a scratch folder.
"""Price of one update on an undisturbed GPU, rebuilt from repeated identical steps on a shared one.

Every GPU operation and every stretch of CPU work between two calls of the CUDA runtime gets its smallest duration over
the repeats. The sequence is then replayed: the CPU issues the work, the GPU does it in order, a synchronization waits."""

import os, re, sys, time, collections
from pathlib import Path

S = Path(os.environ["S"])
home = S / "real"
os.environ["BRAGG_SPOTIFLOW_RUNS"], os.environ["BRAGG_ROTATED_CONFIG"] = str(home / "runs"), str(home / "rotated.yaml")
import numpy as np, torch
from torch.profiler import profile, ProfilerActivity as PA
from bragg_spotiflow.rotated.settings import load_study, SHARED, CENTERS
from bragg_spotiflow.rotated import training as T
from bragg_spotiflow.rotated.arms import make_arm
from bragg_spotiflow.round5.training import loader
from bragg_spotiflow.train import configure_determinism

torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]))
repeats = int(sys.argv[2])
s = load_study()
T.configure(s)
data = T.fit_data(s)
size, micro = int(s.v2["train"]["effective_batch"]), int(s.v2["train"]["microbatch"])
order = data.schedule.positions(0, 0)
names = data.part.frames["frame_id"].to_numpy(object)
random = make_arm(s, SHARED, 0, 1, "cpu").model.state_dict()

if os.environ.get("CHUNK"):
    # For the measurement only: the long operations in pieces that fit between two interruptions by other programs.
    import torch.nn.functional as F
    from bragg_spotiflow.roundb import setmodel as M

    n = int(os.environ["CHUNK"])

    def fwd(ctx, memory, rows, share):
        ctx.save_for_backward(memory, rows, share)
        return torch.cat(
            [
                F.embedding_bag(r, memory, mode="sum", per_sample_weights=w)
                for r, w in zip(rows.chunk(n), share.chunk(n))
            ]
        )

    def bwd(ctx, up):
        memory, rows, share = ctx.saved_tensors
        a = b = None
        if ctx.needs_input_grad[0]:
            row, read = torch.sort(rows.flatten().int(), stable=True)
            first = torch.searchsorted(row, torch.arange(len(memory), device=row.device, dtype=row.dtype))
            a = F.embedding_bag(read // rows.shape[1], up, first, mode="sum", per_sample_weights=share.flatten()[read])
        if ctx.needs_input_grad[2]:
            b = torch.cat(
                [
                    torch.bmm(memory.index_select(0, r.flatten()).view(*r.shape, -1), g[..., None])[..., 0]
                    for r, g in zip(rows.chunk(n), up.chunk(n))
                ]
            )
        return a, None, b

    M.WeightedRows.forward, M.WeightedRows.backward = staticmethod(fwd), staticmethod(bwd)


def sequence(events):
    gpu = (
        {
            e.correlation_id(): e.duration_ns()
            for e in events
            if e.device_type() == torch.profiler.DeviceType.CUDA and e.correlation_id()
        }
        if hasattr(torch.profiler, "DeviceType")
        else {e.correlation_id(): e.duration_ns() for e in events if "CUDA" in str(e.device_type())}
    )
    calls = sorted(
        (e.start_ns(), e.start_ns() + e.duration_ns(), e.name(), e.correlation_id())
        for e in events
        if "CPU" in str(e.device_type())
        and e.name().startswith("cuda")
        and "Query" not in e.name()
        and "EventSync" not in e.name()
        and any(k in e.name() for k in ("LaunchKernel", "Memcpy", "Memset", "Synchronize"))
    )
    return calls, gpu


def price(system, queries):
    arm = make_arm(s, system, 0, 1000, "cuda", queries if system in CENTERS else None, random, names)
    group = list(loader(s, data.examples(system), order[size * 3 : size * 4].tolist(), "cuda"))
    for k in range(1, 3):
        arm.step(group, k)
    runs, wall = [], []
    for k in range(3, 3 + repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with profile(activities=[PA.CPU, PA.CUDA], acc_events=False) as p:
            t = time.perf_counter()
            arm.step(group, k)
            torch.cuda.synchronize()
            wall.append(time.perf_counter() - t)
        runs.append(sequence(p.profiler.kineto_results.events()))
    shapes = collections.Counter(tuple(c[2] for c in calls) for calls, _ in runs)
    shape, votes = shapes.most_common(1)[0]
    kept = [r for r in runs if tuple(c[2] for c in r[0]) == shape]
    gap = np.min([[0] + [max(0, b[0] - a[1]) for a, b in zip(c, c[1:])] for c, _ in kept], axis=0) / 1e9
    call = np.min([[b - a for a, b, _, _ in c] for c, _ in kept], axis=0) / 1e9
    work = np.array([[g.get(i, 0) for *_, i in c] for c, g in kept]) / 1e9
    out, wait = {}, None
    kinds = {e.correlation_id(): e.name() for e in p.profiler.kineto_results.events() if "CUDA" in str(e.device_type())}
    sent = [j for j, c in enumerate(runs[-1][0]) if "DtoH" in kinds.get(c[3], "") and j < len(shape) * 0.8][:3]
    if system in CENTERS and tuple(c[2] for c in runs[-1][0]) == shape:
        wait = sent[-1] + 1 + int(np.argmax(gap[sent[-1] + 1 :]))
        print(f"   the loss waits {gap[wait] * 1e3:.0f} ms at call {wait}, transfers at {sent}")
        gap[wait] = 0.0
    for label, w in (("min", work.min(0)), ("p25", np.percentile(work, 25, axis=0))):
        cpu = gpu = there = 0.0
        for j, (g, c, d, n) in enumerate(zip(gap, call, w, shape)):
            cpu += g
            if j == wait:
                cpu = max(cpu, there + 0.020)
            if sent and j == sent[-1] + 1:
                there = gpu
            if "Synchronize" in n:
                cpu = max(cpu, gpu) + 2e-6
            else:
                cpu += min(c, 2e-5)
                gpu = max(gpu, cpu) + d
        out[label] = max(cpu, gpu)
    if os.environ.get("TOP"):
        name = {}
        for _, g in kept:
            pass
        labels = {
            e.correlation_id(): e.name() for e in p.profiler.kineto_results.events() if "CUDA" in str(e.device_type())
        }
        last, total = runs[-1][0], collections.Counter()
        count = collections.Counter()
        for (_, _, n, i), d in zip(last, work.min(0)):
            total[re.sub(r"at::native::|\(anonymous namespace\)::", "", labels.get(i, n))[:90]] += d
            count[re.sub(r"at::native::|\(anonymous namespace\)::", "", labels.get(i, n))[:90]] += 1
        for n, d in total.most_common(int(os.environ["TOP"])):
            print(f"   {d * 1e3:7.1f} ms {count[n]:5d}  {n}")
    if os.environ.get("GAPS"):
        cpu = gpu = 0.0
        idle = []
        for j, (g, c, d, n) in enumerate(zip(gap, call, work.min(0), shape)):
            cpu += g
            if "Synchronize" in n:
                cpu = max(cpu, gpu) + 2e-6
            else:
                cpu += min(c, 2e-5)
                idle.append((max(0.0, cpu - gpu), j, g))
                gpu = max(gpu, cpu) + d
        print("   GPU idle in the replay %.1f ms; largest:" % (1e3 * sum(x[0] for x in idle)))
        for w, j, g in sorted(idle, reverse=True)[:8]:
            print(
                f"   {w * 1e3:6.1f} ms before call {j}: {labels.get(kept[-1][0][j][3], shape[j])[:60]} | previous {shape[j - 1]} {labels.get(kept[-1][0][j - 1][3], '')[:40]} (gap {g * 1e3:.1f} ms)"
            )
    peak = torch.cuda.max_memory_allocated() / 1e9
    torch.cuda.reset_peak_memory_stats()
    print(
        f"{system:10s} Q {queries}: replay {out['min']:.3f} (p25 {out['p25']:.3f}) s, kernels {work.min(0).sum():.3f} s, CPU gaps "
        f"{gap.sum():.3f} s, wall min {min(wall):.3f} median {np.median(wall):.3f}, {len(shape)} calls, {votes}/{repeats} alike, {peak:.1f} GB",
        flush=True,
    )
    del arm
    torch.cuda.empty_cache()


price("spotiflow", 0)
for q in map(int, sys.argv[3:]):
    for system in os.environ.get("ONLY", ",".join(CENTERS)).split(","):
        price(system, q)
