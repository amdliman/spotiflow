"""Does bfloat16 inside the query attention change the outputs, the gradients or the learning of the center detectors?

Needs a GPU and the prepared arrays of ``rehearsal.py prep`` (real rotated training frames) below ``$S/real``.

.. code-block:: bash

    export S=/some/scratch PYTHONPATH=src
    python reports/sf-bragg-rotated-preflight/attention_check.py same ordinary 1500          # also diffusion, advanced
    TF32=0 python reports/sf-bragg-rotated-preflight/attention_check.py same ordinary 1500   # full 32-bit convolutions
    python reports/sf-bragg-rotated-preflight/attention_check.py repeat ordinary 1500        # the same training twice
    python reports/sf-bragg-rotated-preflight/attention_check.py learn ordinary 1500 120     # 120 updates, four runs
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

S = Path(os.environ["S"])
os.environ["BRAGG_SPOTIFLOW_RUNS"] = str(S / "real" / "runs")
os.environ["BRAGG_ROTATED_CONFIG"] = str(S / "real" / "rotated.yaml")

from bragg_spotiflow.rotated import arms as A  # noqa: E402
from bragg_spotiflow.rotated import training as T  # noqa: E402
from bragg_spotiflow.rotated.settings import SHARED, load_study  # noqa: E402
from bragg_spotiflow.round5.training import loader  # noqa: E402
from bragg_spotiflow.roundb import setmodel as M  # noqa: E402

SIZE, REVISION = 8, "8125dc7"
BF16, NEW_ASSIGN = M.QueryAttention.forward, A.assign_beside


def full_precision(self: M.QueryAttention, h: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """The attention of the final code without the conversion to bfloat16."""
    size, n, c = h.shape
    q, k, v = (f(z).view(size, n, self.heads, c // self.heads).transpose(1, 2)
               for f, z in ((self.query, h + position), (self.key, h + position), (self.value, h)))
    return self.output(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(size, n, c))


def committed() -> ModuleType:
    """``roundb/setmodel.py`` as it was before this study: explicit 32-bit softmax attention, index-select sampling."""
    path = S / "setmodel_committed.py"
    path.write_text(subprocess.run(["git", "show", f"{REVISION}:src/bragg_spotiflow/roundb/setmodel.py"], text=True,
                                   check=True, capture_output=True).stdout)
    spec = importlib.util.spec_from_file_location("setmodel_committed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def use(attention: Callable[..., torch.Tensor], assign: Callable[..., Any] = NEW_ASSIGN) -> None:
    """Select the implementation that the next arm or step uses."""
    M.QueryAttention.forward, A.assign_beside = attention, assign


def outputs(arm: A.CenterArm, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Loss, gradients, logits and centers of a training step without the step."""
    seen, original = [], A.set_loss

    def spy(z: torch.Tensor, c: torch.Tensor, *rest: Any) -> dict[str, torch.Tensor]:
        seen.append((z.detach().clone(), c.detach().clone(), rest[2]))
        return original(z, c, *rest)

    A.set_loss = spy
    arm.optimizer.zero_grad(set_to_none=True)
    terms, _ = arm.terms(batch, 500)
    (terms["loss"] + terms.get("auxiliary", 0)).backward()
    A.set_loss = original
    grads = {n: p.grad.clone() for n, p in arm.model.named_parameters() if p.grad is not None}
    return {"loss": float(terms["loss"].detach()), "grads": grads, "seen": seen}


def compare(x: dict[str, Any], y: dict[str, Any]) -> str:
    """Differences of two :func:`outputs` in the units of the study."""
    text = [f"loss {x['loss']:.6f} / {y['loss']:.6f}"]
    for name, inside in (("U-Net", True), ("decoder", False)):
        a, b = (torch.cat([g.flatten() for n, g in v["grads"].items() if n.startswith("image") == inside])
                for v in (x, y))
        text.append(f"{name} gradient: difference {float((a - b).norm() / b.norm()):.1e}, cosine "
                    f"{float(torch.dot(a, b) / a.norm() / b.norm()):.6f}")
    z, c = (torch.stack([p[i] - q[i] for p, q in zip(x["seen"], y["seen"], strict=True)]) for i in (0, 1))
    d = torch.linalg.vector_norm(c, dim=-1).flatten()
    text.append(f"center shift median {float(d.median()):.1e}, 99.9% {float(d.kthvalue(int(.999 * len(d)))[0]):.1e}, "
                f"max {float(d.max()):.1e} px")
    text.append(f"logit rms {float(z.pow(2).mean().sqrt()):.1e}")
    pairs = [[set(zip(*(v.tolist() for v in f), strict=True)) for e in run["seen"] for f in e[2]] for run in (x, y)]
    changed = sum(len(a - b) for a, b in zip(*pairs, strict=True)) / sum(map(len, pairs[1]))
    text.append(f"changed assignments {100 * changed:.2f}%")
    return "; ".join(text)


def main(what: str, system: str, queries: int, updates: int) -> None:
    """``same``: implementations at the same trained weights. ``repeat``, ``learn``: whole trainings from one start."""
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMORY", "0.3")))
    s = load_study()
    T.configure(s)
    torch.backends.cudnn.allow_tf32 = os.environ.get("TF32", "1") == "1"       # the study keeps the default, 1
    data, old = T.fit_data(s), committed()
    s.v2["train"]["microbatch"] = SIZE                          # half a real batch, to fit beside other users
    order = np.concatenate([data.schedule.positions(0, k) for k in range(8)])        # eight passes
    names = data.part.frames["frame_id"].to_numpy(object)
    start = A.make_arm(s, SHARED, 0, 1, "cpu").model.state_dict()
    # The last six batches are never trained on.
    batches = list(loader(s, data.examples(system), order[:SIZE * (updates + 6)].tolist(), "cuda"))

    def train(noise: float = 0.0) -> tuple[A.CenterArm, np.ndarray]:
        arm = A.make_arm(s, system, 0, updates, "cuda", queries, start, names)
        g = torch.Generator("cuda").manual_seed(1)
        with torch.no_grad():
            for p in arm.model.parameters():
                p.mul_(1 + noise * torch.randn(p.shape, generator=g, device=p.device))
        return arm, np.array([arm.step([batches[u]], u)["loss"] for u in range(updates)])

    if what == "same":
        use(BF16)
        arm = train()[0]
        for k in range(updates, updates + 3):
            b, found = batches[k], {}
            for name, attention in (("32 bits", full_precision), ("bf16", BF16), ("32 bits again", full_precision)):
                use(attention)
                found[name] = outputs(arm, b)
            print(f"{system}, batch {k}")
            for name in ("32 bits again", "bf16"):
                print(f"  {name} against 32 bits:", compare(found[name], found["32 bits"]), flush=True)
            if system != "advanced":                           # the committed code has no auxiliary task
                model, arm.model = arm.model, old.SetDetector(s.centers, system, 0, start).cuda()
                arm.model.load_state_dict(model.state_dict())
                use(full_precision, assign=A.start_assignment)
                print(f"  32 bits against {REVISION}:", compare(found["32 bits"], outputs(arm, b)), flush=True)
                arm.model = model
        return
    if what == "repeat":
        ends = [torch.cat([v.flatten().double().cpu() for v in train()[0].model.state_dict().values()])
                for _ in range(2)]
        print(f"{system}: two runs of {updates} updates, weights identical bit by bit: {torch.equal(*ends)}")
        return
    curves = {}
    for name, attention, noise in (("32 bits", full_precision, 0.0), ("32 bits, start changed by 1e-6",
                                                                      full_precision, 1e-6),
                                   ("32 bits, start changed by -1e-6", full_precision, -1e-6), ("bf16", BF16, 0.0)):
        use(attention)
        arm, curves[name] = train(noise)
        use(BF16)                                              # one implementation judges all trained weights
        held = [outputs(arm, b)["loss"] for b in batches[updates:]]
        end = slice(-(updates // 4), None)
        apart = np.sqrt(np.mean((curves[name][end] - curves["32 bits"][end]) ** 2))
        print(f"{system}, {updates} updates, {name}: training loss of the last quarter {curves[name][end].mean():.4f}, "
              f"loss on 6 new batches {np.mean(held):.4f}, rms difference to the first run {apart:.4f}", flush=True)
        del arm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40)
