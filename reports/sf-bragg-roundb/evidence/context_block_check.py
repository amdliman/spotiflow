"""Do the trained blocks of the `context` stage change the detector, and how far does the attention reach?

A block starts as the identity. If training had left it there, equal results of both arms would say nothing about
context. Four frames of the primary validation panel per view and angle, the final weights, CPU; nothing is written.

.. code-block:: bash

    PYTHONPATH=src BRAGG_ROUNDB_CONFIG=configs/roundb_mixed.yaml \
        python reports/sf-bragg-roundb/evidence/context_block_check.py attention 0
"""

import sys

import numpy as np
import torch

from bragg_spotiflow.round7.arrays import load_part
from bragg_spotiflow.roundb.context import ContextBlock, context_model
from bragg_spotiflow.roundb.settings import load_roundb


def rms(x: torch.Tensor) -> float:
    """Root mean square."""
    return float(x.pow(2).mean().sqrt())


@torch.no_grad()
def main(arm: str, seed: int) -> None:
    """Print the size of both parts of the block, the effect of leaving it out, and the reach of the attention.

    .. code-block:: python

        main("attention", 0)
    """
    torch.set_num_threads(6)
    b = load_roundb()
    part = load_part(b.a, "primary")
    f = part.frames.assign(at=np.arange(len(part.frames)))
    rows = np.sort(f.groupby(["kind", "alpha_mrad"])["at"].apply(lambda v: v.iloc[:: len(v) // 4].iloc[:4]).to_numpy())
    x = torch.from_numpy(np.array(part.windows[rows], np.float32))[:, None]
    angle = torch.from_numpy(f["alpha_mrad"].to_numpy()[rows].astype(np.float32))
    model = context_model(b, seed, arm).eval()
    model.load_state_dict(torch.load(b.root / "fits" / arm / f"seed-{seed}" / "pass-4.pt", map_location="cpu",
                                     weights_only=False)["model"])
    block = next(m for m in model.modules() if isinstance(m, ContextBlock))
    seen = {}
    hooks = [block.register_forward_hook(lambda m, i, o: seen.update(before=i[0], after=o)),
             block.mix.register_forward_hook(lambda m, i, o: seen.update(tokens=i[0], mix=o)),
             block.leave.register_forward_hook(lambda m, i, o: seen.update(leave=o))]
    full = model(x, angle, None, supervised=1)[0]["heatmaps"][0]
    for h in hooks:
        h.remove()
    size = rms(seen["before"])
    print(f"{arm}-s{seed}, {len(rows)} frames: size relative to the features that enter the block: "
          f"mixing {rms(seen['mix']) / size:.2f}, feed-forward {rms(seen['leave']) / size:.2f}")
    if arm == "attention":
        a, t = block.mix, seen["tokens"]
        n, c = t.shape[1], t.shape[2]
        q, k = (g(t + a.position).view(len(t), n, a.heads, c // a.heads).transpose(1, 2) for g in (a.query, a.key))
        weight = (q @ k.transpose(2, 3) / (c // a.heads) ** 0.5).softmax(dim=-1).mean(0)          # heads, to, from
        side = torch.arange(int(n**0.5))
        at = torch.cartesian_prod(side, side).float()
        near = ((at[:, None] - at[None]).abs().amax(-1) <= 2).float()
        inside, even = (weight * near).sum(-1).mean(-1), float(near.mean())
        print(f"{arm}-s{seed}: attention weight outside the 5 x 5 tokens that the convolution sees, per head: "
              + ", ".join(f"{1 - v:.2f}" for v in inside.tolist()) + f" (even attention: {1 - even:.2f})")

    def skip(name: str) -> torch.Tensor:
        """The logits with one part of the block left out."""
        layer = {"mixing": block.mix, "block": block}[name]
        h = layer.register_forward_hook(lambda m, i, o: i[0] if name == "block" else torch.zeros_like(o))
        out = model(x, angle, None, supervised=1)[0]["heatmaps"][0]
        h.remove()
        return out

    print(f"{arm}-s{seed}: change of the finest heatmap logits, relative to their size, without mixing "
          f"{rms(skip('mixing') - full) / rms(full):.2f}, without the block "
          f"{rms(skip('block') - full) / rms(full):.2f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
