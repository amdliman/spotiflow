"""Is the angle conditioning (FiLM) of the trained Mixed detectors active, and do the context arms and D0 to D3 keep it?

Outputs checked: the finest heatmap logit of the context arms, and the query confidences of D0 to D3 after one decoder
evaluation. Not covered: flow, coarser heatmaps, centers, the penalty arms, the refiners, and the ranking heads R1 and
R3, which get the angle a second time through an embedding of their own.

One real detector-training frame per angle; nothing is written. For the context arms, which start from random
weights, FiLM is the identity at the start by design, so the trained reference weights are put into them here. One
process per seed.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-roundb/evidence/film_check.py Mixed 0
"""

import sys

import numpy as np
import torch

from bragg_spotiflow.round7.arrays import load_part
from bragg_spotiflow.round7.training import load_state
from bragg_spotiflow.roundb import diffusion as D
from bragg_spotiflow.roundb.context import context_model
from bragg_spotiflow.roundb.setmodel import SetDetector
from bragg_spotiflow.roundb.settings import load_roundb


def change(a: torch.Tensor, b: torch.Tensor) -> float:
    """Root mean square difference relative to the root mean square of ``a``."""
    return float((a - b).pow(2).mean().sqrt() / a.pow(2).mean().sqrt())


@torch.no_grad()
def main(arm: str, seed: int) -> None:
    """Print the modulation per angle, and what a wrong angle or no FiLM changes in the outputs named above.

    .. code-block:: python

        main("Mixed", 0)
    """
    torch.set_num_threads(8)
    b, angles = load_roundb(), (1.0, 2.0, 4.0)
    part = load_part(b.a, "train")
    alpha = part.frames["alpha_mrad"].to_numpy()
    rows = np.concatenate([np.flatnonzero(alpha == a)[:1] for a in angles])
    x = torch.from_numpy(np.array(part.windows[np.sort(rows)], np.float32))[:, None]
    own = torch.from_numpy(alpha[np.sort(rows)].astype(np.float32))
    wrong = torch.where(own == 4.0, 1.0, own * 2)
    state = load_state(b.a, arm, seed)["model"]
    models = {k: context_model(b, seed, k).eval() for k in ("conv", "attention")}
    for m in models.values():
        missing = m.load_state_dict(state, strict=False)
        assert not missing.unexpected_keys and all(".down_blocks.3." in k for k in missing.missing_keys)
    one = models["conv"]
    for name, film in one.films.items():
        gamma, beta = film.project(one.condition(torch.tensor(angles), None)).chunk(2, dim=1)
        text = [", ".join(f"{v:.3f}" for v in part.pow(2).mean(1).sqrt().tolist()) for part in (gamma, beta)]
        print(f"{arm}-s{seed} FiLM {name}: rms at 1, 2, 4 mrad: gamma {text[0]}; beta {text[1]}")
    outputs = {k: (lambda angle, m=m: m(x, angle, None, supervised=1)[0]["heatmaps"][0]) for k, m in models.items()}
    for name in b.cfg["set"]["arms"]:
        m = SetDetector(b, name, seed, state).eval()
        models[name] = m.image
        torch.nn.init.normal_(m.confidence.weight, std=0.1, generator=torch.Generator().manual_seed(0))
        centers = D.even_centers(2000).expand(len(x), -1, -1)
        outputs[name] = lambda angle, m=m, c=centers: m.decode(m.features(x, angle), c, torch.ones(len(x)))[0]
    for name, f in outputs.items():
        right, other = f(own), f(wrong)
        for p in models[name].films.parameters():
            p.zero_()
        blind = torch.equal(f(own), f(wrong))                   # the angle has no other way to this output
        print(f"{arm}-s{seed} {name}: a wrong angle changes the logits by {change(right, other):.3f} of their "
              f"size; without FiLM the angle has no effect: {blind}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
