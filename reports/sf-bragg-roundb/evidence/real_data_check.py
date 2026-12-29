"""Two CPU updates of the arms of a Round B stage on real Round 7 frames and checkpoints; nothing is written.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-roundb/evidence/real_data_check.py context 4      # stage, frames per batch
"""

import sys

import numpy as np

from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.roundb import training as T
from bragg_spotiflow.roundb.parents import resolve
from bragg_spotiflow.roundb.settings import load_roundb
from bragg_spotiflow.train import configure_determinism


def check(stage: str, size: int) -> None:
    """Print the plan, the views that the schedule shows, and the losses of two updates of every arm.

    .. code-block:: python

        check("set", 2)
    """
    b = load_roundb()
    configure_determinism(b.a.v2)
    plan = resolve(b, [stage], "read-only check", save=False)
    reference, data = plan["reference"]["arm"], T.stage_data(b, stage)
    order = data.schedule.positions(reference, b.seeds[0], 0)
    views, counts = np.unique(data.part.frames["kind"].to_numpy()[order], return_counts=True)
    shown = dict(zip(views.tolist(), counts.tolist(), strict=True))
    print(f"{stage}: reference {reference}, queries {plan['queries']['value']}, frames of pass 1 by view {shown}")
    batches = [collate([data.examples[i] for i in order[k * size:(k + 1) * size].tolist()]) for k in range(2)]
    horizon = T.PASSES * (data.schedule.slots // int(b.a.v2["train"]["effective_batch"]))
    for name in T.stage_arms(b, stage):
        arm = T.build_arm(b, plan, stage, name, b.seeds[0], horizon, "cpu")
        logs = [arm.step([x], k) for k, x in enumerate(batches)]
        finite = all(np.isfinite(float(v)) for x in logs for v in x.values())
        # A parameter without a gradient would never learn.
        idle = [k for k, p in arm.model.named_parameters() if p.grad is None]
        print(f"  {name}: {sum(p.numel() for p in arm.model.parameters())} parameters, losses "
              f"{[round(float(x['loss']), 4) for x in logs]}, finite {finite}, without a gradient {idle}")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]))
