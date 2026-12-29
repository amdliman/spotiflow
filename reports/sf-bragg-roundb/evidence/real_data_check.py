"""Two CPU updates of the arms of a Round B stage on real Round 7 frames and checkpoints; nothing is written.

.. code-block:: bash

    export PYTHONPATH=src BRAGG_ROUNDB_CONFIG=configs/roundb_mixed.yaml
    python reports/sf-bragg-roundb/evidence/real_data_check.py context 4      # stage, frames per batch
"""

import collections
import re
import sys
from pathlib import Path

import numpy as np

from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.roundb import training as T
from bragg_spotiflow.roundb.parents import resolve
from bragg_spotiflow.roundb.settings import load_roundb
from bragg_spotiflow.train import configure_determinism

OPENED: set[str] = set()
sys.addaudithook(lambda event, args: OPENED.add(str(args[0])) if event == "open" else None)


def check(stage: str, size: int) -> None:
    """Print the plan, the views per slot over four passes, the losses of two updates of every arm and the arrays read.

    .. code-block:: python

        check("set", 2)
    """
    b = load_roundb()
    configure_determinism(b.a.v2)
    plan = resolve(b, [stage], "read-only check", save=False)
    reference, data = plan["reference"]["arm"], T.stage_data(b, stage)
    order = data.schedule.positions(reference, b.seeds[0], 0)
    print(f"{b.cfg['experiment_id']}, {stage}: reference {reference}, queries {plan['queries']['value']}")
    for seed in b.seeds:
        rows = np.concatenate([data.schedule.positions(reference, seed, j) for j in range(T.PASSES)])
        f = data.part.frames.iloc[rows]
        slots = f.assign(U=f["kind"] == "U", Z=f["kind"] == "Z", F=f["kind"] == "F").groupby(
            ["parent_uuid", "alpha_mrad", "depth_index"])[["U", "Z", "F"]].sum()
        print(f"  seed {seed}: {len(rows)} frames in {T.PASSES} passes; views of a parent, angle and depth (U, Z, F): "
              f"{dict(collections.Counter(map(tuple, slots.to_numpy().tolist())))}")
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
    arrays = sorted({re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}", "*", "/".join(Path(x).parts[-3:])) for x in OPENED
                     if Path(x).suffix in (".npy", ".npz", ".h5", ".bin", ".dat")})
    print(f"  arrays opened: {arrays}")


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]))
