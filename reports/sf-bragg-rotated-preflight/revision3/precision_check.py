"""Number formats of a GPU job against 32-bit floats everywhere, at full network size on real rotated training frames.

Every system starts from the shared fit of the rehearsal, makes 40 updates of 16 frames, and then takes the same update
of 8 frames from the same state in three ways: as in a job, in the strict 32-bit reference, and in the reference with
every input pixel changed by one part in a million. The last one shows how far rounding alone moves a number. The
reference holds the full attention matrices, which is why it gets 8 frames.

.. code-block:: bash

    export S=/some/scratch PYTHONPATH=src:tests        # after `rehearsal.py gpu`
    python reports/sf-bragg-rotated-preflight/revision3/precision_check.py 0.4 spotiflow ordinary diffusion advanced
"""
# ruff: noqa: E402

from __future__ import annotations

import copy
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HOME = Path(os.environ["S"]) / "real"
os.environ["BRAGG_SPOTIFLOW_RUNS"], os.environ["BRAGG_ROTATED_CONFIG"] = str(HOME / "runs"), str(HOME / "rotated.yaml")

import numpy as np
import torch
from rotated_helpers import one_update, strict_reference

from bragg_spotiflow.rotated import training as T
from bragg_spotiflow.rotated.arms import make_arm
from bragg_spotiflow.rotated.settings import CENTERS, SHARED, load_study
from bragg_spotiflow.round5.training import loader

WARM, FRAMES, BATCHES = 40, 8, 2


def gaps(own: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
    """Largest absolute differences of outputs and positions; relative ones of losses, gradients and weight changes.

    .. code-block:: python

        gaps(own, reference)["flow head gradient"]
    """
    same = own["status"] == reference["status"]
    out = {f"{k}, largest": float(np.nanmax(np.abs(own[k] - reference[k]))) for k in ("logit", "raw", "flow")}
    moved = np.linalg.norm(own["refined"] - reference["refined"], axis=-1)[same]
    out |= {"refined px, median": float(np.median(moved)), "refined px, 99%": float(np.quantile(moved, 0.99)),
            "refined px, largest": float(moved.max()), "other flow status": float((~same).mean())}
    out |= {f"{k} loss": abs(own["losses"][k] / v - 1) for k, v in reference["losses"].items()}
    out |= {f"{k} gradient": float((own["gradients"][k] - v).norm() / v.norm())
            for k, v in reference["gradients"].items()}
    return out | {"weight change": float((own["change"] - reference["change"]).norm() / reference["change"].norm())}


def main() -> None:
    """Print the largest value of every difference over the batches, one line per quantity."""
    torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]))
    s = load_study()
    T.configure(s)
    data = T.fit_data(s)
    order, names = data.schedule.positions(0, 0), data.part.frames["frame_id"].to_numpy(object)
    start = torch.load(next(s.layout.fit_dir(SHARED, 0).glob("*.pt")), map_location="cpu", weights_only=False)["model"]
    print(f"{WARM} updates of 16 frames, then {BATCHES} batches of {FRAMES} frames, {T.queries(s)} queries; "
          "job format | input changed by 1e-6, both against 32-bit floats", flush=True)
    for system in sys.argv[2:]:
        arm = make_arm(s, system, 0, 1000, "cuda", T.queries(s) if system in CENTERS else None, start, names)
        positions = np.resize(order, 16 * WARM + FRAMES * BATCHES)
        for k, batch in enumerate(loader(s, data.examples(system), positions[:16 * WARM].tolist(), "cuda")):
            arm.step([batch], k)
        state = copy.deepcopy((arm.model.state_dict(), arm.optimizer.state_dict()))
        rows: list[tuple[dict[str, float], dict[str, float]]] = []
        for b in range(BATCHES):
            own = positions[16 * WARM + FRAMES * b:][:FRAMES].tolist()
            batch, = loader(s, data.examples(system), own, "cuda")
            noise = torch.randn(batch["img"].shape, generator=torch.Generator().manual_seed(b))
            nudged = dict(batch) | {"img": batch["img"] * (1 + 1e-6 * noise.sign().to(batch["img"]))}
            job = one_update(arm, state, batch, WARM)
            with strict_reference():
                torch.cuda.empty_cache()
                reference, other = one_update(arm, state, batch, WARM), one_update(arm, state, nudged, WARM)
            rows.append((gaps(job, reference), gaps(other, reference)))
            torch.cuda.empty_cache()
        print(f"\n{system}")
        for k in rows[0][0]:
            print(f"    {k:26s} {max(r[0][k] for r in rows):9.1e} | {max(r[1][k] for r in rows):9.1e}")
        sys.stdout.flush()
        del arm, state
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
