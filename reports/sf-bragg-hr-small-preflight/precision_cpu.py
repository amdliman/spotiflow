"""BF16 against FP32 on the small networks of the tests, with two controls. CPU only, synthetic frames, no real data.

Every row starts from one state (weights and AdamW after four updates) and uses the comparison of the GPU job,
``timing.compare_precisions``. The second run is FP32 again (control, must differ by nothing), BF16, or FP32 with every
output of a convolution or linear layer multiplied by a random factor within 1 +- 2^-9, the rounding error of BF16.

.. code-block:: bash

    export PYTHONPATH=src:tests:tests/guard OMP_NUM_THREADS=2             # the numbers depend on the threads: 2 and 3
    python reports/sf-bragg-hr-small-preflight/precision_cpu.py hrformer_s
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from hr_small_helpers import tiny_data, tiny_study
from write_guard import ROOTS

from bragg_spotiflow.hr_small import timing as M
from bragg_spotiflow.hr_small import training as T

METRICS = ("output", "loss", "gradient", "cosine", "update")


def second_run(kind: str) -> Callable[..., dict[str, Any]]:
    """The forward pass in which the run after the FP32 reference uses ``kind`` instead of BF16.

    .. code-block:: python

        second_run("fp32")
    """
    real, generator = T.Arm.forward, torch.Generator().manual_seed(0)

    def noise(_: torch.nn.Module, __: Any, out: torch.Tensor) -> torch.Tensor:
        return out * (1 + 2**-9 * (2 * torch.rand(out.shape, generator=generator) - 1))

    def forward(self: T.Arm, batch: dict[str, torch.Tensor], *rest: Any) -> dict[str, Any]:
        if self.policy.precision == T.FP32 or kind == "bf16":
            return real(self, batch, *rest)
        if kind == "fp32 with noise" and not hasattr(self, "noisy"):
            self.noisy = [m.register_forward_hook(noise) for m in self.model.modules()
                          if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
        return self.model(batch["img"], batch["angle"])

    return forward


def main(system: str) -> None:
    """Print one line per frame size, memory-saving mode and kind of the second run.

    .. code-block:: python

        main("spotiflow")
    """
    for side in (32, 64):
        for save in (False, True):
            # The test helpers write only below the folders that this variable names.
            with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {ROOTS: folder}):
                s = tiny_study(Path(folder))
                data, policy = tiny_data(s, side), T.Policy("fp32", 2, 2, save_memory=save)
                state = M.snapshot(M.time_updates(s, system, data, policy, "cpu")[0])
                steps = {int(v["step"]) for v in state["optimizer"]["state"].values()}
                for kind in ("fp32", "bf16", "fp32 with noise"):
                    if save and kind == "fp32 with noise":
                        continue                               # recomputed blocks would draw another noise
                    with mock.patch.object(T.Arm, "forward", second_run(kind)):
                        row = M.compare_precisions(s, system, data, state, policy, "cpu")
                    print(f"{system},{side},{save},{max(steps)},{kind}," + ",".join(f"{row[k]:.5g}" for k in METRICS) +
                          f",{row['passed']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
