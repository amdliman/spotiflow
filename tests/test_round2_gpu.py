"""Functional check of the Round 2 GPU path on synthetic frames (about 3 GB of GPU memory, under a minute).

.. code-block:: bash

    python -m pytest -m gpu tests/test_round2_gpu.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from round2_helpers import synthetic_split, tiny_settings

from bragg_spotiflow.round2 import training as TR
from bragg_spotiflow.round2.plan import calibrate_arm


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_calibration_training_and_resume_on_gpu(cfg: dict[str, Any], tmp_path: Path) -> None:
    torch.cuda.set_per_process_memory_fraction(min(1.0, 8e9 / torch.cuda.get_device_properties(0).total_memory))
    s = tiny_settings(cfg, tmp_path)
    data = TR.assemble(s, synthetic_split(12, 0), synthetic_split(6, 1, prefix="v"), 0.5)
    for arm in ("E1", "E2"):
        c = calibrate_arm(s, data, arm, "cuda", None)
        norms = c["gradient_norm_on_shared_features"]
        assert c["seconds_per_update"] > 0 and all(np.isfinite(v) for v in norms.values())
        kw = {"epochs": 2, "horizon_epochs": 3, "device": "cuda", "out_dir": tmp_path / arm}
        assert TR.run_arm(s, data, arm, 0, max_updates=4, **kw)["status"] == "paused"
        done = TR.run_arm(s, data, arm, 0, **kw)
        assert done["status"] == "complete" and done["epochs_completed"] == 2
        history = torch.load(tmp_path / arm / "resume.pt", weights_only=False)["state"]["history"]
        assert all(np.isfinite(r["train_loss"]) for r in history if r["kind"] == "epoch")
