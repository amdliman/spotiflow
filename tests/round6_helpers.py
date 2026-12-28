"""Synthetic Round 6 settings and fits below a temporary folder.

.. code-block:: python

    s = tiny_round6(tmp_path)
    data = tiny_data(s)
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from round3_helpers import write_split

from bragg_spotiflow.config import PROJECT_ROOT
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round5.data import collate
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round5.training import FitData, Panel
from bragg_spotiflow.round6.settings import Round6Layout, Settings, load_settings
from bragg_spotiflow.round6.training import GridExamples


def tiny_round6(root: Path) -> Settings:
    """Round 6 settings writing below ``root``: effective batch 2, checkpoints after every update."""
    s = load_settings()
    v2, r4, r5, r6 = (copy.deepcopy(x) for x in (s.v2, s.r4, s.r5, s.r6))
    v2["paths"]["runs_root"] = str(root)
    v2["train"] |= {"effective_batch": 2, "microbatch": 2, "num_workers": 0, "validation_subset_per_angle": 1}
    r6["checkpoint_every_updates"] = 1
    layout = Round6Layout(root / "round6", PROJECT_ROOT, root / "v2", root / "round3", root / "round4",
                          root / "round5")
    return replace(s, v2=v2, r4=r4, r5=r5, r6=r6, layout=layout, a8_root=root / "a8", package=root / "package")


def tiny_batch(s: Settings, n: int = 2, seed: int = 0) -> tuple[dict[str, torch.Tensor], Any]:
    """One collated batch of synthetic frames with anchors, and their labels."""
    labels, inputs = write_split(s, "train", n=n, seed=seed)
    data = GridExamples(s, inputs, labels, detector_spec(s, "B0"), np.arange(n))
    return collate([data[k] for k in range(n)]), labels


def tiny_data(s: Settings) -> FitData:
    """Four training and three validation frames with known spots."""
    spec = detector_spec(s, "B0")
    train, x_train = write_split(s, "train", n=4, seed=0)
    val, x_val = write_split(s, "validation", n=3, seed=1)
    return FitData(GridExamples(s, x_train, train, spec, np.arange(4)),
                   GridExamples(s, x_val, val, spec, np.arange(3)), SC.build_context(s, "validation", labels=val),
                   {"inputs": np.asarray(x_val[:2], np.float32), "names": ["a", "b"],
                    "alphas": val.frames["alpha_mrad"].to_numpy(np.float64)[:2]}, None, {"data": "synthetic"})


def tiny_panel(s: Settings, data: FitData) -> Panel:
    return Panel(s, data, "cpu", None)
