"""Synthetic Round 4 settings, probes and fit data below a temporary folder.

.. code-block:: python

    s = tiny_round4(tmp_path)
    data = tiny_fit_data(s)
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from round3_helpers import write_split

from bragg_spotiflow.config import PROJECT_ROOT
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.data import Examples, ProbeBank, strength_scale
from bragg_spotiflow.round4.settings import Round4Layout, Settings, load_settings
from bragg_spotiflow.round4.training import FitData, Frames


def tiny_round4(root: Path) -> Settings:
    """Round 4 settings writing below ``root``: batch 2, two epochs (screen 1), a checkpoint after every update."""
    s = load_settings()
    v2, r4 = copy.deepcopy(s.v2), copy.deepcopy(s.r4)
    v2["train"] |= {"effective_batch": 2, "microbatch": 2, "num_workers": 0, "validation_subset_per_angle": 1}
    r4["schedule"] = {"epochs": 2, "screen_epochs": 1, "confirm_epochs": 2, "capture_epochs": [1, 2],
                      "checkpoint_every_updates": 1}
    layout = Round4Layout(root / "round4", PROJECT_ROOT, root / "v2", root / "round3")
    return replace(s, v2=v2, r4=r4, layout=layout, a8_root=root / "a8", package=root / "package")


def probe_disk(radius: float, center: tuple[float, float] = (128.0, 128.0)) -> np.ndarray:
    """A soft disk standing in for a measured vacuum probe."""
    rows, cols = np.mgrid[:256, :256]
    distance = np.hypot(rows - center[0], cols - center[1])
    return np.clip(radius + 0.5 - distance, 0.0, 1.0).astype(np.float32)


def tiny_bank(alphas: np.ndarray) -> ProbeBank:
    """One probe per angle and the index of every frame's own."""
    probes = np.stack([probe_disk(r) for r in (3.0, 5.0, 9.0)])
    return ProbeBank(probes, ["p1", "p2", "p4"], np.searchsorted([1, 2, 4], alphas))


def tiny_fit_data(s: Settings, levels: int = 2) -> FitData:
    """Four training and three validation frames with known spots."""
    train, x_train = write_split(s, "train", n=4, seed=0)
    val, x_val = write_split(s, "validation", n=3, seed=1)
    bank = tiny_bank(train.frames["alpha_mrad"].to_numpy())
    val_bank = tiny_bank(val.frames["alpha_mrad"].to_numpy())
    scale = strength_scale(train)
    panel = Examples(s, x_val, val, val_bank, scale, levels)
    alphas = val.frames["alpha_mrad"].to_numpy(np.float64)
    frames = Frames(x_val, alphas, val_bank.index, val_bank.normalized())
    development = Frames(x_val[:2], alphas[:2], val_bank.index[:2], val_bank.normalized(), ["a", "b"])
    return FitData(Examples(s, x_train, train, bank, scale, levels), bank.normalized(), panel, frames,
                   SC.build_context(s, "validation", labels=val), development, scale, None, {"data": "synthetic"})
