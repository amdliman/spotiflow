"""Synthetic Round 5 settings, kernels and frames below a temporary folder.

.. code-block:: python

    s = tiny_round5(tmp_path)
    kernels = tiny_kernels()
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
from bragg_spotiflow.round5.data import DetectorExamples, collate
from bragg_spotiflow.round5.measure import Kernels, template
from bragg_spotiflow.round5.settings import Round5Layout, Settings, detector_spec, load_settings

RADII = {1: 3.0, 2: 5.0, 4: 9.0}


def tiny_round5(root: Path) -> Settings:
    """Round 5 settings writing below ``root``: batch 2, three epochs, a checkpoint after every update."""
    s = load_settings()
    v2, r4, r5 = copy.deepcopy(s.v2), copy.deepcopy(s.r4), copy.deepcopy(s.r5)
    v2["train"] |= {"effective_batch": 2, "microbatch": 2, "num_workers": 0, "validation_subset_per_angle": 1}
    r5["schedule"] = {"epochs": 3, "capture_epochs": [1, 2, 3], "branch_epoch": 2, "checkpoint_every_updates": 1}
    r5["gate"]["gradient_batches"] = 1
    layout = Round5Layout(root / "round5", PROJECT_ROOT, root / "v2", root / "round3", root / "round4")
    return replace(s, v2=v2, r4=r4, r5=r5, layout=layout, a8_root=root / "a8", package=root / "package")


def disk(radius: float, center: tuple[float, float] = (128.0, 128.0)) -> np.ndarray:
    """A soft disk standing in for a vacuum probe."""
    rows, cols = np.mgrid[:256, :256]
    return np.clip(radius + 0.5 - np.hypot(rows - center[0], cols - center[1]), 0.0, 1.0)


def tiny_kernels(offset: float = 7.55e-5, ceiling: float = 2.02) -> Kernels:
    """Frozen kernels of three disk sizes with a uniform percentile table on [0, 1]."""
    masks = {a: template(disk(r), 0.5, 2.0) for a, r in RADII.items()}
    grid = np.linspace(0.0, 1.0, 20001)
    return Kernels(offset, ceiling, 0.8, {a: m[0] for a, m in masks.items()}, {a: m[1] for a, m in masks.items()},
                   {k: dict.fromkeys(RADII, grid) for k in ("I", "C")}, dict.fromkeys(RADII, 0.05))


class Sites:
    """Protected sites that equal the labels, plus optional extra ones."""

    def __init__(self, cache: Any, extra: np.ndarray | None = None) -> None:
        self.cache, self.extra = cache, np.empty((0, 2)) if extra is None else np.asarray(extra, np.float64)

    def sites(self, position: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.cache.array("unresolved_offsets")[position:position + 2]
        points = np.asarray(self.cache.frame(position)[0], np.float64)
        return np.concatenate([points, self.extra]), np.asarray(self.cache.array("unresolved_rc")[a:b], np.float64)


def batch_of(s: Settings, name: str = "B0", n: int = 2, seed: int = 0, extra: np.ndarray | None = None,
             split: str = "train") -> tuple[dict[str, torch.Tensor], Any]:
    """One collated batch of synthetic frames and their labels."""
    labels, inputs = write_split(s, split, n=n, seed=seed)
    protected = Sites(labels.cache, extra)
    data = DetectorExamples(s, inputs, labels, detector_spec(s, name), np.arange(n), protected)
    return collate([data[k] for k in range(n)]), labels


def tiny_fit(s: Settings, name: str, bright: float = 0.0) -> Any:
    """Four training and three validation frames with known spots; the percentile tables start at ``bright``."""
    from bragg_spotiflow.round4 import scoring as SC
    from bragg_spotiflow.round5.training import FitData

    spec = detector_spec(s, name)
    train, x_train = write_split(s, "train", n=4, seed=0)
    val, x_val = write_split(s, "validation", n=3, seed=1)
    kernels = None
    if spec["penalty"]:
        kernels = tiny_kernels()
        # Low tables make ordinary background count as bright, so an untrained detector already finds anchors.
        grids = {k: dict.fromkeys(RADII, np.linspace(bright - 1.0, bright, 20001)) for k in ("I", "C")}
        kernels = replace(kernels, grids=grids)
    return FitData(DetectorExamples(s, x_train, train, spec, np.arange(4), Sites(train.cache)),
                   DetectorExamples(s, x_val, val, spec | {"penalty": None}, np.arange(3)),
                   SC.build_context(s, "validation", labels=val),
                   {"inputs": np.asarray(x_val[:2], np.float32), "names": ["a", "b"],
                    "alphas": val.frames["alpha_mrad"].to_numpy(np.float64)[:2]}, kernels, {"data": "synthetic"})
