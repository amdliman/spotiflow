"""The fits of the run: their specification, their checkpoints and the validation record of each.

``M0`` is the verified E4 checkpoint of the same epoch; ``M6`` and ``M7`` add auxiliary terms to the frozen parent.

.. code-block:: python

    spec = spec_of(s, "M7")                      # parent's architecture with consistency
    model, head = load_detector(s, "M5", 1, "cuda")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round4.m0 import e4_checkpoint
from bragg_spotiflow.round4.models import Detector, build_detector, build_readout
from bragg_spotiflow.round4.settings import Settings, arm_spec, fit_name
from bragg_spotiflow.round4.training import checkpoint_at


def parent_of(s: Settings) -> str:
    """The frozen parent P."""
    return read_json(s.layout.parent_path)["parent"]


def spec_of(s: Settings, name: str) -> dict[str, Any]:
    """Resolved specification of any arm of the run.

    .. code-block:: python

        spec_of(s, "M7")["consistency"]      # True
    """
    return arm_spec(s, name, parent_of(s) if name in s.r4["stage2"] else None)


def confirmed_arms(s: Settings) -> list[str]:
    """The arms trained on to the confirmation epoch and evaluated on test: M0 and the challenger.

    .. code-block:: python

        confirmed_arms(s)     # ['M0', 'M3']
    """
    return ["M0", read_json(s.layout.selection_path)["challenger"]]


def checkpoint_path(s: Settings, name: str, seed: int, epoch: int | None = None) -> Path:
    """The checkpoint of a fit at an epoch (the confirmation epoch by default); E4's own for M0.

    .. code-block:: python

        checkpoint_path(s, "M0", 0, 2)
    """
    epoch = int(epoch or s.r4["schedule"]["confirm_epochs"])
    if name == "M0":
        return e4_checkpoint(s, seed, epoch)
    return checkpoint_at(s, name, seed, epoch)


def load_state(model: Detector, head: torch.nn.Module, path: Path) -> None:
    """Load a Round 4 checkpoint, or an E4 checkpoint into the U-Net of a detector without added parts.

    .. code-block:: python

        load_state(model, head, checkpoint_path(s, "M0", 0))
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "spec" in ck:
        model.load_state_dict(ck["model"])
    elif model.condition is None and not model.compact and model.coverage_head is None:
        model.net.load_state_dict(ck["model"])
    else:
        raise ValueError(f"{path.name} is an E4 checkpoint and fits only the plain U-Net")
    head.load_state_dict(ck["head"])


def load_detector(s: Settings, name: str, seed: int, device: str, epoch: int | None = None
                  ) -> tuple[Detector, torch.nn.Module]:
    """Detector and readout of a finished fit, in evaluation mode.

    .. code-block:: python

        model, head = load_detector(s, "M4", 0, "cpu")
    """
    model, head = build_detector(s, spec_of(s, name), seed), build_readout(s, seed)
    load_state(model, head, checkpoint_path(s, name, seed, epoch))
    return model.to(device).eval(), head.to(device).eval()


def maxima_path(s: Settings, name: str, seed: int, split: str) -> Path:
    """Raw maxima of a fit on a split."""
    return s.layout.maxima / f"{fit_name(name, seed)}_{split}.parquet"


def score_path(s: Settings, name: str, seed: int, split: str) -> Path:
    """Folder of the scoring of a fit on a split."""
    return s.layout.evaluation / split / fit_name(name, seed)
