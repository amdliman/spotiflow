"""Round 2 configuration and output layout over the read-only v2 caches (light imports only).

:class:`Settings` pairs the v2 configuration (data, network, loss, decode; used by the unchanged v2 functions) with
``configs/round2.yaml``. :class:`Round2Layout` writes everything below ``<runs>/sf-bragg-round2`` but reads manifest,
labels and input caches from the v2 run. Its lock is the Round 2 lock, so the v2 guards refuse test inputs and labels
until Round 2 itself is locked.

.. code-block:: python

    s = load_settings()
    s.layout.root.name, s.layout.source.name     # ('sf-bragg-round2', 'sf-bragg-v2')
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, Layout, json_sha256, load_config

DEFAULT_ROUND2 = PROJECT_ROOT / "configs" / "round2.yaml"


@dataclass(frozen=True)
class Round2Layout(Layout):
    """Round 2 outputs under ``root``; manifest, labels and inputs under the read-only ``source`` run.

    .. code-block:: python

        layout.inputs            # .../sf-bragg-v2/inputs
        layout.lock_path         # .../sf-bragg-round2/lock/lock.json
    """

    source: Path = Path()

    @property
    def manifest_path(self) -> Path:
        return self.source / "manifest" / "frames.parquet"

    @property
    def split_record(self) -> Path:
        return self.source / "manifest" / "split.json"

    @property
    def labels(self) -> Path:
        return self.source / "labels"

    @property
    def inputs(self) -> Path:
        return self.source / "inputs"

    @property
    def plan_path(self) -> Path:
        return self.root / "plan.json"

    @property
    def tables(self) -> Path:
        return self.root / "tables"


@dataclass(frozen=True)
class Settings:
    """The v2 configuration, the Round 2 configuration and the layout.

    .. code-block:: python

        s = load_settings()
        s.v2["train"]["lr"], s.r2["strength"]["coefficient"]      # (1e-4, 0.1)
    """

    v2: dict[str, Any]
    r2: dict[str, Any]
    layout: Round2Layout


def load_settings(path: str | Path | None = None, v2_path: str | Path | None = None) -> Settings:
    """Read both configurations and build the layout (environment overrides of the v2 loader apply).

    .. code-block:: python

        s = load_settings("configs/round2.yaml")
    """
    v2 = load_config(v2_path)
    with open(path or os.environ.get("BRAGG_ROUND2_CONFIG") or DEFAULT_ROUND2) as fh:
        r2 = yaml.safe_load(fh)
    # Only the smoke configuration uses this block (a small batch on the CPU).
    for block, values in (r2.get("v2_overrides") or {}).items():
        v2[block] |= values
    # The v2 functions name their random streams after the experiment ID of the configuration they receive.
    v2["experiment_id"] = r2["source"]["streams"]
    runs = Path(v2["paths"]["runs_root"])
    layout = Round2Layout(runs / r2["experiment_id"], PROJECT_ROOT, runs / r2["source"]["experiment_id"])
    if layout.root == layout.source:
        raise ValueError("Round 2 must not write into the v2 run")
    return Settings(v2, r2, layout)


def round2_sha256(s: Settings) -> str:
    """Hash of everything that defines the experiment (both configurations, without machine-specific paths).

    .. code-block:: python

        round2_sha256(load_settings())
    """
    v2 = {k: v for k, v in s.v2.items() if k not in ("paths", "environment") and not k.startswith("_")}
    # The GPU cap can be raised by the PI without changing the experiment; it is recorded separately in the plan.
    r2 = dict(s.r2) | {"budget": {k: v for k, v in s.r2["budget"].items() if k != "gpu_hours"}}
    return json_sha256({"v2": v2, "round2": r2})
