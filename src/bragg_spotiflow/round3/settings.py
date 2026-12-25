"""Round 3 configuration, output layout, access guards and identity hashes (light imports only).

Everything is written below ``<runs>/<experiment_id>`` and, by the export, to ``reports/<experiment_id>``. The v2 run
(manifest, inputs) and the A8 run (labels) are only read. Withheld families never open. Test inputs and test labels
open only after the shared lock, which exists once both systems have frozen validation settings.

.. code-block:: python

    s = load_settings()
    s.layout.root.name, s.layout.source.name, s.a8_root.name   # ('sf-bragg-round3', 'sf-bragg-v2', 'sf-bragg-a8-v1')
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, Layout, json_sha256, load_config, sha256_file

DEFAULT_ROUND3 = PROJECT_ROOT / "configs" / "round3.yaml"
ARMS = ("E4", "E5", "E6")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Round3Layout(Layout):
    """Round 3 outputs under ``root``; manifest and inputs under the read-only ``source`` run.

    .. code-block:: python

        layout.inputs         # .../sf-bragg-v2/inputs
        layout.lock_path      # .../sf-bragg-round3/lock/lock.json
    """

    source: Path = Path()

    @property
    def manifest_path(self) -> Path:
        return self.source / "manifest" / "frames.parquet"

    @property
    def split_record(self) -> Path:
        return self.source / "manifest" / "split.json"

    @property
    def inputs(self) -> Path:
        return self.source / "inputs"

    @property
    def plan_path(self) -> Path:
        return self.root / "plan.json"

    @property
    def maxima(self) -> Path:
        return self.root / "maxima"

    @property
    def fcunet(self) -> Path:
        return self.root / "fcunet"

    @property
    def test_labels(self) -> Path:
        return self.root / "evaluation_only" / "a8_test"


@dataclass(frozen=True)
class Settings:
    """The v2 configuration, the Round 3 configuration, the layout, the A8 run and the report folder.

    .. code-block:: python

        s = load_settings()
        s.v2["train"]["lr"], s.r3["arms"]["E6"]["boost"]      # (1e-4, 1.5)
    """

    v2: dict[str, Any]
    r3: dict[str, Any]
    layout: Round3Layout
    a8_root: Path
    package: Path


def load_settings(path: str | Path | None = None) -> Settings:
    """Read ``configs/round3.yaml`` (or ``BRAGG_ROUND3_CONFIG``) over ``configs/experiment.yaml``.

    ``v2_overrides`` and ``package`` in the Round 3 file are used by the smoke test only.

    .. code-block:: python

        s = load_settings("configs/round3.yaml")
    """
    v2 = load_config()
    with open(path or os.environ.get("BRAGG_ROUND3_CONFIG") or DEFAULT_ROUND3) as fh:
        r3 = yaml.safe_load(fh)
    for block, values in (r3.get("v2_overrides") or {}).items():
        v2[block] |= values
    v2["experiment_id"] = r3["source"]["streams"]
    runs = Path(v2["paths"]["runs_root"])
    layout = Round3Layout(runs / r3["experiment_id"], PROJECT_ROOT, runs / r3["source"]["experiment_id"])
    a8_root = runs / r3["a8"]["experiment_id"]
    if layout.root in (layout.source, a8_root):
        raise ValueError("Round 3 must not write into the v2 or the A8 run")
    package = Path(r3.get("package") or PROJECT_ROOT / "reports" / r3["experiment_id"])
    return Settings(v2, r3, layout, a8_root, package)


def round3_sha256(s: Settings) -> str:
    """Hash of everything that defines the experiment: both configurations without paths and resource settings.

    .. code-block:: python

        round3_sha256(load_settings())
    """
    v2 = {k: v for k, v in s.v2.items() if k not in ("paths", "environment") and not k.startswith("_")}
    r3 = {k: v for k, v in s.r3.items() if k not in ("resources", "budget", "package")}
    r3["fcunet"] = {k: v for k, v in r3["fcunet"].items() if k not in ("zip", "project", "python")}
    return json_sha256({"v2": v2, "round3": r3})


def require_open(s: Settings, split: str) -> None:
    """Refuse withheld families always, and the test split before the shared lock.

    Raises
    ------
    PermissionError
        If the split is closed.

    .. code-block:: python

        require_open(s, "validation")
    """
    if split not in SPLITS:
        raise PermissionError(f"{split} families stay closed")
    if split == "test" and not s.layout.lock_path.is_file():
        raise PermissionError("the test split opens only after the shared Round 3 lock")


def utc() -> str:
    """Current UTC time, to the second.

    .. code-block:: python

        utc()   # '2026-12-24T01:02:03Z'
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def package_digest(*names: str) -> str:
    """SHA-256 over the content of source files of the package, named relative to ``src/bragg_spotiflow``.

    .. code-block:: python

        package_digest("round3/objective.py", "loss.py")[:12]
    """
    here = Path(__file__).resolve().parents[1]
    return json_sha256({n: sha256_file(here / n) for n in sorted(names)})
