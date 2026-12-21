"""Configuration loading, run-directory layout and content hashing.

The one configuration is ``configs/experiment.yaml``. Three roots can be overridden from the environment so the same
code runs in tests and on other machines: ``BRAGG_SPOTIFLOW_DATA`` (read-only dataset), ``BRAGG_SPOTIFLOW_RUNS``
(scratch outputs) and ``SPOTIFLOW_CACHE_DIR`` (official checkpoints).

.. code-block:: python

    cfg = load_config()
    layout = Layout.from_config(cfg)
    layout.fit_dir("A1", 0)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
CONFIG_IDS = ("A1", "A2", "B1", "B2", "C1", "C2")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the experiment YAML and apply the environment overrides of the data, runs and checkpoint-cache roots.

    .. code-block:: python

        cfg = load_config("configs/experiment.yaml")
        cfg["train"]["lr"]   # 1e-4
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    paths = cfg["paths"]
    paths["data_root"] = os.environ.get("BRAGG_SPOTIFLOW_DATA", paths["data_root"])
    paths["runs_root"] = os.environ.get("BRAGG_SPOTIFLOW_RUNS", paths["runs_root"])
    paths["checkpoint_cache"] = os.environ.get(
        "SPOTIFLOW_CACHE_DIR", str(Path(paths["runs_root"]) / "cache" / "spotiflow"))
    cfg["_config_path"] = str(path.resolve())
    return cfg


def scientific_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The configuration without machine-specific roots or private keys: the part that defines the experiment.

    .. code-block:: python

        sha = json_sha256(scientific_config(cfg))
    """
    drop = {"paths", "environment", "slurm"}
    return {k: v for k, v in cfg.items() if k not in drop and not k.startswith("_")}


def json_sha256(obj: Any) -> str:
    """SHA-256 of a canonical JSON encoding (sorted keys, no whitespace, numpy scalars as Python numbers).

    .. code-block:: python

        assert json_sha256({"b": 1, "a": 2}) == json_sha256({"a": 2, "b": 1})
    """
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def canonical_json(obj: Any) -> str:
    """Canonical JSON text used for every recorded hash.

    .. code-block:: python

        canonical_json({"x": np.float32(1.5)})   # '{"x":1.5}'
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of a file's bytes, read in 4 MiB chunks.

    .. code-block:: python

        sha256_file("configs/experiment.yaml")
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def frame_table_sha256(frame: pd.DataFrame, columns: list[str]) -> str:
    """SHA-256 of selected columns as UTF-8 CSV with header and LF, rows in the table's order.

    .. code-block:: python

        frame_table_sha256(manifest.sort_values("frame_id"), ["frame_id", "family_id", "split"])
    """
    text = frame[columns].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: str | Path, obj: Any) -> None:
    """Write indented JSON atomically (temporary file, then rename).

    .. code-block:: python

        write_json(layout.reports / "summary.json", {"ok": True})
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")
    tmp.replace(path)


def read_json(path: str | Path) -> Any:
    """Read a JSON file.

    .. code-block:: python

        lock = read_json(layout.lock_path)
    """
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class Layout:
    """Every output location of one experiment under the scratch runs root.

    .. code-block:: python

        layout = Layout.from_config(cfg)
        layout.inputs / "train.f32"
    """

    root: Path
    project: Path

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> Layout:
        return cls(Path(cfg["paths"]["runs_root"]) / cfg["experiment_id"], PROJECT_ROOT)

    @property
    def audit(self) -> Path:
        return self.root / "audit"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest" / "frames.parquet"

    @property
    def split_record(self) -> Path:
        return self.root / "manifest" / "split.json"

    @property
    def labels(self) -> Path:
        return self.root / "labels"

    @property
    def inputs(self) -> Path:
        return self.root / "inputs"

    @property
    def fits(self) -> Path:
        return self.root / "fits"

    @property
    def lock_path(self) -> Path:
        return self.root / "lock" / "lock.json"

    @property
    def evaluation(self) -> Path:
        return self.root / "evaluation"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def report_dir(self) -> Path:
        return self.root / "report"

    @property
    def project_reports(self) -> Path:
        return self.project / "reports"

    def fit_dir(self, config_id: str, seed: int) -> Path:
        return self.fits / f"{config_id}-s{seed}"


def fit_ids(cfg: Mapping[str, Any]) -> list[tuple[str, int]]:
    """All (configuration, seed) pairs in launcher order: seeds outer, configurations inner (array index order).

    .. code-block:: python

        fit_ids(cfg)[:2]   # [('A1', 0), ('A2', 0)]
    """
    return [(c, int(s)) for s in cfg["seeds"] for c in CONFIG_IDS if c in cfg["configurations"]]


def code_revision(project: Path) -> dict[str, Any]:
    """Git commit and uncommitted changes of the project (recorded with every lock and report).

    .. code-block:: python

        code_revision(layout.project)["commit"]
    """
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(project), *args], capture_output=True, text=True,
                                  check=False).stdout.strip()
        except OSError:
            return ""
    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--porcelain"),
            "diff_sha256": json_sha256(run("diff", "HEAD"))}
