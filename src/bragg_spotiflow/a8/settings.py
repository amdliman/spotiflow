"""Configuration, output layout, source digests, the rule lock and the access guard of the A8 run.

Everything is written below ``<runs>/<experiment_id>`` (and, by the export, to ``reports/sf-bragg-a8``). The v2 run is
only read. Training and validation planes are open; a test plane opens only for the six reviewed specimens and
depths, and only after :func:`write_lock` froze the rule; withheld families never open.

.. code-block:: python

    s = load_settings()
    s.root.name, s.source.root.name      # ('sf-bragg-a8-v1', 'sf-bragg-v2')
"""

from __future__ import annotations

import csv
import hashlib
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import PROJECT_ROOT, Layout, json_sha256, load_config, read_json, sha256_file, write_json

DEFAULT_A8 = PROJECT_ROOT / "configs" / "a8.yaml"
# Files whose content decides the labels: a change invalidates cached labels and the lock.
LABEL_SOURCES = ("a7.py", "labels.py", "a8/rule.py", "a8/cohort.py", "a8/scoring.py")


@dataclass(frozen=True)
class Settings:
    """The v2 configuration, the A8 configuration and where to read and write.

    .. code-block:: python

        s = load_settings()
        s.a8["rule"]["peak_z"], s.package      # 5.0, .../reports/sf-bragg-a8/visual_review_data
    """

    v2: dict[str, Any]
    a8: dict[str, Any]
    source: Layout
    root: Path
    package: Path

    @property
    def lock_path(self) -> Path:
        return self.root / "lock" / "lock.json"

    @property
    def review_dir(self) -> Path:
        return PROJECT_ROOT / self.a8["review"]["directory"]


def load_settings(path: str | Path | None = None) -> Settings:
    """Read ``configs/a8.yaml`` (or ``BRAGG_A8_CONFIG``) and ``configs/experiment.yaml``.

    ``package`` in the A8 configuration overrides the export directory (tests only).

    .. code-block:: python

        s = load_settings("configs/a8.yaml")
    """
    v2 = load_config()
    with open(path or os.environ.get("BRAGG_A8_CONFIG") or DEFAULT_A8) as fh:
        a8 = yaml.safe_load(fh)
    runs = Path(v2["paths"]["runs_root"])
    root, source = runs / a8["experiment_id"], runs / a8["source"]["experiment_id"]
    if root == source:
        raise ValueError("A8 must not write into the v2 run")
    package = Path(a8.get("package") or PROJECT_ROOT / "reports" / "sf-bragg-a8" / "visual_review_data")
    return Settings(v2, a8, Layout(source, PROJECT_ROOT), root, package)


def process_pool(workers: int, initializer: Callable[..., None] | None = None, initargs: tuple[Any, ...] = ()
                 ) -> ProcessPoolExecutor:
    """Worker processes that start from a clean server process instead of a copy of this one.

    Reading Parquet starts threads in the main process, and a plain fork of a threaded process can deadlock. The
    server imports the heavy modules once, so further workers start quickly.

    .. code-block:: python

        with process_pool(64) as pool:
            records = list(pool.map(label_specimen, jobs))
    """
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["bragg_spotiflow.a8.export", "bragg_spotiflow.a8.reference"])
    return ProcessPoolExecutor(workers, mp_context=context, initializer=initializer, initargs=initargs)


def utc() -> str:
    """Current UTC time, to the second.

    .. code-block:: python

        utc()   # '2026-12-24T01:02:03Z'
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def label_digest(s: Settings) -> str:
    """SHA-256 of everything that decides a label: rule values, source files as they are on disk, library versions.

    .. code-block:: python

        label_digest(s)[:12]
    """
    package = Path(__file__).resolve().parents[1]
    return json_sha256({"rule": s.a8["rule"], "association_px": s.a8["association_px"],
                        "radial_edges_px": s.a8["radial_edges_px"], "outer_px": s.a8["outer_px"],
                        "margin": s.a8["development"]["near_threshold_margin"],
                        "sources": {n: sha256_file(package / n) for n in LABEL_SOURCES},
                        "libraries": {n: version(n) for n in ("py4DSTEM", "numpy", "scipy")}})


def implementation(s: Settings) -> dict[str, Any]:
    """Digests of the actual source files in use (the working tree may be uncommitted) and one digest over all.

    .. code-block:: python

        implementation(s)["sha256"]
    """
    names = sorted([*(f"src/bragg_spotiflow/{n}" for n in ("a7.py", "config.py", "data.py", "labels.py", "matching.py",
                                                           "targets.py")),
                    *(str(p.relative_to(PROJECT_ROOT)) for p in Path(__file__).resolve().parent.glob("*.py")),
                    "configs/a8.yaml", "configs/experiment.yaml", "slurm/launch_a8.sh", "slurm/a8_cpu.sbatch"])
    files = {n: sha256_file(PROJECT_ROOT / n) for n in names if (PROJECT_ROOT / n).is_file()}
    return {"sha256": json_sha256(files), "files": files, "label_sha256": label_digest(s),
            "versions": {n: version(n) for n in ("py4DSTEM", "numpy", "scipy", "pandas", "h5py", "pyarrow")}}


def write_lock(s: Settings, labels: dict[str, Any]) -> dict[str, Any]:
    """Freeze the rule with the finished training and validation labels; required before any test plane.

    .. code-block:: python

        write_lock(s, {"content_sha256": digest, "triplets": 19625})
    """
    lock = {"rule": s.a8["rule"], "label_sha256": label_digest(s), "labels": labels, "created_utc": utc()}
    write_json(s.lock_path, lock)
    return lock


def reviewed_planes(s: Settings) -> set[tuple[str, int]]:
    """``(uuid, depth_index)`` of the six previously reviewed test frames.

    .. code-block:: python

        len(reviewed_planes(s))   # 6
    """
    with open(s.review_dir / "crystals.csv", newline="") as fh:
        return {(r["uuid"], int(r["depth_index"])) for r in csv.DictReader(fh)}


def check_access(s: Settings, split: str, uuid: str, depths: Iterable[int]) -> None:
    """Refuse planes outside the scope of this run.

    Raises
    ------
    PermissionError
        For withheld families, for test planes other than the reviewed ones, and for those before the lock.

    .. code-block:: python

        check_access(s, "train", uuid, range(25))
    """
    if split in s.a8["splits"] and split in ("train", "validation"):
        return
    if split != "test":
        raise PermissionError(f"{split} families stay closed")
    if not s.lock_path.is_file() or read_json(s.lock_path)["label_sha256"] != label_digest(s):
        raise PermissionError("test planes open only after the rule is locked in its present form")
    if not {(uuid, int(t)) for t in depths} <= reviewed_planes(s):
        raise PermissionError("only the six reviewed test specimens and depths may be read")


def digest_arrays(*arrays: Any) -> str:
    """SHA-256 over the bytes of several arrays, in order.

    .. code-block:: python

        digest_arrays(rows, cols)
    """
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()
