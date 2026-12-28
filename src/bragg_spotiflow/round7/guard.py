"""The only door to the HDF5 stacks: an allow-list by resolved path, checked before every read in every process.

The allow-list comes from the census (``scan``: every complete view of a retained parent with an open role) or from the
integrity check (``eligible``: the views that passed). A path that is not on the list, that goes through a link or that
resolves outside its archive is refused before HDF5 sees it. Every accepted read is written to a ledger, one file per
process, so the runs can show what they opened.

.. code-block:: python

    guard = Guard.load(s, "scan")
    stack = guard.read("rotated_main", "<uuid>/<sim_id>_training.h5", ("dataPots",), "labels")
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, sha256_file
from bragg_spotiflow.round7.settings import Settings

LISTS = {"scan": ("census", "allowed_scan.parquet"), "eligible": ("integrity", "allowed_eligible.parquet")}
COLUMNS = ["root_key", "rel_path", "role", "child_uuid", "parent_uuid", "family_id", "kind", "alpha_mrad"]


class ClosedData(PermissionError):
    """An array that this run may not open."""


class Guard:
    """Allow-list of stacks with their roles.

    .. code-block:: python

        Guard({"rotated_main": root}, table, None).path("rotated_main", rel, "test")
    """

    def __init__(self, roots: Mapping[str, Path], table: pd.DataFrame, ledger: Path | None,
                 open_roles: Sequence[str] = ("detector", "validation")) -> None:
        closed = set(table["role"]) - set(open_roles)
        if closed:
            raise ClosedData(f"the allow-list holds closed roles: {sorted(closed)}")
        self.roots = {k: Path(v) for k, v in roots.items()}
        self.role = dict(zip(zip(table["root_key"], table["rel_path"], strict=True), table["role"], strict=True))
        self.ledger = ledger

    @classmethod
    def load(cls, s: Settings, which: str) -> Guard:
        """The recorded allow-list, after comparing it with the receipt of the step that wrote it.

        Raises
        ------
        ClosedData
            If the step has not finished or the list changed since.

        .. code-block:: python

            Guard.load(s, "eligible")
        """
        name, file = LISTS[which]
        path, record = s.layout.manifest / file, s.layout.stages / f"{name}.json"
        known = read_json(record)["outputs"].get(f"manifest/{file}") if record.is_file() else None
        if known is None or not path.is_file() or sha256_file(path) != known["sha256"]:
            raise ClosedData(f"no valid allow-list {file}; run the {name} step first")
        return cls({k: s.root(k) for k in s.r7["data"]["roots"]}, pd.read_parquet(path),
                   s.layout.accounting / "access", s.r7["census"]["open_roles"])

    def path(self, root_key: str, rel_path: str, purpose: str) -> Path:
        """The path of an allowed stack; records the access.

        Raises
        ------
        ClosedData
            For anything that is not on the list, and for every link or alias.
        """
        role = self.role.get((root_key, rel_path))
        if role is None:
            raise ClosedData(f"{root_key}/{rel_path} is not on the allow-list ({purpose})")
        path = self.roots[root_key] / rel_path
        if path.resolve() != self.roots[root_key].resolve() / rel_path:
            raise ClosedData(f"{root_key}/{rel_path} is an alias of {path.resolve()} ({purpose})")
        if self.ledger is not None:
            self.ledger.mkdir(parents=True, exist_ok=True)
            row = {"time": round(time.time(), 3), "purpose": purpose, "root": root_key, "path": rel_path, "role": role,
                   "job": os.environ.get("SLURM_JOB_ID")}
            with open(self.ledger / f"{socket.gethostname()}-{os.getpid()}.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
        return path

    def read(self, root_key: str, rel_path: str, keys: Sequence[str], purpose: str) -> dict[str, np.ndarray]:
        """Whole arrays of an allowed stack.

        .. code-block:: python

            guard.read("unrotated_main", rel, ("dataMeas", "dataProbe"), "inputs")["dataMeas"].shape
        """
        with h5py.File(self.path(root_key, rel_path, purpose), "r") as f:
            return {k: f[k][()] for k in keys}

    def read_hashed(self, root_key: str, rel_path: str, keys: Sequence[str], purpose: str
                    ) -> tuple[dict[str, np.ndarray], str]:
        """Whole arrays of an allowed stack and the SHA-256 of the file, from a single read of its bytes.

        .. code-block:: python

            arrays, digest = guard.read_hashed("rotated_main", rel, ("dataMeas",), "integrity")
        """
        raw = self.path(root_key, rel_path, purpose).read_bytes()
        with h5py.File(io.BytesIO(raw), "r") as f:
            return {k: f[k][()] for k in keys}, hashlib.sha256(raw).hexdigest()


def access_summary(folder: Path) -> dict[str, Any]:
    """Reads per purpose and role over all processes, and the number of distinct files.

    .. code-block:: python

        access_summary(s.layout.accounting / "access")["reads"]
    """
    rows = [json.loads(line) for p in sorted(folder.glob("*.jsonl")) for line in p.read_text().splitlines()]
    if not rows:
        return {"reads": [], "files": 0, "roles": []}
    t = pd.DataFrame(rows)
    counts = t.groupby(["purpose", "role", "root"], as_index=False).agg(reads=("path", "size"),
                                                                        files=("path", "nunique"))
    return {"reads": counts.to_dict("records"), "files": int(t[["root", "path"]].drop_duplicates().shape[0]),
            "roles": sorted(t["role"].unique())}


__all__ = ["COLUMNS", "ClosedData", "Guard", "access_summary"]
