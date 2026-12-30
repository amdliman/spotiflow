"""The only door to the rotated stacks: zone and free views of the open roles, below one archive, in every process.

It extends the Round 7 guard. A list with an original view, another archive, a closed role, a repeated stack or a path
in the folder of another view is refused as a whole, before any file is opened. Test stacks open only after the PI has
authorized the confirmation, and only while the manifest of Run 1 that was authorized is unchanged.

.. code-block:: python

    guard = RotatedGuard.load(s, "eligible")
    guard.read("rotated_main", "<child>/<sim_id>_training.h5", ("dataMeas", "dataProbe"), "fcunet")
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.rotated.settings import ARCHIVE, KINDS, Study, science_sha256, utc
from bragg_spotiflow.round7.guard import COLUMNS, LISTS, ClosedData, Guard, access_summary

MANIFEST = "frozen.json"                         # of Run 1; written by its last CPU step
AUTHORIZATION = "authorization.json"             # of Run 2; written by the launcher after the PI typed the phrase


class RotatedGuard(Guard):
    """Allow-list of zone and free stacks with their roles.

    .. code-block:: python

        RotatedGuard(s.root("rotated_main"), table, None, ("detector",)).path("rotated_main", rel, "test")
    """

    def __init__(self, root: Path, table: pd.DataFrame, ledger: Path | None, open_roles: Sequence[str]) -> None:
        folder = table["rel_path"].str.split("/").str[0]
        for text, bad in {
                "views that are neither zone nor free": ~table["kind"].isin(KINDS),
                f"stacks outside {ARCHIVE}": table["root_key"] != ARCHIVE,
                "stacks in the folder of another view": folder != table["child_uuid"],
                "repeated stacks": table.duplicated(["root_key", "rel_path"])}.items():
            if bad.any():
                raise ClosedData(f"the allow-list holds {int(bad.sum())} {text}")
        super().__init__({ARCHIVE: root}, table, ledger, open_roles)

    @classmethod
    def load(cls, s: Study, which: str) -> RotatedGuard:
        """The recorded allow-list of a mode, compared with the receipt of the step that wrote it.

        Raises
        ------
        ClosedData
            If the step has not finished, the list changed, or the confirmation is not authorized.

        .. code-block:: python

            RotatedGuard.load(s, "scan")
        """
        if s.mode == "confirm":
            authorized(s)
        name, file = LISTS[which]
        path, record = s.layout.manifest / file, s.layout.stages / f"{name}.json"
        known = read_json(record)["outputs"].get(f"manifest/{file}") if record.is_file() else None
        if known is None or not path.is_file() or sha256_file(path) != known["sha256"]:
            raise ClosedData(f"no valid allow-list {file}; run the {name} step first")
        return cls(s.root(ARCHIVE), pd.read_parquet(path), s.layout.accounting / "access", s.roles)


def authorize(s: Study, phrase: str, locked: Mapping[str, Any]) -> dict[str, Any]:
    """Record the PI's permission to open the historical test families once, for one frozen Run 1.

    ``locked`` holds the ``systems`` and ``contrasts`` of the confirmation. They are fixed here, before any test array
    is read; a repeated call returns the first record unchanged.

    Raises
    ------
    ClosedData
        If the phrase is wrong, Run 1 has no frozen manifest, or another Run 1 was authorized before.

    .. code-block:: python

        authorize(s.confirmation, "confirm-rotated-test-families", sets["full"])
    """
    s = s.confirmation
    if phrase != s.cfg["confirmation"]["phrase"]:
        raise ClosedData("the confirmation needs --authorize with the phrase of configs/rotated.yaml")
    frozen = s.first.layout.root / MANIFEST
    if not frozen.is_file():
        raise ClosedData("Run 1 has not been frozen; the test families stay closed")
    path = s.layout.root / AUTHORIZATION
    own = {"manifest_sha256": sha256_file(frozen), "science_sha256": science_sha256(s)}
    if path.is_file():
        old = read_json(path)
        if {k: old[k] for k in own} != own:
            raise ClosedData("the test families were authorized for another frozen Run 1; they are not opened again")
        return old
    record = own | {"utc": utc(), "phrase": phrase, "user": os.environ.get("USER", ""), "locked": dict(locked)}
    write_json(path, record)
    return record


def authorized(s: Study) -> dict[str, Any]:
    """The permission behind a confirmation, after comparing it with the present frozen Run 1.

    Raises
    ------
    ClosedData
        If it is missing or belongs to other frozen artifacts.

    .. code-block:: python

        authorized(s.confirmation)["manifest_sha256"]
    """
    s = s.confirmation
    path, frozen = s.layout.root / AUTHORIZATION, s.first.layout.root / MANIFEST
    if not path.is_file() or not frozen.is_file():
        raise ClosedData("the confirmation is not authorized; no test array was opened")
    record = read_json(path)
    if record["manifest_sha256"] != sha256_file(frozen) or record["science_sha256"] != science_sha256(s):
        raise ClosedData("the frozen Run 1 or the configuration changed after the authorization")
    return record


__all__ = ["AUTHORIZATION", "COLUMNS", "MANIFEST", "ClosedData", "RotatedGuard", "access_summary", "authorize",
           "authorized"]
