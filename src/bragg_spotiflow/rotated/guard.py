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

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.rotated.settings import ARCHIVE, KINDS, Study, science_sha256, utc
from bragg_spotiflow.round7.guard import COLUMNS, LISTS, ClosedData, Guard, access_summary

MANIFEST = "frozen.json"                         # of Run 1; written by its last CPU step
AUTHORIZATION = "authorization.json"             # of Run 2; written by the launcher after the PI typed the phrase
COST = ("needed_seconds", "seconds_left")        # stand beside the locked list; they chose its size and nothing else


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


def check_locked(locked: Mapping[str, Any], sets: Mapping[str, Mapping[str, Any]]) -> None:
    """Compare the locked confirmation with the one of its kind that Run 1 froze; only its cost may stand beside it.

    Raises
    ------
    ClosedData
        If a system, a contrast or their order, an omission or the use of FCU-Net differs.

    .. code-block:: python

        check_locked(record["locked"], decision["confirmation"])
    """
    own = {k: v for k, v in locked.items() if k not in ("kind", *COST)}
    if locked.get("kind") not in sets or json_sha256(own) != json_sha256(sets[locked["kind"]]):
        raise ClosedData("the locked list is neither the full nor the minimum confirmation that Run 1 froze; no test "
                         "array was opened")


def authorize(s: Study, phrase: str, locked: Mapping[str, Any]) -> dict[str, Any]:
    """Record the PI's permission to open the historical test families once, for one frozen Run 1.

    ``locked`` is the full or the minimum confirmation of the frozen Run 1 (:func:`.frozen.lock`). It is fixed here,
    before any test array is read; a repeated call returns the first record unchanged, whatever the balance is by then.

    Raises
    ------
    ClosedData
        If the phrase is wrong, Run 1 has no frozen manifest, ``locked`` is not one of its two confirmations, or the
        first record no longer fits.
    Blocked
        If the manifest does not describe the files of Run 1.

    .. code-block:: python

        authorize(s.confirmation, "confirm-rotated-test-families", lock(s, 2600))
    """
    from bragg_spotiflow.rotated.frozen import unchanged  # it imports this module

    s = s.confirmation
    if phrase != s.cfg["confirmation"]["phrase"]:
        raise ClosedData("the confirmation needs --authorize with the phrase of configs/rotated.yaml")
    frozen = s.first.layout.root / MANIFEST
    if not frozen.is_file():
        raise ClosedData("Run 1 has not been frozen; the test families stay closed")
    path = s.layout.root / AUTHORIZATION
    if path.is_file():
        return authorized(s)
    check_locked(locked, unchanged(s)["contents"]["decision"]["confirmation"])
    record = {"manifest_sha256": sha256_file(frozen), "science_sha256": science_sha256(s), "utc": utc(),
              "phrase": phrase, "user": os.environ.get("USER", ""), "locked": dict(locked)}
    write_json(path, record | {"sha256": json_sha256(record)})
    return authorized(s)


def authorized(s: Study) -> dict[str, Any]:
    """The permission behind a confirmation, after comparing it with itself and with the present frozen Run 1.

    :func:`.frozen.verify_frozen` compares the frozen Run 1 itself with all its files; every job does that first.

    Raises
    ------
    ClosedData
        If it is missing, was edited, or belongs to other frozen artifacts.

    .. code-block:: python

        authorized(s.confirmation)["manifest_sha256"]
    """
    s = s.confirmation
    path, frozen = s.layout.root / AUTHORIZATION, s.first.layout.root / MANIFEST
    if not path.is_file() or not frozen.is_file():
        raise ClosedData("the confirmation is not authorized; no test array was opened")
    record = read_json(path)
    if record.get("sha256") != json_sha256({k: v for k, v in record.items() if k != "sha256"}):
        raise ClosedData("the authorization was edited after it was given; no test array was opened")
    if record["manifest_sha256"] != sha256_file(frozen) or record["science_sha256"] != science_sha256(s):
        raise ClosedData("the frozen Run 1 or the configuration changed after the authorization")
    check_locked(record["locked"], read_json(frozen)["contents"]["decision"]["confirmation"])
    return record


__all__ = ["AUTHORIZATION", "COLUMNS", "COST", "MANIFEST", "ClosedData", "RotatedGuard", "access_summary",
           "authorize", "authorized", "check_locked"]
