"""Machine-readable results of every check: ``pass``, ``fail`` or ``unavailable``, with the affected frames.

.. code-block:: python

    checks = Checks(s.root, "reference")
    checks.add("site_classes", ok, "532 triplets compared", affected=[])
    checks.save()
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bragg_spotiflow.config import read_json, write_json

STAGES = ("quick", "labels", "reference", "review", "export")


class Checks:
    """Results of one stage, saved to ``checks/<stage>.json`` (a rerun of the stage replaces them).

    .. code-block:: python

        Checks(root, "quick").add("study_checkout", None, "checkout not found")     # unavailable
    """

    def __init__(self, root: Path, stage: str) -> None:
        self.path = root / "checks" / f"{stage}.json"
        self.stage = stage
        self.records: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool | None, detail: str, affected: Sequence[str] = ()) -> bool | None:
        """Record one result; ``ok=None`` means the check could not be made.

        .. code-block:: python

            checks.add("a7_cache", True, "60 frames bitwise identical")
        """
        status = "unavailable" if ok is None else "pass" if ok else "fail"
        self.records.append({"stage": self.stage, "check": name, "status": status, "detail": detail,
                             "affected_count": len(affected), "affected": list(affected)[:50]})
        print(f"  [{status}] {name}: {detail}", flush=True)
        return ok

    def save(self) -> None:
        """Write the stage's results.

        .. code-block:: python

            checks.save()
        """
        write_json(self.path, self.records)


def all_checks(root: Path) -> list[dict[str, Any]]:
    """Results of all stages in order.

    .. code-block:: python

        failed = [c for c in all_checks(s.root) if c["status"] == "fail"]
    """
    paths = [root / "checks" / f"{stage}.json" for stage in STAGES]
    return [record for p in paths if p.is_file() for record in read_json(p)]
