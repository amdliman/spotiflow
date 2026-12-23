"""GPU time ledger and authorized cap of Round 2 (no torch import, so the launcher can ask quickly).

.. code-block:: python

    3600 * authorized_hours(s) - used_seconds(s)    # seconds that may still be requested
"""

from __future__ import annotations

import datetime
import json
import time
from typing import Any

from bragg_spotiflow.round2.settings import Settings


def utc(t: float | None = None) -> str:
    """ISO timestamp in UTC.

    .. code-block:: python

        utc()
    """
    return datetime.datetime.fromtimestamp(time.time() if t is None else t, datetime.UTC).isoformat()


def authorized_hours(s: Settings) -> float:
    """The GPU cap in force: the last launcher authorization, else the configured default.

    .. code-block:: python

        authorized_hours(s)   # 3.0
    """
    path = s.layout.root / "authorization.jsonl"
    if path.is_file() and (lines := path.read_text().splitlines()):
        return float(json.loads(lines[-1])["gpu_hours"])
    return float(s.r2["budget"]["gpu_hours"])


def used_seconds(s: Settings) -> float:
    """GPU seconds charged so far (a job without an end event counts up to its last heartbeat).

    .. code-block:: python

        used_seconds(s) / 3600
    """
    path = s.layout.root / "gpu_ledger.jsonl"
    jobs: dict[str, dict[str, float]] = {}
    for line in path.read_text().splitlines() if path.is_file() else []:
        e = json.loads(line)
        j = jobs.setdefault(e["run"], {"start": e["time"], "last": e["time"]})
        j["last"] = max(j["last"], e["time"])
    return float(sum(j["last"] - j["start"] for j in jobs.values()))


def ledger_event(s: Settings, run: str, event: str, t: float | None = None, **extra: Any) -> None:
    """Append one event of a GPU job.

    .. code-block:: python

        ledger_event(s, "12345", "start", job_start)
    """
    s.layout.root.mkdir(parents=True, exist_ok=True)
    with open(s.layout.root / "gpu_ledger.jsonl", "a") as fh:
        fh.write(json.dumps({"run": run, "event": event, "time": time.time() if t is None else t, **extra}) + "\n")
