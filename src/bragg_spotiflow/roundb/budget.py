"""The GPU time of Round B: a record of its own under the accounting rules of Round 7.

The record lives in ``<runs>/sf-bragg-roundb-budget`` and its jobs are named ``sfbb-*``. The rules (reservation before
``sbatch``, charge from ``sacct`` or the runner's own span, an unknown state blocks) are those of Round 7 and are not
written a second time: :class:`Scheduler` shows them the jobs of this round under the names they expect and hides the
real jobs of Round 7. So neither round can charge, block or see the other.

.. code-block:: python

    balance(b.s.layout.budget, cap_seconds(3), Scheduler())["left"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bragg_spotiflow.round7 import budget as B7
from bragg_spotiflow.round7.budget import (
    BudgetError,
    balance,
    hms,
    launch_lock,
    record_job,
    request_seconds,
    reserve,
    submitted,
    summary,
)

PREFIX, TOKEN = "sfbb-", "BRAGG_ROUNDB_TOKEN"


def renamed(text: str) -> str:
    """Slurm rows of this round under Round 7 names; the rows of Round 7 itself are removed.

    .. code-block:: python

        renamed("1|sfb7-gpu-a|RUNNING\\n2|sfbb-gpu-b|PENDING")        # '2|sfb7-gpu-b|PENDING'
    """
    rows = [line.split("|") for line in text.splitlines()]
    return "\n".join("|".join(B7.PREFIX + x.removeprefix(PREFIX) if x.startswith(PREFIX) else x for x in row)
                     for row in rows if not any(x.startswith(B7.PREFIX) for x in row))


class Scheduler(B7.Scheduler):
    """The Slurm queries of Round 7, restricted to the jobs of this round.

    .. code-block:: python

        Scheduler().queue()        # {'123': {'name': 'sfb7-gpu-ab12cd34', ...}} for the job sfbb-gpu-ab12cd34
    """

    def run(self, *command: str) -> str:
        text = super().run(*command)
        return renamed(text) if command[0] in ("squeue", "sacct") else text


def cap_seconds(hours: float | str | None, ceiling: float) -> int:
    """GPU-seconds allowed in total: the smaller of the wish and the configured ceiling.

    Raises
    ------
    BudgetError
        If the wish is not a positive number of hours or exceeds the ceiling.

    .. code-block:: python

        cap_seconds("2.5", 4.0)        # 9000
    """
    try:
        value = float(ceiling if hours is None else hours)
    except ValueError:
        raise BudgetError(f"--gpu-hours is not a number: {hours!r}") from None
    if not (math.isfinite(value) and 0 < value <= ceiling):
        raise BudgetError(f"--gpu-hours must lie above 0 and at most at {ceiling:g}, not {hours}")
    return math.floor(value * 3600)


def authorize_runner(folder: Path, cap: int, scheduler: Scheduler, environment: Mapping[str, str],
                     exit_reserve: float) -> dict[str, Any]:
    """Check that this process is the reserved GPU job; see :func:`bragg_spotiflow.round7.budget.authorize_runner`.

    .. code-block:: python

        authorize_runner(folder, 14400, Scheduler(), os.environ, 180)["deadline"]
    """
    if not environment.get(TOKEN) or not environment.get("SLURM_JOB_ID"):
        raise BudgetError("the GPU runner needs a Slurm allocation made by slurm/launch_roundb.sh")
    return B7.authorize_runner(folder, cap, scheduler, {**environment, "BRAGG_ROUND7_TOKEN": environment[TOKEN]},
                               exit_reserve)


__all__ = ["PREFIX", "TOKEN", "BudgetError", "Scheduler", "authorize_runner", "balance", "cap_seconds", "hms",
           "launch_lock", "record_job", "renamed", "request_seconds", "reserve", "submitted", "summary"]
