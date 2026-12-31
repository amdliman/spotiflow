"""The GPU time of this study: a record of its own under the accounting rules of Rounds 7 and B.

The record lives in ``<runs>/sf-bragg-hr-small-budget`` and its jobs are named ``sfhr-*``. A request is reserved before
it is made; a finished job is charged with its allocated seconds from ``sacct`` or the longer span its runner reported;
an unknown state blocks. As in Round B, :class:`Scheduler` shows those rules the jobs of this study under the names they
expect and hides the real jobs of Round 7. The records of the earlier rounds are read for display and never written.

.. code-block:: python

    balance(s.layout.budget, cap_seconds(None, 7.0), Scheduler())["left"]
"""

from __future__ import annotations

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
from bragg_spotiflow.roundb.budget import cap_seconds

PREFIX, TOKEN = "sfhr-", "BRAGG_HR_SMALL_TOKEN"


def renamed(text: str) -> str:
    """Slurm rows of this study under Round 7 names; the rows of Round 7 itself are removed.

    .. code-block:: python

        renamed("1|sfb7-gpu-a|RUNNING\\n2|sfhr-gpu-b|PENDING")        # '2|sfb7-gpu-b|PENDING'
    """
    rows = [line.split("|") for line in text.splitlines()]
    return "\n".join("|".join(B7.PREFIX + x.removeprefix(PREFIX) if x.startswith(PREFIX) else x for x in row)
                     for row in rows if not any(x.startswith(B7.PREFIX) for x in row))


class Scheduler(B7.Scheduler):
    """The Slurm queries of Round 7, restricted to the jobs of this study.

    .. code-block:: python

        Scheduler().queue()        # {'123': {'name': 'sfb7-gpu-ab12cd34', ...}} for the job sfhr-gpu-ab12cd34
    """

    def run(self, *command: str) -> str:
        text = super().run(*command)
        return renamed(text) if command[0] in ("squeue", "sacct") else text


def authorize_runner(folder: Path, cap: int, scheduler: Scheduler, environment: Mapping[str, str],
                     exit_reserve: float) -> dict[str, Any]:
    """Check that this process is the reserved GPU job; see :func:`bragg_spotiflow.round7.budget.authorize_runner`.

    .. code-block:: python

        authorize_runner(folder, 25200, Scheduler(), os.environ, 180)["deadline"]
    """
    if not environment.get(TOKEN) or not environment.get("SLURM_JOB_ID"):
        raise BudgetError("the GPU runner needs a Slurm allocation made by slurm/launch_hr_small.sh")
    return B7.authorize_runner(folder, cap, scheduler, {**environment, "BRAGG_ROUND7_TOKEN": environment[TOKEN]},
                               exit_reserve)


__all__ = ["PREFIX", "TOKEN", "BudgetError", "Scheduler", "authorize_runner", "balance", "cap_seconds", "hms",
           "launch_lock", "record_job", "renamed", "request_seconds", "reserve", "submitted", "summary"]
