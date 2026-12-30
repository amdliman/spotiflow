"""One account of the GPU time, from the launcher through the job to the next session and to Run 2.

The launcher, the ledger, the permission of the runner and the job are the real code. Slurm, the clock and the measured
prices are stand-ins, so every second is known. Nothing is trained.
"""

from __future__ import annotations

import importlib.util
import math
import re
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import pytest
from test_rotated_launcher import CAP, HERE, choose, complete, s  # noqa: F401  (s is a fixture)
from test_round6_launcher import Slurm, slurm, walltime  # noqa: F401  (slurm is a fixture)

from bragg_spotiflow.config import PROJECT_ROOT, write_json
from bragg_spotiflow.rotated import gpu as J
from bragg_spotiflow.rotated import launch as L
from bragg_spotiflow.rotated import plan as P
from bragg_spotiflow.rotated.settings import CENTERS, FITTED, SHARED, Study, receipt, write_receipt
from bragg_spotiflow.roundb import budget as B

CHARGED, SETUP, TIMING, SESSION = 2288, 122, 300, 14400
SLOW = (0.46, 0.43, 0.49)
REPLAY = PROJECT_ROOT / "reports/sf-bragg-rotated-preflight/revision4/budget.py"
# Prices of the ordinary, diffusion and advanced detector, the schedule they lead to and its updates in total.
CASES = [((0.32, 0.30, 0.34), (4, 17), 72144), ((0.35, 0.35, 0.40), (4, 15), 64128), (SLOW, (4, 12), 52104)]


class Clock:
    """The time of the whole test; only the test moves it."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 30, 12).timestamp()

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    c = Clock()
    monkeypatch.setattr(time, "time", c)
    return c


def charge(s: Study, slurm: Slurm, *jobs: tuple[str, str, int]) -> None:  # noqa: F811
    """Finished GPU jobs ``(id, token, seconds)`` in the accounting; the first one is that of Round B."""
    slurm.set("accounts", *(slurm.finish(j, f"sfbb-gpu-{t}", "COMPLETED", n) + "|0" for j, t, n in jobs))


@pytest.fixture
def used(s: Study, slurm: Slurm, clock: Clock) -> Study:  # noqa: F811
    """2,288 s of the ledger are charged, as on 2026-12-29."""
    B.reserve(s.layout.budget, "0badcafe", 3600, 14400)
    B.submitted(s.layout.budget, "0badcafe", "77")
    charge(s, slurm, ("77", "0badcafe", CHARGED))
    for name in ("schedule", "capacity"):
        write_receipt(s, name, "prepare")
    return s


class Allocation(B.Scheduler):
    """What Slurm tells the running job about itself: its name, start and end."""

    def __init__(self, name: str, start: float, seconds: int) -> None:
        self.name, self.start, self.seconds = name, start, seconds

    def run(self, *command: str) -> str:
        if command[0] == "squeue" and "-j" in command:
            return "|".join([self.name.replace("sfbb", "sfb7"), *(datetime.fromtimestamp(x).isoformat() for x in (
                self.start, self.start + self.seconds))])
        return super().run(*command)


def begin(s: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
          centers: Sequence[float] = SLOW, setup: float = SETUP, timing: float = TIMING) -> J.Job:
    """The job of the last GPU request that the launcher sent, ``setup`` seconds after its start."""
    line = [x for x in slurm.sent() if "sfbb-gpu" in x][-1]
    name, number = re.search(r"-J (\S+)", line)[1], str(1000 + slurm.sent().index(line) + 1)
    cap = B.cap_seconds(re.search(r"--gpu-hours (\S+)", line)[1], 8.0)
    environment = {"SLURM_JOB_ID": number, B.TOKEN: name.removeprefix("sfbb-gpu-")}
    grant = B.authorize_runner(s.layout.budget, cap, Allocation(name, clock.now, walltime(line)), environment, 180)
    clock.now += setup

    def measure(self: J.Job) -> dict[str, Any]:
        clock.now += timing
        return {"source": "measured", "update": {SHARED: 0.113, "spotiflow": 0.113, **dict(zip(CENTERS, centers,
                                                                                            strict=True))},
                "frame": P.prices(s)["frame"], "pass_end": dict.fromkeys((SHARED, *FITTED), 12.0), "setup": setup}

    monkeypatch.setattr(J.Job, "measure", measure)
    return J.Job(s, "cpu", grant)


def launched(s: Study, **more: Any) -> list[str]:  # noqa: F811
    return L.launch(s, environment=HERE, **more)


@pytest.mark.parametrize(("centers", "plan", "updates"), CASES)
def test_the_running_job_leaves_the_same_buffer_as_the_launcher(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch, centers: tuple[float, ...],  # noqa: F811
        plan: tuple[int, int], updates: int) -> None:
    launched(used)
    job = begin(used, slurm, clock, monkeypatch, centers)
    job.settle()
    choice = receipt(used, "plan")["record"]
    assert choice["plan"] == list(plan) and choice["covers_confirmation"] and choice["sessions"] == 2
    assert choice["horizons"] == {"shared": 4008, "further": 1002 * plan[1]} and choice["updates"] == updates
    assert choice["confirmation_seconds"] == 780
    # It is the first in the order: the next longer one does not fit any more.
    fits = [x["fits_with_confirmation"] for x in choice["schedules"]]
    assert choice["schedules"][fits.index(True)]["plan"] == list(plan)
    assert choice["seconds_left"] == CAP - CHARGED - 300 - SETUP - TIMING == 25790
    assert choice["ledger"] == {"limit": CAP, "others_charged_or_reserved": CHARGED, "never_requested": 300,
                                "elapsed": SETUP + TIMING}
    assert job.credit() == 25790 and job.wall() == SESSION - SETUP - TIMING


def test_the_published_replay_gives_the_same_schedules(s: Study, capsys: pytest.CaptureFixture[str],  # noqa: F811
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("replay", REPLAY)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    for name in ("counts", "prices"):
        monkeypatch.setattr(P, name, getattr(P, name))               # the replay replaces them; restored afterwards
    replay.main()
    text = capsys.readouterr().out
    assert "= 25790 s" in text and "estimates" in text
    for case, old, (_, plan, updates) in zip(("replay, scaled", "assumed", "replay as it is"), ("4+8", "4+7", "4+5"),
                                             CASES, strict=True):
        cells = [old, f"{plan[0]}+{plan[1]}", f"{1002 * plan[1]:,}", f"{updates:,}"]
        assert re.search(rf"^{case} .* {' +'.join(map(re.escape, cells))} .* 2, Run 2 covered$", text, re.M)
    assert (REPLAY.parent / "budget.txt").read_text() == text


def cost(s: Study, centers: Sequence[float] = SLOW) -> dict[str, Any]:  # noqa: F811
    """What ``choose_schedule`` finds inside the first allocation for these prices, without a limit of the credit."""
    with pytest.MonkeyPatch.context() as m:
        update = {SHARED: 0.113, "spotiflow": 0.113, **dict(zip(CENTERS, centers, strict=True))}
        known = P.prices(s) | {"update": update}
        m.setattr(P, "prices", lambda s: known)
        return P.choose_schedule(s, 1e9, SESSION - SETUP - TIMING)


def needed(choice: dict[str, Any], plan: tuple[int, int]) -> float:
    """Seconds from now on that the choice asks for one named schedule."""
    return next(x["needed"] for x in choice["schedules"] if tuple(x["plan"]) == plan)


@pytest.mark.parametrize(("missing", "plan"), [(0, [4, 13]), (1, [4, 12])])
def test_the_last_second_decides_and_later_requests_fit_after_rounding(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch, missing: int, plan: list[int]  # noqa: F811
        ) -> None:
    known = cost(used)
    second = needed(known, (4, 13)) - (SESSION - SETUP - TIMING)                         # in whole minutes
    later = known["confirmation_seconds"]
    assert second % 60 == later % 60 == 0
    charged = CAP - 300 - SESSION - int(second) - later + missing
    charge(used, slurm, ("77", "0badcafe", charged))
    launched(used)
    begin(used, slurm, clock, monkeypatch).settle()
    assert receipt(used, "plan")["record"]["plan"] == plan
    # If both sessions of 4+13 use all that was planned, the rest can be requested for Run 2 only in the first case.
    token = re.search(r"sfbb-gpu-(\S+)", slurm.sent()[1])[1]
    charge(used, slurm, ("77", "0badcafe", charged), ("1002", token, SESSION + int(second)))
    rest = L.requestable(used, B.balance(used.layout.budget, CAP, B.Scheduler()))
    assert (rest >= later) == (missing == 0)


def test_a_lower_limit_of_the_user_holds_in_the_launcher_and_in_the_job(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    launched(used, hours="6.1234")
    job = begin(used, slurm, clock, monkeypatch, (0.32, 0.30, 0.34))
    job.settle()
    cap = math.floor(6.1234 * 3600)
    assert job.grant["cap"] == cap and job.credit() == cap - CHARGED - 300 - SETUP - TIMING
    assert receipt(used, "plan")["record"]["plan"] == [4, 12]
    for value in range(60, CAP + 1):                                 # no limit loses a second on its way into the job
        text = L.command(used, "gpu", 60, "t", value, ("a_g", None), {}, None)[-1] if value % 97 == 0 else None
        assert text is None or B.cap_seconds(text, 8.0) == value


def test_other_reservations_reduce_the_credit_and_the_own_grant_does_not(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    launched(used)
    B.reserve(used.layout.budget, "feedbeef", 3600, CAP)              # of another launcher, not accounted for yet
    job = begin(used, slurm, clock, monkeypatch, (0.32, 0.30, 0.34))
    assert job.grant["charged_before"] == CHARGED + 3600
    job.settle()
    assert job.credit() == 25790 - 3600 and receipt(used, "plan")["record"]["plan"] == [4, 14]
    # Even a reservation that leaves less than the allocation ends the job in time. The first one never became a job
    # within two minutes, so the ledger has released it.
    B.reserve(used.layout.budget, "feedcafe", 12000, CAP)
    late = begin(used, slurm, clock, monkeypatch)
    assert late.wall() == late.credit() == CAP - CHARGED - 12000 - 300 - SETUP


def test_the_second_session_keeps_the_schedule_and_gets_the_unused_time_back(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    launched(used)
    begin(used, slurm, clock, monkeypatch).settle()
    units = {u["unit"]: u for u in P.units(used, (4, 12))}
    names = list(units)
    # The first session ended in the middle of the diffusion fit.
    complete(used, names[:names.index("fit-diffusion-s0")])
    write_json(used.layout.fit_dir("diffusion", 0) / "resume.json", {
        "update": units["fit-diffusion-s0"]["updates"] // 2})
    write_json(used.layout.root / "protocol.json", {"identity_sha256": "x"})
    token = re.search(r"sfbb-gpu-(\S+)", slurm.sent()[1])[1]
    charge(used, slurm, ("77", "0badcafe", CHARGED), ("1002", token, 14233))
    before = receipt(used, "plan")
    launched(used)
    line = [x for x in slurm.sent() if "sfbb-gpu" in x][-1]
    f = P.forecast(used, (4, 12))
    assert [u["unit"] for u in f["units"]] == names[names.index("fit-diffusion-s0"):]
    assert walltime(line) == P.whole_minutes(f["with_margin"]) < SESSION        # only what the rest needs
    job = begin(used, slurm, clock, monkeypatch, timing=1e6)                    # the prices are not measured again
    job.settle()
    assert receipt(used, "plan") == before and job.plan == (4, 12)
    assert job.credit() == CAP - CHARGED - 14233 - 300 - SETUP


def test_a_locked_schedule_is_finished_without_the_margin_but_never_beyond_the_credit(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    launched(used)
    job = begin(used, slurm, clock, monkeypatch)
    job.settle()
    names = [u["unit"] for u in P.units(used, (4, 12))]
    complete(used, names[:names.index("fit-advanced-s0")])
    rest = P.forecast(used, (4, 12))["work"] + P.prices(used)["finish"] + 180
    job.grant = job.grant | {"start": clock.now, "cap": math.ceil(rest) + 300, "charged_before": 0}
    job.affordable()                                                 # not enough with the margin of 20 percent
    assert P.forecast(used, (4, 12))["with_margin"] > job.credit()
    clock.now += 2
    with pytest.raises(J.Infeasible, match="with its reserves"):
        job.affordable()


def test_the_pace_check_stops_at_the_same_credit(used: Study, slurm: Slurm, clock: Clock,  # noqa: F811
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    launched(used)
    job = begin(used, slurm, clock, monkeypatch)
    job.settle()
    units = {u["unit"]: u for u in P.units(used, (4, 12))}
    left = ["fit-advanced-s0", "proposals-advanced-s0", "latency"]
    assert list(units)[-3:] == left
    complete(used, list(units)[:-3])
    later = sum(units[k]["seconds"] for k in left[1:]) + P.prices(used)["finish"] + 180
    spare = job.credit() - later
    monkeypatch.setattr(J.Stop, "flag", False)
    job.deadline = clock.now + 1e9
    assert job.guard("advanced-s0", 5000, (spare - 1) / 5000) is None
    assert "no longer fits" in job.guard("advanced-s0", 5000, (spare + 1) / 5000)


def test_a_schedule_that_covers_only_run_1_says_what_is_missing_and_nothing_starts_without_one(
        used: Study, slurm: Slurm, clock: Clock, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    known = cost(used)
    lean = needed(known, (2, 3))
    launched(used)
    job = begin(used, slurm, clock, monkeypatch, timing=0)
    job.grant = job.grant | {"charged_before": CAP - 300 - SETUP - math.ceil(lean) - 100}
    job.settle()
    choice = receipt(used, "plan")["record"]
    assert choice["plan"] == [2, 3] and not choice["covers_confirmation"]
    assert choice["confirmation_shortfall_seconds"] == pytest.approx(known["confirmation_seconds"] - 100, abs=1)
    (used.layout.stages / "plan.json").unlink()
    job.plan = None
    job.grant = job.grant | {"charged_before": job.grant["charged_before"] + 200}
    with pytest.raises(J.Infeasible, match="no production fit was started"):
        job.settle()
    assert receipt(used, "plan") is None and not any(used.layout.fits.glob("*/*/fit.json"))


def test_a_finished_run_asks_for_nothing(used: Study, slurm: Slurm) -> None:  # noqa: F811
    write_json(used.layout.root / "protocol.json", {"identity_sha256": "x"})
    choose(used, (4, 12))
    complete(used, [u["unit"] for u in P.units(used, (4, 12))] + ["report"])
    assert launched(used) == [] and slurm.sent() == []
