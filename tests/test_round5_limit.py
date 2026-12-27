"""The 5 GPU-hour limit: a simulated job must always reach its test results in time, whatever the speed of the GPU."""

from __future__ import annotations

from pathlib import Path

import pytest
from round5_helpers import tiny_round5

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round2.ledger import ledger_event
from bragg_spotiflow.round5 import decisions as D
from bragg_spotiflow.round5 import gpu as G
from bragg_spotiflow.round5.accounting import forecast, needed_hours, request_seconds, units
from bragg_spotiflow.round5.settings import Settings, load_settings, write_receipt

LIMIT = 5.0


class SimulatedJob(G.GpuJob):
    """The real scheduling rules on a virtual clock: units take ``pace`` times their forecast and write receipts."""

    def __init__(self, s: Settings, monkeypatch: pytest.MonkeyPatch, pace: float, late: float) -> None:
        self.s, self.seeds, self.hours, self.pace, self.late = s, [0, 1], 0.0, pace, late
        self.trained: list[str] = []
        self.deadline = 3600 * LIMIT - 60 * float(s.r5["resources"]["reserve_minutes"])
        monkeypatch.setattr(G.time, "time", lambda: self.hours * 3600)
        ledger_event(s, "job", "start", 0.0)

    def log(self, *_args: object, **_extra: object) -> None:
        pass

    def spend(self, *names: str) -> None:
        for row in [u for u in units(self.s, G.prior_timing()) if u["unit"] in names]:
            self.hours += row["hours"] * self.pace
            for r in row["receipts"]:
                (self.s.layout.root / "x").write_text("x")
                write_receipt(self.s, r, "training", [self.s.layout.root / "x"])
        ledger_event(self.s, "job", "heartbeat", self.hours * 3600)

    def fit(self, name: str, seed: int, _stop: int) -> None:
        self.trained.append(f"{name}-s{seed}")
        self.spend(f"{name}-s{seed}")

    def validate(self, name: str, seed: int) -> None:
        self.spend(f"{name}-s{seed} inference")

    def simulate(self, gate: bool, justified: str | None) -> dict[str, bool]:
        """Core before the gate, penalty arms, second seed, combination, lock and test."""
        first = [u["unit"] for u in units(self.s, G.prior_timing())]
        self.spend(*first[:first.index("A*-s1")])
        write_json(self.s.layout.decisions / "gate.json", {"passed": gate})
        write_json(self.s.layout.decisions / "width.json", {"selected": "A2"})
        self.pace = self.late
        penalty = self.penalty_arms(gate)
        self.spend("A2-s1", "A2-s1 inference", "diagnostics", "wait for the combination")
        short = self.shortage("combination", justified) if justified else "nothing justified"
        kind = None if short else justified
        write_json(self.s.layout.decisions / "combination.json", {"kind": kind, "detector": "A2"})
        rest = [u["unit"] for u in units(self.s, G.prior_timing())]
        self.spend(*[n for n in rest if n.startswith(("combination", "lock"))])
        # One receipt covers all test passes, so they are spent together.
        self.spend(*[n for n in rest if n.startswith("test inference")])
        return {"penalty": penalty, "combination": kind is not None}


@pytest.fixture
def s(tmp_path: Path) -> Settings:
    """Production schedule and limits, outputs below a temporary folder."""
    out, real = tiny_round5(tmp_path), load_settings()
    out.r5["schedule"], out.r5["resources"] = dict(real.r5["schedule"]), dict(real.r5["resources"])
    out.layout.stages.mkdir(parents=True)
    out.layout.decisions.mkdir(parents=True)
    return out


def test_the_request_never_exceeds_the_limit(s: Settings) -> None:
    plan = forecast(s, G.prior_timing())
    assert float(s.r5["resources"]["gpu_hours_ceiling"]) == LIMIT
    assert request_seconds(s)["seconds"] <= 3600 * LIMIT
    assert plan["expected_gpu_hours"] < plan["with_penalty_gpu_hours"] < plan["worst_gpu_hours"] < LIMIT


@pytest.mark.parametrize("justified", [None, "context", "penalty"])
@pytest.mark.parametrize("gate", [True, False])
@pytest.mark.parametrize(("pace", "late"), [(0.7, 0.7), (0.9, 0.9), (1.0, 1.0), (1.05, 1.05), (1.1, 1.1), (1.25, 1.25),
                                            (1.5, 1.5), (1.0, 1.15), (1.0, 1.3), (1.3, 1.0)])
def test_the_run_always_reaches_its_results_in_time(s: Settings, monkeypatch: pytest.MonkeyPatch, pace: float,
                                                    late: float, gate: bool, justified: str | None) -> None:
    job = SimulatedJob(s, monkeypatch, pace, late)
    ran = job.simulate(gate, justified)
    assert job.hours * 3600 <= 3600 * LIMIT
    record = read_json(s.layout.decisions / "penalty.json")
    assert record["runs"] == ran["penalty"] == (len(job.trained) == 4) and record["gate_passed"] == gate
    assert (record["reason"] is None) == record["runs"]
    if not gate:
        assert not job.trained and "gate" in record["reason"]
    elif pace == late and pace <= 1.25:
        assert ran["penalty"]                                        # the forecast speed is enough for question B
    elif min(pace, late) >= 1.5:
        assert not ran["penalty"] and "GPU limit" in record["reason"]


def test_a_recorded_outcome_is_kept_by_a_later_job(s: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    job = SimulatedJob(s, monkeypatch, 1.0, 1.0)
    write_json(s.layout.decisions / "penalty.json", {"runs": False, "reason": "stopped", "gate_passed": True})
    assert job.penalty_arms(True) is False and not job.trained


def test_an_unaffordable_combination_is_recorded_with_what_was_justified(s: Settings, monkeypatch: pytest.MonkeyPatch
                                                                         ) -> None:
    values = {k: [1.0, 1.0] for k in ("ap", "weak", "pair", "strong", "bright_rate", "bright_recall")}
    better = values | {"weak": [1.1, 1.1], "pair": [1.1, 1.1]}
    monkeypatch.setattr(D, "seed_values", lambda _s, n: better if n in ("B0.R3", "A2") else values)
    write_json(s.layout.decisions / "width.json", {"selected": "A2"})
    write_json(s.layout.decisions / "penalty.json", {"runs": False, "reason": "x", "gate_passed": True})
    out = D.choose_combination(s, lambda kind: f"{kind} needs 9 h")
    assert out["kind"] is None and out["systems"] == [] and out["justified"] == "A2.R3"
    assert "context needs 9 h" in out["reason"]
    assert D.choose_combination(s, lambda _kind: None) == out        # more time later changes nothing
    assert not any("+" in n or n.startswith("A2.") or n.startswith("B1") for n, _ in D.systems(s, "test"))
    monkeypatch.setattr(D, "seed_values", lambda _s, _n: values)
    with pytest.raises(RuntimeError):
        D.choose_combination(s)


def test_a_finished_fit_counts_before_its_inference(s: Settings) -> None:
    """The first job ended between a fit and its inference; its hours must not look like lost time."""
    job = {u["unit"]: u for u in units(s, G.prior_timing())}
    before = [n for n in job if n in ("start and calibration", "B0-s0 to epoch 2, panel", "B0-s0", "B0-s0 inference")]
    (s.layout.root / "x").write_text("x")
    for r in [r for n in before for r in job[n]["receipts"]] + ["fit-B0-s1-e4"]:
        write_receipt(s, r, "training", [s.layout.root / "x"])
    hours = sum(job[n]["hours"] for n in (*before, "B0-s1"))
    ledger_event(s, "job", "start", 0.0)
    ledger_event(s, "job", "end", 3600 * hours)
    margin = float(s.r5["resources"]["conditional_margin"])
    left = sum(u["hours"] for n, u in job.items() if n not in (*before, "B0-s1") and u["condition"] != "combination")
    assert needed_hours(s, "gate") == pytest.approx(margin * left)


def test_needed_hours_include_the_rest_of_the_core(s: Settings) -> None:
    rows, margin = units(s, G.prior_timing()), float(s.r5["resources"]["conditional_margin"])
    core = sum(u["hours"] for u in rows if u["condition"] in ("always", "width"))
    arms = sum(u["hours"] for u in rows if u["condition"] == "gate")
    assert needed_hours(s, "gate") == pytest.approx(margin * (core + arms))
