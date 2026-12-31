"""The choice of the passes from measured prices, to the second, and the configuration that the study accepts."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bragg_spotiflow.config import write_json
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small.gpu import blocker
from bragg_spotiflow.hr_small.settings import (
    CONTRASTS,
    SYSTEMS,
    HRStudy,
    check_config,
    load_study,
    receipt,
    write_receipt,
)

FP32 = {"precision": "fp32", "batch": 4, "predict": 8, "save_memory": False, "strict": True}
BF16 = FP32 | {"precision": "bf16", "batch": 8}


@pytest.fixture
def s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HRStudy:
    """The production configuration on an empty runs root."""
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("BRAGG_HR_SMALL_CONFIG", raising=False)
    return replace(load_study(), package=tmp_path / "package")


def cost(*update: float) -> dict[str, Any]:
    """Prices with the given seconds per update of the three systems and round numbers for the rest."""
    return {"update": dict(zip(SYSTEMS, update, strict=True)), "pass_end": dict.fromkeys(SYSTEMS, 15.0),
            "normalization": dict.fromkeys(SYSTEMS, 40.0),
            "frame": dict.fromkeys(SYSTEMS, 0.02), "latency": dict.fromkeys(SYSTEMS, 20.0)}


def timing(*policies: tuple[dict[str, Any], dict[str, Any] | None], evidence: dict[str, Any] | None = None
           ) -> dict[str, Any]:
    return {"policies": [{"policy": p, "usable": c is not None, "cost": c, "reason": None if c else "out of memory",
                          "evidence": evidence} for p, c in policies]}


def passed(s: HRStudy) -> dict[str, Any]:
    """A comparison of BF16 with FP32 that lies exactly on every limit of the configuration."""
    states = {k: f"state of {k}" for k in SYSTEMS}
    return {"identity": P.evidence_identity(s), "precisions": ["fp32", "bf16"], "frames": list(range(100, 116)),
            "strict": True, "limits": dict(s.cfg["checks"]["bf16"]), "batch": 4, "save_memory": False,
            "states": states, "rows": [{"system": k, "batch": 4, "save_memory": False, "state": states[k],
                                        "update_index": 499, "learning_rate": 1e-4, **s.cfg["checks"]["bf16"]}
                                       for k in SYSTEMS]}


def test_the_work_of_a_schedule(s: HRStudy) -> None:
    c = cost(0.1, 0.4, 0.5)
    rows = P.units(s, 18, c)
    assert [u["unit"] for u in rows] == [*(f"{x}-{k}-s0" for k in SYSTEMS for x in (
        "fit", "normalization", "proposals", "film")),
                                         "latency"]
    assert [u["updates"] for u in rows if "updates" in u] == [18036] * 3
    assert P.counts(s) == {"updates_per_pass": 1002, "frames": 5550, "film": 96}
    assert sum(u["updates"] for u in P.units(s, 22, c) if "updates" in u) == 66132
    by_hand = 18036 * 1.0 + 3 * 19 * 15 + 3 * (40 + 5) + 3 * (5550 * 0.02 + 5) + 3 * (4 * 96 * 0.02 + 5) + 65
    assert sum(u["seconds"] for u in rows) == pytest.approx(by_hand)


@pytest.mark.parametrize("passes", [22, 18, 17, 10])
def test_the_last_second_decides(s: HRStudy, passes: int) -> None:
    """The credit covers the work with 20% and the exit reserve; one second less gives one pass less, or none."""
    c = timing((FP32, cost(0.2, 0.5, 0.6)))
    work = sum(u["seconds"] for u in P.units(s, passes, c["policies"][0]["cost"])) + 30
    need = 1.2 * work + 180
    found = P.choose(s, c, need)
    assert found["passes"] == passes and found["needed"] == pytest.approx(need) and found["sessions"] == 1
    assert found["updates_per_system"] == 1002 * passes and found["limited_evidence"] == (passes < 18)
    less = P.choose(s, c, need - 1)
    assert less["passes"] == (passes - 1 if passes > 10 else None)
    if passes == 10:
        assert "not even 10 matched passes" in less["reason"] and less["affordable"] == {"fp32": 9}
        last = less["options"][0]
        assert last["schedules"][-1]["shortfall"] == pytest.approx(1)
        assert [r["passes"] for r in last["reported"]] == [10, 18, 22] and all(r["shortfall"] > 0 for r in
                                                                               last["reported"])


def test_the_check_of_the_brief(s: HRStudy) -> None:
    """Eighteen passes need the three update times to stay below about 1.16 s in 7 GPU-hours."""
    assert 25200 / 1.2 / 18036 == pytest.approx(1.164, abs=0.001)
    credit = P.usable_credit(s, 25200, 180)
    assert credit == 25200 - 300 - 180
    assert P.choose(s, timing((FP32, cost(0.11, 0.5, 0.56))), credit)["passes"] < 18


def test_the_measurement_of_every_system_is_reported(s: HRStudy) -> None:
    """Seconds per update, batch, memory, precision and the hours of 10, 18 and 22 passes, spent time included."""
    slow = cost(0.1, 0.4, 0.5)
    t = timing((FP32, slow), (BF16, None)) | {"training_attempts": [
        {"system": k, "precision": "fp32", "batch": 4, "save_memory": False, "fits": True, "peak_reserved_bytes": 3e10}
        for k in SYSTEMS]}
    rows = P.measurements(s, t, spent=600.0)
    assert [(r["system"], r["seconds_per_update"], r["batch"], r["precision"], r["training_peak_gb"]) for r in rows] \
        == [(k, v, 4, "fp32", 30.0) for k, v in slow["update"].items()]
    own = 18 * 1002 * 0.4 + 19 * 15 + 45 + (5550 * 0.02 + 5) + (4 * 96 * 0.02 + 5)
    assert rows[1]["system_h"]["18"] == pytest.approx(own / 3600)
    work = sum(u["seconds"] for u in P.units(s, 18, slow)) + 30
    need, sessions = P.with_sessions(s, 1.2 * work, 14400 - 600)
    assert rows[0]["study_h"]["18"] == pytest.approx((need + 600) / 3600) and sessions == 2
    assert list(rows[0]["study_h"]) == ["10", "18", "22"] and rows[0]["study_h"] == rows[2]["study_h"]
    short = P.choose(s, timing((FP32, cost(1.0, 2.0, 3.0))), 24000.0)
    assert P.shortfall(short)["fp32"] == pytest.approx((short["options"][0]["schedules"][-1]["needed"] - 24000) / 3600)
    assert P.shortfall(P.choose(s, t, 24000.0)) is None


def test_32_bit_floats_are_kept_if_they_reach_the_target_or_tie(s: HRStudy) -> None:
    # One second for three updates: (26000 - 180) / 1.2 = 21517 s, less 661 s for the rest, are 19 passes of 1047 s.
    # The slow one needs 1.85 s: 21517 s less 661 s are 10 passes of 1899 s.
    slow, fast = cost(0.15, 0.8, 0.9), cost(0.1, 0.4, 0.5)

    def chosen(a: dict | None, b: dict | None, credit: float = 26000) -> tuple[Any, Any]:
        r = P.choose(s, timing((FP32, a), (BF16, b), evidence=passed(s)), credit)
        return r["passes"], (r.get("policy") or {}).get("precision")

    assert chosen(fast, cost(0.01, 0.01, 0.01)) == (19, "fp32")                       # the target range is enough
    assert chosen(slow, fast) == (19, "bf16") and chosen(slow, slow) == (10, "fp32")  # a gain, and a tie
    assert chosen(slow, None) == (10, "fp32") and chosen(None, fast) == (19, "bf16")
    assert chosen(None, None) == (None, None)
    assert "out of memory" in P.choose(s, timing((FP32, None), (BF16, None)), 26000)["reason"]
    # Without a comparison BF16 is not even taken if nothing else can be trained.
    alone = P.choose(s, timing((FP32, None), (BF16, fast)), 26000)
    assert alone["passes"] is None and "no comparison with 32-bit floats" in alone["reason"]
    assert P.choose(s, timing((FP32, slow), (BF16, fast)), 26000)["policy"]["precision"] == "fp32"


def test_every_field_of_a_comparison_counts_in_any_form(s: HRStudy) -> None:
    """Each field missing or with another value: always a reason, never an exception, and FP32 is taken instead."""
    good, junk = passed(s), (None, True, 3, 0.5, math.nan, math.inf, "0.01", "", [], ["x"], [[]], {}, {"x": 1})
    slow, fast = cost(0.15, 0.8, 0.9), cost(0.1, 0.4, 0.5)
    assert P.evidence_problem(s, good, True) is None and P.evidence_problem(s, good, False)
    spoiled: list[Any] = [x for x in junk if x is not None]
    for path in (*((k,) for k in good), *(("rows", i) for i in range(3)),
                 *(("rows", 1, k) for k in good["rows"][1]), *(("states", k) for k in SYSTEMS)):
        for value in (*junk, "missing key"):
            e = copy.deepcopy(good)
            inner = e
            for k in path[:-1]:
                inner = inner[k]
            if value is inner[path[-1]]:                                        # `strict` is True in the good one
                continue
            if value == "missing key":
                del inner[path[-1]]
            else:
                inner[path[-1]] = value
            spoiled.append(e)
    assert len(spoiled) > 300
    for e in spoiled:
        assert isinstance(P.evidence_problem(s, e, True), str), e
    for e in spoiled[::20]:
        found = P.choose(s, timing((FP32, slow), (BF16, fast), evidence=e), 26000)
        assert found["policy"]["precision"] == "fp32" and "bf16 is not available" in found["options"][1]["reason"]


def test_the_expected_update_comes_from_the_frozen_schedule_alone(s: HRStudy) -> None:
    """The last update of the warm-up: 499 at 1e-4 in every allowed schedule, another pair in a short synthetic one."""
    assert P.compared_update(s) == (499, 1e-4)
    for passes in s.cfg["training"]["passes"]:
        assert T.lr_at(s, 499, 1002 * passes) == 1e-4 > T.lr_at(s, 498, 1002 * passes)
    write_receipt(s, "schedule", "hr-prepare", [], {"updates_per_pass": 3, "film_panel": {"frames": 96},
                                                    "comparison_frames": list(range(100, 116))})
    horizon = 3 * max(s.cfg["training"]["passes"])
    index, rate = P.compared_update(s)
    assert (index, rate) == (horizon // 4 - 1, 1e-4) and rate == T.lr_at(s, index, horizon)
    # The pair of the production schedule is wrong here, and that of the short one is accepted.
    e = passed(s)
    assert f"update_index 499 instead of {index}" in P.evidence_problem(s, e, True)
    for r in e["rows"]:
        r["update_index"] = index
    assert P.evidence_problem(s, e, True) is None


WRONG_UPDATE = [
    *(("update_index", x) for x in (0, 498, 500, 499.0, "499", True, None, math.nan, math.inf, -499, [499], "gone")),
    *(("learning_rate", x) for x in (1e-5, math.nextafter(1e-4, 1), math.nextafter(1e-4, 0), 0.0, 0, -1e-4, math.nan,
                                     math.inf, -math.inf, "0.0001", True, 1, None, [1e-4], "gone"))]


@pytest.mark.parametrize("systems", [SYSTEMS[:1], SYSTEMS[1:2], SYSTEMS[2:], SYSTEMS], ids="-".join)
@pytest.mark.parametrize(("name", "value"), WRONG_UPDATE)
def test_a_comparison_at_another_update_or_rate_is_no_evidence(s: HRStudy, name: str, value: Any,
                                                               systems: tuple[str, ...]) -> None:
    """One field at a time, in one system or equally wrong in all of them; every metric still passes."""
    e = passed(s)
    assert P.evidence_problem(s, e, True) is None
    for r in e["rows"]:
        if r["system"] in systems and value == "gone":
            del r[name]
        elif r["system"] in systems:
            r[name] = value
    why = P.evidence_problem(s, e, True)
    assert "was not made with the full learning rate at the end of the warm-up" in why
    assert [k for k in SYSTEMS if f"{k}: {name} " in why] == list(systems)
    assert f"{name} {'missing' if value == 'gone' else value!r} instead of" in why
    # An affordable FP32 schedule takes its place; without one the measured shortfall stays.
    slow, fast = cost(0.15, 0.8, 0.9), cost(0.1, 0.4, 0.5)
    found = P.choose(s, timing((FP32, slow), (BF16, fast), evidence=e), 26000)
    assert found["policy"]["precision"] == "fp32" and found["passes"] == 10 and why in found["options"][1]["reason"]
    none = P.choose(s, timing((FP32, cost(1.0, 2.0, 3.0)), (BF16, fast), evidence=e), 26000)
    assert none["passes"] is None and none["reason"].startswith("not even 10 matched passes fit the balance")
    assert P.shortfall(none)["fp32"] > 0 and why in none["options"][1]["reason"]


def test_a_comparison_belongs_to_the_frames_of_the_frozen_schedule(s: HRStudy) -> None:
    e = passed(s)
    record = {"updates_per_pass": 1002, "film_panel": {"frames": 96}}
    write_receipt(s, "schedule", "hr-prepare", [], record | {"comparison_frames": list(range(100, 116))})
    assert P.evidence_problem(s, e, True) is None
    write_receipt(s, "schedule", "hr-prepare", [], record | {"comparison_frames": list(range(101, 117))})
    assert "other frames than those of the frozen schedule" in P.evidence_problem(s, e, True)


def test_a_reason_tells_a_value_from_its_limit(s: HRStudy) -> None:
    limits = s.cfg["checks"]["bf16"]
    near = {"output": 0.0500001, "loss": 0.0123456, "gradient": 0.15, "cosine": 0.97999, "update": math.nan}
    assert P.outside(near, limits) == ["output 0.0500001 (limit 0.05)", "loss 0.0123 (limit 0.01)",
                                       "cosine 0.97999 (limit 0.98)", "update nan (limit 0.35)"]
    assert P.outside(limits, limits) == [] and P.outside(limits | {"cosine": math.nextafter(0.98, 0)}, limits)[0] in (
        "cosine 0.9799999999999999 (limit 0.98)", "cosine 0.97999999999999998 (limit 0.98)")
    assert P.outside(limits | {"loss": "0.001"}, limits) == ["loss '0.001' (limit 0.01)"]


def test_a_shorter_allocation_costs_setup_and_reserve_of_the_next_one(s: HRStudy) -> None:
    session, setup, reserve = 14400, P.fixed(s)["setup"], 180
    assert setup == 180
    assert P.with_sessions(s, 5000, 5180) == (5180, 1)
    need, sessions = P.with_sessions(s, 5001, 5180)
    assert sessions == 2 and need == 5180 + P.whole_minutes(1 + setup + reserve)
    usable = session - setup - reserve
    assert [P.with_sessions(s, 5000 + x, 5180)[1] for x in (usable, usable + 1)] == [2, 3]
    # The second session is paid from the same credit, so it can cost a pass.
    c = timing((FP32, cost(0.2, 0.5, 0.6)))
    one = P.choose(s, c, 28000)
    need = one["needed"]
    assert P.choose(s, c, need, need)["passes"] == one["passes"] and P.choose(s, c, need, 13000)["passes"] == \
        one["passes"] - 1


def test_saved_work_is_not_paid_twice(s: HRStudy) -> None:
    c = cost(0.2, 0.5, 0.6)
    before = {u["unit"]: u["seconds"] for u in P.unfinished(s, 10, c)}
    write_receipt(s, "fit-spotiflow-s0", "hr-training")
    write_json(s.layout.fit_dir("hrformer_s", 0) / "resume.json", {"update": 5010})
    after = {u["unit"]: u["seconds"] for u in P.unfinished(s, 10, c)}
    assert "fit-spotiflow-s0" not in after and after["fit-hrformer_s-s0"] == pytest.approx(
        before["fit-hrformer_s-s0"] / 2)
    assert after["fit-hrvmamba_s-s0"] == before["fit-hrvmamba_s-s0"]


def test_an_unchanged_study_that_does_not_fit_is_not_measured_again(s: HRStudy) -> None:
    assert blocker(s) is None
    found = P.choose(s, timing((FP32, cost(1.0, 2.0, 3.0))), 26000)
    write_receipt(s, "plan", "hr-schedule", [], found)
    assert "not even 10 matched passes" in blocker(s)
    write_receipt(s, "checks", "hr-schedule", [], {"passed": False, "failed": ["DCNv4: forward 1e-2"]})
    assert "DCNv4: forward 1e-2" in blocker(s)
    changed = replace(s, cfg=copy.deepcopy(s.cfg))
    changed.cfg["checks"]["forward"] = 0.1
    assert blocker(changed) is None                              # another configuration has to be measured again


def test_the_measured_setup_replaces_a_smaller_assumption(s: HRStudy) -> None:
    write_json(s.layout.root / "timing.json", {"setup": 251.5})
    write_receipt(s, "timing", "hr-schedule", [s.layout.root / "timing.json"])
    assert P.fixed(s)["setup"] == 251.5
    write_json(s.layout.root / "timing.json", {"setup": 20.0})
    write_receipt(s, "timing", "hr-schedule", [s.layout.root / "timing.json"])
    assert P.fixed(s)["setup"] == 180


# ------------------------------------------------------------------------------------------------------- configuration


def test_the_configuration_is_that_of_the_brief(s: HRStudy) -> None:
    assert tuple(s.cfg["systems"]) == ("spotiflow", "hrformer_s", "hrvmamba_s") == SYSTEMS
    assert CONTRASTS == (("hrformer_s", "spotiflow"), ("hrvmamba_s", "spotiflow"), ("hrvmamba_s", "hrformer_s"))
    t = s.v2["train"]
    assert [t[k] for k in ("lr", "min_lr", "weight_decay", "betas", "effective_batch")] == [
        1e-4, 1e-6, 0.01, [0.9, 0.999], 16]
    assert s.v2["loss"]["pos_weight"] == 10 and s.v2["loss"]["positive_threshold"] == 0.01
    assert s.roles == ("detector", "validation") and s.seed == 0
    assert s.layout.root.name == "sf-bragg-hr-small-s0-v1" and s.layout.budget.name == "sf-bragg-hr-small-budget"
    with pytest.raises(PermissionError):
        _ = s.confirmation


@pytest.mark.parametrize(("path", "value", "match"), [
    (("data", "kinds"), ["Z", "F", "U"], "must be Z and F"), (("training", "seeds"), [0, 1], "one training seed"),
    (("training", "passes"), [22, 18, 10], "passes and their order"),
    (("training", "batches"), [16, 5, 1], "divide 16"),
    (("training", "batches"), [16, 8], "one frame"), (("training", "prediction_batches"), [32], "one frame"),
    (("backbone", "widths"), [48, 96, 192, 384], "published Small"),
    (("backbone", "drop_path"), 0.0, "published Small"),
    (("backbone", "modules"), [1, 1, 1], "published Small"),
    (("evaluation", "radii_px"), [2.0, 1.0], "2, 1 and 0.5 px"),
    (("evaluation", "bootstrap"), {"draws": 500, "seed": 0}, "2,000 resamples"),
    (("resources", "gpu_hours_ceiling"), 8.0, "at most 7 GPU-hours"),
    (("resources", "gpu_hours_ceiling"), 7.0001, "at most 7 GPU-hours"),
    (("resources", "gpu_hours_ceiling"), math.nan, "at most 7 GPU-hours"),
    (("training", "warmup"), {"updates": 0, "start": 1e-5}, "warm-up is linear"),
    (("training", "inspected"), {"updates": [0], "near": 0.05}, "are inspected"),
    (("rules", "guard"), 0.02, "decision rule is fixed"), (("rules", "bright_fp"), 0.5, "decision rule is fixed"),
    (("panels", "normalization"), {"text": "x", "frames": 8, "covered": 0.99}, "80 frames per view and angle"),
    (("resources", "cpu_walltime"), "01:30:00", "60 minutes")])
def test_a_configuration_against_the_brief_is_refused(s: HRStudy, path: tuple[str, str], value: Any, match: str
                                                             ) -> None:
    with pytest.raises(ValueError, match=match):
        check_config(s.cfg | {path[0]: s.cfg[path[0]] | {path[1]: value}})
    with pytest.raises(ValueError, match="systems and their order"):
        check_config(s.cfg | {"systems": {k: {} for k in reversed(SYSTEMS)}})


def test_resources_are_not_part_of_the_identity(s: HRStudy) -> None:
    write_receipt(s, "x", "hr-schedule", [], {"n": 1})
    other = replace(s, cfg=s.cfg | {"resources": s.cfg["resources"] | {"margin": 1.3}})
    assert receipt(other, "x") is not None
    assert receipt(replace(s, cfg=s.cfg | {"experiment_id": "another"}), "x") is None and not math.isnan(P.REPORTED[0])
