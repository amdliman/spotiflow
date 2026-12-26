"""The version-2 summary contract, checked by the export's own checker."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bragg_spotiflow.round4.examples import png
from bragg_spotiflow.round4.export import check_contract, strict_json


def payload() -> dict[str, Any]:
    """A minimal summary that satisfies the contract (arbitrary values)."""
    arms = ["M0", "M3"]
    weak = {"M0": 0.25, "M3": 0.29}
    row = {"irap": 0.8, "pair": 0.4, "fp": 50.0, "weakFrozen": 0.24, "precision": 0.8, "recall": 0.5, "mae": 0.5,
           "params": 9_000_000, "ms": 8.0, "ap": 0.7}
    gain = weak["M3"] - weak["M0"]
    return {
        "schema": "spotiflow-round4-v2", "run": "test", "verified": True, "lock": "a" * 64, "parent": "M3",
        "challenger": "M3", "notes": [],
        "screen": [{"id": f"M{k}", "weak50": 0.2, "delta": 0.0, "ap": 0.6} for k in range(8)],
        "arms": [{"id": a, "weak50": weak[a], "weak4": weak[a]} | row for a in arms],
        "primary": {"low": gain - 0.01, "high": gain + 0.01, "apLow": -0.005, "apHigh": 0.005, "high4": 0.01,
                    "seeds": [gain - 0.001, gain + 0.001], "draws": 2000, "valid": 2000},
        "contrasts": [{"name": "C-M0", "delta": gain, "low": gain - 0.01, "high": gain + 0.01, "apDelta": 0.0,
                       "seed0": gain, "seed1": gain}],
        "angles": [{"id": a, "angle": g, "weak50": weak[a], "weakFrozen": 0.24, "fp": 50.0, "pair": 0.4,
                    "noPeak": 0.1, "below": 0.5} for a in arms for g in (1, 2, 4)],
        "history": [{"id": a, "seed": k, "epoch": e, "train": 0.1, "val": 0.1, "weak": 0.2, "ap": 0.6}
                    for a in arms for k in (0, 1) for e in (1, 2)],
        "curves": [{"id": a, "seed": k, "points": [[0.0, 0.0, 0.0, 1.0], [50.0, 0.2, 0.5, 0.8]]}
                   for a in arms for k in (0, 1)],
        "checks": [{"name": "lock", "value": "ok", "detail": "test"}],
        "jobs": [{"job": "1", "gpuHours": 1.0, "cpuHours": None, "idle": None, "minutes": 60.0}],
        "examples": [{"label": "one", "image": png(np.zeros((256, 256))), "marks": [[1.5, 2.0, "TP"]]}]}


def test_a_valid_summary_passes() -> None:
    assert check_contract(payload()) == []


BREAKS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("missing arm", lambda d: d["arms"].pop(1)),
    ("challenger not screened", lambda d: d["screen"].pop(3)),
    ("challenger is M0", lambda d: d.update(challenger="M0")),
    ("angle differs from weak4", lambda d: d["angles"][2].update(weak50=0.9)),
    ("stages above one", lambda d: d["angles"][0].update(below=0.9)),
    ("seed deltas differ from arms", lambda d: d["primary"].update(seeds=[0.5, 0.5])),
    ("too few draws", lambda d: d["primary"].update(draws=1000, valid=1000)),
    ("unsorted curve", lambda d: d["curves"][0]["points"].reverse()),
    ("one history row", lambda d: d["history"].pop(0)),
    ("screen value missing", lambda d: d["screen"][2].update(weak50=None)),
    ("mark outside", lambda d: d["examples"][0]["marks"].append([300.0, 1.0, "FP"])),
    ("not a PNG", lambda d: d["examples"][0].update(image="aGVsbG8=")),
    ("short lock", lambda d: d.update(lock="abc")),
]


@pytest.mark.parametrize("name,damage", BREAKS, ids=[n for n, _ in BREAKS])
def test_a_broken_summary_is_rejected(name: str, damage: Callable[[dict[str, Any]], None]) -> None:
    data = copy.deepcopy(payload())
    damage(data)
    assert check_contract(data), name


def test_strict_json_has_no_non_finite_numbers(tmp_path: Path) -> None:
    strict_json(tmp_path / "x.json", {"a": float("nan"), "b": [np.float32(1.5), float("inf")]})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": None, "b": [1.5, None]}
