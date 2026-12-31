"""The scoring of three random detectors from candidates to the recommendation, its independent recount, and one
deliberate error at a time in everything that was saved: each must stop the run before anything is frozen."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hr_small_helpers import tiny_study
from round7_helpers import World, frames_table
from test_rotated_recount import altered, references

from bragg_spotiflow.config import write_json
from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import recount as RC
from bragg_spotiflow.hr_small.settings import RAW, SYSTEMS, HRStudy, receipt, write_receipt
from bragg_spotiflow.rotated import recount as RR
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.positions import query_table
from bragg_spotiflow.round5.measure import Kernels

WORKERS = 6
FALSE = 90                                       # random maxima per frame: enough for a cutoff at 50 false positives


def candidates(sites: pd.DataFrame, alphas: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Integer maxima near most sites and elsewhere, decoded by the project from a flow that mostly points to the site.

    .. code-block:: python

        candidates(sites, np.array([1.0, 2.0]), rng)[["raw_row", "row", "status"]]
    """
    parts = []
    for f, alpha in enumerate(alphas):
        own = sites.loc[(sites["frame"] == f) & (rng.random(len(sites)) < 0.85), ["row", "col"]].to_numpy()
        at = np.r_[np.rint(own + rng.normal(0, 0.7, own.shape)), rng.integers(25, 105, (FALSE, 2))].astype(float)
        aim = np.r_[own - at[:len(own)], np.zeros((FALSE, 2))] + rng.normal(0, 0.3, at.shape)
        square = (aim**2).sum(axis=1)
        # The inverse of the decoding with a scale of 1 px: offset = (y', x') / (1 + z').
        flow = np.column_stack([1 - square, 2 * aim]) / (1 + square)[:, None]
        flow[rng.random(len(flow)) < 0.05] = np.nan
        _, first = np.unique(at, axis=0, return_index=True)                       # a pixel holds one maximum
        t = query_table(rng.random(len(first)).round(2), at[first], flow[first], float(alpha), 1.0, 2**0.5)
        parts.append(pd.DataFrame(t).drop(columns="query").assign(frame=f, site=np.arange(len(t["score"]))))
    return pd.concat(parts, ignore_index=True)


def drawn_brightness(s: HRStudy, t: Any, table: pd.DataFrame, pool: Any) -> pd.DataFrame:
    """Stands for the measurement in the diffraction pattern: a number for every pixel of a frame, a tenth undefined."""
    code = (7 * table["frame"] + 13 * table["anchor_row"].astype(int) + 31 * table["anchor_col"].astype(int)) % 101
    level = np.where(code % 10 == 3, np.nan, code / 95).astype(np.float32)
    return table.assign(I=level, C=level, valid_I=np.isfinite(level), valid_C=np.isfinite(level),
                        lattice_px=np.float32(np.nan))


def write_inputs(s: HRStudy, seed: int) -> dict[str, pd.DataFrame]:
    """References, calibration, candidates, angle diagnostic and times of a finished GPU stage, with their receipts."""
    rng, root = np.random.default_rng(seed), s.layout.root
    frames = frames_table(["Z", "F"] * 6, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    frames["alpha_mrad"] = np.resize([1, 1, 2, 2, 4, 4], 12)
    points = []
    for f in range(11):                                                 # the last frame has no site
        base = rng.uniform(40, 80, (12, 2))
        points += [(f, *p) for p in np.r_[base, base[:6] + rng.uniform(1.5, 3.4, (6, 1)) * np.array([[0.6, 0.8]])]]
    sites = references(points, rng)
    unresolved = pd.DataFrame([(f, *rng.uniform(40, 80, 2)) for f in range(12) for _ in range(3)],
                              columns=["frame", "row", "col"])
    for x in ("references", "pairs", "calibration", "proposals", "manifest", "accounting"):
        (root / x).mkdir(parents=True, exist_ok=True)
    t = World(frames, sites, unresolved, pd.DataFrame()).context()
    for name, table in (("frames", frames), ("sites", sites), ("unresolved", unresolved)):
        table.to_parquet(root / "references" / f"primary_{name}.parquet")
    t.ctx.pairs.to_parquet(root / "pairs" / "primary.parquet")
    k = Kernels.load(s.layout.measure / "kernels.npz")
    write_json(root / "calibration" / "calibration.json", {"angles": {str(a): {
        "visible_threshold_C": k.visible[a], **{x: {f"p{round(100 * q)}": k.threshold(x, a, q) for q in (0.9, 0.99)}
                                                for x in "IC"}} for a in (1, 2, 4)}})
    panel = [4, 0, 2, 5, 1, 3]                                          # in the order of selection, not sorted
    pd.DataFrame({"frame": panel}).to_parquet(root / "manifest" / "film.parquet")
    times = [{"system": x, "batch": b, "network_median_ms": 1.0 + i, "network_p90_ms": 2.0 + i,
              "with_decoding_median_ms": 3.0 + i, "with_decoding_p90_ms": 4.0 + i}
             for i, x in enumerate(SYSTEMS) for b in (1, 5)]
    pd.DataFrame(times).to_parquet(s.layout.accounting / "latency.parquet")
    write_receipt(s, "latency", "hr-inference", [s.layout.accounting / "latency.parquet"], {})
    lists = {}
    for x in SYSTEMS:
        lists[x] = candidates(sites, frames["alpha_mrad"].to_numpy(), rng)
        lists[x].to_parquet(root / "proposals" / f"{x}-s0_primary.parquet")
        both = pd.concat([lists[x][lists[x]["frame"] == f].assign(exchanged=e, shown_mrad=1.0) for e in (False, True)
                          for f in panel], ignore_index=True)
        path = root / "proposals" / f"{x}-s0_film.parquet"
        both.to_parquet(path)
        write_receipt(s, f"film-{x}-s0", "hr-inference", [path], {})
        write_json(s.layout.fit_dir(x, 0) / "done.json", {})
    return lists


@dataclass
class Finished:
    """A run up to its decisions, and what the recount read from its candidates."""

    s: HRStudy
    choices: dict[str, Any]
    run: dict[str, Any] | None

    def problems(self) -> list[str]:
        return RC.problems_of(self.s, self.run, self.choices)

    @contextmanager
    def changed(self, path: Path) -> Iterator[Path]:
        """The original file is back in place afterwards."""
        old = path.read_bytes()
        try:
            yield path
        finally:
            path.write_bytes(old)


def finished(root: Path, seed: int, patch: pytest.MonkeyPatch) -> Finished:
    """Score, resample and decide as in a real run; brightness was drawn, and no fit exists that could be matched."""
    s = tiny_study(root)
    patch.setattr(TB, "measured", drawn_brightness)
    patch.setattr(E, "check_fits", lambda records: [])
    scored = {x: E.score_system(s, x, table, None) for x, table in write_inputs(s, seed).items()}
    for x in SYSTEMS:
        write_receipt(s, f"scored-{x}-s0", "hr-evaluation", [], {})
    choices = E.freeze_choices(s, scored)
    written = E.draw_all(s, choices, WORKERS)
    write_receipt(s, "draws", "hr-evaluation", written, {})
    E.conclude(s, scored)
    return Finished(s, choices, None)


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Finished]:
    with pytest.MonkeyPatch.context() as patch:
        out = finished(tmp_path_factory.mktemp("run"), 0, patch)
        out.run = RC.replay_run(out.s, out.choices, WORKERS)
        yield out


def saved(done: Finished, name: str) -> Path:
    return done.s.layout.scored / f"{name}.parquet"


# ---------------------------------------------------------------------------------------------------------- agreement


def test_the_recount_agrees_with_six_random_lists(done: Finished) -> None:
    assert done.problems() == []
    assert set(done.run["tables"]) == set(RC.KEYS) and RC.LISTS == (*SYSTEMS, *RAW.values())
    # The random lists exercise the rules: every reason of a miss, gains, losses and repeated matches occur.
    missed = pd.read_parquet(saved(done, "missed")).query("scope == 'Z'")
    assert (missed[["no_maximum", "all_suppressed", "below_cutoff", "competition", "gained"]].sum() > 0).all()
    counts = pd.read_parquet(saved(done, "radius_counts"))
    assert len(counts) == 6 * 3 * 8 and (counts.query("scope == 'F'")[["duplicates", "ignored"]].sum() > 0).all()
    assert (pd.read_parquet(saved(done, "paired_errors")).query("scope == 'Z'")["matches"] > 0).all()


def test_the_visible_sites_have_a_curve_of_their_own(done: Finished) -> None:
    """The added column agrees at every published score with a count of the saved matches."""
    s, t = done.s, TB.load_tables(done.s)
    refs, frames = t.ctx.refs, t.ctx.frames
    curve = pd.read_parquet(E.SC.paths(s, "hrformer_s", 0)["curves"]).query("scope == 'F'")
    ev = pd.read_parquet(E.SC.paths(s, "hrformer_s", 0)["events"])
    ev = ev[(frames["kind"].to_numpy() == "F")[ev["frame"]] & (ev["status"] == 1)]
    visible = refs["visible"].to_numpy(bool)
    total = int((visible & (frames["kind"].to_numpy() == "F")[refs["frame"]]).sum())
    assert len(curve) > 10 and total > 10
    for r in curve.iloc[::5].itertuples():
        assert r.visible == pytest.approx(visible[ev.loc[ev["logit"] >= r.score, "ref"]].sum() / total)


# ------------------------------------------------------------------------------------------------- one error at a time


def test_the_groups_by_visibility_occur_and_add_up(done: Finished) -> None:
    parts, d = pd.read_parquet(saved(done, "contributions")), json.loads(
        (done.s.layout.root / "decisions.json").read_text())
    assert (parts[parts["group"].isin(E.VISIBILITY)]["sites"] > 10).all() and len(parts) == 3 * 3 * 6
    for name, own in d["contributions"].items():
        assert sum(own.values()) == pytest.approx(d["comparisons"][name]["primary"]["delta"], abs=1e-12)
        assert len({round(v, 6) for v in own.values()}) == 3                          # three different numbers
    # Charging the ignored detections changes the recall of these lists, so the recount had something to find.
    v = done.run["values"]["hrformer_s", "Z"]
    assert abs(v["all@50_charged"][0] - v["all@50"][0]) > 1e-4
    cells = pd.read_parquet(saved(done, "cells"))
    assert len(cells) == 3 * 6 and cells["recall_at_50"].notna().any()


@pytest.mark.parametrize("name", ["radius_counts", "paired_errors", "missed", "flow", "counts", "center_errors",
                                  "rescues", "pair_rescues", "residuals"])
def test_an_altered_cell_of_a_counted_table_is_found(done: Finished, name: str) -> None:
    table = pd.read_parquet(saved(done, name))
    with done.changed(saved(done, name)) as path:
        for column in (c for c in table.columns if c not in RC.KEYS[name]):
            wrong = table.copy()
            i = int(table[column].notna().to_numpy().nonzero()[0][-1])
            wrong.loc[i, column] = altered(table.loc[i, column])
            wrong.to_parquet(path)
            found = done.problems()
            assert len(found) == 1 and column in found[0], (column, found)
        table.iloc[1:].to_parquet(path)
        assert any("missing rows" in x for x in done.problems())
    assert done.problems() == []


# What the recount does not repeat: names, times (they are measured) and quantities that enter no statement.
MEASURED = ("name", "network_", "with_decoding_", "total", "families", "sparse")


@pytest.mark.parametrize("name", ["scorecard", "flow_scorecard", "flow_gains", "effects", "points", "contributions",
                                  "cells"])
def test_an_altered_cell_of_a_summary_is_found(done: Finished, name: str) -> None:
    table = pd.read_parquet(saved(done, name))
    keys = {"scorecard": ["system"], "flow_scorecard": ["system", "quantity"],
            "flow_gains": ["new", "reference", "point", "radius_px"],
            "effects": ["new", "reference", "quantity", "scope"],
            "points": ["system", "seed", "scope", "radius_px", "point", "group"],
            "contributions": ["new", "reference", "scope", "group"], "cells": ["system", "scope"]}[name]
    # A quantity of the decision, where the table also holds others.
    main = {"effects": "quantity == 'all@50'", "points": "point == '50' and group == 'all' and scope == 'Z'"}.get(name)
    i, checked = int(table.query(main).index[0]) if main else 0, 0
    with done.changed(saved(done, name)) as path:
        for column in (c for c in table.columns if c not in keys and not c.startswith(MEASURED)):
            wrong = table.copy()
            value = table.loc[i, column]
            wrong.loc[i, column] = value + 1e-5 if isinstance(value, float) else altered(value)
            wrong.to_parquet(path)
            assert done.problems(), column
            checked += 1
    assert checked >= 2


@pytest.mark.parametrize("quantity", ["all@50|Z", "all@50_1px|F", "all@cutoff_0.5px|F", "all@cutoff|Z", "f1@cutoff|Z",
                                      "precision@cutoff|F", "bright_fp@50|F", "strength@50|Z", "visible@50|F",
                                      "bright_ref@50|Z", "weak@50|F", "ap|F", "irap|Z", "bright_fp@recall|Z",
                                      "fp@recall|F", "below_cutoff@50|Z", "undefined@50|F", "visible_part@50|Z",
                                      "below_cutoff_weak_part@50|F", "all@50_charged|Z"])
def test_an_altered_resample_is_found(done: Finished, quantity: str) -> None:
    path = done.s.layout.scored / "draws" / "hrvmamba_s-raw-s0_primary.npz"
    with np.load(path) as z:
        arrays = {k: z[k].copy() for k in z.files}
    # Areas are repeated for the estimate and three resamples, everything else for all of them.
    i = 1 if quantity.startswith(("ap", "irap")) else int(np.flatnonzero(np.isfinite(arrays[quantity]))[-1])
    arrays[quantity][i] += 1e-6
    with done.changed(path):
        np.savez_compressed(path, **arrays)
        assert any(quantity.split("|")[0] in x for x in done.problems())


def edits() -> dict[str, Callable[[dict[str, Any]], Any]]:
    """Single wrong statements in the published decision."""
    pair = "hrformer_s - spotiflow"

    def put(*keys: str, value: Callable[[Any], Any]) -> Callable[[dict[str, Any]], None]:
        def change(d: dict[str, Any]) -> None:
            for k in keys[:-1]:
                d = d[k]
            d[keys[-1]] = value(d[keys[-1]])
        return change

    def more(x: float) -> float:
        return x + 1e-6

    return {"estimate": put("comparisons", pair, "primary", "delta", value=more),
            "bound": put("comparisons", pair, "primary", "low", value=more),
            "valid": put("comparisons", pair, "primary", "valid", value=lambda x: x - 1),
            "guard": put("comparisons", pair, "guards", "visible", "low", value=more),
            "bright": put("comparisons", pair, "guards", "bright_fp", "delta", value=more),
            "weak": put("comparisons", pair, "guards", "weak", "low", value=more),
            "bright interval": put("comparisons", pair, "guards", "bright_fp", "high", value=more),
            "state": put("comparisons", pair, "guards", "weak", "state", value=lambda x: "other"),
            "passed": put("comparisons", pair, "passed", value=lambda x: not x),
            "missing guard": lambda d: d["comparisons"][pair]["guards"].update(other={}),
            "part": put("contributions", pair, "undefined", value=more),
            "missing part": lambda d: d["contributions"][pair].pop("undefined"),
            "charged": put("ignored_as_false", pair, "charged", "delta", value=more),
            "reversal": put("ignored_as_false", pair, "reversed", value=lambda x: not x),
            "changed gain": put("ignored_as_false", pair, "gain_changes", value=lambda x: not x),
            "qualified": put("selection", "qualified", value=lambda x: [*x, "hrformer_s"]),
            "promising": put("selection", "promising", value=lambda x: [*x, "hrformer_s"]),
            "better": put("selection", "better", value=lambda x: "nothing"),
            "verdict": put("comparisons", pair, "verdict", value=lambda x: "worse" if x != "worse" else "uncertain"),
            "joint": put("joint_intervals", pair, "high", value=more),
            "score": put("primary_scores", "hrvmamba_s", value=more),
            "viable": put("selection", "viable", value=lambda x: [*x, "hrvmamba_s"]),
            "recommendation": put("selection", "recommendation", value=lambda x: "nothing"),
            "deployment": put("selection", "deployment", value=lambda x: "nothing"),
            "backward": put("selection", "direct", "backward", value=lambda x: "nothing"),
            "contrast": lambda d: d["comparisons"].update(other=d["comparisons"][pair])}


@pytest.mark.parametrize("name", list(edits()))
def test_a_wrong_statement_in_the_decision_is_found(done: Finished, name: str) -> None:
    path = done.s.layout.root / "decisions.json"
    record = json.loads(path.read_text())
    edits()[name](record)
    with done.changed(path):
        path.write_text(json.dumps(record))
        assert done.problems()


def test_another_recall_target_or_cutoff_is_found(done: Finished) -> None:
    c: Mapping[str, Any] = done.choices
    wrong = c | {"targets": c["targets"] | {"Z": c["targets"]["Z"] + 1e-6}}
    assert "another recall target for Z" in RC.draw_problems(done.s, done.run, wrong)
    one = c["cutoffs"]["hrformer_s-s0"]
    wrong = c | {"cutoffs": c["cutoffs"] | {"hrformer_s-s0": one | {"F": math.nextafter(one["F"], 0)}}}
    assert "hrformer_s-s0 F: another cutoff" in RC.draw_problems(done.s, done.run, wrong)


# ---------------------------------------------------------------------------------------------------- the whole recount


def test_a_corrupted_match_or_position_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The complete recount as the run calls it: it raises, writes the reasons, and leaves no receipt."""
    out = finished(tmp_path, 1, monkeypatch)
    s, root = out.s, out.s.layout.root
    monkeypatch.setattr(RR, "brightness_problems", lambda s, lists: [])            # these frames have no measured plane
    matches, proposals = (root / "matches" / "hrformer_s-raw-s0_primary_1px.parquet",
                          root / "proposals" / "hrvmamba_s-s0_primary.parquet")
    table = pd.read_parquet(matches)
    i = table.index[table["status"] == 1][-1]
    with out.changed(matches):
        table.assign(dist=table["dist"] + 0.01 * (table.index == i)).to_parquet(matches)
        with pytest.raises(RuntimeError, match="the recount disagrees"):
            RC.verify_run(s, WORKERS)
    assert receipt(s, "recount") is None and json.loads((root / "recount.json").read_text())["problems"]
    with pytest.raises(Exception, match="recount"):
        E.freeze(s)
    assert not (root / "frozen.json").exists()
    table = pd.read_parquet(proposals)
    with out.changed(proposals):
        table.assign(row=table["row"] + 0.01 * (table.index == len(table) - 1)).to_parquet(proposals)
        with pytest.raises(RuntimeError, match="refined positions differ"):
            RC.verify_run(s, WORKERS)
    assert RC.verify_run(s, WORKERS)["problems"] == [] and receipt(s, "recount") is not None
    assert not (root / "recount").exists()                                          # its working folder is gone
