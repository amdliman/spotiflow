"""Round 7 diagnostics: every class of loss, chance, matched controls, lattices, close pairs and later comparisons."""

from __future__ import annotations

import math
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from round7_helpers import NOTHING, World, frames_table, sites_table, table_of, tiny_round7, with_kernels

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7 import controls as C
from bragg_spotiflow.round7 import diagnostics as X
from bragg_spotiflow.round7 import extensions as E
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7 import routing as B
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.export import route_rows
from bragg_spotiflow.round7.settings import Settings, load_settings

SETTINGS = load_settings()
CONTROL, LATTICE = SETTINGS.r7["diagnostics"]["background"], SETTINGS.r7["diagnostics"]["lattice"]


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return with_kernels(tiny_round7(tmp_path_factory.mktemp("diagnostics")))


def scored(s: Settings, w: World, cutoff: float = 0.0) -> X.Scored:
    """A scored fit from small tables with one cutoff for every operating point."""
    t, ev = w.matched(s)
    names = {f"above_{k}": cutoff for k in ("prefix", "pooled", "recall")}
    return X.Scored(s, "Mixed", 0, t, w.proposals.assign(**{k: w.proposals["score"] - v for k, v in names.items()}),
                    ev.assign(**{k: ev["logit"] - v for k, v in names.items()}), {})


def one_frame(sites: Sequence[tuple[float, float]], points: Sequence[tuple[float, ...]], **groups: Any) -> World:
    """One zone frame from sites ``(row, col)`` and points ``(row, col, score[, anchor row, anchor col])``."""
    t = table_of([(0, *p[:3]) for p in points])
    for k, name in ((3, "anchor_row"), (4, "anchor_col")):
        t[name] = [p[k] if len(p) > 3 else a for p, a in zip(points, t[name], strict=True)]
    rows = sites_table([(0, *p) for p in sites], alpha_mrad=1, percentile=0.5, separation_px=50.0, **groups)
    return World(frames_table(["Z"]), rows, NOTHING, t)


# ----------------------------------------------------------------------------------------------- outcome of every site


def test_every_class_of_loss(s: Settings) -> None:
    sites = [(60.0, 60.0), (60.0, 75.0), (80.0, 60.0), (80.0, 62.5), (100.0, 60.0), (120.0, 60.0), (140.0, 60.0),
             (160.0, 60.0)]
    points = [(60.0, 60.5, 5.0), (60.0, 75.0, -1.0), (80.0, 61.2, 4.0), (100.0, 60.0, 3.0), (120.0, 63.5, 2.0, 120, 61),
              (160.0, 61.8, 1.0, 160, 63)]
    w = one_frame(sites, points)
    w.proposals.loc[w.proposals["row"] == 100.0, "suppressor_2"] = 0
    v = scored(s, w)
    out = X.site_outcomes(v)
    want = ["found", "below_cutoff", "found", "matched_elsewhere", "suppressed_by_nms", "moved_by_refinement",
            "no_raw_maximum", "found"]
    assert [X.STAGES[k] for k in out["stage_prefix"]] == want
    assert out["moved_in"].tolist() == [False] * 7 + [True]                     # only its corrected position is near
    assert out["choices"].tolist() == [1, 0, 1, 1, 0, 0, 0, 1]
    # The independent implementation gives the same codes.
    data = {"sites": w.sites}
    kept = w.proposals[w.proposals["suppressor_2"] < 0].sort_values("score", ascending=False)
    matched = R.match_all(kept, data | {"unresolved": NOTHING}, 2.0, [0])
    codes = R.outcome(R.reach(w.proposals, kept, matched, data, 2.0, [0]), 0.0)
    assert codes.tolist() == out["stage_prefix"].tolist() and len(R.OUTCOMES) == len(X.STAGES)
    table = X.outcome_table(v, out).query("group == 'all' and point == 'prefix'").iloc[0]
    assert table["sites"] == 8 and table["found"] == 3 and table["moved_in"] == 1
    counts = X.detection_table(v).query("point == 'prefix'").iloc[0]
    assert counts[["maxima", "suppressed", "detections", "true", "false", "ambiguous"]].tolist() == [6, 1, 4, 3, 1, 1]


def test_a_corrected_position_can_rescue_lose_and_switch_sites(s: Settings) -> None:
    sites = [(60.0, 60.0), (80.0, 60.0), (100.0, 60.0), (100.0, 63.0), (120.0, 60.3)]
    points = [(60.5, 61.0, 5.0, 61, 62), (80.0, 62.5, 4.0, 80, 61), (100.0, 62.2, 3.0, 100, 61),
              (120.0, 60.4, 2.0, 120, 60)]
    v = scored(s, one_frame(sites, points))
    close = one_frame(sites, points).matched(s, 1.0)[1]
    errors, changes, histogram = X.flow_tables(v, close)
    wide = changes.set_index("radius_px").loc[2.0]
    # Rescued: the first site and the second one of the switched detection. Lost: the second site and the third.
    assert wide[["rescued_sites", "lost_sites", "switched_detections"]].tolist() == [2, 2, 1]
    assert wide["recall_anchor"] == wide["recall_refined"] == 3 / 5 and wide["fp_per_frame_refined"] == 1
    strict = changes.set_index("radius_px").loc[1.0]
    assert strict[["rescued_sites", "lost_sites", "switched_detections"]].tolist() == [1, 2, 1]
    one = errors.query("stratum == 'all' and kind == 'Z'").set_index(["population", "position"])
    # Three pairs were matched before the correction; only one keeps its site afterwards.
    assert one["matches"].to_dict() == {("fixed identities", "anchor"): 3, ("fixed identities", "refined"): 3,
                                        ("common identities", "anchor"): 1, ("common identities", "refined"): 1}
    assert one.loc[("common identities", "anchor"), "median_px"] == pytest.approx(0.3)
    assert one.loc[("common identities", "refined"), "bias_col_px"] == pytest.approx(0.1)
    assert one.loc[("fixed identities", "refined"), "median_px"] == pytest.approx(2.2)          # it stays in the count
    assert histogram.groupby("position")["matches"].sum().to_dict() == {"anchor": 3, "refined": 3}


def test_one_to_one_coverage_is_smaller_than_any_coverage() -> None:
    sites, point, weak = np.array([[60.0, 60.0], [60.0, 62.0]]), np.array([[60.0, 61.0]]), np.array([False, True])
    assert X.cover(sites, point, weak, [2.0, 0.5]).tolist() == [[2, 1, 1, 1, 0], [0, 0, 0, 0, 0]]
    assert X.cover(sites, np.vstack([point, [[60.0, 63.9]]]), weak, [2.0]).tolist() == [[2, 2, 1, 1, 1]]
    assert not X.cover(sites, np.empty((0, 2)), weak, [2.0]).any() and not X.cover(sites[:0], point, weak[:0],
                                                                                 [2.0]).any()


# ------------------------------------------------------------------------------------------------------------- chance


def test_random_points_keep_the_number_the_mask_and_the_spacing(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = geometric_mask(4.0)
    pixels = np.argwhere(mask)
    for spaced in (False, True):
        p = X.random_points(np.random.default_rng(0), pixels, 3000, spaced).astype(int)
        assert len(np.unique(p, axis=0)) == 3000 and mask[p[:, 0], p[:, 1]].all()
        if spaced:
            d = np.abs(p[:, None] - p[None]).max(axis=2)
            assert d[~np.eye(3000, dtype=bool)].min() >= 2                                     # never neighbors
    seen = []
    monkeypatch.setattr(X, "cover", lambda refs, points, weak, radii: seen.append(points) or np.zeros((1, 5), int))
    offsets = np.random.default_rng(1).uniform(-0.5, 0.5, (700, 2))
    X._null_chunk([("frame", 4.0, np.zeros((3, 2)), np.ones(3, bool), 900, 700, offsets, 120)], (2.0,), 3, "x")
    assert [len(p) for p in seen] == [900, 700, 700, 120] * 3
    for d in range(3):
        moved = seen[4 * d + 2]
        pixel = np.rint(moved).astype(int)
        assert mask[pixel[:, 0], pixel[:, 1]].mean() > 0.95 and np.allclose(np.sort(np.hypot(*(moved - pixel).T)),
                                                                            np.sort(np.hypot(*offsets.T)))
        assert np.array_equal(seen[4 * d + 3], moved[:120])
    assert not np.array_equal(seen[0], seen[4])                                                # another draw


def test_excess_over_chance_vanishes_for_random_candidates(s: Settings) -> None:
    rng, pixels = np.random.default_rng(3), np.argwhere(geometric_mask(1.0))
    sites = pixels[rng.choice(len(pixels), 400, replace=False)].astype(float)
    points = X.random_points(rng, pixels, 900, True)
    w = one_frame(sites.tolist(), [(*p, 1.0) for p in points.tolist()])
    w.frames["frame_id"] = "f"
    s.r7["diagnostics"]["null_draws"] = 20
    t = X.chance_table(scored(s, w), np.array([0]), [2.0]).query("alpha_mrad == 'all' and coverage == 'any'")
    spaced = t.set_index("stage").loc["surviving anchors, 2 px spacing"]
    assert abs(spaced["excess"]) < 4 * spaced["null_sd"] and 0.1 < spaced["observed"] < 0.3
    exact = one_frame(sites.tolist(), [(*p, 1.0) for p in sites.tolist()])
    exact.frames["frame_id"] = "f"
    t = X.chance_table(scored(s, exact), np.array([0]), [2.0]).query("alpha_mrad == 'all' and coverage == 'any'")
    assert t.set_index("stage").loc["refined", "observed"] == 1 and (t["excess"] > 0.8).all()


# -------------------------------------------------------------------------------------------------- matched background


def test_background_pixels_keep_their_distance_radius_and_crowding() -> None:
    rng, valid = np.random.default_rng(0), geometric_mask(1.0)
    sites = rng.uniform(30, 225, (150, 2))
    sites = sites[np.hypot(*(sites - 128).T) > 20]
    weak, others = np.arange(len(sites)) % 3 == 0, rng.uniform(30, 225, (40, 2))
    out = C.pick_background(sites, weak, others, valid, CONTROL, np.random.default_rng(1))
    got = out["row"] >= 0
    at, own = np.column_stack([out["row"], out["col"]])[got].astype(float), sites[weak][got]
    assert got.mean() > 0.8 and len(np.unique(at, axis=0)) == len(at)
    d = np.hypot(*(at - own).T)
    assert ((d >= 4) & (d <= 8)).all() and valid[at[:, 0].astype(int), at[:, 1].astype(int)].all()
    everything = np.concatenate([sites, others])
    assert np.hypot(*(at[:, None] - everything[None]).transpose(2, 0, 1)).min() >= 3
    ring = [np.floor(np.hypot(*(x - 128).T) / 8) for x in (at, own)]
    assert np.array_equal(*ring)
    near = [(np.hypot(*(x[:, None] - sites[None]).transpose(2, 0, 1)) <= 10).sum(axis=1) - 1 for x in (at, own)]
    level = [np.searchsorted(CONTROL["neighbor_edges"], n, side="right") for n in near]
    assert np.array_equal(*level) and np.array_equal(near[1], out["neighbors"][got])
    again = C.pick_background(sites, weak, others, valid, CONTROL, np.random.default_rng(1))
    assert all(np.array_equal(again[k], out[k]) for k in out)


def test_a_crowded_site_has_no_background() -> None:
    grid = np.stack(np.meshgrid(np.arange(40.0, 90, 4), np.arange(40.0, 90, 4), indexing="ij"), -1).reshape(-1, 2)
    weak = (grid == [64, 64]).all(axis=1)
    out = C.pick_background(grid, weak, np.empty((0, 2)), geometric_mask(1.0), CONTROL, np.random.default_rng(0))
    assert out["row"].tolist() == [-1] and out["candidates"].tolist() == [0]
    # A contrast band that no pixel shares leaves the second control empty but not the first.
    alone = C.pick_background(np.array([[60.0, 60.0]]), np.array([True]), np.empty((0, 2)), geometric_mask(1.0),
                              CONTROL, np.random.default_rng(0), (lambda p: np.zeros(len(p), int), np.array([3])))
    assert alone["row"][0] >= 0 and alone["band_row"].tolist() == [-1]


# ----------------------------------------------------------------------------------------------------- bright matching


def test_bright_detections_of_many_frames_need_little_memory(s: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every frame once kept its own copy of the whole table, which only shows at production size."""
    grid, frames = [(r, c) for r in range(20, 240, 24) for c in range(20, 160, 20)], range(300)
    rows = [(f, r, c, 1.0) for f in frames for r, c in grid]
    sites = sites_table([(f, 128.0, 200.0) for f in frames], alpha_mrad=1, percentile=0.5, separation_px=50.0)
    v = scored(s, World(frames_table(["Z"] * len(frames)).assign(thickness_A=20), sites, NOTHING,
                        table_of(rows, [0.95] * len(rows))))
    monkeypatch.setattr(C, "chunked", lambda pool, function, jobs, size, **_: [np.zeros(len(j[2])) for j in jobs])
    monkeypatch.setattr(C.S, "opened", lambda *_: (None, Kernels.load(s.layout.measure / "kernels.npz")))
    tracemalloc.start()
    out = C.bright_detections(v)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(out) == len(rows) and (out["outcome"] == "false").all()
    assert peak < 40e6                                          # one copy per frame would be 100 MB


def bright(rows: Sequence[tuple[Any, ...]]) -> pd.DataFrame:
    t = pd.DataFrame(rows, columns=["outcome", "I", "frame", "family", "alpha_mrad"])
    return t.assign(event=range(len(t)), above=True, kind="Z", thickness_band="20-100", rank_I=t["I"],
                    logit=-np.arange(len(t), dtype=float))


def test_bright_partners_come_from_the_nearest_context_once() -> None:
    t = bright([("false", 0.960, 0, 0, 1), ("false", 0.961, 0, 0, 1), ("false", 0.962, 0, 0, 1),
                ("false", 0.960, 5, 2, 4), ("true", 0.958, 0, 0, 1), ("true", 0.970, 1, 0, 1),
                ("true", 0.980, 3, 1, 1), ("true", 0.960, 3, 1, 2), ("duplicate", 0.960, 0, 0, 1),
                ("true", 0.949, 0, 0, 1), ("true", 0.995, 0, 0, 1)])          # the last two: other classes of I
    m = C.match_bright(t).set_index("false_event")
    assert m["true_event"].tolist() == [4, 5, 6, -1]
    assert m["partner"].tolist() == ["same frame", "same family", "another family", "none"]      # no 4 mrad partner
    balance = C.bright_balance(t.assign(**{f: t["I"] for f in C.BRIGHT_FEATURES}), m.reset_index())
    four = balance[balance["alpha_mrad"] == 4]
    assert (four["unmatched_share"] == 1).all() and four["standardized_difference"].isna().all()
    assert (balance.loc[balance["alpha_mrad"] == 1, "unmatched_share"] == 0).all()


@pytest.mark.parametrize("rows, partners", [
    ([("false", 0.96, 0, 0, 1), ("true", 0.96, 0, 0, 1)], ["same frame"]),       # nobody is left for the wider search
    ([("false", 0.96, 0, 0, 1)], ["none"]), ([("true", 0.96, 0, 0, 1)], []), ([], [])])
def test_bright_matching_with_nothing_left_to_match(rows: list[tuple[Any, ...]], partners: list[str]) -> None:
    t = bright(rows).astype({"I": float, "rank_I": float, "frame": int, "family": int, "alpha_mrad": int})
    m = C.match_bright(t)
    assert m["partner"].tolist() == partners
    balance = C.bright_balance(t.assign(**{f: t["I"] for f in C.BRIGHT_FEATURES}), m)
    assert len(balance) == (len(C.BRIGHT_FEATURES) if partners else 0)


def test_nearest_unused_equals_a_direct_search() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        wanted, offered = rng.random(12).round(1), np.sort(rng.random(rng.integers(0, 15)).round(1))
        free, want = list(range(len(offered))), []
        for x in wanted:
            best = min(free, key=lambda k: (abs(offered[k] - x), offered[k]), default=-1)
            want.append(offered[best] if best >= 0 else None)
            if best >= 0:
                free.remove(best)
        got = C.nearest_unused(wanted, offered)
        assert [offered[k] if k >= 0 else None for k in got] == want and len(set(got[got >= 0])) == (got >= 0).sum()


# ----------------------------------------------------------------------------------------------------------- lattices


def lattice(points: np.ndarray, scores: np.ndarray, sites: np.ndarray) -> tuple[Any, ...]:
    return C.lattice_frame(points, scores, sites, np.empty((0, 2)), 1.0, SETTINGS.r5["lattice"], LATTICE, 3.0,
                           np.random.default_rng(0))


def test_a_lattice_is_fitted_without_the_judged_neighborhood() -> None:
    basis, origin = np.array([[21.0, 3.0], [-4.0, 24.0]]), np.array([128.0, 128.0])
    nodes = C.lattice_nodes({"origin": origin, "basis": basis}, geometric_mask(1.0))
    keep = np.random.default_rng(0).random(len(nodes)) < 0.75
    present, absent = nodes[keep], nodes[~keep]
    off = np.array([[70.0, 70.0]])
    off = off if np.hypot(*(nodes - off).T).min() > 4 else off + 6
    record, distance, found = lattice(present, np.ones(len(present)), np.concatenate([present, off]))
    assert record["reason"] == "ok" and np.nanmax(distance[:-1]) < 1e-6 and distance[-1] > 3
    assert record["occupied"] == len(present) and record["empty"] + record["unassessable"] == len(absent)
    d = np.hypot(*(found["empty"][:, None] - absent[None]).transpose(2, 0, 1)).min(axis=1)
    assert d.max() < 0.05
    gap = found["gap"][np.isfinite(found["gap"]).all(axis=1)]
    assert len(gap) and np.hypot(*(gap[:, None] - nodes[None]).transpose(2, 0, 1)).min() > 2 - 1e-6


@pytest.mark.parametrize("case", ["few", "random"])
def test_a_frame_without_a_lattice_is_not_judged(case: str) -> None:
    rng = np.random.default_rng(4)
    points = rng.uniform(10, 245, (6 if case == "few" else 60, 2))
    record, distance, found = lattice(points, np.ones(len(points)), points)
    assert record["reason"] != "ok" and np.isnan(distance).all() and not len(found["empty"]) and record["nodes"] == 0


# -------------------------------------------------------------------------------------------------------- close pairs


def test_every_outcome_of_a_close_pair(s: Settings) -> None:
    """Pairs 2.5 px apart: recovered, below the cutoff, no peak, one merged peak, two peaks off center."""
    rows = [60.0, 80.0, 100.0, 120.0, 140.0]
    sites = [(r, c) for r in rows for c in (60.0, 62.5)]
    points = [(60.0, 60.2, 9.0), (60.0, 62.4, 8.0), (80.0, 60.0, 7.0), (80.0, 62.5, -1.0), (120.0, 61.2, 6.0),
              (140.0, 60.0, 5.0), (140.0, 63.9, 4.0)]
    v = scored(s, one_frame(sites, points))
    out = X.pair_outcomes(v)
    assert out["outcome_prefix"].tolist() == list(X.PAIR_OUTCOMES) and out["peaks"].tolist() == [2, 2, 0, 1, 2]
    from bragg_spotiflow.config import write_json

    write_json(s.layout.measure / "calibration.json", {"angles": {str(a): {"radius_px": 2.5 * a} for a in (1, 2, 4)}})
    ideal = X.ideal_table(s, v.t)
    facts = X.pair_facts(s, v.t, ideal)
    assert facts["separation_over_diameter"].tolist() == [0.5] * 5 and facts["primary"].all()
    assert facts["fine_bin_px"].tolist() == [2.5] * 5


def test_the_ideal_target_limits_close_pairs(s: Settings) -> None:
    """Neighboring pixels cannot both be maxima; from 2.5 px on the target separates nearly every pair."""
    s.r7["diagnostics"]["synthetic_separations_px"] = [1.0, 2.5, 2.75, 4.0]
    single, pairs = X.synthetic_centers(s)
    assert single["error_px"].max() < 1e-3 and (single["maxima"] == 1).all()
    share = pairs.groupby("separation_px")["both_accurate"].mean()
    assert share[1.0] == 0 and share[2.5] > 0.95 and share[2.75] == share[4.0] == 1


def test_the_depth_of_the_valley(s: Settings) -> None:
    v = scored(s, one_frame([(60.0, 60.0), (60.0, 63.0), (90.0, 60.0), (90.0, 63.0)], [(60.0, 60.0, 1.0)]))
    facts = pd.DataFrame({"frame": 0, "primary": True, "kind": "Z", "alpha_mrad": 1, "fine_bin_px": 3.0}, index=[0, 1])
    z = np.full((256, 256), -5.0, np.float32)
    z[60, 60:64], z[90, 60:64] = [4.0, 1.0, 1.5, 3.0], [4.0, 5.0, 5.0, 4.0]
    t = X.valley_table(s, v.t, facts, {"positions": np.array([0]), "logits": z[None]})
    assert t["valley_depth"].iloc[0] == pytest.approx(2.0) and t["valley_depth"].iloc[1] == pytest.approx(0.0)


# ------------------------------------------------------------------------------------------------- later comparisons


def test_a_route_needs_the_minimum_in_both_seeds() -> None:
    assert B.judge([0.05, 0.04], 0.03)[0] == "supported" and B.judge([0.05, 0.02], 0.03)[0] == "unresolved"
    assert B.judge([0.01, 0.02], 0.03)[0] == "unsupported" and B.judge([0.05, math.nan], 0.03)[0] == "unresolved"
    assert B.judge([0.5, 0.5], 0.03, "too few bright errors")[0] == "unsupported"
    assert B.judge([0.05, 0.04], 0.03, unclear="too few families") == ("unresolved", "too few families")
    rows = [{"route": "a", "stage": 4, "status": "unsupported", "recoverable": [0.9, 0.9], "reason": "",
             "primary_benefit": "weak", "comparison": {}}]
    assert B.recommend(rows, SETTINGS.r7["rules"])["route"] is None
    more = [rows[0] | {"route": r, "status": "supported", "recoverable": v, "primary_benefit": k}
            for r, v, k in (("b", [0.06, 0.05], "weak"), ("c", [0.20, 0.30], "bright"))]
    assert B.recommend(rows + more, SETTINGS.r7["rules"])["route"] == "b"          # 1.7 minima against 1.3


def evidence(found: float = 0.10, lost: float = 0.60, chance: float = 0.5, merged: float = 0.5, alike: float = 0.0,
             families: int = 10) -> dict[str, pd.DataFrame]:
    """Tables of one arm with round numbers: 1,000 weak sites, none of them visible, and 100 close pairs per kind."""
    base = pd.DataFrame([(seed, kind) for seed in (0, 1) for kind in "ZF"], columns=["seed", "kind"])
    sites = [base.assign(point="prefix", group=group, sites=n, found=n * found, below_cutoff=n * (1 - found - lost),
                         suppressed_by_nms=0.0, moved_by_refinement=0.0, no_raw_maximum=n * lost)
             for group, n in (("weak", 1000.0), ("visible_weak", 0.0))]
    at_two = base.assign(stage="refined", radius_px=2.0)
    return {
        "outcomes": pd.concat(sites),
        "coverage": at_two.assign(weak_sites=1000.0, distinct_weak_only=1000.0 * (1 - lost)),
        "chance": at_two.assign(alpha_mrad="all", coverage="distinct_weak_only", null_mean=chance * (1 - lost),
                                observed=1 - lost),
        "pair_summary": base.assign(division="all", pairs=100.0, ideal_two_peaks=100.0 * (1 - alike),
                                    recovered_prefix=50.0 * (1 - merged))
        .assign(**{"one merged peak": 100.0 * merged, "no peak": 0.0}),
        "penalty": base.assign(bright_errors_per_frame=10.0, eligible_share=0.5, eligible_families=50.0,
                               bright_true_recall=0.8, recall_at_risk=0.1, already_rejected_share=0.1),
        "flow_changes": pd.concat([base.assign(radius_px=r, recall_refined=v) for r, v in ((1.0, 0.50), (2.0, 0.51))]),
        "flow_errors": base.assign(population="fixed identities", stratum="all", position="refined", median_px=0.4),
        "capacity": pd.DataFrame({"division": "all", "target": "accepted", "queries": [300, 500],
                                  "ceiling": [0.9, 0.995]}),
        "effects": pd.DataFrame({"quantity": "pair_primary@50", "scope": "ZF", "measure": "difference", "valid": [2000],
                                 "draws": [2000], "families": [families]})}


def test_benefits_of_later_comparisons_from_round_numbers() -> None:
    rows = {r["route"]: r for r in B.routes(SETTINGS, evidence())}
    assert {k: r["status"] for k, r in rows.items()} == {
        "candidate formation": "supported", "candidate ranking": "supported", "bright errors": "supported",
        "set detector": "unresolved", "subpixel refinement": "unsupported"}
    formation, ranking = rows["candidate formation"], rows["candidate ranking"]
    # 10 of 40 sites with a candidate are found today, so 60 new candidates bring 15 sites, visible or not.
    assert formation["primary_benefit"] == "weak" and formation["plausible_benefit"] == pytest.approx([0.15, 0.15])
    assert formation["recoverable"] == pytest.approx([0.6, 0.6])
    assert formation["risks"]["visible_share_of_the_loss"] == [0.0, 0.0]
    # 40 sites have a distinct candidate and 10 are found. Half of the other 30 candidates are there by chance.
    assert ranking["plausible_benefit"] == pytest.approx([0.15, 0.15])
    assert B.recommend(list(rows.values()), SETTINGS.r7["rules"])["route"] == "candidate formation"
    shown = {r["route"]: r for r in route_rows({"routes": list(rows.values())})}
    assert (shown["candidate formation"]["recoverable"], shown["candidate formation"]["plausible"],
            shown["candidate formation"]["visible"]) == ("60.0 and 60.0", "15.0 and 15.0", "0.0 and 0.0")
    assert shown["bright errors"]["loss"].endswith(": 10.00 and 10.00") and "% of these errors" in shown[
        "bright errors"]["reason"]


@pytest.mark.parametrize(("change", "route", "status", "benefit", "text"), [
    ({"chance": 0.95}, "candidate ranking", "unsupported", "weak", "with a perfect ranking"),
    ({"lost": 0.02, "found": 0.5}, "candidate formation", "supported", "pair", "of only 1.0 and 1.0 points"),
    ({"lost": 0.02, "found": 0.5, "families": 1}, "candidate formation", "unresolved", "pair", "too few families"),
    ({"lost": 0.02, "found": 0.5, "alike": 0.6}, "candidate formation", "unsupported", "weak",
     "the ideal target merges 60 % of close pairs"),
    ({"lost": 0.02, "found": 0.5}, "set detector", "unsupported", "weak", "not the largest loss"),
    ({"lost": 1.0, "found": 0.0}, "candidate ranking", "unresolved", "weak", "cannot be measured")])
def test_conditions_of_later_comparisons(change: dict[str, float], route: str, status: str, benefit: str, text: str
                                         ) -> None:
    r = next(r for r in B.routes(SETTINGS, evidence(**change)) if r["route"] == route)
    assert (r["status"], r["primary_benefit"]) == (status, benefit) and text in r["reason"]


def state(kind: str) -> Any:
    return lambda s: {"status": kind, "reason": f"because {kind}", "evidence": {}}


def test_extensions_need_a_trigger_and_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_round7(tmp_path)
    with pytest.raises(Blocked, match="not sealed"):
        E.resolve(s)
    done: set[str] = {"primary"}
    monkeypatch.setattr(E, "receipt", lambda s, name, **_: {"record": {}} if name in done else None)
    cost = {E.WIDE: 2000.0, E.EIGHT: 9000.0}
    monkeypatch.setattr(E, "forecast", lambda s, name: {"expected": cost[name] / 1.2, "with_margin": cost[name]})

    def decisions(wide: str, eight: str, left: float | None) -> list[str]:
        monkeypatch.setattr(E, "TRIGGERS", {E.WIDE: state(wide), E.EIGHT: state(eight)})
        return [r["decision"] for r in E.resolve(s, left)]

    assert decisions("not eligible", "unknown", 20_000) == ["skip", "skip"]        # a large balance triggers nothing
    assert decisions("eligible", "eligible", None) == ["available", "available"]
    assert decisions("eligible", "eligible", 20_000) == ["run", "run"]
    assert decisions("eligible", "eligible", 10_000) == ["run", "skip"]            # the first one uses its share
    assert decisions("not eligible", "eligible", 10_000) == ["skip", "run"]        # a skipped stage blocks no other
    assert decisions("eligible", "not eligible", 1_000) == ["skip", "skip"]
    assert "are left" in E.resolve(s, 1_000.0)[0]["decision_reason"]
    done.add(f"compared-{E.WIDE}")
    assert decisions("eligible", "eligible", 9_500) == ["done", "run"]             # a finished stage costs nothing


def write_history(s: Settings, values: dict[tuple[str, int], tuple[float, float, float, float, bool]]) -> None:
    for (arm, seed), (r3, r4, l3, l4, supported) in values.items():
        folder = s.layout.fit_dir(arm, seed)
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"pass": [1, 2, 3, 4], "val_weak50_ZF": [0.1, 0.2, r3, r4], "val_loss": [3.0, 2.0, l3, l4],
                      "val_weak50_Z_supported": supported, "val_weak50_F_supported": True}).to_csv(
                          folder / "history.csv", index=False)


def test_eight_passes_need_both_recipes_improving_in_both_seeds(tmp_path: Path) -> None:
    s = tiny_round7(tmp_path)
    fits = [(a, k) for a in ("Original", "Mixed") for k in (0, 1)]
    good = dict.fromkeys(fits, (0.3, 0.4, 1.0, 0.9, True))
    for change, status in (({}, "eligible"), ({("Mixed", 1): (0.3, 0.29, 1.0, 0.9, True)}, "not eligible"),
                           ({("Original", 0): (0.3, 0.4, 1.0, 1.0, True)}, "not eligible"),
                           ({("Mixed", 0): (0.3, 0.4, 1.0, 0.9, False)}, "unknown"),
                           ({("Mixed", 0): (0.3, math.nan, 1.0, 0.9, True)}, "unknown")):
        write_history(s, good | change)
        assert E.eight_trigger(s)["status"] == status


def test_the_wide_schedule_cycles_the_frozen_views() -> None:
    lists = pd.DataFrame([(p, k, f"{p}-{k}{i}", i) for p, n in (("a", 3), ("b", 1)) for k in "UZF"
                          for i in range(1 if k == "U" else n)], columns=["parent_uuid", "kind", "child_uuid",
                                                                          "view_rank"])
    triplets = pd.DataFrame({"parent_uuid": ["a"] * 5 + ["b"] * 2, "depth_index": [9, 1, 4, 20, 12, 3, 0]})
    out = E.wide_choice(lists, triplets).set_index(["parent_uuid", "kind", "depth_index"])["child_uuid"]
    assert out.loc[("a", "Z")].sort_index().tolist() == ["a-Z0", "a-Z1", "a-Z2", "a-Z0", "a-Z1"]
    assert out.loc[("a", "U")].nunique() == 1 and out.loc[("b", "F")].tolist() == ["b-F0"] * 2
    assert len(out) == 3 * len(triplets)
