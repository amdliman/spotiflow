"""Round 7 evaluation against the independent implementation, explicit copies of families, and hand calculations."""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from round7_helpers import NOTHING, World, frames_table, sites_table, table_of, tiny_round7, with_kernels

from bragg_spotiflow.config import write_json
from bragg_spotiflow.round5.curves import SITE_GROUPS
from bragg_spotiflow.round7 import controls as Q
from bragg_spotiflow.round7 import decisions as D
from bragg_spotiflow.round7 import evaluate as V
from bragg_spotiflow.round7 import recount as RC
from bragg_spotiflow.round7 import reference as R
from bragg_spotiflow.round7 import scoring as SC
from bragg_spotiflow.round7 import tables as T
from bragg_spotiflow.round7.answers import Results
from bragg_spotiflow.round7.settings import Settings

FAMILIES = 4
NAMES = ("all", "weak", "visible", "bright_ref", "bright_fp", "pair")
SAME = {"pair": "pair_primary"}                              # names that differ between the two implementations


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return with_kernels(tiny_round7(tmp_path_factory.mktemp("scores")))


def random_world(seed: int) -> World:
    """Families of 1 to 7 frames with unequal numbers of zone and free views, tied scores, and an empty frame."""
    rng = np.random.default_rng(seed)
    family = np.repeat(np.arange(FAMILIES), [1, 3, 7, 4])
    n = len(family)
    frames = frames_table(rng.choice(["U", "Z", "Z", "Z", "F"], n), family)
    frames["alpha_mrad"] = rng.choice([1, 2, 4], n)
    sites, unresolved, proposals = [], [], []
    for f in range(n):
        rc = rng.uniform(40, 62, (0 if f == 4 else rng.integers(2, 12), 2)).astype(np.float32)
        sites += [(f, *p) for p in rc]
        unresolved += [(f, *p) for p in rng.uniform(40, 62, (rng.integers(0, 4), 2))]
        near = rc[rng.random(len(rc)) < 0.8] + rng.normal(0, 0.9, (1, 2))
        rows = np.vstack([near, rng.uniform(40, 62, (0 if f == 5 else 14, 2))])
        proposals += [(f, *p, x) for p, x in zip(rows, np.round(rng.normal(0, 1, len(rows)), 1), strict=True)]
    groups = {k: rng.random(len(sites)) < 0.4 for k in (*SITE_GROUPS, "below_cutoff_weak", "undefined_weak")}
    level = np.where(rng.random(len(proposals)) < 0.1, np.nan, rng.random(len(proposals)).round(2))
    return World(frames, sites_table(sites, **groups),
                 pd.DataFrame(unresolved, columns=["frame", "row", "col"]), table_of(proposals, level))


def budget_value(c: Any, budget: float, name: str, m: np.ndarray | None = None) -> float:
    return float(c.at_budget(np.ones((1, len(c.frames))) if m is None else m[None], budget)[name][0])


# --------------------------------------------------------------------------------- two implementations, whole rankings


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("radius", [2.0, 1.0])
def test_production_and_reference_agree_for_family_draws(s: Settings, seed: int, radius: float) -> None:
    w = random_world(seed)
    t, ev = w.matched(s, radius)
    SC.check_events(t, ev)
    m = D.multiplicities(FAMILIES, 12, seed)
    for kind in set(w.frames["kind"]):
        c, r = SC.kind_curves(s, t, ev, SC.scopes(t)[kind], radius), w.replay(kind, radius)
        assert np.array_equal(c.frames, r.frames) and all(np.array_equal(c.totals[k], r.totals[k]) for k in ("all",
                                                                                                             "weak"))
        ranked = {b: c.at_budget(m, b) for b in (0.0, 1.0, 2.7, 5.0, 50.0)}
        matched = {q: c.at_recall(m, q) for q in (0.05, 0.3, 0.61, 0.99)}
        for d, row in enumerate(m):
            for b, got in ranked.items():
                want = R.values(r, row, NAMES, budget=b)
                np.testing.assert_allclose([got[SAME.get(k, k)][d] for k in NAMES], want, atol=1e-12)
            for q, got in matched.items():
                names = [k for k in NAMES if k != "all"]
                want = R.values(r, row, [*names, "fp"], target=q)
                np.testing.assert_allclose([got[SAME.get(k, k)][d] for k in (*names, "fp")], want, atol=1e-9)


@pytest.mark.parametrize("times", [(1, 1, 1, 1), (2, 0, 1, 1), (0, 3, 1, 0), (1, 1, 0, 2)])
def test_a_family_drawn_twice_counts_like_a_copy(s: Settings, times: tuple[int, ...]) -> None:
    """Draws resample whole families: a weight equals explicit copies that are matched and ranked again."""
    w = random_world(7)
    (t, ev), copied = w.matched(s), w.copied(times)
    t2, ev2 = copied.matched(s)
    m = np.asarray(times)
    for kind in ("Z", "F"):
        a, b = (SC.kind_curves(s, x, e, SC.scopes(x)[kind]) for x, e in ((t, ev), (t2, ev2)))
        r = copied.replay(kind)
        for budget in (1.0, 3.3, 6.0):
            for name in ("weak", "all", "bright_fp", "pair_primary"):
                value = budget_value(a, budget, name, m)
                np.testing.assert_allclose(value, budget_value(b, budget, name), atol=1e-12)
                other = R.values(r, np.ones(len(r.frames), int), [{"pair_primary": "pair"}.get(name, name)], budget)
                np.testing.assert_allclose(value, other[0], atol=1e-12)


def test_the_two_random_streams_and_summaries_agree() -> None:
    m = D.multiplicities(37, 2000, 0)
    assert np.array_equal(m, R.bootstrap_rows(37, 2000, 0)) and m.shape == (2038, 37)
    assert (m[1:2001].sum(axis=1) == 37).all() and (m[2001:].sum(axis=1) == 36).all()
    rng = np.random.default_rng(0)
    seeds = [rng.normal(0.02, 0.01, 2038) for _ in range(2)]
    seeds[0][5] = np.nan
    a, b = D.effect(seeds, m), R.summarize(seeds, 37)
    assert all(a[k] == pytest.approx(b[k], rel=1e-12) for k in ("delta", "low", "high", "seeds", "valid", "draws"))
    assert a["valid"] == 1999


def test_the_reference_loads_no_network_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAGG_SPOTIFLOW_RUNS", str(tmp_path))             # no child process sees the real runs
    code = ("import sys, bragg_spotiflow.round7.recount, bragg_spotiflow.round7.reference; "
            "assert not {'torch', 'spotiflow'} & set(sys.modules), 'torch'")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=100)
    source = Path(R.__file__).read_text()
    assert "bragg_spotiflow" not in "\n".join(x for x in source.splitlines() if x.startswith(("import", "from")))


# --------------------------------------------------------------------------------------------- matching, by hand


def outcome(s: Settings, sites: Sequence[Any], points: Sequence[Any], unresolved: Sequence[Any] = (),
            radius: float = 2.0) -> pd.DataFrame:
    """Matches of one frame from both implementations, which must agree."""
    clear = pd.DataFrame([(0, *p) for p in unresolved], columns=["frame", "row", "col"]) if unresolved else NOTHING
    w = World(frames_table(["Z"]), sites_table([(0, *p) for p in sites]), clear, table_of([(0, *p) for p in points]))
    ev = w.matched(s, radius)[1]
    order = np.argsort([-p[2] for p in points], kind="stable")
    status, site, distance = R.match(np.array([p[:2] for p in points], float)[order], np.array(sites, float),
                                     clear[["row", "col"]].to_numpy(float), radius, 2.0)
    assert ev["status"].tolist() == status.tolist() and ev["ref"].tolist() == site.tolist()
    np.testing.assert_allclose(ev["dist"].where(ev["status"] == 1), distance)
    return ev


def test_competing_sites_go_to_the_stronger_detection_first(s: Settings) -> None:
    sites = [(60.0, 59.0), (60.0, 60.5)]
    ev = outcome(s, sites, [(60.0, 61.0, 1.0), (60.0, 60.0, 3.0)])
    assert ev["ref"].tolist() == [1, 0] and ev["dist"].tolist() == [0.5, 2.0]       # 2.0 px still counts
    ev = outcome(s, sites, [(60.0, 61.01, 1.0), (60.0, 60.0, 3.0)])
    assert ev["status"].tolist() == [1, 0]                                          # its only free site is too far
    ev = outcome(s, [(60.0, 59.0), (60.0, 61.0)], [(60.0, 60.0, 1.0)])
    assert ev["ref"].tolist() == [0]                                                # equal distances: the earlier site


def test_duplicates_are_false_and_unresolved_sites_absorb_once(s: Settings) -> None:
    ev = outcome(s, [(60.0, 60.0)], [(60.0, 60.2, 3.0), (60.0, 60.6, 2.0)])
    assert ev["status"].tolist() == [1, 0] and ev["duplicate"].tolist() == [False, True]
    ev = outcome(s, [(60.0, 60.0)], [(60.0, 70.2, 3.0), (60.0, 69.5, 2.0), (60.0, 60.0, 1.0)], [(60.0, 70.0)])
    assert ev["status"].tolist() == [2, 0, 1] and ev["unresolved"].tolist() == [0, -1, -1]
    # An accepted site in reach goes before an unresolved one, even if that is closer.
    assert outcome(s, [(60.0, 61.5)], [(60.0, 60.0, 1.0)], [(60.0, 60.1)])["status"].tolist() == [1]


def test_one_and_two_pixels(s: Settings) -> None:
    sites, points = [(60.0, 60.0), (80.0, 80.0)], [(60.0, 61.5, 2.0), (80.0, 81.0, 1.0)]
    assert outcome(s, sites, points)["status"].tolist() == [1, 1]
    assert outcome(s, sites, points, radius=1.0)["status"].tolist() == [0, 1]
    # Unresolved sites absorb within 2 px in both cases.
    assert outcome(s, sites, points, [(60.0, 63.0)], radius=1.0)["status"].tolist() == [2, 1]


def test_a_pair_needs_both_centers_within_half_its_separation(s: Settings) -> None:
    """2.5 px apart: 1.25 px at each site; with 1 px matching the smaller radius decides."""
    def credit(first: float, second: float, radius: float = 2.0) -> float:
        w = World(frames_table(["Z"]), sites_table([(0, 60.0, 60.0), (0, 60.0, 62.5)]), NOTHING,
                  table_of([(0, 60.0, 60.0 - first, 3.0), (0, 60.0, 62.5 + second, 2.0), (0, 90.0, 90.0, 1.0)]))
        t, ev = w.matched(s, radius)
        value = budget_value(SC.kind_curves(s, t, ev, np.array([True]), radius), 1.0, "pair_primary")
        assert value == R.values(w.replay("Z", radius), np.ones(1, int), ["pair"], budget=1.0)[0]
        return value

    assert credit(1.25, 0.0) == 1 and credit(1.26, 0.0) == 0 and credit(1.0, 1.25) == 1 and credit(0.0, 1.9) == 0
    assert credit(1.0, 1.0, 1.0) == 1 and credit(1.1, 0.0, 1.0) == 0


# --------------------------------------------------------------------------------------- ranked points, by hand


def ranking(s: Settings, hits: Sequence[tuple[float, bool]], frames: int = 1, extra: int = 0) -> tuple[Any, R.Replay]:
    """One view with a detection per entry ``(score, true)`` in frame 0, and further empty frames and missed sites."""
    sites, points = [], []
    for k, (score, true) in enumerate(hits):
        at = (0, 40.0 + 5 * (k // 30), 40.0 + 5 * (k % 30))
        points.append((*at, score))
        sites += [at] if true else []
    sites += [(0, 200.0, 40.0 + 5 * k) for k in range(extra)]
    w = World(frames_table(["Z"] * frames, [0] * frames), sites_table(sites), NOTHING, table_of(points))
    t, ev = w.matched(s)
    return SC.kind_curves(s, t, ev, np.ones(frames, bool)), w.replay("Z")


def both(pair: tuple[Any, R.Replay], name: str, **at: float) -> float:
    c, r = pair
    one = np.ones((1, 1))
    got = (c.at_budget(one, at["budget"]) if "budget" in at else c.at_recall(one, at["target"]))[name][0]
    np.testing.assert_allclose(got, R.values(r, np.ones(1, int), [name], **at)[0], atol=1e-12)
    return float(got)


def test_equal_scores_are_taken_together(s: Settings) -> None:
    # Block 1: one true. Block 2: two true and two false with the same score. Block 3: one true, two false.
    c = ranking(s, [(5, True), (4, True), (4, False), (4, True), (4, False), (3, True), (3, False), (3, False)])
    assert both(c, "weak", budget=0.0) == 0.25                       # the longest list without a false positive
    assert both(c, "weak", budget=1.0) == 0.5                        # halfway along the block, not inside it
    assert both(c, "weak", budget=2.0) == 0.75 and both(c, "weak", budget=4.0) == 1.0
    assert both(c, "fp", target=0.75) == 2.0 and both(c, "fp", target=0.5) == 1.0


def test_the_flat_start_and_repeated_recalls(s: Settings) -> None:
    c = ranking(s, [(9, True), (8, True), (7, False), (6, False), (5, True)], extra=1)
    assert both(c, "weak", budget=0.0) == 0.5                        # two hits before the first error
    assert both(c, "fp", target=0.5) == 0.0                          # the shortest list with this recall
    assert both(c, "fp", target=0.75) == 2.0


def test_unattainable_points_are_undefined(s: Settings) -> None:
    c = ranking(s, [(2, True), (1, False)], extra=2)
    assert math.isnan(both(c, "weak", budget=1.5)) and math.isnan(both(c, "fp", target=0.5))
    rows = pd.DataFrame(SC.point_rows(c[0], [1.0, 50.0])).set_index(["fp_per_frame", "group"])
    assert rows.loc[(1.0, "weak"), "value"] == pytest.approx(1 / 3) and not rows.loc[(50.0, "weak"), "supported"]
    assert math.isnan(rows.loc[(50.0, "weak"), "value"]) and math.isnan(rows.loc[(50.0, "fp"), "value"])


def test_frames_without_sites_or_detections_count(s: Settings) -> None:
    hits = [(3, True), (2, False), (1, False), (0, False), (-1, True)]
    assert both(ranking(s, hits), "weak", budget=1.0) == 0.5
    assert both(ranking(s, hits, frames=3), "weak", budget=1.0) == 1.0          # three errors on three frames


def test_no_sites_of_a_kind_leave_the_recall_undefined(s: Settings) -> None:
    w = World(frames_table(["Z", "F"]), sites_table([(0, 60.0, 60.0)]), NOTHING,
              table_of([(0, 60.0, 60.0, 1.0), (1, 60.0, 60.0, 1.0)]))
    t, ev = w.matched(s)
    c = SC.kind_curves(s, t, ev, SC.scopes(t)["F"])
    assert math.isnan(budget_value(c, 1.0, "weak")) and budget_value(c, 1.0, "undefined_fp") == 0


# ------------------------------------------------------------------------------------------------------ frozen cutoffs


def test_a_frozen_cutoff_is_applied_unchanged_and_includes_equal_scores(s: Settings) -> None:
    cut = float(np.float32(0.3))
    points = [(0, 60.0, 60.0, 0.4), (0, 70.0, 70.0, cut), (1, 60.0, 60.0, cut), (1, 80.0, 80.0, 0.2)]
    w = World(frames_table(["Z", "F"]), sites_table([(0, 60.0, 60.0), (1, 60.0, 60.0), (1, 80.0, 80.0)]), NOTHING,
              table_of(points, [0.95, 0.95, 0.1, np.nan]))
    t, ev = w.matched(s)
    rows = pd.DataFrame(SC.cutoff_rows(t, ev, cut)).set_index("scope")
    assert rows.loc["pooled", ["detections", "tp", "fp", "fn", "sites"]].tolist() == [3, 2, 1, 1, 3]
    assert rows.loc["Z", ["fp_per_frame", "bright_fp", "weak_found", "weak_sites"]].tolist() == [1, 1, 1, 1]
    assert rows.loc["F", ["fp_per_frame", "recall", "weak_found"]].tolist() == [0, 0.5, 1]
    higher = pd.DataFrame(SC.cutoff_rows(t, ev, np.nextafter(cut, 1))).set_index("scope")
    assert higher.loc["pooled", "detections"] == 1


def test_the_cutoff_of_the_budget_reproduces_a_real_list(s: Settings) -> None:
    w = random_world(3)
    t, ev = w.matched(s)
    c = SC.kind_curves(s, t, ev, SC.scopes(t)["pooled"])
    cut = c.thresholds([3.0])["3"]
    row = pd.DataFrame(SC.cutoff_rows(t, ev, cut["threshold"])).set_index("scope").loc["pooled"]
    assert row["fp_per_frame"] <= 3.0
    scores = np.unique(ev.loc[ev["status"] != 2, "logit"])
    lower = scores[scores < cut["threshold"]].max()                          # the next longer list exceeds the budget
    assert pd.DataFrame(SC.cutoff_rows(t, ev, lower)).set_index("scope").loc["pooled", "fp_per_frame"] > 3.0


def test_the_additional_views_stay_closed_before_the_seal(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="not sealed"):
        SC.load_context(tiny_round7(tmp_path), "additional")


# ------------------------------------------------------------------------------------------------ effects, by hand


def draws(z: float, f: float, u: float = 0.5, n: int = 3, rows: int = 2, **more: float) -> dict[str, np.ndarray]:
    """Constant bootstrapped values of a fit in every scope."""
    level = {"Z": z, "F": f, "U": u}
    out = {}
    for scope in (*level, *(f"{k}_{a}" for k in level for a in (1, 2, 4))):
        for group in ("weak", "visible", "bright_ref", "bright_fp"):
            value = more.get(group, level[scope[0]])
            out[f"{group}@50|{scope}"] = np.full(1 + rows + n, value)
            out[f"families:{group}|{scope}"] = np.ones(n, bool)
    return out


def test_zone_and_free_views_count_equally_and_seeds_last() -> None:
    """Z +4 and F +2 points give 3, however many sites each has; with 1 point in the other seed the mean is 2."""
    m = np.ones((6, 3), int)
    new = [draws(0.44, 0.32), draws(0.41, 0.31)]
    old = [draws(0.40, 0.30), draws(0.40, 0.30)]
    e = V.paired_effects(new, old, m)["weak@50", "ZF", "difference"]
    assert e["seeds"] == pytest.approx([0.03, 0.01]) and e["delta"] == pytest.approx(0.02)
    assert V.paired_effects(new, old, m)["weak@50", "Z", "difference"]["seeds"] == pytest.approx([0.04, 0.01])


def write_draws(s: Settings, name: str, seed: int, values: Mapping[str, np.ndarray]) -> None:
    path = V.draws_path(s, name, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)


@pytest.mark.parametrize(("second", "visible", "u", "action"), [
    ((0.01, 0.01), 0.5, 0.5, "keep the reference"),            # the mean gain of 2 points is below 3
    ((0.05, 0.05), 0.5, 0.5, "adopt"), ((0.05, 0.05), 0.48, 0.5, "keep the reference"),
    ((0.05, 0.05), 0.5, 0.46, "hold for review")])
def test_the_declared_rule_on_saved_draws(tmp_path: Path, second: tuple[float, float], visible: float, u: float,
                                          action: str) -> None:
    s = tiny_round7(tmp_path)
    s.r5["evaluation"]["bootstrap"]["draws"] = 20
    for seed, (z, f) in enumerate(((0.04, 0.02), second)):
        write_draws(s, "Original", seed, draws(0.4, 0.3, rows=20, visible=0.5, bright_ref=0.5))
        write_draws(s, "Mixed", seed, draws(0.4 + z, 0.3 + f, rows=20, visible=visible, bright_ref=0.5) | {
            k: v - 0.5 + u for k, v in draws(0, 0, rows=20).items() if k.startswith("weak@50|U")})
    decision, table, omitted = V.compare(s, "Mixed", "Original", [0, 1])
    assert decision["effect"]["delta"] == pytest.approx((0.03 + sum(second) / 2) / 2)
    assert decision["recommendation"]["action"] == action
    row = table.set_index(["quantity", "scope", "measure"]).loc[("weak@50", "ZF", "difference")]
    assert row["effect_seed0"] == pytest.approx(0.03) and row["families"] == 3
    # All families are alike here, so leaving one out changes nothing.
    assert set(omitted["action"]) == {action} and not decision["support"]["fragile"]


def test_one_family_that_breaks_a_safeguard_makes_the_result_fragile(tmp_path: Path) -> None:
    """The gain is the same without any family, but one family alone carries the whole loss of visible sites."""
    s = tiny_round7(tmp_path)
    s.r5["evaluation"]["bootstrap"]["draws"] = 400
    n = 6
    m = D.multiplicities(n, 400, 0)
    share = m @ np.array([0.0, 0.0, 0.0, 0.0, 0.0, -0.12]) / m.sum(axis=1)
    for seed in (0, 1):
        old = draws(0.4, 0.4, n=n, rows=400, visible=0.5)
        write_draws(s, "Original", seed, old)
        write_draws(s, "Mixed", seed, {k: v + 0.05 if k.startswith("weak@") else v + share if k.startswith("visible@")
                                       else v for k, v in old.items()})
    decision, _, omitted = V.compare(s, "Mixed", "Original", [0, 1])
    support = decision["support"]
    assert decision["recommendation"]["action"] == "unresolved" and decision["safeguards"]["status"] == "unresolved"
    assert support["state_changes_without"] == [] and support["direction_changes_without"] == []
    assert support["action_changes_without"] == [5] and support["fragile"]
    row = omitted.set_index(["quantity", "scope", "family"]).loc[("visible@50", "ZF", 5)]
    assert row["action"] == "adopt" and row["delta"] == row["low"] == row["high"] == 0
    assert row["draws"] == (m[1:401, 5] == 0).sum() and row["families"] == 5
    named = V.with_family_names(decision, [f"fam-{i}" for i in range(n)])
    assert named["support"]["action_changes_without"] == ["fam-5"]


def test_relative_reductions_need_errors_in_the_reference() -> None:
    assert D.reduction(np.array([8.5, 1.0, 0.0]), np.array([10.0, 0.0, 4.0])).tolist() == pytest.approx(
        [0.15, math.nan, 1.0], nan_ok=True)
    m = np.ones((6, 3), int)
    new, old = [draws(0.4, 0.4, bright_fp=8.5)], [draws(0.4, 0.4, bright_fp=10.0)]
    assert V.paired_effects(new, old, m)["bright_fp@50", "ZF", "reduction"]["delta"] == pytest.approx(0.15)
    zero = V.paired_effects(new, [draws(0.4, 0.4, bright_fp=0.0)], m)["bright_fp@50", "ZF", "reduction"]
    assert math.isnan(zero["delta"]) and zero["valid"] == 0 and not D.usable(zero)


def test_draws_without_support_block_a_conclusion() -> None:
    """Only one of three families has weak free-view sites: many draws miss it, and nothing is concluded."""
    m = D.multiplicities(3, 200, 0)
    gain = np.where(m[:, 0] > 0, 0.05, np.nan)
    e = D.effect([gain, gain], m, np.array([True, False, False]))
    assert e["valid"] == (m[1:201, 0] > 0).sum() < 0.99 * 200 and e["families"] == 1
    rules = {"weak_gain": 0.03, "min_families": 2}
    assert D.decide("weak", e, {}, [], rules)["recommendation"]["action"] == "unresolved"
    assert D.guard(e, -0.01)["status"] == "unresolved"


def test_both_versions_of_the_rule_give_the_same_action() -> None:
    rng, rules = np.random.default_rng(1), {"weak_gain": 0.03, "safeguard": 0.01, "u_drop": 0.03, "min_families": 2}
    m, seen = D.multiplicities(6, 60, 0), set()
    for _ in range(400):
        def change(center: float, spread: float) -> list[np.ndarray]:
            family = rng.normal(center, spread, 6)
            return [(m @ family) / np.maximum(m.sum(axis=1), 1) + rng.normal(0, 0.005) for _ in range(2)]

        gain, *others = (change(c, w) for c, w in ((rng.choice([0.0, 0.03, 0.06]), 0.02), (rng.choice([-0.03, 0.01]),
                                                                                           0.008), (0.01, 0.008)))
        if rng.random() < 0.05:
            gain[0][1:30] = np.nan
        loss = rng.choice([-0.05, 0.0], p=[0.2, 0.8])
        guards = {k: D.guard(D.effect(x, m), -0.01) for k, x in zip("ab", others, strict=True)}
        drop = D.effect([np.full(len(m), loss)] * 2, m)
        flags = D.trade_offs({"weak sites": {"U": drop}}, rules["u_drop"])
        first = D.decide("weak", D.effect(gain, m), guards, flags, rules)["recommendation"]["action"]
        second = R.verdict(R.summarize(gain, 6), [R.summarize(x, 6) for x in others], [loss], rules, 6)
        assert first == second
        seen.add(first)
        f = int(rng.integers(6))                               # the same without one family
        guards = {k: D.guard(D.without(D.effect(x, m), f), -0.01) for k, x in zip("ab", others, strict=True)}
        first = D.decide("weak", D.without(D.effect(gain, m), f), guards, flags, rules)["recommendation"]["action"]
        assert first == R.verdict(R.summarize(gain, 6, (f, m)), [R.summarize(x, 6, (f, m)) for x in others], [loss],
                                  rules, 5)
    assert seen == {"adopt", "hold for review", "keep the reference", "unresolved"}


def test_the_reason_names_only_the_safeguard_that_decides() -> None:
    rules, m = {"weak_gain": 0.03, "min_families": 2}, D.multiplicities(3, 40, 0)
    gain = D.effect([np.full(len(m), 0.05)] * 2, m)
    kept, failed, unclear = ({"status": x} for x in ("kept", "failed", "unresolved"))
    for guards, action, named in (((failed, unclear), "keep the reference", "fails for a"),
                                  ((failed, failed), "keep the reference", "fails for a and b"),
                                  ((kept, unclear), "unresolved", "not shown to hold for b")):
        out = D.decide("weak", gain, dict(zip("ab", guards, strict=True)), [], rules)["recommendation"]
        assert out["action"] == action and out["reason"].endswith(named)


def test_balanced_recall_counts_every_family_once() -> None:
    rows = [("Original", 1, 10), ("Original", 90, 100), ("Mixed", 3, 10), ("Mixed", 90, 100)]
    t = pd.DataFrame([{"arm": a, "seed": 0, "kind": k, "family": i % 2, "group": "weak", "found": x, "total": n,
                       "recall": x / n} for k in "ZF" for i, (a, x, n) in enumerate(rows)])
    out = V.balanced_table(t).set_index("kind")
    assert out.loc["ZF", "difference"] == pytest.approx(0.1) and out.loc["Z", "Mixed"] == pytest.approx(0.6)
    # Shares of 10 and 100 sites: 1 / sum of squared shares.
    assert V.family_weights(t, ["a", "b"])["Z"]["effective_families"] == pytest.approx(110**2 / (10**2 + 100**2))


def test_family_changes_keep_undefined_recalls_undefined() -> None:
    recall = {("Original", "Z"): 0.1, ("Mixed", "Z"): 0.3, ("Original", "F"): 0.2, ("Mixed", "F"): 0.2}
    t = pd.DataFrame([{"arm": a, "seed": seed, "kind": kind, "family": family, "group": "weak", "total": 10,
                       "recall": math.nan if family == 1 and kind == "F" and a == "Mixed" else v}
                      for (a, kind), v in recall.items() for seed in (0, 1) for family in (0, 1)])
    out = T.family_changes(t, ["a", "b"], ["Original", "Mixed"], [0, 1]).set_index(["scope", "family_id"])
    assert out.loc[("Z", "a"), "delta"] == pytest.approx(0.2) and out.loc[("ZF", "a"), "delta"] == pytest.approx(0.1)
    assert out.loc[("ZF", "a"), "weak_sites"] == 20
    assert math.isnan(out.loc[("F", "b"), "delta"]) and ("ZF", "b") not in out.index
    # A method without any defined recall, as for a list that ends before the budget.
    none = T.family_changes(t.assign(recall=t["recall"].where(t["arm"] == "Original")), ["a", "b"],
                            ["Original", "Mixed"], [0, 1])
    assert len(none) == 4 and none["delta"].isna().all()


def test_an_effect_that_does_not_exist_is_undefined() -> None:
    row = {"quantity": "weak@50", "scope": "ZF", "measure": "difference", "new": "Mixed", "new_seed0": 0.3,
           "new_seed1": 0.5, "reference_seed0": 0.2, "reference_seed1": 0.2, "delta": 0.2, "valid": 40, "draws": 40}
    r = Results({"effects": pd.DataFrame([row])}, {"primary": {}}, {},
                {"training": {"arms": ["Original", "Mixed"], "seeds": [0, 1]}, "rules": {}})
    assert r.effect("weak@50")["new_mean"] == pytest.approx(0.4)
    none = r.effect("bright_fp@recall", measure="reduction")                 # no list reaches the common recall
    assert math.isnan(none["delta"]) and math.isnan(none["new_mean"]) and none["valid"] == 0


def test_the_recount_misses_only_effects_that_have_a_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = tiny_round7(tmp_path)
    s.layout.scores.mkdir(parents=True)
    write_json(s.layout.scores / "seal.json", {"recall_targets": {}, "cutoffs": {}})
    write_json(s.layout.root / "decisions.json", {"primary": {"support": {"families": 2},
                                                              "recommendation": {"action": "unresolved"}}})
    pd.DataFrame([{"quantity": f"{g}@50", "scope": x, "measure": "difference", "delta": 0.0}
                  for g in ("weak", "visible", "bright_ref") for x in ("U", "Z", "F", "U_4", "ZF_4")]).to_parquet(
        s.layout.scores / "effects.parquet")
    pd.DataFrame({"a": [1]}).to_parquet(s.layout.scores / "multiplicities.parquet")
    monkeypatch.setattr(RC, "action_of", lambda *a: "unresolved")
    monkeypatch.setattr(RC, "omitted_problems", lambda *a: [])
    run = {"different": 0, "targets": {}, "cutoffs": {}, "reach": {}, "multiplicities": np.array([[1]])}
    for value, problems in ((math.nan, []), (0.1, ["bright_fp@recall ZF reduction is missing: 0.1"])):
        found = pd.DataFrame([{"quantity": "bright_fp", "scope": "ZF", "measure": "reduction", "delta": value}])
        assert RC.compare_published(s, run, found) == problems


def test_a_fixed_number_of_slots_bounds_the_recall() -> None:
    """Free slots of a frame with one site cannot serve the frame with nine."""
    out = Q.ceiling(np.array([1, 9]), 5)
    assert out["ceiling"] == pytest.approx(0.6) and out["overflow"] == 0.5
    assert Q.ceiling(np.array([1, 9]), 5, top=3)["ceiling"] == pytest.approx(0.4)
    assert math.isnan(Q.ceiling(np.array([0, 0]), 5)["ceiling"])
