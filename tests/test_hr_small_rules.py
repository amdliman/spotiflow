"""Known answers for the metrics, the added tables and every branch of the decision between the three backbones."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hr_small_helpers import tiny_study
from round7_helpers import NOTHING, World, frames_table, sites_table, table_of

from bragg_spotiflow.hr_small import evaluate as E
from bragg_spotiflow.hr_small import misses as X
from bragg_spotiflow.hr_small import recount as RC
from bragg_spotiflow.hr_small.settings import BASE, CHALLENGERS, CONTRASTS, RAW, SYSTEMS, HRStudy
from bragg_spotiflow.rotated import decide as D
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.positions import view

ONE = np.ones((1, 1))
SITES = [(0, 50.0, 50.0), (0, 100.0, 100.0)]
FOUND = [(0, 50, 50, 0.9), (0, 200, 200, 0.8), (0, 100, 100, 0.7)]           # strength 9, false, strength 1
UNRESOLVED = pd.DataFrame({"frame": [0], "row": [150.0], "col": [150.0]})


@pytest.fixture(scope="module")
def s(tmp_path_factory: pytest.TempPathFactory) -> HRStudy:
    return tiny_study(tmp_path_factory.mktemp("study"))


def world(sites: Sequence[tuple[int, float, float]], strength: Sequence[float], found: Sequence[tuple],
          families: Sequence[int] = (0,), unresolved: pd.DataFrame = NOTHING, level: Sequence[float] | None = None
          ) -> World:
    refs = sites_table(sites, quarter_2=False, quarter_3=False, I_G=np.asarray(strength, float), percentile=0.1)
    return World(frames_table(["Z"] * len(families), families), refs, unresolved, table_of(found, level))


def ranked(s: HRStudy, w: World, radius: float = 2.0) -> TB.Ranked:
    t = w.context()
    return TB.Ranked.build(s, t, TB.match_list(s, t, w.proposals, radius), np.ones(len(w.frames), bool), radius)


# ------------------------------------------------------------------------------------------- the example of the brief


@pytest.mark.parametrize("extra", [[], [(0, 150, 151, 0.95)], [(0, 150, 150, 0.75)]])
def test_the_worked_example_with_and_without_an_ignored_detection(s: HRStudy, extra: list[tuple]) -> None:
    r = ranked(s, world(SITES, [9, 1], [*FOUND, *extra], unresolved=UNRESOLVED))
    ap, irap = r.areas(ONE)
    assert ap[0] == pytest.approx(5 / 6) and irap[0] == pytest.approx(29 / 30)
    two = r.at_cutoff(ONE, 0.8 - 1e-6)
    assert (two["precision"][0], two["all"][0], two["strength"][0]) == pytest.approx((0.5, 0.5, 0.9))
    assert two["f1"][0] == pytest.approx(0.5) and two["fp"][0] == 1


def test_brightness_alone_changes_no_area_and_no_order(s: HRStudy) -> None:
    a, b = (ranked(s, world(SITES, [9, 1], FOUND, level=level)) for level in ([0, 0, 0], [0.2, 7.0, np.nan]))
    assert np.array_equal(a.areas(ONE), b.areas(ONE)) and np.array_equal(a.c.scores, b.c.scores)
    x, y = (r.at_cutoff(ONE, 0.0) for r in (a, b))
    assert (x["bright_fp"][0], y["bright_fp"][0]) == (0, 1) and x["fp"][0] == y["fp"][0]


def test_families_of_unequal_size_are_resampled_whole(s: HRStudy) -> None:
    # Family 0 has two frames with one site each, family 1 has one; only the site of family 1 is found.
    w = world([(0, 50, 50), (1, 50, 50), (2, 50, 50)], [1, 1, 1], [(2, 50, 50, 0.9)], families=(0, 0, 1))
    r = ranked(s, w)
    rows = np.array([[1, 1], [2, 0], [0, 2]])
    out = r.at_cutoff(rows, 0.0)
    assert out["all"] == pytest.approx([1 / 3, 0, 1]) and out["strength"] == pytest.approx([0.5, 0, 1])


def test_an_unreached_rate_has_no_value_and_a_real_cutoff_is_no_interpolation(s: HRStudy) -> None:
    # Two false detections share a score: a list with exactly one false detection does not exist.
    found = [(0, 50, 50, 0.9), (0, 200, 200, 0.8), (0, 200, 100, 0.8), (0, 100, 100, 0.8)]
    r = ranked(s, world(SITES, [1, 1], found))
    assert r.at_budget(ONE, 1.0)["all"][0] == pytest.approx(0.75)                  # half way along the block
    assert r.real_cutoff(1.0)["recall"] == 0.5 and r.real_cutoff(1.0)["fp_per_frame"] == 0
    assert math.isnan(r.at_budget(ONE, 2.5)["all"][0])


# ---------------------------------------------------------------------------------------------------- reasons of misses


def candidates(rows: Sequence[tuple]) -> pd.DataFrame:
    """Candidates ``(raw row, raw col, refined row, refined col, score, suppressor)`` of frame 0."""
    t = table_of([(0, *r[2:5]) for r in rows])
    return t.assign(raw_row=[float(r[0]) for r in rows], raw_col=[float(r[1]) for r in rows],
                    suppressor_2=[r[5] for r in rows])


def lists(s: HRStudy, t: Any, table: pd.DataFrame, radius: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    return tuple(TB.match_list(s, t, view(table, k), radius) for k in ("raw", "refined"))


def test_every_reason_of_a_miss_by_hand(s: HRStudy) -> None:
    sites = [(0, 40.0, 40.0),                          # no maximum in reach
             (0, 60.0, 60.0),                          # its only maximum was suppressed
             (0, 80.0, 80.0),                          # its candidate lies below the cutoff
             (0, 100.0, 100.0), (0, 100.0, 102.0),     # one candidate for two sites: the second one loses it
             (0, 130.0, 130.0)]                        # reached only after the flow
    table = candidates([(60, 60, 60, 60, 0.95, 5), (80, 80, 80, 80, 0.1, -1), (100, 100.5, 100, 100.5, 0.9, -1),
                        (130, 133, 130, 131, 0.8, -1), (200, 200, 200, 200, 0.7, -1)])
    w = World(frames_table(["Z"]), sites_table(sites, I_G=1.0, percentile=0.1, quarter_2=False, quarter_3=False),
              NOTHING, table)
    t, cut = w.context(), {"Z": 0.5, "F": 0.5}
    raw, refined = lists(s, t, table, 2.0)
    row = X.missed_rows(t, table, raw, refined, cut, 2.0, system="spotiflow", seed=0)[0]
    assert {k: row[k] for k in X.REASONS} == {"no_maximum": 2, "all_suppressed": 1, "below_cutoff": 1, "competition": 1}
    assert (row["sites"], row["tp_raw"], row["missed"], row["gained"], row["lost"], row["tp_refined"]) == (
        6, 1, 5, 1, 0, 2)
    counts = pd.DataFrame([x for name, ev in (("spotiflow", refined), (RAW["spotiflow"], raw))
                           for x in X.radius_rows(t, ev, cut, 2.0, system=name, seed=0)])
    z = counts[(counts["system"] == "spotiflow") & (counts["scope"] == "Z")].iloc[0]
    assert (z["detections"], z["tp"], z["fp"], z["fn"], z["ignored"]) == (3, 2, 1, 4, 0)
    assert z["precision"] == pytest.approx(2 / 3) and z["f1"] == pytest.approx(4 / 9)
    assert counts.loc[counts["scope"] == "F", ["precision", "recall", "f1"]].isna().all(axis=None)

    # The three tables describe the same lists; any wrong cell is a contradiction.
    flow = pd.DataFrame(TB.flow_rows(t, raw, refined, cut, 2.0, (2.5, 4.0), system="spotiflow", seed=0))
    missed = pd.DataFrame(X.missed_rows(t, table, raw, refined, cut, 2.0, system="spotiflow", seed=0))
    assert X.reconcile(counts, missed, flow, RAW) == []
    for frame, column in ((flow, "gained"), (flow, "found_raw"), (missed, "missed"), (missed, "tp_raw")):
        wrong = frame.assign(**{column: frame[column] + 1})
        args = (wrong, flow) if frame is missed else (missed, wrong)
        assert X.reconcile(counts, *args, RAW)


def test_duplicates_are_false_positives_in_reach_of_a_site(s: HRStudy) -> None:
    found = [(0, 50, 50, 0.9), (0, 50, 51.5, 0.8), (0, 150, 150, 0.7), (0, 150, 151, 0.6), (0, 200, 200, 0.5)]
    w = world(SITES[:1], [1], found, unresolved=UNRESOLVED)
    t = w.context()
    row = X.radius_rows(t, TB.match_list(s, t, w.proposals, 2.0), {"Z": 0.0, "F": 0.0}, 2.0)[0]
    assert (row["tp"], row["fp"], row["ignored"], row["duplicates"], row["fn"]) == (1, 3, 1, 2, 0)
    assert row["duplicates_per_frame"] == 2 and row["precision"] == 0.25


def test_position_errors_are_paired_over_identical_matches(s: HRStudy) -> None:
    sites = [(0, 50.0, 50.0), (0, 80.0, 80.0), (0, 80.0, 82.0), (0, 110.0, 110.0)]
    # Improves by 0.75 px; changes its site, so it is no pair; is lost.
    table = candidates([(50, 51, 50, 50.25, 0.9, -1), (80, 80.5, 80, 81.75, 0.8, -1), (110, 111, 110, 113, 0.7, -1)])
    t = World(frames_table(["Z"]), sites_table(sites, I_G=1.0, percentile=0.1), NOTHING, table).context()
    row = X.paired_rows(t, *lists(s, t, table, 2.0), {"Z": 0.0, "F": 0.0}, 2.0, system="spotiflow", seed=0)[0]
    assert row["matches"] == 1
    assert [row[f"{a}_{b}_px"] for a in ("raw", "refined") for b in ("mean", "rmse", "median", "p90")] == [
        1.0] * 4 + [0.25] * 4


@pytest.mark.parametrize("column", ["logit", "anchor_row", "I", "refinement"])
def test_the_raw_and_the_refined_list_may_differ_in_positions_only(s: HRStudy, column: str) -> None:
    table = candidates([(50, 51, 50, 50.25, 0.9, -1), (200, 200, 200, 200, 0.8, -1)])
    t = World(frames_table(["Z"]), sites_table(SITES, I_G=1.0, percentile=0.1), NOTHING, table).context()
    raw, refined = lists(s, t, table, 2.0)
    X.check_identity(raw, refined)
    with pytest.raises(RuntimeError, match=column):
        X.check_identity(raw, refined.assign(**{column: refined[column] + 1}))
    with pytest.raises(RuntimeError, match="length"):
        X.check_identity(raw, refined.iloc[1:])


# ---------------------------------------------------------------------------------------------------------- decision


KEYS = ("all@50", "visible@50", "bright_ref@50", "bright_fp@50", "weak@50", "strength@50", "irap", "bright_fp@recall")


def draws_of(**shift: float) -> dict[str, dict[str, np.ndarray]]:
    """Resamples of all systems; ``hrformer_s=0.03`` lifts its recalls by three points and lowers its bright FP."""
    noise = {k: np.random.default_rng(i).normal(0, 0.05, 400) for i, k in enumerate(KEYS)}
    out = {}
    for i, system in enumerate(SYSTEMS):
        own = np.random.default_rng(100 + i).normal(0, 0.002, 400)
        up = shift.get(system, 0.0)
        # The common noise of the families cancels in every paired difference.
        out[system] = {f"{k}|ZF": np.r_[0.4, 0.4 + noise[k] + own] + (-up if "bright_fp" in k else up) for k in KEYS}
    return out


def test_the_three_contrasts_are_locked_and_paired(s: HRStudy) -> None:
    assert CONTRASTS == (("hrformer_s", BASE), ("hrvmamba_s", BASE), ("hrvmamba_s", "hrformer_s"))
    v = E.judge(s, draws_of(hrformer_s=0.03, hrvmamba_s=-0.03))
    assert list(v) == ["hrformer_s - spotiflow", "hrvmamba_s - spotiflow", "hrvmamba_s - hrformer_s"]
    assert [e["verdict"] for e in v.values()] == ["useful gain", "worse", "worse"]
    first = v["hrformer_s - spotiflow"]["primary"]
    assert first["delta"] == pytest.approx(0.03) and first["high"] - first["low"] < 0.02          # not 0.2 as unpaired
    assert v["hrvmamba_s - hrformer_s"]["primary"]["delta"] == pytest.approx(-0.06)


def test_both_views_count_equally_and_a_missing_view_gives_no_mean(s: HRStudy) -> None:
    a = {"all@50|ZF": np.array([0.5, 0.5]), "all@50|Z": np.array([0.7, 0.7]), "all@50|F": np.array([0.3, 0.3])}
    d = {"hrformer_s": a, BASE: {k: v * np.nan if k != "all@50|Z" else v for k, v in a.items()}}
    assert np.isnan(E.difference(d, "hrformer_s", BASE, "all@50")).all()
    v = E.judge(s, {k: {q: x if k == BASE else x * np.nan for q, x in v.items()} for k, v in draws_of().items()})
    assert {e["verdict"] for e in v.values()} == {"unresolved"}


def test_losses_beside_a_gain_are_flagged(s: HRStudy) -> None:
    d = draws_of(hrformer_s=0.03)
    d["hrformer_s"]["weak@50|ZF"] = d[BASE]["weak@50|ZF"] - 0.02
    d["hrformer_s"]["bright_fp@recall|ZF"] = d[BASE]["bright_fp@recall|ZF"] + 1.0
    v = E.judge(s, d)["hrformer_s - spotiflow"]
    assert v["verdict"] == "useful gain"
    assert sorted(v["worsened"]) == ["bright FP per frame at equal recall", "weak-site recall"]
    assert v["beside"]["weak-site recall"]["interval_excludes_zero"]


def test_a_direction_must_survive_the_joint_intervals(s: HRStudy) -> None:
    rng = np.random.default_rng(0)
    # A lower pointwise bound just above zero: the wider joint interval contains zero.
    d = {k: {"all@50|ZF": np.r_[m, rng.normal(m, 0.01, 2000)]} for k, m in zip(SYSTEMS, (0.0, 0.03, 0.10), strict=True)}
    out = E.joint(s, d)
    one = out["hrformer_s - spotiflow"]
    assert one["pointwise_excludes_zero"] and not one["joint_excludes_zero"] and not one["direction_holds"]
    assert out["hrvmamba_s - spotiflow"]["direction_holds"]
    assert all(e["low"] <= e["pointwise_low"] and e["high"] >= e["pointwise_high"] for e in out.values())


def one_verdict(word: str) -> dict[str, Any]:
    """Numbers that the rule reads as ``word``, with their guards."""
    numbers = {"useful gain": (0.03, 0.01, 0.05), "worse": (-0.03, -0.05, -0.01), "uncertain": (0.01, -0.01, 0.03),
               "smaller gain": (0.015, 0.005, 0.03), "useful gain excluded": (0.0, -0.01, 0.015),
               "unresolved": (math.nan, math.nan, math.nan), "trade-off": (0.03, 0.01, 0.05),
               "small loss": (-0.015, -0.03, -0.005)}
    delta, low, high = numbers[word]
    base = {"valid": 400, "draws": 400}
    loss = -0.02 if word == "trade-off" else 0.0
    guards = {"visible": base | {"delta": loss, "low": loss, "high": loss},
              "bright_ref": base | {"delta": 0.0, "low": 0.0, "high": 0.0},
              "bright_fp": base | {"delta": 0.0, "low": 0.0, "high": 0.0}}
    return D.verdict(base | {"delta": delta, "low": low, "high": high}, guards, {
        "gain": 0.02, "guard": 0.01, "bright_fp": 0.0}, 0.99)


WORDS = ("useful gain", "worse", "uncertain", "smaller gain", "trade-off", "unresolved", "small loss")


@pytest.mark.parametrize(("against_unet", "direct", "viable", "deploy"), [
    (("uncertain", "worse"), "useful gain", [BASE], BASE),                    # nothing passes: the U-Net stays
    (("smaller gain", "trade-off"), "useful gain", [BASE], BASE),
    (("unresolved", "unresolved"), "unresolved", [BASE], BASE),
    (("useful gain", "uncertain"), "worse", ["hrformer_s"], "hrformer_s"),
    (("uncertain", "useful gain"), "uncertain", ["hrvmamba_s"], "hrvmamba_s"),
    (("trade-off", "useful gain"), "worse", ["hrvmamba_s"], "hrvmamba_s"),    # only one passes: no direct contest
    (("useful gain", "useful gain"), "useful gain", ["hrvmamba_s"], "hrvmamba_s"),
    (("useful gain", "useful gain"), "worse", ["hrformer_s"], "hrformer_s"),  # a useful gain the other way round
    (("useful gain", "useful gain"), "small loss", list(CHALLENGERS), "hrformer_s"),
    (("useful gain", "useful gain"), "uncertain", list(CHALLENGERS), "hrformer_s"),
    (("useful gain", "useful gain"), "unresolved", list(CHALLENGERS), "hrformer_s")])
def test_every_branch_of_the_recommendation(s: HRStudy, against_unet: tuple[str, str], direct: str, viable: list[str],
                                            deploy: str) -> None:
    v = dict(zip([f"{a} - {b}" for a, b in CONTRASTS], map(one_verdict, (*against_unet, direct)), strict=True))
    scores = {BASE: 0.40, "hrformer_s": 0.41, "hrvmamba_s": 0.45}
    out = E.select(s, v, scores, {BASE: 5.0, "hrformer_s": 60.0, "hrvmamba_s": 70.0})
    assert (out["viable"], out["deployment"]) == (viable, deploy)
    assert out["recommendation"] == (viable[0] if len(viable) == 1 else None)
    assert out["replace_unet"] == (viable != [BASE]) and out["numerical_leader"] == "hrvmamba_s"


def test_a_tie_in_time_names_no_deployment_and_a_missing_time_neither(s: HRStudy) -> None:
    v = {f"{a} - {b}": one_verdict("uncertain" if (a, b) == CONTRASTS[2] else "useful gain") for a, b in CONTRASTS}
    for times in ({k: 60.0 for k in CHALLENGERS}, {"hrformer_s": 60.0}, {}):
        out = E.select(s, v, {}, times)
        assert out["deployment"] is None and out["viable"] == list(CHALLENGERS) and out["numerical_leader"] is None
    assert E.select(s, v, {}, {"hrformer_s": 60.0, "hrvmamba_s": 50.0})["deployment"] == "hrvmamba_s"


def test_the_recount_recommends_the_same_in_all_cases(s: HRStudy) -> None:
    times: Mapping[str, float]
    for words in itertools.product(WORDS, repeat=3):
        v = dict(zip([f"{a} - {b}" for a, b in CONTRASTS], map(one_verdict, words), strict=True))
        for times in ({"hrformer_s": 60.0, "hrvmamba_s": 50.0}, {k: 1.0 for k in CHALLENGERS}, {}):
            out = E.select(s, v, {}, times)
            again = RC.recommend({k: e["verdict"] for k, e in v.items()}, out["direct"]["backward"], times)
            assert again == (out["viable"], out["deployment"]), words


# --------------------------------------------------------------------------------------------------------------- flow


def test_the_gain_of_the_flow_is_compared_in_the_same_resamples() -> None:
    keys = [f"all@{p}{end}|ZF" for p in ("cutoff", "50") for end in E.ENDS]
    noise = np.random.default_rng(0).normal(0, 0.05, 300)
    d = {x: {k: np.r_[0.4, 0.4 + noise] for k in keys} for x in (*SYSTEMS, *RAW.values())}
    d["hrformer_s"]["all@cutoff_1px|ZF"] = d["hrformer_s"]["all@cutoff_1px|ZF"] + 0.05
    t = E.flow_gains(d).set_index(["new", "reference", "point", "radius_px"])
    assert len(t) == 18
    one = t.loc[("hrformer_s", BASE, "cutoff", 1.0)]
    assert one[["gain_new", "gain_reference", "delta", "low", "high"]].tolist() == pytest.approx([0.05, 0, 0.05, 0.05,
                                                                                                0.05])
    assert t.loc[("hrvmamba_s", "hrformer_s", "cutoff", 1.0), "delta"] == pytest.approx(-0.05)
    assert t.loc[("hrformer_s", BASE, "50", 1.0), "delta"] == 0


def test_the_scorecard_leaves_an_unsupported_mean_empty(s: HRStudy) -> None:
    d = {k: {"all@50|ZF": np.array([0.4, 0.4]), "ap|ZF": np.array([np.nan, 0.1])} for k in SYSTEMS}
    latency = pd.DataFrame([{"system": k, "batch": b, "network_median_ms": 1.0, "network_p90_ms": 2.0,
                             "with_decoding_median_ms": 3.0 * b, "with_decoding_p90_ms": 4.0}
                            for k in SYSTEMS for b in (1, 8)])
    t = E.scorecard(s, d, latency).set_index("system")
    assert t["recall"].tolist() == [0.4] * 3 and t["count_ap"].isna().all() and t["weak_recall"].isna().all()
    assert t.loc[BASE, "with_decoding_median_ms_batch8"] == 24.0
