"""The independent recount of the detailed tables: known answers, agreement with the scoring on random lists, and one
deliberate error at a time in everything that was saved. A correct file hash would accept each of these errors."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rotated_helpers import tiny_study
from round7_helpers import BRIGHT, NOTHING, World, frames_table, sites_table, table_of

from bragg_spotiflow.config import write_json
from bragg_spotiflow.rotated import recount_tables as RT
from bragg_spotiflow.rotated import scorecard as SC
from bragg_spotiflow.rotated import tables as TB
from bragg_spotiflow.rotated.positions import view
from bragg_spotiflow.rotated.recount import brightness_problems
from bragg_spotiflow.rotated.settings import RAW, Study
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7 import reference as R

FAINT = 0.5                                                             # contrast limit, see `with_kernels`
RADII = {"": 2.0, "_1px": 1.0, "_0.5px": 0.5}
EDGES, CLOSE, BAND = (0.0, 1.0, 2.0, 2.5, 4.0, 5.0), (2.5, 4.0), (45, 55)     # of configs/rotated.yaml


def groups_of(sites: pd.DataFrame) -> pd.DataFrame:
    """The groups of the reference table as the preparation defines them, by one loop over the frames."""
    out = sites.copy()
    for _, one in sites.groupby("frame"):
        order = one.sort_values(["I_G", "ordinal"], ascending=[False, True]).index
        out.loc[order, "percentile"] = (np.arange(len(one)) + 0.5) / len(one)
    p, c = out["percentile"], out["measured_C"]
    out = out.assign(weak=p > 0.75, strong_quarter=p <= 0.25, strong_decile=p <= 0.1, quarter_2=(p > 0.25) & (p <= 0.5),
                     quarter_3=(p > 0.5) & (p <= 0.75), valid_C=c.notna(), visible=c > FAINT,
                     bright_ref=out["measured_I"] >= BRIGHT)
    return out.assign(visible_weak=out["visible"] & out["weak"], undefined_weak=out["weak"] & c.isna(),
                      below_cutoff_weak=out["weak"] & c.notna() & ~out["visible"])


def references(points: Sequence[tuple[int, float, float]], rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Accepted sites with strength, intensity and contrast; without ``rng`` all of them are strong and visible."""
    t = sites_table(sorted(points))
    n = len(t)
    draw = (lambda: np.ones(n)) if rng is None else (lambda: rng.uniform(0, 1, n))
    level, contrast = draw(), draw()
    if rng is not None:
        level[rng.random(n) < 0.1] = contrast[rng.random(n) < 0.2] = math.nan
    return groups_of(t.assign(ordinal=t.groupby("frame").cumcount(), I_G=draw().round(1), measured_I=level,
                              measured_C=contrast, percentile=0.0))


def pair_of_lists(rows: Sequence[tuple], level: Sequence[float]) -> pd.DataFrame:
    """Candidates ``(frame, row, col, score, raw row, raw col, flow status)`` in the form of a proposal table."""
    t = table_of([r[:4] for r in rows], level)
    order = np.argsort([r[0] for r in rows], kind="stable")
    raw = np.array([r[4:7] for r in rows], np.float64)[order]
    return t.assign(raw_row=raw[:, 0], raw_col=raw[:, 1], status=raw[:, 2].astype(np.int8))


class Export:
    """What the scoring wrote for two learned systems, and the same tables recounted."""

    def __init__(self, s: Study, frames: pd.DataFrame, sites: pd.DataFrame, unresolved: pd.DataFrame,
                 lists: dict[str, pd.DataFrame], cutoffs: dict[str, dict[str, float]]) -> None:
        self.s, self.root, self.cutoffs = s, s.layout.root, {f"{k}-s0": v for k, v in cutoffs.items()}
        self.cutoffs |= {f"{RAW[k]}-s0": v for k, v in cutoffs.items()}
        t = World(frames, sites, unresolved, next(iter(lists.values()))).context()
        kernels = Kernels.load(s.layout.measure / "kernels.npz")
        folder = self.root / "references"
        for path in (folder, self.root / "pairs", self.root / "calibration"):
            path.mkdir(parents=True, exist_ok=True)
        for name, table in (("frames", frames), ("sites", sites), ("unresolved", unresolved)):
            table.to_parquet(folder / f"primary_{name}.parquet")
        t.ctx.pairs.to_parquet(self.root / "pairs" / "primary.parquet")
        write_json(self.root / "calibration" / "calibration.json", {"angles": {str(a): {
            "visible_threshold_C": kernels.visible[a], **{k: {f"p{round(100 * q)}": kernels.threshold(k, a, q)
                                                              for q in (0.9, 0.99)} for k in "IC"}}
            for a in (1, 2, 4)}})
        self.lists, rows = {}, {"counts": [], "center_errors": [], "flow": [], "rescues": [], "pair_rescues": []}
        for system, table in lists.items():
            record, after = SC.score_list(s, t, system, 0, table, None, cutoffs[system])
            other, before = SC.score_list(s, t, RAW[system], 0, view(table, "raw"), None, cutoffs[system])
            for one in (record, other):
                rows["counts"] += one["counts"]
                rows["center_errors"] += one["errors"]
            rows["flow"] += [x for r in RADII.values() for x in TB.flow_rows(
                t, before[r], after[r], cutoffs[system], r, CLOSE, system=system, seed=0)]
            self.lists |= {f"{system}-s0": table, f"{RAW[system]}-s0": view(table, "raw")}
        rows["rescues"] = SC.rescue_rows(s, t, "ordinary", 0)
        rows["pair_rescues"] = SC.pair_rescue_rows(s, t, "ordinary", 0)
        self.saved = {k: pd.DataFrame(v) for k, v in rows.items()}

    def matches(self) -> list[str]:
        """Problems of all saved matches, site outcomes and close pairs, in two ranges of frames as in a real run."""
        frames = pd.read_parquet(self.root / "references" / "primary_frames.parquet")
        of_site = pd.read_parquet(self.root / "references" / "primary_sites.parquet")["frame"].to_numpy()
        out: list[str] = []
        for first, last in ((0, len(frames) // 2), (len(frames) // 2, len(frames))):
            span, data = (first, last, int(np.searchsorted(of_site, first))), R.read_sites(self.root, first, last)
            chosen = range(first, last)
            out += RT.pair_problems(self.root, data, span, EDGES[-1])
            for name, t in self.lists.items():
                t = t[(t["frame"] >= first) & (t["frame"] < last)]
                own = t.iloc[np.lexsort((t["anchor_col"], t["anchor_row"], -t["score"], t["frame"]))]
                near = RT.nearest(own, data, chosen)
                for end, radius in RADII.items():
                    matched = R.match_all(own, data, radius, chosen)
                    out += RT.match_problems(self.root, name, end, radius, own, matched, near, data, span)
                    if not end:
                        out += RT.outcome_problems(self.root, name, own, matched, near, data, self.cutoffs[name],
                                                   span[2])
        return out

    def recounted(self) -> dict[str, pd.DataFrame]:
        """All five tables, rebuilt from the saved matches."""
        two = [RT.counts_again(self.root, name.removesuffix("-s0"), 0, self.cutoffs[name], BAND) for name in self.lists]
        flow = [RT.flow_again(self.root, k, 0, r, self.cutoffs[f"{k}-s0"], CLOSE) for k in ("spotiflow", "ordinary")
                for r in RADII.values()]
        tables = [*zip(*two, strict=True), flow, *([x] for x in RT.rescues_again(
            self.root, "ordinary", 0, self.cutoffs, EDGES, CLOSE))]
        return {k: pd.concat(v, ignore_index=True) for k, v in zip(self.saved, tables, strict=True)}


def random_export(root: Path, seed: int) -> Export:
    """Crowded random frames of both views and all angles, with ties, unresolved sites and undefined brightness."""
    rng, frames = np.random.default_rng(seed), frames_table(["Z", "F"] * 6, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    frames["alpha_mrad"] = np.resize([1, 1, 2, 2, 4, 4], 12)
    points = []
    for f in range(11):                                                 # the last frame has no site
        base = rng.uniform(40, 80, (12, 2))
        near = base[:6] + rng.uniform(1.5, 3.4, (6, 1)) * np.array([[0.6, 0.8]])
        points += [(f, *p) for p in np.r_[base, near]]
    sites = references(points, rng)
    lists = {}
    for system in ("spotiflow", "ordinary"):
        rows = []
        for f, r, c in sites[["frame", "row", "col"]].itertuples(index=False):
            if rng.random() < 0.85:
                raw, flow = rng.normal(0, 0.9, 2), rng.normal(0, 0.6, 2)
                rows.append((int(f), r + raw[0] + flow[0], c + raw[1] + flow[1], round(rng.random(), 2), r + raw[0],
                             c + raw[1], int(rng.choice([0, 0, 0, 1, 2, 3, 4]))))
        rows += [(int(f), *p, round(rng.random(), 2), *p, 0) for f in rng.integers(0, 12, 60)
                 for p in [rng.uniform(40, 80, 2)]]
        level = rng.uniform(0, 1.05, len(rows))
        level[rng.random(len(rows)) < 0.1] = math.nan
        lists[system] = pair_of_lists(rows, level)
    unresolved = pd.DataFrame([(f, *rng.uniform(40, 80, 2)) for f in range(12) for _ in range(3)],
                              columns=["frame", "row", "col"])
    cut = {k: {"Z": 0.35, "F": 0.2} for k in lists}
    # An infinite cutoff is the empty list: every share of its detections is undefined.
    return Export(tiny_study(root), frames, sites, unresolved, lists, cut | {"ordinary": {
        "Z": 0.25, "F": math.inf if seed % 3 == 2 else 0.3}})


@pytest.fixture(scope="module")
def export(tmp_path_factory: pytest.TempPathFactory) -> Export:
    return random_export(tmp_path_factory.mktemp("export"), 0)


# ------------------------------------------------------------------------------------------------------- known answers


def test_a_switched_match_and_a_rescued_pair(tmp_path: Path) -> None:
    """Two sites 2 px apart and a pair 3 px apart, by hand.

    Spotiflow finds one member of the close pair. The other system finds both after the flow, but only one before it:
    1.6 px is within the match radius and beyond half the separation. Its candidate at site 1 moves to site 2.
    """
    points = [(0, 50.0, 50.0), (0, 50.0, 52.0), (0, 80.0, 80.0), (0, 80.0, 83.0)]
    lists = {"spotiflow": pair_of_lists([(0, 80.0, 80.0, 0.9, 80.0, 80.0, 0), (0, 200.0, 60.0, 0.8, 200.0, 60.0, 0)],
                                        [0.0, 0.0]),
             "ordinary": pair_of_lists([(0, 50.0, 51.75, 0.9, 50.0, 50.5, 0), (0, 80.0, 80.25, 0.8, 80.0, 80.5, 0),
                                        (0, 80.0, 84.0, 0.7, 80.0, 84.6, 0), (0, 200.0, 60.0, 0.6, 200.0, 60.0, 2),
                                        (0, 50.0, 50.0, 0.1, 50.0, 50.0, 0)], [0.0] * 5)}
    e = Export(tiny_study(tmp_path), frames_table(["Z", "F"]), references(points), NOTHING, lists,
               {k: {"Z": 0.5, "F": 0.5} for k in lists})
    assert e.matches() == []
    again = e.recounted()
    for k, table in again.items():
        assert RT.differences(k, table, e.saved[k], RT.KEYS[k]) == [], k
    row = again["flow"].query("system == 'ordinary' and scope == 'Z_1' and radius_px == 2").iloc[0]
    assert row[["eligible", "candidates", "found_raw", "found_refined", "gained", "lost", "retained", "switched"]
               ].tolist() == [4, 4, 3, 3, 1, 1, 2, 1]
    assert row[["retained_same_candidate", "same_matches", "fallback_flow_not_finite", "fallback_offset_too_long"]
               ].tolist() == [2, 2, 1, 0]
    # The two candidates of the pair: 0.5 -> 0.25 px and 1.6 -> 1.0 px.
    assert row[["raw_mae_px", "refined_mae_px", "mean_change_px", "nearer_fraction"]].tolist() == pytest.approx(
        [1.05, 0.625, -0.425, 1.0])
    assert row[["pairs", "pairs_raw", "pairs_refined", "pairs_gained", "pairs_lost"]].tolist() == [1, 0, 1, 1, 0]
    # At 1 px only the first member is found before the flow; at 0.5 px the second one is found neither time.
    strict = again["flow"].query("system == 'ordinary' and scope == 'Z'").set_index("radius_px")
    assert strict.loc[1.0, ["found_raw", "found_refined", "pairs_gained"]].tolist() == [2, 3, 1]
    assert strict.loc[0.5, ["found_raw", "found_refined", "switched", "pairs_refined"]].tolist() == [2, 2, 1, 0]
    pairs = again["pair_rescues"].set_index(["group", "scope"])[["pairs", "both", "rescues", "losses"]]
    for group in ("pair_2.5_4", "pair_primary"):
        assert pairs.loc[(group, "Z_1")].tolist() == [1, 0, 1, 0]
    assert pairs.loc[("pair_2_2.5", "Z")].tolist() == [1, 0, 0, 0] and pairs.loc[("pair_all", "F")].sum() == 0
    # Site 1 has a candidate within 2 px in the other list, but none in that of Spotiflow.
    sites = again["rescues"].set_index(["spotiflow_candidate", "own_candidate"])[["both", "rescues", "neither"]]
    assert sites.loc[(False, True)].tolist() == [0, 2, 1] and sites.loc[(True, True)].tolist() == [1, 0, 0]


@pytest.mark.parametrize("seed", range(6))
def test_the_recount_agrees_with_the_scoring_on_random_lists(tmp_path: Path, seed: int) -> None:
    e = random_export(tmp_path, seed)
    assert e.matches() == []
    for k, table in e.recounted().items():
        assert RT.differences(k, table, e.saved[k], RT.KEYS[k]) == [], k
    flow = e.saved["flow"].query("scope == 'Z'")
    assert (flow[["gained", "lost", "switched", "same_matches"]].sum() > 0).all()       # the lists exercise the rules
    assert e.saved["pair_rescues"].query("group == 'pair_primary' and scope == 'Z'")["rescues"].iloc[0] > 0


# ------------------------------------------------------------------------------------------------- one error at a time


def altered(value: Any) -> Any:
    """The smallest change that must be noticed: another truth value, one more, or a millionth."""
    if isinstance(value, (bool, np.bool_)):
        return not value
    if isinstance(value, (int, np.integer)):
        return value + 1
    return 0.5 if math.isnan(value) else math.nan if math.isinf(value) else value + 1e-6


@pytest.mark.parametrize("name", list(RT.KEYS))
def test_every_altered_cell_of_a_detailed_table_is_found(export: Export, name: str) -> None:
    again, saved = export.recounted()[name], export.saved[name]
    keys = RT.KEYS[name]
    for column in (c for c in saved.columns if c not in keys):
        # One defined and, where the table has one, one undefined cell.
        rows = {0, int(saved[column].isna().argmax()), len(saved) - 1}
        for i in rows:
            wrong = saved.copy()
            wrong.loc[i, column] = altered(saved.loc[i, column])
            found = RT.differences(name, again, wrong, keys)
            assert len(found) == 1 and f"{column} differs in 1 rows" in found[0], (column, i)
    some = saved.iloc[[0]]
    for wrong, text in ((saved.iloc[1:], "1 missing rows"), (pd.concat([saved, some]), "1 repeated rows"),
                        (pd.concat([saved, some.assign(seed=7)]), "1 additional rows"),
                        (saved.assign(note=1), "other columns"),
                        (saved.drop(columns=saved.columns[-1]), "other columns")):
        assert any(text in x for x in RT.differences(name, again, wrong, keys)), text


MATCHED = ("status", "ref", "dist", "logit", "refinement", "duplicate", "bright", "brightest", "bright_C", "valid_I")


@pytest.mark.parametrize(("file", "column"), [
    *(("matches/ordinary-s0_primary.parquet", c) for c in MATCHED),
    *((f"matches/{x}_primary_1px.parquet", "ref") for x in ("ordinary-s0", "ordinary-raw-s0")),
    ("matches/spotiflow-raw-s0_primary_0.5px.parquet", "dist"),
    *(("matches/spotiflow-s0_primary_sites.parquet", c) for c in ("found", "distance", "candidate")),
    ("pairs/primary.parquet", "separation_px"), ("pairs/primary.parquet", "b")])
def test_every_altered_match_is_found(tmp_path: Path, file: str, column: str) -> None:
    e = random_export(tmp_path, 1)
    path = e.root / file
    table = pd.read_parquet(path)
    # The last matched detection: rows of the second range of frames are compared too.
    i = int(np.flatnonzero(table["status"] == R.TRUE)[-1]) if "status" in table else int(
        table[column].notna().to_numpy().nonzero()[0][-1])
    table.loc[i, column] = altered(table.loc[i, column])
    table.to_parquet(path)
    found = e.matches()
    assert found and all(column in x or "rows, first" in x for x in found), found
    table.drop(index=i).to_parquet(path)
    assert e.matches() != []


def test_two_swapped_matches_with_equal_outcomes_are_found(tmp_path: Path) -> None:
    """The number of found sites, the rates and every recall stay the same; only the identities are wrong."""
    e = random_export(tmp_path, 3)
    path = e.root / "matches" / "ordinary-s0_primary.parquet"
    table = pd.read_parquet(path)
    a, b = table.index[(table["status"] == R.TRUE) & (table["frame"] == 0)][:2]
    table.loc[[a, b], "ref"] = table.loc[[b, a], "ref"].to_numpy()
    table.to_parquet(path)
    assert e.matches() and all("ref differs" in x for x in e.matches())


@pytest.mark.parametrize("change", [
    lambda t: t.assign(gained=t["gained"] + (t["scope"] == "Z")), lambda t: t[t["radius_px"] != 0.5]])
def test_a_wrong_table_is_not_hidden_by_right_matches(export: Export, change: Callable[[pd.DataFrame], pd.DataFrame]
                                                      ) -> None:
    assert export.matches() == []
    assert RT.differences("flow", export.recounted()["flow"], change(export.saved["flow"]), RT.KEYS["flow"]) != []


def test_the_brightness_of_a_site_on_a_half_pixel_is_read_where_it_was_measured(tmp_path: Path) -> None:
    """The measurement rounds exact halves to the even pixel; a run stopped because the recount rounded them up."""
    s, plane = tiny_study(tmp_path), np.random.default_rng(0).uniform(0, 1, (256, 256)).astype(np.float32)
    path = s.layout.references / "primary_sites.parquet"
    for folder in (s.layout.fcunet, s.layout.references):
        folder.mkdir(parents=True, exist_ok=True)
    np.save(s.layout.fcunet / "meas.npy", plane[None])
    pixels = [(180, 226), (181, 100), (60, 72)]                         # of 179.9, 226.5; 181.2, 100.5; 60.5, 71.5
    sites = pd.DataFrame({"frame": 0, "row": np.float32([179.9, 181.2, 60.5]), "col": np.float32([226.5, 100.5, 71.5]),
                          "measured_I": [plane[a - 1:a + 2, b - 1:b + 2].mean(dtype=np.float64) for a, b in pixels]})
    sites.to_parquet(path)
    assert brightness_problems(s, []) == []
    sites.assign(measured_I=sites["measured_I"] + [0, 0, 1e-3]).to_parquet(path)
    assert len(brightness_problems(s, [])) == 1
