"""Which stacks the rotated study may open, the frames it uses and the FCU-Net input, on a synthetic archive.

Every unrotated, reserved, withheld or test stack of that archive is unreadable text, so opening one fails loudly.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest
from rotated_helpers import copy_runs, stand_in

from bragg_spotiflow.a8.rule import PEAK, UNRESOLVED, eligible_sites, frame_masks, label_mean, mean_plane
from bragg_spotiflow.config import sha256_file
from bragg_spotiflow.rotated import arrays as A
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated import guard as G
from bragg_spotiflow.rotated.census import run_census
from bragg_spotiflow.rotated.integrity import run_integrity
from bragg_spotiflow.rotated.prepare import altered
from bragg_spotiflow.rotated.settings import ARCHIVE, Study, load_study, receipt, write_receipt
from bragg_spotiflow.rotated.smoke import CLOSED, make_smoke
from bragg_spotiflow.round7.census import Blocked
from bragg_spotiflow.round7.smoke import identifier


@pytest.fixture(scope="module")
def home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict[str, str]]]:
    """An archive whose frames were chosen, labelled and cached once, with the FCU-Net planes."""
    root = tmp_path_factory.mktemp("rotated") / "mini"
    env = make_smoke(root)
    with pytest.MonkeyPatch.context() as patch:
        for k, v in env.items():
            patch.setenv(k, v)
        s = load_study()
        run_census(s, 4)
        run_integrity(s, 4)
        A.prepare_labels(s, 4)
        A.prepare_inputs(s, 4)
        F.prepare_planes(s, 4)
        yield root, env


@pytest.fixture
def s(home: tuple[Path, dict[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Study:
    """The study on its own copy of the prepared run; the archive itself is shared and never changed."""
    root, env = home
    copy_runs(root, tmp_path / "runs")
    for k, v in (env | {"BRAGG_SPOTIFLOW_RUNS": str(tmp_path / "runs")}).items():
        monkeypatch.setenv(k, v)
    return replace(load_study(), package=tmp_path / "package")


def allowed(s: Study) -> pd.DataFrame:
    return pd.read_parquet(s.layout.manifest / "allowed_eligible.parquet")


def frames(s: Study, part: str) -> pd.DataFrame:
    return pd.read_parquet(s.layout.manifest / f"{part}.parquet")


# --------------------------------------------------------------------------------------------------------- the guard


@pytest.mark.parametrize(("change", "match"), [
    (lambda t: t.assign(kind=["U", *t["kind"][1:]]), "neither zone nor free"),
    (lambda t: t.assign(root_key=["unrotated_main", *t["root_key"][1:]]), "outside rotated_main"),
    (lambda t: t.assign(child_uuid=[t["child_uuid"].iloc[-1], *t["child_uuid"][1:]]), "folder of another view"),
    (lambda t: pd.concat([t, t.iloc[:1]]), "repeated stacks"),
    (lambda t: t.assign(role=["withheld", *t["role"][1:]]), "closed roles"),
    (lambda t: t.assign(role=["head", *t["role"][1:]]), "closed roles"),
    (lambda t: t.assign(role=["test", *t["role"][1:]]), "closed roles")])
def test_one_wrong_row_closes_the_whole_list(s: Study, change: object, match: str) -> None:
    table = allowed(s)
    G.RotatedGuard(s.root(ARCHIVE), table, None, s.roles)
    with pytest.raises(G.ClosedData, match=match):
        G.RotatedGuard(s.root(ARCHIVE), change(table), None, s.roles)


def test_other_paths_links_and_lists_are_refused_before_they_are_opened(s: Study, tmp_path: Path) -> None:
    guard, root = G.RotatedGuard.load(s, "eligible"), s.root(ARCHIVE)
    listed = set(allowed(s)["rel_path"])
    others = sorted(str(p.relative_to(root)) for p in root.glob("*/*_training.h5"))
    closed = [x for x in others if x not in listed]
    assert closed and all(r not in ("U",) for r in allowed(s)["kind"])
    for rel in closed:
        with pytest.raises(G.ClosedData, match="not on the allow-list"):
            guard.read(ARCHIVE, rel, ("dataMeas",), "test")
    with pytest.raises(G.ClosedData, match="not on the allow-list"):
        guard.path("unrotated_main", sorted(listed)[0], "test")
    link = tmp_path / "links"
    link.mkdir()
    first = allowed(s).iloc[:1]
    os.symlink(root / first["child_uuid"].iloc[0], link / first["child_uuid"].iloc[0])
    with pytest.raises(G.ClosedData, match="alias"):
        G.RotatedGuard(link, first, None, s.roles).path(ARCHIVE, first["rel_path"].iloc[0], "test")
    path = s.layout.manifest / "allowed_eligible.parquet"
    pd.read_parquet(path).iloc[1:].to_parquet(path)
    with pytest.raises(G.ClosedData, match="no valid allow-list"):
        G.RotatedGuard.load(s, "eligible")


def test_a_confirmation_without_permission_opens_nothing(s: Study) -> None:
    c = s.confirmation
    for action in (lambda: run_census(c, 2), lambda: G.RotatedGuard.load(c, "eligible"), lambda: G.authorized(c)):
        with pytest.raises(G.ClosedData, match="not authorized"):
            action()
    with pytest.raises(G.ClosedData, match="has not been frozen"):
        G.authorize(c, "confirm-rotated-test-families", {})
    with pytest.raises(G.ClosedData, match="needs --authorize"):
        G.authorize(c, "confirm", {})
    assert not c.layout.root.exists() and s.roles == ("detector", "validation") and c.roles == ("test",)


def test_only_open_rotated_stacks_were_read(s: Study) -> None:
    rows = [json.loads(x) for p in (s.layout.accounting / "access").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert rows and {r["role"] for r in rows} == {"detector", "validation"} and {r["root"] for r in rows} == {ARCHIVE}
    assert {r["path"] for r in rows} <= set(pd.read_parquet(s.layout.manifest / "allowed_scan.parquet")["rel_path"])
    # All closed stacks are still the unreadable text, so nothing could have been taken from them.
    root = s.root("unrotated_main")
    assert all(p.read_bytes() == CLOSED for p in root.glob("*/*_training.h5"))


# --------------------------------------------------------------------------------------------------- frames and labels


def test_training_takes_all_siblings_and_scoring_one_view_per_kind(s: Study) -> None:
    train, primary = frames(s, "train"), frames(s, "primary")
    views = train.groupby(["parent_uuid", "kind"])["child_uuid"].nunique()
    assert set(train["kind"]) == set(primary["kind"]) == {"Z", "F"}
    assert set(train["parent_uuid"]) == {identifier("d0"), identifier("d1")}        # d1x is distorted
    assert views[identifier("d0"), "Z"] == 2 and views[identifier("d1"), "Z"] == 1
    assert (primary.groupby(["parent_uuid", "kind"])["child_uuid"].nunique() == 1).all()
    assert identifier("v3") not in set(primary["parent_uuid"])                       # it has no free view
    assert not set(train["family_id"]) & set(primary["family_id"])
    assert train["frame_id"].is_unique and primary["frame_id"].is_unique
    out = pd.read_parquet(s.layout.manifest / "exclusions.parquet")
    assert (out["outcome"] != "").all()                                              # every view has a use or a reason
    assert not out.loc[out["role"].isin(["head", "test", "withheld"]), "outcome"].isin(["train", "primary"]).any()


def test_labels_and_masks_are_the_rule_on_the_mean_of_three_planes(s: Study) -> None:
    """Sites and ignored pixels of a few frames against the pinned rule on independently read planes."""
    for name in ("train", "primary"):
        part = A.load_part(s, name)
        for i in (0, len(part.frames) // 2, len(part.frames) - 1):
            row = part.frames.iloc[i]
            planes = []
            for path in sorted((s.root(ARCHIVE) / row["child_uuid"]).glob("*_training.h5")):
                with h5py.File(path) as f:
                    planes.append(f["dataPots"][:, :, int(row["depth_index"])])
            sites, alpha = label_mean(mean_plane(planes), s.rule), int(row["alpha_mrad"])
            eligible = eligible_sites(sites["row"].to_numpy(), sites["col"].to_numpy(), alpha)
            for label, table in ((PEAK, part.labels.references), (UNRESOLVED, part.labels.unresolved)):
                want, own = sites[eligible & (sites["label"] == label)], table[table["frame"] == i]
                assert len(own) == len(want)
                assert np.allclose(np.sort(own["row"]), np.sort(want["row"]), atol=1e-4)
                assert np.allclose(np.sort(own["col"]), np.sort(want["col"]), atol=1e-4)
            assert len(planes) == 3
            mask = np.unpackbits(part.labels.cache.array("ignore_bits")[i], axis=1).astype(bool)
            radius = float(s.rule["ignore_radius_px"])
            assert np.array_equal(mask, frame_masks(sites, alpha, radius)[0])


def test_a_mode_reads_only_its_own_parts(s: Study) -> None:
    with pytest.raises(PermissionError, match="has no part train"):
        A.load_part(s.confirmation, "train")
    path = s.layout.manifest / "primary.parquet"
    table = pd.read_parquet(path)
    table.assign(role="withheld").to_parquet(path)
    with pytest.raises(RuntimeError, match="missing or stale"):          # the changed table is refused by its receipt
        A.load_part(s, "primary")


def test_wrong_counts_and_other_primary_views_stop_the_run(s: Study) -> None:
    with pytest.raises(Blocked, match="counts differ"):
        A.check_expected({"primary_Z": 2774}, {"primary_Z": 2775})
    primary = frames(s, "primary")
    chosen = primary.drop_duplicates("child_uuid").assign(part="primary")
    folder = s.layout.root.parent / "known"
    folder.mkdir()
    for table, match in ((primary, None), (primary[primary["child_uuid"] != chosen["child_uuid"].iloc[0]], "are new")):
        table.to_parquet(folder / "primary.parquet")
        known = {"file": "known/primary.parquet", "sha256": sha256_file(folder / "primary.parquet")}
        own = replace(s, cfg=s.cfg | {"data": s.cfg["data"] | {"round7_primary": known}})
        if match is None:
            assert A.reconcile_primary(own, chosen)["agree"] == len(chosen)
        else:
            with pytest.raises(Blocked, match=match):
                A.reconcile_primary(own, chosen)
    (folder / "primary.parquet").write_bytes(b"changed")
    with pytest.raises(Blocked, match="missing or changed"):
        A.reconcile_primary(own, chosen)


def test_a_changed_cache_is_found_and_a_stale_step_is_repeated(s: Study) -> None:
    assert altered(s) == []
    data = np.load(s.layout.root / "cache" / "train" / "inputs.npy", mmap_mode="r+")
    data[0, 0, 0] += 1
    data.flush()
    assert altered(s) == ["inputs"]
    assert receipt(s, "labels") is not None
    other = replace(s, rule=s.rule | {"changed": True})
    assert receipt(other, "labels") is None                              # other science: nothing old is accepted


# ------------------------------------------------------------------------------------------------------------ FCU-Net


def test_fcunet_gets_raw_planes_with_the_probe_of_their_own_stack(s: Study) -> None:
    primary, root = frames(s, "primary"), s.layout.fcunet
    meas = np.load(root / "meas.npy")
    with np.load(root / "probes.npz") as z:
        probe, stack = z["probe"], z["stack"]
    assert len(probe) == primary["rel_path"].nunique()
    for i in np.linspace(0, len(primary) - 1, 9).astype(int):
        row = primary.iloc[i]
        with h5py.File(s.root(ARCHIVE) / row["rel_path"]) as f:
            assert np.array_equal(f["dataMeas"][:, :, int(row["depth_index"])], meas[i])
            assert np.array_equal(f["dataProbe"][()], probe[stack[i]])
    table = allowed(s)
    changed = primary.copy()
    changed.loc[0, "rel_path"] = table[table["child_uuid"] != primary["child_uuid"].iloc[0]]["rel_path"].iloc[0]
    with pytest.raises(Blocked, match="differs from the integrity scan"):
        F.read_planes(s, changed, ("dataMeas",), 2, "fcunet")


@pytest.mark.parametrize(("error", "contract", "route"), [(0.0, True, "gpu"), (0.5, True, "cpu"),
                                                          (0.0, False, "blocked")])
def test_the_three_routes_of_the_released_model(s: Study, monkeypatch: pytest.MonkeyPatch, error: float,
                                                contract: bool, route: str) -> None:
    calls = stand_in(monkeypatch, error, contract)
    with ProcessPoolExecutor(4) as pool:
        record = F.prepare(s, 4, pool)
        assert record["contract_passed"] == F.contract(s) == contract
        assert record["panel"]["source"] == "detector training"
        assert sum(record["panel"]["per_kind_angle"].values()) == record["panel"]["frames"]
        if contract:
            F.port_maps(s, "cpu")
            before = (s.layout.fcunet / "maps.npy").stat().st_mtime_ns
            F.port_maps(s, "cpu")                                        # finished maps are read, not made again
            assert (s.layout.fcunet / "maps.npy").stat().st_mtime_ns == before
        assert F.accept(s, pool)["route"] == route
        found = F.detections(s, 8, pool)
    if route == "blocked":
        assert found is None and not (s.layout.fcunet / "maps.npy").exists()
        return
    assert {"height", "relative", "contrast"} <= set(found.columns) and found["frame"].nunique() > 1
    assert receipt(s, "fcunet-maxima")["record"]["route"] == route
    assert calls.count("average") == (0 if route == "gpu" else int(np.ceil(len(frames(s, "primary")) / 25)))
    if route == "cpu":
        # A repeated job keeps finished parts; the maps of the release are never averaged twice.
        count = len(calls)
        F.detections(s, 8, None)
        assert len(calls) == count and not list(s.layout.fcunet.glob("cpu_out_*"))


def test_a_changed_zip_or_weight_file_is_refused(s: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(monkeypatch)
    other = replace(s, cfg=s.cfg | {"fcunet": s.cfg["fcunet"] | {"zip_sha256": "0" * 64}})
    with pytest.raises(Blocked, match="archives of the two configurations differ"):
        F.prepare(other, 2)
    F.prepare(s, 2)
    with np.load(s.layout.fcunet / "weights.npz") as z:
        np.savez(s.layout.fcunet / "weights.npz", **{k: z[k] + 1 for k in z.files})
    assert receipt(s, "fcunet-reference", hashes=True) is None


def panel_of(gains: dict[int, list[float]]) -> pd.DataFrame:
    """The contract table of a panel with these gains of the own probe at every angle."""
    rows = [{"alpha_mrad": a, "probe_gain": g, "kind": "ZF"[i % 2], "thickness_A": (100, 260, 420)[i % 3],
             "crowded": i % 4 > 1} for a, own in gains.items() for i, g in enumerate(own)]
    return pd.DataFrame(rows)


def checks_of(probe: bool = True, axes: bool = True) -> dict[str, dict[str, Any]]:
    """The checks of the release; the port failed, which must not touch the verdict on the input."""
    checks = {k: {"value": None, "limit": None, "passed": True} for k in (
        "orientation_fraction", *F.PROBE_CHECKS, *F.PORT_CHECKS)}
    checks["orientation_fraction"]["passed"], checks["port_relative_l2"]["passed"] = axes, False
    for k in F.PROBE_CHECKS:
        checks[k]["passed"] = probe
    return checks


GOOD, BAD = [0.1] * 12, [-0.1] * 12
MEDIAN = [0.1] * 7 + [-5.0] * 5                             # 58% positive, positive median, large negative values
HALF = [0.1] * 6 + [-0.1] * 6                               # not more than half
SKEW = [0.1] * 9 + [np.nan] * 3                             # three frames without a value


@pytest.mark.parametrize(("gains", "axes", "problems", "verdict", "usable"), [
    ({1: GOOD, 2: GOOD, 4: GOOD}, True, [], True, True),
    ({1: GOOD, 2: GOOD, 4: BAD}, True, [], True, True),                 # 4 mrad is reported, it does not decide
    ({1: GOOD, 2: BAD, 4: GOOD}, True, [], False, True),
    ({1: GOOD, 2: HALF, 4: GOOD}, True, [], False, True),               # 75% together, but not more than half at 2 mrad
    ({1: GOOD, 2: MEDIAN, 4: BAD}, True, [], True, True),
    ({1: MEDIAN, 2: MEDIAN, 4: GOOD}, True, [], False, True),           # 58% together
    ({1: GOOD, 2: SKEW, 4: GOOD}, True, [], False, True),               # a missing value is not a passed frame
    ({1: GOOD, 2: GOOD[:9], 4: GOOD}, True, [], False, True),           # nor is a missing frame
    ({1: GOOD, 4: GOOD}, True, [], False, True),
    ({1: GOOD, 2: GOOD, 4: GOOD}, True, ["swapped"], False, False),     # a wrong probe is never excused
    ({1: GOOD, 2: GOOD, 4: GOOD}, False, [], False, False)])
def test_the_probe_decision_uses_1_and_2_mrad_and_reports_4(
        s: Study, gains: dict[int, list[float]], axes: bool, problems: list[str], verdict: bool, usable: bool) -> None:
    assert s.cfg["fcunet"]["probe_angles"] == [1, 2]
    # The panel of the production run: twelve frames per angle.
    whole = {"per_cell": 2, "thicknesses_A": {"Z": [20, 140, 380], "F": [60, 260, 500]}}
    s = replace(s, cfg=s.cfg | {"fcunet": s.cfg["fcunet"] | {"panel": s.cfg["fcunet"]["panel"] | whole}})
    checks = checks_of(probe=gains.get(4) != BAD, axes=axes)
    r = F.judged(s, {"checks": checks}, panel_of(gains), problems)
    assert (r["contract_passed"], r["usable"], r["port_passed"]) == (verdict, usable, False)
    assert checks["correct_probe_each_angle"]["value"] is None            # the record of the checks is not changed
    assert r["probe"]["original"] == {"passed": gains.get(4) != BAD, "angles": [1, 2, 4]}
    four = r["probe"]["angles"]["4"]
    assert four["frames"] == 12 and four["positive_fraction"] == (0.0 if gains[4] == BAD else 1.0)
    cells = r["probe"]["at_4_mrad"]
    assert {len(cells[k]) for k in ("thickness", "crowding", "thickness_and_crowding")} == {6, 4, 12}
    assert all(sum(c["frames"] for c in own) == 12 for own in cells.values())


def test_every_frame_must_get_the_probe_of_its_own_file_and_angle(s: Study) -> None:
    primary = frames(s, "primary")
    # Two stacks of every angle are enough to exchange probes within and between angles.
    chosen = primary[primary["rel_path"].isin(primary.drop_duplicates("rel_path").groupby("alpha_mrad").head(2)[
        "rel_path"])].reset_index(drop=True)
    good = F.read_planes(s, chosen, ("dataMeas",), 2, "fcunet")
    assert F.probe_problems(s, chosen, good) == []
    angle = chosen.drop_duplicates("rel_path")["alpha_mrad"].to_numpy()
    one, two = np.flatnonzero(angle == 1)[0], np.flatnonzero(angle == 2)[0]
    swap = np.arange(len(angle))
    swap[[one, two]] = two, one

    def problems(**changed: np.ndarray) -> str:
        return " ".join(F.probe_problems(s, chosen, good | changed))

    assert "another digest" in (text := problems(probe=good["probe"][swap])) and "size of another angle" in text
    # Frames that point to the stack of another angle.
    text = problems(stack=swap[good["stack"]])
    assert all(x in text for x in ("another file", "another digest", "size of another angle"))
    wrong = chosen.assign(alpha_mrad=chosen["alpha_mrad"].where(chosen["alpha_mrad"] != 1, 2))
    assert "another angle in the integrity scan" in " ".join(F.probe_problems(s, wrong, good))
    moved = good["probe"].copy()
    moved[one] = np.roll(moved[one], 7, axis=1)
    assert "no centred disk" in (text := problems(probe=moved)) and "another digest" in text
    n = int((good["stack"] == one).sum())
    assert f"{n} of {len(chosen)} probes" in text and chosen["frame_id"][good["stack"] == one].iloc[0] in text
    empty = good["probe"].copy()
    empty[two] = 0
    assert "size of another angle" in problems(probe=empty) and "another file" in problems(
        source=np.roll(good["source"], 1))


def test_wrong_probes_of_the_scored_frames_block_the_comparison(s: Study, monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(monkeypatch)
    F.prepare(s, 2)
    assert F.contract(s)
    done = receipt(s, "fcunet-planes")
    write_receipt(s, "fcunet-planes", "fcunet", [s.layout.fcunet / "meas.npy", s.layout.fcunet / "probes.npz"],
                  done["record"] | {"probe_problems": ["3 of 9 probes have the size of another angle"]})
    F.port_maps(s, "cpu")
    record = F.accept(s, None)
    assert record["route"] == "blocked" and not record["contract_passed"] and not F.eligible(s)
