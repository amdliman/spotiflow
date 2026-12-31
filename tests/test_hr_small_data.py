"""Which arrays the backbone comparison may open, its labels, the frame order of the fits and the frozen protocol.

Every unrotated, reserved, withheld or test stack of the synthetic archive is unreadable text, so opening one fails
loudly. No real array is touched."""

from __future__ import annotations

import json
import os
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from rotated_helpers import copy_runs

from bragg_spotiflow.a8.rule import PEAK, UNRESOLVED, eligible_sites, frame_masks, label_mean, mean_plane
from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import candidates as K
from bragg_spotiflow.hr_small import prepare as P
from bragg_spotiflow.hr_small import settings as S
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRStudy, load_study, receipt, science_sha256
from bragg_spotiflow.hr_small.smoke import make_smoke
from bragg_spotiflow.rotated import arrays as A
from bragg_spotiflow.rotated import guard as G
from bragg_spotiflow.rotated.settings import ARCHIVE
from bragg_spotiflow.rotated.smoke import CLOSED
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round7 import census as C
from bragg_spotiflow.round7.census import Blocked


@pytest.fixture(scope="module")
def home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict[str, str]]]:
    """An archive with the whole CPU preparation done once."""
    root = tmp_path_factory.mktemp("hr") / "mini"
    env = make_smoke(root)
    with pytest.MonkeyPatch.context() as patch:
        for k, v in env.items():
            patch.setenv(k, v)
        P.run_prepare(load_study(), 4)
        yield root, env


@pytest.fixture
def s(home: tuple[Path, dict[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> HRStudy:
    """The study on its own copy of the prepared run; the archive itself is shared and never changed."""
    root, env = home
    copy_runs(root, tmp_path / "runs")
    for k, v in (env | {"BRAGG_SPOTIFLOW_RUNS": str(tmp_path / "runs")}).items():
        monkeypatch.setenv(k, v)
    return replace(load_study(), package=tmp_path / "package")


def table(s: HRStudy, name: str) -> pd.DataFrame:
    return pd.read_parquet(s.layout.manifest / f"{name}.parquet")


# --------------------------------------------------------------------------------------------------------- the guard


@pytest.mark.parametrize(("change", "match"), [
    (lambda t: t.assign(kind=["U", *t["kind"][1:]]), "neither zone nor free"),
    (lambda t: t.assign(root_key=["unrotated_main", *t["root_key"][1:]]), "outside rotated_main"),
    (lambda t: t.assign(child_uuid=[t["child_uuid"].iloc[-1], *t["child_uuid"][1:]]), "folder of another view"),
    (lambda t: pd.concat([t, t.iloc[:1]]), "repeated stacks"),
    *((lambda t, r=role: t.assign(role=[r, *t["role"][1:]]), "closed roles") for role in ("withheld", "head", "test"))])
def test_one_wrong_row_closes_the_whole_list(s: HRStudy, change: Callable, match: str) -> None:
    allowed = table(s, "allowed_eligible")
    G.RotatedGuard(s.root(ARCHIVE), allowed, None, s.roles)
    with pytest.raises(G.ClosedData, match=match):
        G.RotatedGuard(s.root(ARCHIVE), change(allowed), None, s.roles)


def test_path_escapes_links_and_unlisted_stacks_are_refused_before_they_are_opened(s: HRStudy, tmp_path: Path) -> None:
    guard, root = G.RotatedGuard.load(s, "eligible"), s.root(ARCHIVE)
    allowed = table(s, "allowed_eligible")
    listed = sorted(allowed["rel_path"])
    others = sorted(str(p.relative_to(root)) for p in root.glob("*/*_training.h5") if str(p.relative_to(root))
                    not in listed)
    escape = f"{Path(listed[0]).parent}/../{others[0]}"
    for rel in (*others, escape, f"../{root.name}/{listed[0]}", str(root / listed[0])):
        with pytest.raises(G.ClosedData, match="not on the allow-list"):
            guard.read(ARCHIVE, rel, ("dataMeas",), "test")
    with pytest.raises(G.ClosedData, match="not on the allow-list"):
        guard.path("unrotated_main", listed[0], "test")
    links, first = tmp_path / "links", allowed.iloc[:1]
    links.mkdir()
    os.symlink(root / first["child_uuid"].iloc[0], links / first["child_uuid"].iloc[0])
    with pytest.raises(G.ClosedData, match="alias"):
        G.RotatedGuard(links, first, None, s.roles).path(ARCHIVE, first["rel_path"].iloc[0], "test")


def test_only_open_rotated_stacks_were_read(s: HRStudy) -> None:
    rows = [json.loads(x) for p in (s.layout.accounting / "access").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert rows and {r["role"] for r in rows} == {"detector", "validation"} and {r["root"] for r in rows} == {ARCHIVE}
    assert {r["path"] for r in rows} <= set(table(s, "allowed_scan")["rel_path"])
    assert all(p.read_bytes() == CLOSED for p in s.root("unrotated_main").glob("*/*_training.h5"))
    assert s.roles == ("detector", "validation")
    with pytest.raises(PermissionError, match="no confirmation"):
        _ = s.confirmation
    with pytest.raises(PermissionError, match="has no part confirm"):
        A.load_part(s, "confirm")


# ------------------------------------------------------------------------------------------------------ frames, labels


def test_families_stay_in_one_role_and_incomplete_views_are_left_out(s: HRStudy) -> None:
    train, primary, out = (table(s, k) for k in ("train", "primary", "exclusions"))
    assert set(train["kind"]) == set(primary["kind"]) == {"Z", "F"}
    for key in ("family_id", "parent_uuid", "child_uuid", "sim_id", "meas_digest"):
        assert not set(train[key]) & set(primary[key]), key
    assert (primary.groupby(["parent_uuid", "kind"])["child_uuid"].nunique() == 1).all()
    assert (out["outcome"] != "").all() and set(out.loc[out["outcome"] == "incomplete", "role"]) == {"detector"}
    assert not out.loc[out["role"].isin(["head", "test", "withheld"]), "outcome"].isin(["train", "primary"]).any()
    # Every view of every parent is used at all three angles; the one without an angle is not used at all.
    assert (train.groupby(["child_uuid", "depth_index"])["alpha_mrad"].nunique() == 3).all()
    assert not set(out.loc[out["outcome"] == "incomplete", "child_uuid"]) & set(train["child_uuid"])


def test_a_family_in_two_roles_is_found(s: HRStudy) -> None:
    views, stacks = table(s, "views"), table(s, "stacks")
    assert C.role_intersections(views, stacks).empty
    family = views.loc[views["role"] == "test", "family_id"].iloc[0]
    row = int(np.flatnonzero(views["role"] == "detector")[0])
    wrong = views.assign(family_id=np.where(np.arange(len(views)) == row, family, views["family_id"]))
    found = C.role_intersections(wrong, stacks)
    assert ("family_id", str(family)) in set(found.itertuples(index=False, name=None))


def test_labels_and_masks_are_the_a8_rule_on_the_mean_of_three_planes(s: HRStudy) -> None:
    numbers = {"peak_z": 5.0, "unresolved_z": 3.0, "prominence_within_px": 5.0, "min_dip": 2.0, "ignore_radius_px": 2.0}
    assert {k: s.rule[k] for k in numbers} == numbers
    assert load_study(S.DEFAULT).rule == s.rule                          # the production study uses the same rule
    for name in ("train", "primary"):
        part = A.load_part(s, name)
        for i in (0, len(part.frames) - 1):
            row = part.frames.iloc[i]
            planes = []
            for path in sorted((s.root(ARCHIVE) / row["child_uuid"]).glob("*_training.h5")):
                with h5py.File(path) as f:
                    planes.append(f["dataPots"][:, :, int(row["depth_index"])])
            sites, alpha = label_mean(mean_plane(planes), s.rule), int(row["alpha_mrad"])
            eligible = eligible_sites(sites["row"].to_numpy(), sites["col"].to_numpy(), alpha)
            for label, own in ((PEAK, part.labels.references), (UNRESOLVED, part.labels.unresolved)):
                want, have = sites[eligible & (sites["label"] == label)], own[own["frame"] == i]
                assert len(planes) == 3 and len(have) == len(want)
                assert np.allclose(np.sort(have["row"]), np.sort(want["row"]), atol=1e-4)
            mask = np.unpackbits(part.labels.cache.array("ignore_bits")[i], axis=1).astype(bool)
            assert np.array_equal(mask, frame_masks(sites, alpha, 2.0)[0])


# ------------------------------------------------------------------------------------------------------ order, panels


def test_the_frame_order_is_frozen_balanced_and_shared(s: HRStudy) -> None:
    record, train = receipt(s, "schedule")["record"], table(s, "train")
    schedule = P.make_schedule(s, A.load_part(s, "train"))
    assert record["updates_per_pass"] == 3 and set(record["streams"]) == {"0", "1"}
    assert [schedule.digest(0, j) for j in (0, 1)] == [record["streams"][str(j)] for j in (0, 1)]
    assert record["streams"]["0"] != record["streams"]["1"]
    # The frames of the comparison of two precisions: the first update of the third pass.
    frames = record["comparison_frames"]
    assert frames == schedule.positions(0, 2)[:8].tolist() and len(set(frames)) == 8
    assert train.iloc[frames]["frame"].tolist() == frames
    for j in (0, 1):
        shown = train.iloc[schedule.shown(j).reshape(-1)]
        assert len(shown) == 48 // 2 and shown["frame"].is_unique
        assert np.ptp(shown.groupby(["kind", "alpha_mrad"]).size()) == 0
    again = P.stream_record(schedule, train, 8, 0, 2)
    assert again["streams"] == record["streams"] and again["seen"] == record["seen"]
    with pytest.raises(Blocked, match="full batches"):
        P.stream_record(schedule, train, 7, 0, 1)


def test_the_normalization_panel_is_balanced_training_data_with_small_disks(s: HRStudy) -> None:
    train, panel = A.load_part(s, "train"), table(s, "normalization")
    assert set(panel["part"]) == {"train"} and not panel["frame_id"].duplicated().any()
    own = train.frames.iloc[panel["frame"]]
    assert own["frame_id"].tolist() == panel["frame_id"].tolist() and set(own["role"]) == {"detector"}
    sizes = panel.groupby(["kind", "alpha_mrad"]).size()
    assert len(sizes) == 6 and set(sizes) == {s.cfg["panels"]["normalization"]["frames"]}
    assert not set(panel["frame_id"]) & set(A.load_part(s, "primary").frames["frame_id"])
    # Neighbors differ in view and angle, and the same call writes the same table.
    assert (panel["kind"].to_numpy()[1:] != panel["kind"].to_numpy()[:-1]).all()
    path = s.layout.manifest / "normalization.parquet"
    before = sha256_file(path)
    (s.layout.stages / "normalization.json").unlink()
    P.freeze_normalization(s)
    assert sha256_file(path) == before
    # The coverage of the finest grid, counted from its definition on two frames of the panel.
    cover = table(s, "target_coverage")
    assert sorted(set(cover["level"])) == [0, 1, 2, 3] and set(cover["side"]) == {256, 128, 64, 32}
    assert (cover["covered"] <= cover["valid"]).all() and (cover["covered"] > 0).any()
    two = P.target_coverage(s, train, panel.iloc[:2], 0.99)
    examples = DetectorExamples(s, train.windows, train.labels, detector_spec(s, "B0"), panel["frame"].to_numpy()[:2])
    for level in range(4):
        y, ok = (np.stack([examples[i][f"{k}_lv{level}"].numpy() for i in range(2)]) for k in ("heatmap", "valid"))
        row = two[two["level"] == level][["valid", "covered"]].sum()
        assert row["valid"] == (ok > 0).sum() and row["covered"] == ((y > 0.99) & (ok > 0)).sum()


def test_all_a8_candidates_of_the_validation_views_are_kept(s: HRStudy) -> None:
    """Of the inspection only: the same rule on the same planes, with the weak candidates that the labels drop."""
    primary, kept = table(s, "primary"), pd.read_parquet(K.path(s))
    views = [set(map(tuple, t[["child_uuid", "depth_index"]].drop_duplicates().to_numpy())) for t in (primary, kept)]
    assert views[1] <= views[0] and K.disagreements(kept, primary) == []
    child, depth = primary.iloc[0]["child_uuid"], int(primary.iloc[0]["depth_index"])
    planes = []
    for path in sorted((s.root(ARCHIVE) / child).glob("*_training.h5")):
        with h5py.File(path) as f:
            planes.append(f["dataPots"][:, :, depth])
    sites = label_mean(mean_plane(planes), s.rule)
    own = kept[(kept["child_uuid"] == child) & (kept["depth_index"] == depth)].reset_index(drop=True)
    pd.testing.assert_frame_equal(own, K.table_of(sites, child, depth), check_dtype=False)
    assert (kept["z"] < 3).any() and set(kept["label"]) >= {PEAK}
    assert kept.loc[(kept["z"] < 3), "label"].isin([PEAK, UNRESOLVED]).sum() == 0
    # A lost candidate of the labels is noticed.
    strong = kept.index[(kept["label"] == PEAK) & kept["eligible_1mrad"]][0]
    assert K.disagreements(kept.drop(index=strong), primary)


def test_the_angle_panel_holds_complete_triplets_of_validation_frames(s: HRStudy) -> None:
    primary, film = table(s, "primary"), table(s, "film")
    assert set(film["frame_id"]) <= set(primary["frame_id"]) and len(film) == 12
    assert (film.groupby(["child_uuid", "depth_index"])["alpha_mrad"].apply(sorted).map(tuple) == (1, 2, 4)).all()
    assert film.groupby("kind").size().to_dict() == {"F": 6, "Z": 6}
    # Two triplets of a view come from two families, and the choice does not depend on the order of the table.
    assert (film.groupby("kind")["family_id"].nunique() == 2).all()
    mixed = primary.sample(frac=1, random_state=0)
    assert np.array_equal(P.film_triplets(mixed, s.cfg["panels"]["film"]["text"], 2), film["frame"])


@pytest.mark.parametrize(("section", "key", "value"), [
    ("expected", "triplets", 9), ("expected", "updates_per_pass", 1002), ("protocol", "train_frames", 61),
    ("protocol", "primary_views", 5)])
def test_another_cohort_stops_the_study(s: HRStudy, section: str, key: str, value: int) -> None:
    data = s.cfg["data"] | {section: s.cfg["data"][section] | {key: value}}
    other = replace(s, cfg=s.cfg | {"data": data})
    assert receipt(other, "schedule") is None                                 # the counts are part of the identity
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(P, "receipt", lambda o, name, **_: None if name == "schedule" else receipt(s, name))
        with pytest.raises(Blocked, match="counts differ"):
            P.freeze_schedule(other)


# ----------------------------------------------------------------------------------------------------------- protocol


def test_the_protocol_names_everything_and_a_repeat_changes_nothing(s: HRStudy) -> None:
    path = s.layout.root / "protocol.json"
    record, before = P.verify_protocol(s), path.read_bytes()
    assert P.freeze_protocol(s) == record and path.read_bytes() == before
    assert record["identity_sha256"] == json_sha256(record["identity"])
    assert record["identity"]["science_sha256"] == science_sha256(s)
    initial = record["initial"]
    assert set(initial) == set(SYSTEMS) and len({json_sha256(v["matched"]) for v in initial.values()}) == 1
    assert len({v["state_sha256"] for v in initial.values()}) == 3
    assert len(record["random_streams"]) == 7 and record["environment"]
    with zipfile.ZipFile(s.layout.root / "source.zip") as z:
        names = set(z.namelist())
    needed = {"src/bragg_spotiflow/hr_small/hrvmamba.py", "slurm/hr_small_gpu.sbatch", "configs/hr_small.yaml",
              "src/bragg_spotiflow/hr_small/csrc/dcnv4/cuda/dcnv4_cuda.cu", "src/bragg_spotiflow/round7/training.py"}
    assert needed <= names and names == set(record["sources"])


def test_a_changed_configuration_code_or_file_closes_the_protocol(s: HRStudy, monkeypatch: pytest.MonkeyPatch) -> None:
    other = replace(s, cfg=s.cfg | {"backbone": s.cfg["backbone"] | {"drop_path": 0.2}})
    with pytest.raises(Blocked, match="missing or stale"):
        P.verify_protocol(other)
    # Resources may change: they are no part of the identity.
    P.verify_protocol(replace(s, cfg=s.cfg | {"resources": s.cfg["resources"] | {"margin": 1.5}}))
    real = P.code_digest
    with monkeypatch.context() as patch:
        patch.setattr(P, "code_digest", lambda k: "other" if k == "hr-training" else real(k))
        with pytest.raises(Blocked, match=r"differs from its protocol in \['code'\]"):
            P.verify_protocol(s)
        # Before the first fit the protocol may be frozen again; with a fit it may not.
        write_json(s.layout.fit_dir("spotiflow", 0) / "fit.json", {})
        with pytest.raises(Blocked, match="fits exist; use a new experiment_id"):
            P.freeze_protocol(s)
    film = s.layout.manifest / "film.parquet"
    pd.read_parquet(film).iloc[::-1].to_parquet(film)
    with pytest.raises(Blocked):
        P.verify_protocol(s)


@pytest.mark.parametrize(("path", "step"), [
    ("cache/train/inputs.npy", "inputs"), ("planes/meas.npy", "planes")])
def test_a_corrupt_cache_is_found_by_its_hash(s: HRStudy, path: str, step: str) -> None:
    assert P.altered(s) == []
    data = np.load(s.layout.root / path, mmap_mode="r+")
    data[(0,) * data.ndim] += 1
    data.flush()
    assert P.altered(s) == [step]


def test_an_edited_protocol_is_refused(s: HRStudy) -> None:
    path = s.layout.root / "protocol.json"
    record = read_json(path)
    write_json(path, record | {"study": {}})
    with pytest.raises(Blocked, match="missing or stale"):
        P.verify_protocol(s)
