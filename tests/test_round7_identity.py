"""Round 7: which simulations belong together, who may be opened, and what stops the run."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from round7_helpers import DEPTHS, Archive

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round7 import census as C
from bragg_spotiflow.round7 import integrity as I
from bragg_spotiflow.round7 import panels as P
from bragg_spotiflow.round7.guard import ClosedData, Guard, access_summary
from bragg_spotiflow.round7.sampler import Schedule
from bragg_spotiflow.round7.settings import Settings, code_digest, receipt
from bragg_spotiflow.round7.smoke import PARENTS, identifier


@pytest.fixture(scope="module")
def original(tmp_path_factory: pytest.TempPathFactory) -> Archive:
    return Archive.make(tmp_path_factory.mktemp("identity"))


@pytest.fixture
def archive(original: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Archive:
    return original.copy(tmp_path, monkeypatch)


def views_of(s: Settings) -> pd.DataFrame:
    return pd.read_parquet(s.layout.manifest / "views.parquet")


# -------------------------------------------------------------------------------------------------------- the census


def test_the_cohort_follows_the_row_id_and_the_cell_flag(archive: Archive) -> None:
    s = archive.settings()
    record = C.run_census(s, workers=2)
    v = views_of(s)
    assert record["blocked"] == [] and record["role_intersections"] == []
    # d1 and d1x share family, formula and material ID. Only the row_id tells their views apart.
    for name in ("d1", "d1x"):
        own = v[v["parent_uuid"] == identifier(name)]
        assert set(own["child_uuid"]) == {identifier(name), identifier(name, "Z", 0), identifier(name, "F", 0)}
        assert own["distorted"].eq(name == "d1x").all()
    assert (v.loc[v["family_id"] == "fam-d1", "mat_id"] == "mp-fam-d1").all()
    assert int((v["registry_candidates"] == 2).sum()) == 4
    allowed = pd.read_parquet(s.layout.manifest / "allowed_scan.parquet")
    assert set(allowed["role"]) == {"detector", "validation"}
    assert identifier("d1") in set(allowed["parent_uuid"]) and identifier("d1x") not in set(allowed["parent_uuid"])


def test_catalogued_uuid_objects_join_as_text(archive: Archive) -> None:
    raw = pd.read_pickle(archive.folder("U") / archive.config["data"]["rotation_catalog"])
    assert not isinstance(raw["uuid"].iloc[0], str)                       # as in the real catalog
    table = C.read_catalog(archive.folder("U") / archive.config["data"]["rotation_catalog"])
    assert isinstance(table["uuid"].iloc[0], str) and identifier("d0") in set(table["uuid"])


def test_a_misleading_table_index_is_ignored(archive: Archive) -> None:
    archive.edit_catalog(lambda t: t.set_axis(np.roll(t["row_id"].to_numpy(), 5), axis=0))
    s = archive.settings()
    C.run_census(s, workers=2)
    v = views_of(s).set_index("child_uuid")["parent_uuid"]
    assert all(v[identifier(p[0], "Z", 0)] == identifier(p[0]) for p in PARENTS)


def test_a_wrong_row_id_stops_the_run(archive: Archive) -> None:
    def swap(t: pd.DataFrame) -> pd.DataFrame:
        t = t.copy()
        t.loc[[str(u) == identifier("v0", "Z", 0) for u in t["uuid"]], "row_id"] = 100          # the row of d0
        return t

    archive.edit_catalog(swap)
    with pytest.raises(C.Blocked, match="differ from their parent"):
        C.run_census(archive.settings(), workers=2)


def test_a_view_without_one_angle_is_never_opened(archive: Archive) -> None:
    s = archive.settings()
    C.run_census(s, workers=2)
    v = views_of(s).set_index("child_uuid").loc[identifier("d0", "F", 1)]
    assert v["stacks"] == 2 and not v["complete"] and v["reason"] == "incomplete"
    allowed = pd.read_parquet(s.layout.manifest / "allowed_scan.parquet")
    assert identifier("d0", "F", 1) not in set(allowed["child_uuid"])


def test_an_extra_original_folder_is_counted_and_not_used(archive: Archive) -> None:
    s = archive.settings()
    record = C.run_census(s, workers=2)
    assert record["counts"]["extra_unrotated"] == 1 and identifier("extra") not in set(views_of(s)["child_uuid"])


def test_an_extra_folder_of_another_kind_stops_the_run(archive: Archive) -> None:
    path = archive.folder("Z") / identifier("extra") / archive.config["data"]["sidecar"]
    pd.read_pickle(path).assign(rotation_type="zone").to_pickle(path)
    with pytest.raises(C.Blocked, match="neither catalogued nor"):
        C.run_census(archive.settings(), workers=2)


def test_a_specimen_without_a_lattice_record_counts_as_distorted_and_stops(archive: Archive) -> None:
    path = archive.home / "lattice" / "lattice_scan.csv"
    table = pd.read_csv(path)
    table[table["uuid"] != identifier("v0")].to_csv(path, index=False)
    s = archive.settings()
    with pytest.raises(C.Blocked, match="no lattice record"):
        C.run_census(s, workers=2)
    parents = pd.read_parquet(s.layout.manifest / "parents.parquet").set_index("parent_uuid")
    assert parents.loc[identifier("v0"), "distorted"]
    assert receipt(s, "census") is None


def test_a_changed_lattice_audit_stops_the_run(archive: Archive) -> None:
    path = archive.home / "lattice" / "lattice_audit.csv"
    table = pd.read_csv(path)
    table.loc[table["uuid"] == identifier("d0"), "distorted"] = True
    table.to_csv(path, index=False)
    with pytest.raises(C.Blocked, match="disagrees with the lattice audit on 1"):
        C.run_census(archive.settings(), workers=2)


def test_a_changed_snapshot_needs_an_explained_difference(archive: Archive) -> None:
    expected = archive.config["census"]["expected"] | {"present_Z": 99}
    with pytest.raises(C.Blocked, match="present_Z: expected 99"):
        C.run_census(archive.settings(expected=expected), workers=2)
    found = sum(p[4] for p in PARENTS)
    C.run_census(archive.settings(expected=expected, accepted_differences={"present_Z": found}), workers=2)
    # Accepting one number does not accept another one.
    rows, problems = C.reconcile({"present_Z": 98}, {"present_Z": 99}, {"present_Z": found})
    assert problems and not rows[0]["accepted"]


def test_a_changed_archive_listing_stops_the_run(archive: Archive) -> None:
    next((archive.folder("F") / identifier("v1", "F", 1)).glob("*_training.h5")).unlink()
    with pytest.raises(C.Blocked, match="rotated_inventory"):
        C.run_census(archive.settings(), workers=2)


def test_an_identity_in_two_roles_is_found() -> None:
    views = pd.DataFrame({"root_key": "r", "child_uuid": ["a", "b"], "parent_uuid": ["a", "b"], "family_id": ["f", "g"],
                          "mat_id": ["m", "m"], "formula": ["X", "Y"], "composition": ["X", "Y"],
                          "xyz_sha256": ["1", "2"], "role": ["detector", "validation"]})
    stacks = pd.DataFrame({"root_key": "r", "child_uuid": ["a", "b"], "sim_id": ["1", "2"]})
    assert C.role_intersections(views, stacks).to_dict("records") == [{"key": "mat_id", "value": "m"}]


def test_the_transposed_cell_criterion() -> None:
    symmetric = np.array([[1.0, 2, 0], [2, 3, 1], [0, 1, 4]])
    shear = np.eye(3)
    shear[0, 1] = 1e-2                                       # M M' - M' M = diag(1e-4, -1e-4, 0)
    assert C.metric_change(np.stack([symmetric, np.eye(3)])).max() < 1e-15
    assert C.metric_change(shear[None])[0] == pytest.approx(1e-4, rel=1e-3)
    assert C.direction(2, 2, 0) == C.direction(1, 1, 0) and C.direction(1, -1, 0) != C.direction(1, 1, 0)


def test_the_upper_bound_needs_no_stack_and_covers_the_cohort(archive: Archive) -> None:
    s = archive.settings()
    bound = C.matched_upper_bound(s)
    assert bound["problems"] == [] and not s.layout.root.exists()
    # d1x has a distorted cell and v3 has no free view. The partial free view of d0 still counts here.
    assert bound["detector"] == {"parents": 2, "views": 8, "families": 2}
    assert bound["validation"] == {"parents": 3, "views": 11, "families": 3}


# ------------------------------------------------------------------------------------------------------- the only door


def test_closed_roles_cannot_enter_an_allow_list(tmp_path: Path) -> None:
    table = pd.DataFrame({"root_key": ["r"], "rel_path": ["a/x.h5"], "role": ["test"]})
    with pytest.raises(ClosedData, match="closed roles"):
        Guard({"r": tmp_path}, table, None)


def test_unlisted_paths_and_aliases_are_refused_before_they_are_opened(tmp_path: Path) -> None:
    for name in ("open", "closed"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.h5").write_text(name)
    os.symlink(tmp_path / "closed", tmp_path / "link")
    os.symlink(tmp_path / "closed" / "x.h5", tmp_path / "open" / "y.h5")
    listed = ["open/x.h5", "link/x.h5", "open/y.h5", "open/../closed/x.h5"]
    guard = Guard({"r": tmp_path}, pd.DataFrame({"root_key": "r", "rel_path": listed, "role": "detector"}),
                  tmp_path / "ledger")
    assert guard.path("r", "open/x.h5", "test").read_text() == "open"
    for alias in listed[1:]:
        with pytest.raises(ClosedData, match="alias"):
            guard.path("r", alias, "test")
    for unknown in ("closed/x.h5", "open//x.h5"):
        with pytest.raises(ClosedData, match="not on the allow-list"):
            guard.path("r", unknown, "test")
    assert access_summary(tmp_path / "ledger")["files"] == 1                    # refused reads are not in the ledger


def test_a_changed_allow_list_is_refused(archive: Archive) -> None:
    s = archive.settings()
    with pytest.raises(ClosedData, match="run the census step first"):
        Guard.load(s, "scan")
    C.run_census(s, workers=2)
    Guard.load(s, "scan")
    path = s.layout.manifest / "allowed_scan.parquet"
    table = pd.read_parquet(path)
    C.write_table(path, pd.concat([table, table.tail(1).assign(rel_path="other/x.h5")]))
    with pytest.raises(ClosedData, match="no valid allow-list"):
        Guard.load(s, "scan")


def test_workers_refuse_a_closed_stack_and_stop_the_parent(archive: Archive) -> None:
    s = archive.settings()
    C.run_census(s, workers=2)
    allowed = pd.read_parquet(s.layout.manifest / "allowed_scan.parquet")
    child = identifier("t0")
    sims = sorted(p.name for p in (archive.folder("U") / child).glob("*.h5"))
    wrong = allowed.head(3).assign(root_key="unrotated_main", child_uuid=child, rel_path=[f"{child}/{x}" for x in sims])
    with pytest.raises(ClosedData, match="not on the allow-list"):
        I.scan_views(s, wrong, 2)
    assert access_summary(s.layout.accounting / "access")["files"] == 0
    good = I.scan_views(s, allowed[allowed["parent_uuid"] == identifier("v2")], 2)
    assert (good["views"]["reasons"] == "").all()
    assert access_summary(s.layout.accounting / "access")["roles"] == ["validation"]


def test_no_module_but_the_guard_opens_a_stack() -> None:
    source = Path(C.__file__).parent
    users = {p.name for p in source.glob("*.py") if "h5py" in p.read_text()}
    assert users == {"guard.py", "smoke.py"}                                 # smoke.py only writes synthetic stacks


# --------------------------------------------------------------------------------------- technical checks and copies


def test_the_integrity_step_keeps_the_good_views(archive: Archive) -> None:
    s = archive.settings()
    C.run_census(s, workers=2)
    record = I.run_integrity(s, workers=4)
    assert record["eligible"] == record["scanned"] and record["changed_original_planes"] == 0
    assert record["cutoffs"]["shift_px"] == 0.5 and record["conflicts"] == 0
    # The receipt vouches for the step; a second call reads nothing again.
    before = access_summary(s.layout.accounting / "access")
    I.run_integrity(s, workers=4)
    assert before == access_summary(s.layout.accounting / "access")


def planes_of(rows: list[tuple[str, str, str, str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows: view, kind, role, digest of the measured plane, digest of the label plane."""
    t = pd.DataFrame(rows, columns=["child_uuid", "kind", "role", "meas_digest", "pots_digest"])
    t = t.assign(root_key="r", alpha_mrad=1, depth_index=0)
    return t.drop(columns=["kind", "role"]), t[["root_key", "child_uuid", "kind", "role"]].drop_duplicates()


def test_copies_keep_one_view_and_conflicts_keep_none() -> None:
    planes, views = planes_of([("c", "U", "detector", "same", "l"), ("a", "Z", "detector", "same", "l"),
                               ("b", "F", "detector", "other", "l"),
                               ("d", "Z", "detector", "twice", "l1"), ("e", "Z", "detector", "twice", "l2"),
                               ("f", "Z", "detector", "roles", "l"), ("g", "Z", "validation", "roles", "l")])
    out = I.resolve_duplicates(planes, views).set_index("child_uuid")
    assert out["outcome"].to_dict() == {"a": "duplicate", "d": "conflict", "e": "conflict", "f": "conflict",
                                        "g": "conflict"}
    assert out.loc["a", "copy_of"] == "r/c"                                  # the original view stays
    planes, views = planes_of([("a", "Z", "detector", "1", "l"), ("b", "F", "detector", "2", "l")])
    assert I.resolve_duplicates(planes, views).empty


def test_a_stack_with_a_technical_fault_is_named(archive: Archive) -> None:
    from bragg_spotiflow.round7.smoke import synthetic_view, write_stack

    s = archive.settings()
    C.run_census(s, workers=2)
    child = identifier("d0", "Z", 1)
    meas, pots = synthetic_view(3, DEPTHS)[2]
    target = next(p for p in sorted((archive.folder("Z") / child).glob("*.h5")) if identifier(child, 2) in p.name)
    faults = {"not finite": (np.where(meas > 0.5 * meas.max(), np.nan, meas), 2), "negative": (meas - 1, 2),
              "size of another angle": (meas, 4), "same measured plane": (np.repeat(meas[:, :, :1], DEPTHS, 2), 2)}
    allowed = pd.read_parquet(s.layout.manifest / "allowed_scan.parquet")
    for text, (values, angle) in faults.items():
        target.unlink()                                                     # the stacks are hard links
        write_stack(target, values.astype(np.float32), pots, angle)
        scan = I.scan_views(s, allowed[allowed["child_uuid"] == child], 1)
        assert text in scan["views"]["reasons"].iloc[0]
    target.unlink()
    target.write_text("broken")
    assert "unreadable" in I.scan_views(s, allowed[allowed["child_uuid"] == child], 1)["views"]["reasons"].iloc[0]


def test_two_broken_views_are_no_copies_of_each_other(archive: Archive) -> None:
    from bragg_spotiflow.round7.smoke import synthetic_view, write_stack

    archive.config["integrity"]["pilot_failures"] = 1.0                      # the pilot of this archive is tiny
    s = archive.settings()
    C.run_census(s, workers=2)
    broken = {identifier("d0", "Z", 1), identifier("v0", "Z", 1)}
    for seed, child in enumerate(sorted(broken), start=100):
        meas, pots = synthetic_view(seed, DEPTHS)[2]
        meas[:, :, 0] = 0
        target = archive.folder("Z") / child / f"{identifier(child, 2)}_training.h5"
        target.unlink()                                                     # the stacks are hard links
        write_stack(target, meas, pots, 2)
    record = I.run_integrity(s, workers=4)
    # Their empty planes are equal, in two roles and with different labels, but both views are out already.
    assert {q["child_uuid"] for q in record["quarantined"]} == broken
    assert all(q["technical"] == "technical" and "empty measured plane" in q["reasons"] for q in record["quarantined"])
    assert record["conflicts"] == 0 and record["duplicate_views"] == 0


def test_registration_finds_a_shifted_label_plane() -> None:
    from bragg_spotiflow.round7.smoke import synthetic_view

    pots = synthetic_view(5, 1)
    first, second = (np.ascontiguousarray(pots[a][1][:, :, 0]) for a in (1, 2))
    cfg = {"margin_px": 3, "strong_peaks": 40, "min_peaks": 8}
    region = I.common_region(3)
    for shift in (0, 2):
        moved = np.roll(second, shift, axis=1)
        r = I.register_pair(first, moved, [I.strong_peaks(p, region, 80) for p in (first, moved)], cfg)
        assert r["assessed"] and r["shift_col"] == pytest.approx(shift, abs=0.05)
        assert abs(r["shift_row"]) < 0.05 and r["displacement_px"] == pytest.approx(shift, abs=0.1)


# --------------------------------------------------------------------------------------------------- choice and frames


def eligible() -> pd.DataFrame:
    rows = [("p", "U", "u0"), ("p", "Z", "z0"), ("p", "Z", "z1"), ("p", "F", "f0"), ("q", "U", "u1"), ("q", "Z", "z2")]
    return pd.DataFrame(rows, columns=["parent_uuid", "kind", "child_uuid"]).assign(role="validation", root_key="r")


def test_one_view_per_kind_and_no_replacement() -> None:
    v = P.choose_views(eligible(), "r7-view-v1")
    again = P.choose_views(eligible().sample(frac=1, random_state=3), "r7-view-v1")
    assert v.equals(again)                                                   # the order of the input does not matter
    assert v[v["parent_uuid"] == "q"]["panel"].tolist() == ["unmatched"] * 2
    assert v[v["parent_uuid"] == "p"]["panel"].value_counts().to_dict() == {"primary": 3, "additional": 1}
    first = min(("z0", "z1"), key=lambda c: I.stable_key("r7-view-v1", "p", "Z", c))
    assert v[(v["panel"] == "primary") & (v["kind"] == "Z")]["child_uuid"].tolist() == [first]
    with pytest.raises(C.Blocked, match="two original views"):
        P.choose_views(pd.concat([eligible(), eligible().head(1).assign(child_uuid="u9")]), "x")


def test_the_eligibility_figure_ends_with_the_views_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bragg_spotiflow.round7 import figures as F

    reasons = ["", "", "catalog_only", "incomplete", "identity_conflict", "distorted_parent", "technical",
               "registration", "duplicate", "conflict", "label_failure", "unmatched_parent", "extra_training_view"]
    final = pd.DataFrame([{"role": role, "system": "cubic", "kind": kind, "family_id": "f", "parent_uuid": "p",
                           "child_uuid": f"{role}-{kind}-{i}", "stacks": 3, "complete": True, "reasons": r}
                          for role in ("detector", "validation") for kind in "UZF" for i, r in enumerate(reasons)])
    last = []
    monkeypatch.setattr(F, "save", lambda fig, path: last.extend(ax.texts[-1].get_text() for ax in fig.axes))
    F.eligibility(tmp_path / "eligibility.png", P.final_attrition(final, 25))
    assert last == ["2"] * 6                                                 # one view failed at every single step


def test_two_descendants_at_one_depth_stay_apart(archive: Archive) -> None:
    s = archive.settings()
    C.run_census(s, workers=2)
    I.run_integrity(s, workers=4)
    m = s.layout.manifest
    chosen = P.choose_views(pd.read_parquet(m / "integrity.parquet").query("technical == ''").merge(
        views_of(s)[["child_uuid", "system", "formula"]], on="child_uuid"), "r7-view-v1")
    frames = {p: P.part_frames(chosen, pd.read_parquet(m / "allowed_eligible.parquet"),
                               pd.read_parquet(m / "planes.parquet"), p, DEPTHS) for p in P.PARTS}
    every = pd.concat(frames.values())
    assert not every["frame_id"].duplicated().any()
    assert set(frames["train"]["parent_uuid"]) == {identifier("d0"), identifier("d1")}
    # v0 has two zone views: one is primary, the other one is scored later. They share material, depth and angle.
    zones = every[(every["parent_uuid"] == identifier("v0")) & (every["kind"] == "Z")]
    assert zones.groupby(["depth_index", "alpha_mrad"])["child_uuid"].nunique().eq(2).all()
    twice = pd.concat([frames["train"], frames["train"].query("kind == 'Z'").head(1)])
    with pytest.raises(C.Blocked, match="two views of one kind"):
        Schedule(pd.DataFrame({"parent_uuid": [], "depth_index": [], "phase": []}), twice, {}, "x")


def test_receipts_follow_code_data_and_configuration(archive: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    s = archive.settings()
    C.run_census(s, workers=2)
    assert receipt(s, "census", hashes=True) is not None
    changed = archive.settings(metric_tolerance=2e-6)
    assert receipt(changed, "census") is None
    path = s.layout.manifest / "views.parquet"
    content = path.read_bytes()
    path.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))                # same size, other content
    assert receipt(s, "census") is not None and receipt(s, "census", hashes=True) is None
    path.write_bytes(content)
    monkeypatch.setattr("bragg_spotiflow.round7.settings.code_digest", lambda step: "other")
    assert receipt(s, "census") is None and code_digest("census") != "other"
    assert read_json(s.layout.stages / "census.json")["name"] == "census"
