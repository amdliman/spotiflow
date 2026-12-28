"""Which simulations exist, whose descendants they are and which may be used. Reads metadata only, never HDF5.

A *view* is one simulated orientation (one ``uuid`` folder with a 1, a 2 and a 4 mrad stack) and belongs to one
original (unrotated) *parent*. A view is linked to its parent by the catalog **column** ``row_id``; the parent decides
its family and role. Every view of a parent whose legacy cell was distorted by the transposed lattice is excluded.
That is a precaution: it neither shows that an excluded view is wrong nor that a kept one is right.

.. code-block:: python

    record = run_census(s, workers=16)
    record["blocked"]        # [] if everything agrees with the audited snapshot
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import frame_table_sha256, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS, reduced_composition
from bragg_spotiflow.round7.guard import COLUMNS as ALLOWED_COLUMNS
from bragg_spotiflow.round7.settings import KIND_NAMES, NAMESPACE, Settings, receipt, write_receipt

ANGLES = (1, 2, 4)
UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
IDENTITY = ("mat_id", "pretty_formula", "full_formula", "space_group_number", "space_group_symbol",
            "space_group_system")
# Keys that may occur in one role only. The families were built so that none of them connects two roles.
LINKS = ("family_id", "parent_uuid", "child_uuid", "mat_id", "formula", "composition", "xyz_sha256")
ROLES = ("detector", "head", "validation", "test", "withheld")


class Blocked(RuntimeError):
    """The cohort differs from the audited snapshot without an explanation; nothing may be trained."""


def write_table(path: Path, table: pd.DataFrame) -> Path:
    """Write a table atomically as compressed parquet.

    .. code-block:: python

        write_table(s.layout.manifest / "views.parquet", views)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    table.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------


def read_catalog(path: Path) -> pd.DataFrame:
    """A trusted local pickle with ``uuid`` as text. It is stored as ``uuid.UUID``, which never matches text in a join.

    .. code-block:: python

        read_catalog(path)["uuid"].iloc[0]        # '003a8d21-79d0-47bc-8865-30a20b06b8e3'
    """
    table = pd.read_pickle(path)
    table["uuid"] = [str(u) for u in table["uuid"]]
    if not table["uuid"].map(lambda u: bool(UUID.fullmatch(u))).all():
        raise Blocked(f"{path.name} holds identifiers that are no UUIDs")
    return table


def metric_change(cells: np.ndarray) -> np.ndarray:
    """Relative change of the cell metric when a lattice matrix (rows are the vectors) is used transposed.

    Lengths and angles of ``M`` follow from ``M M'``, those of the transposed cell from ``M' M``. Zero means that the
    transpose only turned the crystal. Same definition as ``18_GenerateData/lattice_audit/metric_scan.py``.

    .. code-block:: python

        metric_change(np.eye(3)[None])       # [0.]
    """
    m = np.asarray(cells, np.float64)
    g, written = m @ m.transpose(0, 2, 1), m.transpose(0, 2, 1) @ m
    return np.abs(g - written).max(axis=(1, 2)) / np.abs(g).max(axis=(1, 2))


def parent_table(s: Settings) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """One row per original specimen: family, frozen role, cell change and flag; the checks; and the blockers.

    The role is that of the saved split and saved inner assignment. Neither is computed again: running the inner split
    on fewer families would change roles.

    .. code-block:: python

        parents, checks, problems = parent_table(s)
        parents.groupby("role")["distorted"].sum()
    """
    d, problems, checks = s.r7["data"], [], {}
    root = s.root("unrotated_main")
    catalog = read_catalog(root / d["rotation_catalog"])
    original = catalog[catalog["rotation_type"] == "unrotated"]
    simulations, own = read_catalog(root / d["simulation_catalog"]), read_catalog(root / d["unrotated_catalog"])
    if original["uuid"].duplicated().any() or original["row_id"].duplicated().any():
        problems.append("an original specimen or its row_id occurs twice in the rotation catalog")
    parents = pd.DataFrame({
        "parent_uuid": original["uuid"].to_numpy(), "row_id": original["row_id"].to_numpy(np.int64),
        "mat_id": original["mat_id"].astype(str).to_numpy(),
        "formula": original["pretty_formula"].astype(str).to_numpy(),
        "composition": [reduced_composition(z) for z in original["atomic_numbers"]],
        "system": original["space_group_system"].astype(str).to_numpy()})
    # The two other catalogs of the original archive must describe the same crystals under the same UUID.
    reference = _identity(original)
    for name, table in (("simulation", simulations), ("unrotated", own)):
        other = _identity(table).drop_duplicates()
        same = reference.merge(other, on="uuid", how="outer", suffixes=("", "_other"), indicator=True)
        wrong = (same["_merge"] != "both") | np.logical_or.reduce(
            [same[c].to_numpy() != same[f"{c}_other"].to_numpy() for c in reference.columns if c != "uuid"])
        checks[f"{name}_catalog_differences"] = int(wrong.sum())
        if wrong.any() or len(other) != len(reference):
            problems.append(f"the {name} catalog disagrees with the rotation catalog on {int(wrong.sum())} specimens")

    families = pd.read_csv(s.layout.source / "audit" / "families.csv", dtype=str)
    inner = pd.read_csv(s.layout.root.parent / "sf-bragg-round6" / "inner_split.csv", dtype=str)
    earlier = pd.read_csv(s.layout.round5 / "inner_split.csv", dtype=str)
    if not inner.equals(earlier):
        problems.append("the inner splits of Rounds 5 and 6 differ")
    joined = parents.merge(families[["uuid", "family_id", "split", "xyz_sha256"]], left_on="parent_uuid",
                           right_on="uuid", how="outer", validate="one_to_one", indicator=True)
    if (joined["_merge"] != "both").any():
        problems.append(f"{int((joined['_merge'] != 'both').sum())} specimens are missing from the family table or "
                        "the catalog")
    joined = joined[joined["_merge"] == "both"].drop(columns=["_merge", "uuid"])
    joined = joined.merge(inner[["family_id", "group"]], on="family_id", how="left", validate="many_to_one")
    joined["role"] = joined["group"].where(joined["split"] == "train", joined["split"])
    if joined["role"].isna().any() or not set(joined["role"]) <= set(ROLES):
        problems.append("some families have no frozen role")
    parents = joined.drop(columns=["group"]).sort_values("parent_uuid", ignore_index=True)

    cells = pd.read_csv(s.layout.lattice / "lattice_scan.csv").set_index("uuid")
    audit = pd.read_csv(s.layout.lattice / "lattice_audit.csv").set_index("uuid")
    if set(cells.index) != set(parents["parent_uuid"]) or set(audit.index) != set(parents["parent_uuid"]):
        problems.append("the lattice audit does not cover exactly the original specimens")
    cells, audit = cells.reindex(parents["parent_uuid"]), audit.reindex(parents["parent_uuid"])
    change = metric_change(cells[[f"M{i}{k}" for i in range(3) for k in range(3)]].to_numpy(float).reshape(-1, 3, 3))
    parents["metric_change"], parents["distorted"] = change, change > float(s.r7["census"]["metric_tolerance"])
    parents["system_changed"] = audit["system_changed"].astype(bool).to_numpy()
    unknown = ~np.isfinite(change)
    if unknown.any():
        problems.append(f"{int(unknown.sum())} specimens have no lattice record")
        parents.loc[unknown, "distorted"] = True
    differs = parents["distorted"].to_numpy() != audit["distorted"].astype(bool).to_numpy()
    if differs.any():
        problems.append(f"the recomputed cell criterion disagrees with the lattice audit on {int(differs.sum())} "
                        "parents")
    clean, flagged = change[~parents["distorted"]], change[parents["distorted"]]
    checks |= {"flag_disagreements": int(differs.sum()),
               "largest_kept_metric_change": float(clean.max()) if len(clean) else None,
               "smallest_flagged_metric_change": float(flagged.min()) if len(flagged) else None,
               "flagged_with_other_system": int((parents["distorted"] & parents["system_changed"]).sum())}
    return parents, checks, problems


def _identity(table: pd.DataFrame) -> pd.DataFrame:
    out = table[["uuid", "row_id", *IDENTITY]].astype(str)
    return out.assign(atomic_numbers=[",".join(map(str, z)) for z in table["atomic_numbers"]])


def direction(u: float, v: float, w: float) -> str:
    """A zone direction divided by the common divisor of its indices, so that [220] and [110] agree.

    .. code-block:: python

        direction(2, 2, 0)       # '1 1 0'
    """
    if not np.isfinite([u, v, w]).all():
        return ""
    whole = [int(x) for x in (u, v, w)]
    divisor = math.gcd(*whole) or 1
    return " ".join(str(x // divisor) for x in whole)


# ---------------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------------


def list_archive(root: Path, threads: int = 8) -> dict[str, list[tuple[str, int]]]:
    """Names and sizes of the files in every UUID folder of one archive. Locks and other folders are ignored.

    .. code-block:: python

        list_archive(s.root("rotated_main"))["<uuid>"]        # [('<sim_id>_training.h5', 19933336), ...]
    """
    names = sorted(e.name for e in os.scandir(root) if UUID.fullmatch(e.name) and e.is_dir(follow_symlinks=False))

    def files(name: str) -> list[tuple[str, int]]:
        return sorted((e.name, e.stat(follow_symlinks=False).st_size) for e in os.scandir(root / name)
                      if e.is_file(follow_symlinks=False) and not e.name.endswith(".lock"))

    with ThreadPoolExecutor(threads) as pool:
        return dict(zip(names, pool.map(files, names), strict=True))


def inventory_sha256(listing: Mapping[str, Sequence[tuple[str, int]]]) -> str:
    """The listing fingerprint of the dataset audit: ``<uuid>/<file>\\t<bytes>\\n`` in sorted order.

    .. code-block:: python

        inventory_sha256(list_archive(root))[:12]
    """
    h = hashlib.sha256()
    for name in sorted(listing):
        for file, size in sorted(listing[name]):
            h.update(f"{name}/{file}\t{size}\n".encode())
    return h.hexdigest()


def read_sidecar(path: str) -> list[dict[str, Any]]:
    """The simulations of one folder: ``sim_id`` (the index of its table), angle, historical output name and recipe.

    .. code-block:: python

        read_sidecar(".../<uuid>/simulation_dataframe.pkl")[0]["alpha_mrad"]
    """
    try:
        table = pd.read_pickle(path)
    except Exception as exc:                       # an unreadable table makes the view incomplete, not the census fail
        return [{"folder": Path(path).parent.name, "error": f"{type(exc).__name__}: {exc}"}]
    rows = []
    for sim_id, r in zip(table.index, table.to_dict("records"), strict=True):
        rows.append({"folder": Path(path).parent.name, "sim_id": str(sim_id), "uuid": str(r["uuid"]),
                     "row_id": int(r["row_id"]), "rotation_type": str(r["rotation_type"]), "mat_id": str(r["mat_id"]),
                     "alpha_mrad": int(r["probeSemiangle"]), "alpha_beam_max": int(r["alphaBeamMax"]),
                     "output": str(r["filenameOutput"]), "error": "",
                     **{k: str(r[k]) for k in ("E0", "probeDefocus", "numFP", "sliceThickness", "numSlices", "potBound",
                                               "no_pixels", "cell_size", "realspacePixelSizeX", "realspacePixelSizeY",
                                               "algorithm", "simulation_program")}})
    return rows


def recipe_ok(row: Mapping[str, Any], recipe: Mapping[str, Any], beam_max: Mapping[int, int]) -> bool:
    """Whether a simulation has the nominal recipe. ``alphaBeamMax`` must fit the angle but never defines it.

    .. code-block:: python

        recipe_ok(rows[0], s.v2["data"]["recipe"], {1: 2, 2: 4, 4: 8})
    """
    nominal = {k: str(v) for k, v in recipe.items() if k != "rotation_type"}
    nominal |= {"potBound": "2", "no_pixels": "[512 512]", "cell_size": "[50, 50, 500]", "algorithm": "multislice",
                "realspacePixelSizeX": "0.09765625", "realspacePixelSizeY": "0.09765625",
                "simulation_program": "pyprismatic"}
    text = {k: str(row[k]).replace(",", "") for k in nominal}
    return text == {k: v.replace(",", "") for k, v in nominal.items()} and \
        beam_max.get(row["alpha_mrad"]) == row["alpha_beam_max"]


# ---------------------------------------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------------------------------------


def view_table(s: Settings, parents: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    """One row per catalogued view, U included as a view of itself, with its parent and the registry check.

    .. code-block:: python

        views, checks, problems = view_table(s, parents)
    """
    problems: list[str] = []
    d = s.r7["data"]
    catalog = read_catalog(s.root("unrotated_main") / d["rotation_catalog"])
    if catalog["uuid"].duplicated().any():
        problems.append("a UUID occurs twice in the rotation catalog")
    kinds = {v if k != "U" else "unrotated": k for k, v in KIND_NAMES.items()}
    if not set(catalog["rotation_type"]) <= set(kinds):
        problems.append(f"unknown rotation types {sorted(set(catalog['rotation_type']) - set(kinds))}")
    column = parents.set_index("row_id")["parent_uuid"]
    parent = catalog["row_id"].map(column)                  # the catalog column, never the index of the table
    if parent.isna().any():
        problems.append(f"{int(parent.isna().sum())} views have no original specimen with their row_id")
    identity = _identity(catalog).drop(columns="uuid")
    reference = identity[(catalog["rotation_type"] == "unrotated").to_numpy()]
    reference = reference.set_index(catalog.loc[catalog["rotation_type"] == "unrotated", "uuid"])
    expected = reference.reindex(parent)
    agrees = (identity.to_numpy() == expected.to_numpy()).all(axis=1)
    if not agrees.all():
        problems.append(f"{int((~agrees).sum())} views differ from their parent in material, formula or space group")
    seed = np.where(catalog["rotation_type"] == "zone", catalog["rotation_seed"], catalog["seed"])
    views = pd.DataFrame({
        "child_uuid": catalog["uuid"].to_numpy(), "kind": catalog["rotation_type"].map(kinds).to_numpy(),
        "parent_uuid": parent.to_numpy(), "row_id": catalog["row_id"].to_numpy(np.int64),
        **{c: pd.to_numeric(catalog[c], errors="coerce").to_numpy(float) for c in ("u", "v", "w", "theta_1", "phi",
                                                                                 "theta_2")},
        "orientation_seed": pd.to_numeric(pd.Series(seed), errors="coerce").to_numpy(float), "identity_ok": agrees})
    views["direction"] = [direction(*r) for r in views[["u", "v", "w"]].to_numpy()]
    views["root_key"] = views["kind"].map(NAMESPACE)
    keep = ["parent_uuid", "family_id", "role", "system", "mat_id", "formula", "composition", "xyz_sha256",
            "metric_change", "distorted"]
    views = views.merge(parents[keep], on="parent_uuid", how="left", validate="many_to_one")

    # The registry joins on the material, so a view can have two candidates; the row-based parent must be one of them.
    registry = pd.read_csv(s.layout.base / d["registry"], dtype=str)
    registry = registry[registry["kind"] == "orientation"].set_index("entity")["parent_uuid"].fillna("")
    rotated = views["kind"] != "U"
    candidates = views["child_uuid"].map(registry)
    missing = rotated & candidates.isna()
    listed = np.array([isinstance(c, str) and p in c.split(";")
                       for c, p in zip(candidates, views["parent_uuid"], strict=True)])
    views["registry_candidates"] = [len(c.split(";")) if isinstance(c, str) else 0 for c in candidates]
    wrong = rotated & ~missing & ~listed
    if wrong.any() or missing.any() or len(registry) != int(rotated.sum()):
        problems.append(f"registry: {int(missing.sum())} views absent, {int(wrong.sum())} without their parent among "
                        "the candidates")
    checks = {"views_with_two_candidates": int((views["registry_candidates"] == 2).sum()),
              "views_checked_with_registry": int((rotated & ~missing).sum())}
    return views, checks, problems


def stack_table(s: Settings, views: pd.DataFrame, listings: Mapping[str, Mapping[str, Sequence[tuple[str, int]]]],
                workers: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """One row per simulation of a present view, the views with their completeness, and the blockers.

    A view is complete with exactly three stacks at 1, 2 and 4 mrad, each named by the sidecar table and by the
    historical output path, and with the nominal recipe. File names never decide a role.

    .. code-block:: python

        stacks, views, problems = stack_table(s, views, listings, workers=16)
    """
    d = s.r7["data"]
    beam_max = {int(k): int(v) for k, v in d["alpha_beam_max"].items()}
    present = [c in listings[r] for c, r in zip(views["child_uuid"], views["root_key"], strict=True)]
    views = views.assign(present=present)
    folders = views[views["present"]]
    paths = [str(s.root(r) / c / d["sidecar"]) for c, r in zip(folders["child_uuid"], folders["root_key"], strict=True)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            tables = list(pool.map(read_sidecar, paths, chunksize=64))
    else:
        tables = [read_sidecar(p) for p in paths]
    rows, notes = [], {}
    for view, table in zip(folders.itertuples(), tables, strict=True):
        files = dict(listings[view.root_key][view.child_uuid])
        note = [r["error"] for r in table if r["error"]]
        for r in table:
            if r["error"]:
                continue
            file = f"{r['sim_id']}_training.h5"
            named = r["output"] == f"/data/{view.child_uuid}/{r['sim_id']}_prismatic.h5"
            own = r["uuid"] == view.child_uuid and r["row_id"] == view.row_id and r["mat_id"] == view.mat_id \
                and r["rotation_type"] == ("unrotated" if view.kind == "U" else KIND_NAMES[view.kind])
            nominal = recipe_ok(r, s.v2["data"]["recipe"], beam_max)
            rows.append({"root_key": view.root_key, "child_uuid": view.child_uuid, "sim_id": r["sim_id"],
                         "alpha_mrad": r["alpha_mrad"], "rel_path": f"{view.child_uuid}/{file}",
                         "file_present": file in files, "bytes": files.pop(file, 0), "sidecar_ok": named and own,
                         "recipe_ok": nominal})
            if not (named and own):
                note.append(f"{r['sim_id']}: the sidecar table names another view")
            if not nominal:
                note.append(f"{r['sim_id']}: recipe differs from the nominal one")
        extra = [f for f in files if f.endswith("_training.h5")]
        if extra:
            note.append(f"{len(extra)} stacks are not in the sidecar table")
        notes[view.child_uuid, view.root_key] = "; ".join(note)
    stacks = pd.DataFrame(rows)
    problems = []
    if stacks["sim_id"].duplicated().any():
        problems.append(f"{int(stacks['sim_id'].duplicated().sum())} simulation IDs occur in two views")
    good = stacks[stacks["file_present"] & stacks["sidecar_ok"] & stacks["recipe_ok"]]
    angles = good.groupby(["root_key", "child_uuid"])["alpha_mrad"].agg(lambda a: tuple(sorted(a)))
    keys = list(zip(views["root_key"], views["child_uuid"], strict=True))
    views["stacks"] = pd.Series(keys).map(stacks[stacks["file_present"]].groupby(["root_key", "child_uuid"]).size()
                                          .to_dict()).fillna(0).astype(int).to_numpy()
    views["note"] = [notes.get((c, r), "") for r, c in keys]
    views["complete"] = [angles.get(k) == ANGLES and not notes[k[1], k[0]] for k in keys]
    return stacks, views, problems


# Why a view is not used, in the order in which the reasons are applied. The first one counts in the attrition table.
REASONS = ("catalog_only", "incomplete", "identity_conflict", "distorted_parent", "closed_role", "reserved_role")


def first_reasons(views: pd.DataFrame, open_roles: Sequence[str]) -> list[str]:
    """All reasons that keep each view from being opened, joined in the order of :data:`REASONS`; empty if none.

    .. code-block:: python

        first_reasons(views, ["detector", "validation"])[0]        # 'distorted_parent;closed_role'
    """
    tests = {"catalog_only": ~views["present"], "incomplete": views["present"] & ~views["complete"],
             "identity_conflict": ~views["identity_ok"] | views["role"].isna(),
             "distorted_parent": views["distorted"].astype("boolean").fillna(True).astype(bool),
             "closed_role": views["role"].isin(["test", "withheld"]) & ~views["role"].isin(open_roles),
             "reserved_role": (views["role"] == "head") & ~views["role"].isin(open_roles)}
    table = np.column_stack([tests[r].to_numpy(bool) for r in REASONS])
    return [";".join(r for r, hit in zip(REASONS, row, strict=True) if hit) for row in table]


def attrition(views: pd.DataFrame, reason: str = "reason", depths: int = 25) -> pd.DataFrame:
    """Views, parents, families, stacks, label triplets and frames per role, crystal system, kind and first reason.

    ``reason`` names the column with the semicolon-separated reasons; an empty text counts as ``kept``. Unique totals
    over all systems and kinds appear with ``all``, because a family can hold more than one system.

    .. code-block:: python

        attrition(views).query("role == 'detector' and system == 'all'")
    """
    v = views.assign(outcome=[t.split(";")[0] or "kept" for t in views[reason]])
    v["triplets"] = np.where(v["complete"], depths, 0)
    v["frames"] = v["stacks"] * depths
    parts = []
    for system in ("all", None):
        for kind in ("all", None):
            t = v.assign(**({"system": "all"} if system else {}), **({"kind": "all"} if kind else {}))
            for outcome in ("before", None):
                part = t.assign(**({"outcome": "before"} if outcome else {}))
                parts.append(part.groupby(["role", "system", "kind", "outcome"], as_index=False).agg(
                    families=("family_id", "nunique"), parents=("parent_uuid", "nunique"), views=("child_uuid", "size"),
                    stacks=("stacks", "sum"), triplets=("triplets", "sum"), frames=("frames", "sum")))
    return pd.concat(parts, ignore_index=True).sort_values(["role", "system", "kind", "outcome"], ignore_index=True)


def role_intersections(views: pd.DataFrame, stacks: pd.DataFrame) -> pd.DataFrame:
    """Values of every identity key that occur in more than one role; an empty table is required.

    .. code-block:: python

        assert role_intersections(views, stacks).empty
    """
    rows = []
    table = views.merge(stacks[["root_key", "child_uuid", "sim_id"]], on=["root_key", "child_uuid"], how="left")
    for key in (*LINKS, "sim_id"):
        n = table.dropna(subset=[key, "role"]).groupby(key)["role"].nunique()
        rows += [{"key": key, "value": str(v)} for v in n.index[n > 1]]
    return pd.DataFrame(rows, columns=["key", "value"])


def reconcile(observed: Mapping[str, int | str], expected: Mapping[str, int | str], accepted: Mapping[str, Any]
              ) -> tuple[list[dict[str, Any]], list[str]]:
    """Observed against audited numbers and fingerprints. A difference blocks training unless the PI accepted it.

    .. code-block:: python

        rows, problems = reconcile({"parents": 999}, {"parents": 1000}, {})
    """
    rows, problems = [], []
    for name, want in expected.items():
        have = observed.get(name)
        agrees = have == want
        explained = not agrees and name in accepted and accepted[name] == have
        rows.append({"check": name, "expected": want, "observed": have, "agrees": agrees, "accepted": explained})
        if not agrees and not explained:
            problems.append(f"{name}: expected {want}, found {have}")
    return rows, problems


# ---------------------------------------------------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------------------------------------------------


def split_fingerprints(s: Settings) -> tuple[dict[str, str], list[str]]:
    """Recomputed digests of the frozen frame manifest and split, compared with the family table.

    .. code-block:: python

        split_fingerprints(s)[0]["split"][:12]
    """
    frames = pd.read_parquet(s.layout.manifest_path, columns=[*MANIFEST_HASH_COLUMNS])
    record = read_json(s.layout.split_record)
    problems = []
    digest = frame_table_sha256(frames, MANIFEST_HASH_COLUMNS)
    if digest != record["split_sha256"]:
        problems.append("the frozen manifest does not have the digest of its split record")
    families = pd.read_csv(s.layout.source / "audit" / "families.csv", dtype=str)[["uuid", "family_id", "split"]]
    used = frames[["uuid", "family_id", "split"]].drop_duplicates()
    if len(used.merge(families, on=["uuid", "family_id", "split"])) != len(used) or used["uuid"].duplicated().any():
        problems.append("the frozen manifest and the family table disagree")
    return {"split": digest, "manifest": record["manifest_sha256"]}, problems


def cohort_counts(parents: pd.DataFrame, views: pd.DataFrame, extra_unrotated: int) -> dict[str, int]:
    """The numbers of the audit's reconciliation table.

    .. code-block:: python

        cohort_counts(parents, views, 103)["clean_parents"]
    """
    z, f = views["kind"] == "Z", views["kind"] == "F"
    flagged = views["distorted"].astype("boolean").fillna(True).astype(bool)
    whole = views["complete"] & (z | f)
    out = {"parents": len(parents), "families": parents["family_id"].nunique()}
    out |= {f"families_{r}": int(parents.loc[parents["role"] == r, "family_id"].nunique()) for r in ROLES}
    out |= {"present_Z": int((views["present"] & z).sum()), "present_F": int((views["present"] & f).sum()),
            "complete_Z": int((whole & z).sum()), "complete_F": int((whole & f).sum()),
            "extra_unrotated": extra_unrotated, "partial_rotated": int((views["present"] & (z | f) & ~whole).sum()),
            "flagged_parents": int(parents["distorted"].sum()), "flagged_views": int((whole & flagged).sum()),
            "clean_parents": int((~parents["distorted"]).sum()), "clean_views": int((whole & ~flagged).sum())}
    clean_u = views["complete"] & (views["kind"] == "U") & ~flagged
    out |= {"frames_U": int(clean_u.sum()) * 75, "frames_ZF": out["clean_views"] * 75}
    return {k: int(v) for k, v in out.items()}


def run_census(s: Settings, workers: int = 16) -> dict[str, Any]:
    """Build and store the cohort tables, the exclusion list and the allow-list of stacks. Writes even when blocked.

    Raises
    ------
    Blocked
        After writing everything, if the cohort or the exclusion rule differs from the audited snapshot.

    .. code-block:: python

        run_census(s)["counts"]["clean_parents"]
    """
    done = receipt(s, "census", hashes=True)
    if done is not None:
        return done["record"]
    out, d, c = s.layout.manifest, s.r7["data"], s.r7["census"]
    root = s.root("unrotated_main")
    parents, checks, problems = parent_table(s)
    views, more, found = view_table(s, parents)
    checks, problems = checks | more, problems + found
    listings = {k: list_archive(s.root(k)) for k in d["roots"]}
    stacks, views, found = stack_table(s, views, listings, workers)
    problems += found
    known = set(views.loc[views["root_key"] == "rotated_main", "child_uuid"])
    extra = sorted(set(listings["rotated_main"]) - known)
    # Folders of the rotated archive that no zone or free row describes must be the extra unrotated simulations.
    rotated = s.root("rotated_main")
    kinds = [{r.get("rotation_type") for r in read_sidecar(str(rotated / x / d["sidecar"]))} for x in extra]
    if any(k != {"unrotated"} for k in kinds):
        problems.append(f"{sum(k != {'unrotated'} for k in kinds)} rotated folders are neither catalogued nor "
                        "unrotated")
    digests, found = split_fingerprints(s)
    problems += found
    observed = {"rotation_catalog": sha256_file(root / d["rotation_catalog"]),
                "simulation_catalog": sha256_file(root / d["simulation_catalog"]),
                "registry": sha256_file(s.layout.base / d["registry"]),
                "rotated_inventory": inventory_sha256(listings["rotated_main"]), **digests,
                "inner_split": sha256_file(s.layout.root.parent / "sf-bragg-round6" / "inner_split.csv")}
    prints, found = reconcile(observed, c["fingerprints"], c["accepted_differences"])
    problems += found
    counts = cohort_counts(parents, views, len(extra))
    rows, found = reconcile(counts, c["expected"], c["accepted_differences"])
    problems += found
    crossing = role_intersections(views, stacks)
    if len(crossing):
        problems.append(f"{len(crossing)} identities occur in two roles")

    views["reason"] = first_reasons(views, c["open_roles"])
    views = views.sort_values(["parent_uuid", "kind", "child_uuid"], ignore_index=True)
    stacks = stacks.sort_values(["child_uuid", "alpha_mrad"], ignore_index=True)
    usable = views[views["reason"] == ""]
    allowed = usable.drop(columns=["stacks"]).merge(stacks, on=["root_key", "child_uuid"], validate="one_to_many")
    excluded = parents[parents["distorted"]].sort_values("parent_uuid")
    exclusion = {
        "criterion": "max|M M' - M' M| / max|M M'| > tolerance; M: rows are the lattice vectors of the source cell, "
                     "the archive holds the cell M'", "tolerance": float(c["metric_tolerance"]), **checks,
        "parents": len(excluded), "families": int(excluded["family_id"].nunique()),
        "sha256": json_sha256(excluded["parent_uuid"].tolist()),
        "note": "Descendants are excluded as a precaution. Exclusion does not show that a view is wrong, nor does "
                "inclusion show that it is right: the rotated structures themselves are not available."}
    excluded_columns = ["parent_uuid", "family_id", "role", "formula", "system", "metric_change", "system_changed"]
    outputs = [write_table(out / "parents.parquet", parents), write_table(out / "views.parquet", views),
               write_table(out / "stacks.parquet", stacks),
               write_table(out / "allowed_scan.parquet", allowed[ALLOWED_COLUMNS]),
               write_table(out / "excluded_parents.parquet", excluded[excluded_columns]),
               write_table(out / "attrition_metadata.parquet", attrition(views)),
               write_table(out / "extra_unrotated.parquet", pd.DataFrame({"child_uuid": extra}))]
    record = {"counts": counts, "reconciliation": rows, "fingerprints": prints, "exclusion": exclusion,
              "role_intersections": crossing.to_dict("records"), "blocked": problems,
              "sources": {"families": sha256_file(s.layout.source / "audit" / "families.csv"),
                          "lattice_audit": sha256_file(s.layout.lattice / "lattice_audit.csv"),
                          "lattice_scan": sha256_file(s.layout.lattice / "lattice_scan.csv")},
              "usable": usable.groupby(["role", "kind"]).agg(parents=("parent_uuid", "nunique"), views=(
                  "child_uuid", "size")).reset_index().to_dict("records")}
    write_json(out / "census.json", record)
    if problems:
        raise Blocked("; ".join(problems))
    write_receipt(s, "census", "census", [*outputs, out / "census.json"], record)
    return record


def matched_upper_bound(s: Settings) -> dict[str, Any]:
    """Largest possible cohort from the catalogs and folder names alone, in a few seconds and without writing.

    The launcher sizes the first request with it, before the preparation job has opened a single stack.

    .. code-block:: python

        matched_upper_bound(s)["detector"]["parents"]
    """
    parents, _, problems = parent_table(s)
    views, _, found = view_table(s, parents)
    folders = {k: {e.name for e in os.scandir(s.root(k)) if UUID.fullmatch(e.name)} for k in s.r7["data"]["roots"]}
    present = [c in folders[r] for c, r in zip(views["child_uuid"], views["root_key"], strict=True)]
    views = views[np.array(present) & ~views["distorted"].astype("boolean").fillna(True).to_numpy(bool)]
    out: dict[str, Any] = {"problems": problems + found}
    for role in s.r7["census"]["open_roles"]:
        n = views[views["role"] == role].groupby(["parent_uuid", "kind"]).size().unstack(fill_value=0)
        n = n.reindex(columns=["U", "Z", "F"], fill_value=0)
        matched = n[(n > 0).all(axis=1)]
        out[role] = {"parents": len(matched), "views": int(matched.to_numpy().sum()),
                     "families": int(views.loc[views["parent_uuid"].isin(matched.index), "family_id"].nunique())}
    return out


__all__ = ["ANGLES", "REASONS", "ROLES", "Blocked", "attrition", "cohort_counts", "direction", "inventory_sha256",
           "list_archive", "matched_upper_bound", "metric_change", "parent_table", "reconcile", "role_intersections",
           "run_census", "stack_table", "view_table", "write_table"]
