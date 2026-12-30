"""Which rotated simulations may be used, from metadata alone; no HDF5 file is opened here.

Parents, families, roles and the exclusion of distorted cells with all their descendants come from the Round 7 census
functions. Only zone and free views reach the allow-list. The original archive contributes its catalogs. Unrotated
simulations inside the rotated archive are listed and rejected.

.. code-block:: python

    run_census(s, workers=16)["counts"]["clean_views"]        # 3456
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from bragg_spotiflow.config import json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.rotated.guard import COLUMNS, RotatedGuard, authorized
from bragg_spotiflow.rotated.settings import ARCHIVE, KINDS, Study, receipt, write_receipt
from bragg_spotiflow.round7 import census as C
from bragg_spotiflow.round7.census import Blocked, write_table


def usable_reasons(views: pd.DataFrame, open_roles: tuple[str, ...]) -> list[str]:
    """Metadata reasons against each view; a view of any role that this mode does not open always has one.

    .. code-block:: python

        usable_reasons(views, ("test",))[0]        # 'closed_role' for a detector-training view
    """
    reasons = C.first_reasons(views, open_roles)
    closed = ~views["role"].isin(open_roles)
    return [r or ("closed_role" if c else "") for r, c in zip(reasons, closed, strict=True)]


def run_census(s: Study, workers: int = 16) -> dict[str, Any]:
    """Build and store cohort tables, exclusions and the allow-list of stacks. Writes its evidence even when blocked.

    Raises
    ------
    Blocked
        If the cohort, a fingerprint or a role differs from the audited snapshot.

    .. code-block:: python

        run_census(s)["usable"]
    """
    if s.mode == "confirm":
        authorized(s)
    done = receipt(s, "census", hashes=True)
    if done is not None:
        return done["record"]
    out, d, c = s.layout.manifest, s.r7["data"], s.r7["census"]
    parents, checks, problems = C.parent_table(s)
    catalogued, more, found = C.view_table(s, parents)
    checks, problems = checks | more, problems + found
    listing = C.list_archive(s.root(ARCHIVE))
    rotated = catalogued[catalogued["kind"].isin(KINDS)].reset_index(drop=True)
    stacks, views, found = C.stack_table(s, rotated, {ARCHIVE: listing}, workers)
    problems += found
    # Folders that no zone or free row describes must be the known extra unrotated simulations; they stay closed.
    extra = sorted(set(listing) - set(views["child_uuid"]))
    kinds = [{r.get("rotation_type") for r in C.read_sidecar(str(s.root(ARCHIVE) / x / d["sidecar"]))} for x in extra]
    if any(k != {"unrotated"} for k in kinds):
        problems.append(f"{sum(k != {'unrotated'} for k in kinds)} folders are neither catalogued nor unrotated")
    digests, found = C.split_fingerprints(s)
    problems += found
    catalogs, runs = s.root("unrotated_main"), s.layout.root.parent
    observed = {"rotation_catalog": sha256_file(catalogs / d["rotation_catalog"]),
                "simulation_catalog": sha256_file(catalogs / d["simulation_catalog"]),
                "registry": sha256_file(s.layout.base / d["registry"]),
                "rotated_inventory": C.inventory_sha256(listing), **digests,
                "inner_split": sha256_file(runs / "sf-bragg-round6" / "inner_split.csv")}
    prints, found = C.reconcile(observed, c["fingerprints"], c["accepted_differences"])
    problems += found
    counts = C.cohort_counts(parents, views, len(extra))
    counts.pop("frames_U")
    rows, found = C.reconcile(counts, c["expected"], c["accepted_differences"])
    problems += found
    # The catalog rows of the parents take part, so that a family of a single original specimen is checked too.
    crossing = C.role_intersections(catalogued, stacks)
    if len(crossing):
        problems.append(f"{len(crossing)} identities occur in two roles")

    views["reason"] = usable_reasons(views, s.roles)
    views = views.sort_values(["parent_uuid", "kind", "child_uuid"], ignore_index=True)
    stacks = stacks.sort_values(["child_uuid", "alpha_mrad"], ignore_index=True)
    usable = views[views["reason"] == ""]
    allowed = usable.drop(columns=["stacks"]).merge(stacks, on=["root_key", "child_uuid"], validate="one_to_many")
    RotatedGuard(s.root(ARCHIVE), allowed, None, s.roles)                 # refuses the list before anything uses it
    excluded = parents[parents["distorted"]].sort_values("parent_uuid")
    outputs = [write_table(out / f"{name}.parquet", table) for name, table in {
        "parents": parents, "views": views, "stacks": stacks, "allowed_scan": allowed[COLUMNS],
        "excluded_parents": excluded[["parent_uuid", "family_id", "role", "formula", "system", "metric_change"]],
        "attrition_metadata": C.attrition(views),
        "extra_unrotated": pd.DataFrame({"child_uuid": extra})}.items()]
    record = {"counts": counts, "reconciliation": rows, "fingerprints": prints, "blocked": problems, "exclusion": {
        "tolerance": float(c["metric_tolerance"]), **checks, "parents": len(excluded),
        "sha256": json_sha256(excluded["parent_uuid"].tolist())},
        "rejected_unrotated_folders": len(extra), "open_roles": list(s.roles),
        "usable": usable.groupby(["role", "kind"]).agg(
            families=("family_id", "nunique"), parents=("parent_uuid", "nunique"),
            views=("child_uuid", "size")).reset_index().to_dict("records")}
    write_json(out / "census.json", record)
    if problems:
        raise Blocked("; ".join(problems))
    write_receipt(s, "census", "census", [*outputs, out / "census.json"], record)
    return record


def catalog_forecast(s: Study) -> dict[str, dict[str, int]]:
    """Frames per part from the catalogs and folder names, in seconds and without writing or opening a stack.

    The launcher plans with it before the preparation has run. ``confirm`` counts the primary views of the historical
    test role; its arrays stay closed.

    .. code-block:: python

        catalog_forecast(s)["confirm"]["frames"]        # 9000
    """
    done = s.first.layout.manifest / "census.json"
    parents, _, problems = C.parent_table(s)
    views, _, found = C.view_table(s, parents)
    if problems or found:
        raise Blocked("; ".join(problems + found))
    present = {e.name for e in os.scandir(s.root(ARCHIVE))}                # names only: listing the files takes long
    # A finished census also knows which views are incomplete.
    whole = None
    if done.is_file() and not read_json(done)["blocked"]:
        whole = pd.read_parquet(s.first.layout.manifest / "views.parquet").set_index("child_uuid")["complete"]
    v = views[views["kind"].isin(KINDS) & views["child_uuid"].isin(present) & ~views["distorted"].astype(bool)]
    if whole is not None:
        v = v[v["child_uuid"].map(whole).fillna(False).astype(bool)]
    both = v.groupby("parent_uuid")["kind"].transform("nunique") == len(KINDS)
    v, per_view = v[both], 3 * int(s.v2["data"]["n_depths"])
    out = {}
    for name, role in (("train", "detector"), ("primary", "validation"), ("confirm", s.cfg["confirmation"]["role"])):
        own = v[v["role"] == role]
        n = own["parent_uuid"].nunique()
        many = len(own) if name == "train" else len(KINDS) * n
        out[name] = {"families": int(own["family_id"].nunique()), "parents": int(n), "views": int(many),
                     "frames": int(many) * per_view}
    return out


__all__ = ["Blocked", "catalog_forecast", "run_census", "usable_reasons", "write_table"]
