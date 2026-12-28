"""The compressed tables of the package, collected or summarized from the saved results.

Row-level tables (sites, detections, matches, pairs) stay on scratch and are listed with their hashes in
``scratch_index``. Views of closed roles appear in counts only.

.. code-block:: python

    write_tables(s, s.package)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round7.panels import PARTS
from bragg_spotiflow.round7.settings import KINDS, Settings, fit_name, main_fits, receipt

# Diagnostic tables that are small enough to travel; pairs, sites and single detections stay on scratch.
DIAGNOSTIC = ("outcomes", "detections", "coverage", "chance", "flow_errors", "flow_changes", "center_errors",
              "contrast", "visibility", "proximity", "bright_counts", "bright_balance", "penalty", "lattice_fits",
              "lattice_recall", "lattice_nodes", "training_counts", "pair_summary", "site_transitions",
              "pair_transitions", "ideal_coverage", "background_balance", "synthetic_single", "synthetic_pairs",
              "capacity", "capacity_counts", "matching_cost", "memory")


def write_csv(table: pd.DataFrame, path: Path) -> None:
    """Write a table; ``.gz`` is compressed without a time stamp, so equal tables give equal files.

    .. code-block:: python

        write_csv(table, folder / "tables" / "effects.csv.gz")
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.10g",
                 compression={"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None)


def lines(path: Path) -> list[dict[str, Any]]:
    """Records of a JSON-lines file, empty if it does not exist.

    .. code-block:: python

        lines(s.layout.accounting / "prepare.jsonl")[-1]["step"]
    """
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------


def registration_summary(s: Settings) -> pd.DataFrame:
    """Offsets between the three stored potential planes per role, kind, angle pair and depth.

    .. code-block:: python

        registration_summary(s)["displacement_px_median"].max()
    """
    m = s.layout.manifest
    t = pd.read_parquet(m / "registration.parquet")
    views = pd.read_parquet(m / "integrity.parquet")[["root_key", "child_uuid", "role", "kind"]]
    t = t.merge(views, on=["root_key", "child_uuid"], how="left", validate="many_to_one")
    t["shift_px"] = np.hypot(t["shift_row"], t["shift_col"]).where(t["assessed"])
    t = t.rename(columns={"displacement_px": "displacement"}).assign(displacement=lambda d: d["displacement"].where(
        d["assessed"]))
    return t.groupby(["role", "kind", "pair", "depth_index"], as_index=False).agg(
        views=("assessed", "size"), assessed=("assessed", "sum"), shift_px_median=("shift_px", "median"),
        shift_px_max=("shift_px", "max"), displacement_px_median=("displacement", "median"),
        displacement_px_max=("displacement", "max"), correlation_median=("correlation", "median"))


def input_window(s: Settings) -> pd.DataFrame:
    """Clipped pixels and the histogram of the fixed input window per role, kind and angle.

    .. code-block:: python

        input_window(s)["clipped_share"].max()
    """
    m = s.layout.manifest
    views = pd.read_parquet(m / "integrity.parquet")[["root_key", "child_uuid", "role", "kind"]]
    checks = pd.read_parquet(m / "stack_checks.parquet").merge(views, on=["root_key", "child_uuid"], how="left",
                                                               validate="many_to_one")
    planes = pd.read_parquet(m / "planes.parquet").merge(views, on=["root_key", "child_uuid"], how="left",
                                                         validate="many_to_one")
    n = planes.groupby(["role", "kind", "alpha_mrad"], as_index=False).agg(
        planes=("clipped", "size"), clipped_pixels=("clipped", "sum"), largest_value=("meas_max", "max"))
    n["clipped_share"] = n["clipped_pixels"] / (n["planes"] * 256 * 256)
    rows = []
    for key, own in checks.groupby(["role", "kind", "alpha_mrad"]):
        total = np.sum([np.asarray(h, dtype=np.int64) for h in own["window_histogram"]], axis=0)
        rows.append({**dict(zip(("role", "kind", "alpha_mrad"), key, strict=True)),
                     **{f"share_from_{i * 5:02d}_percent": v for i, v in enumerate(total / max(total.sum(), 1))}})
    return n.merge(pd.DataFrame(rows), on=["role", "kind", "alpha_mrad"], how="left")


def data_tables(s: Settings) -> dict[str, pd.DataFrame]:
    """Attrition, retained systems, coverage, integrity, labels, calibration and support.

    .. code-block:: python

        data_tables(s)["crystal_systems"]
    """
    m = s.layout.manifest
    views = pd.read_parquet(m / "final_views.parquet")
    open_views = views[views["role"].isin(s.r7["census"]["open_roles"])]
    systems = open_views.groupby(["role", "system"], as_index=False).agg(
        parents_before=("parent_uuid", "nunique"), families_before=("family_id", "nunique"))
    used = open_views[open_views["panel"].isin(["train", "primary"])].groupby(["role", "system"], as_index=False).agg(
        parents_used=("parent_uuid", "nunique"), families_used=("family_id", "nunique"))
    systems = systems.merge(used, on=["role", "system"], how="left").fillna({"parents_used": 0, "families_used": 0})
    coverage = []
    for part in PARTS:
        frames = pd.read_parquet(m / f"{part}.parquet")
        # Validation views of parents that lack a Z or an F view are scored apart, so they get rows of their own.
        for matched, kind in ((x, k) for x in (True, False) for k in KINDS):
            own = frames[(frames["matched"] == matched) & (frames["kind"] == kind)]
            if len(own):
                coverage.append({"part": part if matched else f"{part}-unmatched", "kind": kind,
                                 "families": own["family_id"].nunique(), "parents": own["parent_uuid"].nunique(),
                                 "views": own["child_uuid"].nunique(), "frames": len(own),
                                 "accepted_sites": int(own["peaks"].sum()),
                                 "unresolved_sites": int(own["unresolved"].sum())})
    agreement = pd.read_parquet(m / "label_agreement.parquet")
    calibration = read_json(s.layout.measure / "calibration.json")["angles"]
    constants = [{"alpha_mrad": int(a), "disk_radius_px": v["radius_px"], "nominal_radius_px": v["geometric_radius_px"],
                  "disk_area_px": v["area_px"], "smallest_area_px": v["area_range_px"][0],
                  "largest_area_px": v["area_range_px"][1], "probe_files": v["files"],
                  "distinct_probes": v["distinct_probes"], "stacks": v["stacks"],
                  "other_probe_stacks": v["other_probe_stacks"], "visible_threshold_C": v["visible_threshold_C"],
                  **{f"I_{k}": x for k, x in v["I"].items()},
                  **{f"C_{k}": x for k, x in v["C"].items()},
                  **{f"control_C_{k}": x for k, x in v["control_C"].items()}} for a, v in calibration.items()]
    keep = ["child_uuid", "parent_uuid", "family_id", "role", "kind", "system", "formula", "direction", "eligible",
            "reasons", "panel", "view_rank"]
    return {"eligibility": pd.read_parquet(m / "attrition.parquet"), "crystal_systems": systems,
            "coverage_by_role": pd.DataFrame(coverage), "open_views": open_views[keep],
            "excluded_parents": pd.read_parquet(m / "excluded_parents.parquet"),
            "registration": registration_summary(s), "input_window": input_window(s),
            "near_duplicates": pd.read_parquet(m / "near_duplicates.parquet"),
            "label_statistics": pd.read_parquet(m / "label_statistics.parquet"),
            "label_agreement": agreement.groupby(["role", "kind", "alpha_mrad"], as_index=False).agg(
                depths=("found", "size"), peaks=("peaks", "sum"), found_median=("found", "median"),
                found_min=("found", "min"), distance_px_median=("distance_px", "median"),
                distance_px_max=("distance_px", "max")),
            "calibration": pd.DataFrame(constants), "support": pd.read_parquet(s.layout.measure / "support.parquet")}


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------


def family_changes(recalls: pd.DataFrame, names: Sequence[str], arms: Sequence[str], seeds: Sequence[int]
                   ) -> pd.DataFrame:
    """Weak recall of the second minus the first arm per family for Z, F, U and the mean of Z and F.

    A recall that is undefined because a list ends before the budget leaves the change undefined.

    .. code-block:: python

        family_changes(recalls, names, ["Original", "Mixed"], [0, 1]).query("scope == 'ZF'")
    """
    weak = recalls[(recalls["group"] == "weak") & (recalls["total"] > 0)]
    wide = weak.set_index(["kind", "family", "arm", "seed"])["recall"].unstack(["arm", "seed"])
    sites = weak.groupby(["kind", "family"])["total"].max()
    change = pd.DataFrame({f"seed{k}": wide[arms[1], k] - wide[arms[0], k] for k in seeds})
    both = change[change.index.isin(["Z", "F"], level="kind")].groupby("family").agg(["mean", "count"])
    mean = pd.DataFrame({c: both[c]["mean"][both[c]["count"] == 2] for c in change})
    out = pd.concat([change.reset_index().rename(columns={"kind": "scope"}),
                     mean.reset_index().assign(scope="ZF")], ignore_index=True)
    out["weak_sites"] = [int(sites.get((r.scope, r.family), 0)) if r.scope != "ZF" else int(
        sites.get(("Z", r.family), 0) + sites.get(("F", r.family), 0)) for r in out.itertuples()]
    out["delta"] = out[[f"seed{k}" for k in seeds]].mean(axis=1, skipna=False)
    return out.assign(family_id=[names[int(f)] for f in out["family"]])


def score_tables(s: Settings) -> dict[str, pd.DataFrame]:
    """Operating points, cutoffs, curves, effects, learning curves and per-family changes of all fits.

    .. code-block:: python

        score_tables(s)["effects"]
    """
    from bragg_spotiflow.round7.extensions import EIGHT, WIDE
    from bragg_spotiflow.round7.plan import stage_fits

    scores, fits = s.layout.scores, main_fits(s)
    extra = [(a, k) for x in (WIDE, EIGHT) if receipt(s, f"compared-{x}") is not None for a, k, _ in stage_fits(s, x)]

    def joined(kind: str, parts: Sequence[str], members: Sequence[tuple[str, int]]) -> pd.DataFrame:
        return pd.concat([pd.read_parquet(p) for a, k in members for x in parts if (
            p := scores / f"{fit_name(a, k)}_{x}_{kind}.parquet").is_file()], ignore_index=True)

    parts = ("primary", "additional", "additional-unmatched")
    recalls = pd.read_parquet(scores / "family_recalls.parquet")
    names = pd.read_parquet(scores / "families.parquet")["family_id"].tolist()
    history = pd.concat([pd.read_csv(s.layout.fit_dir(a, k) / "history.csv").assign(arm=a, seed=k)
                         for a, k in [*fits, *extra]], ignore_index=True)
    out = {"operating_points": joined("points", parts, [*fits, *extra]),
           "frozen_cutoffs": joined("counts", parts, [*fits, *extra]), "curves": joined("curve", ("primary",), fits),
           "effects": pd.read_parquet(scores / "effects.parquet"), "learning_curves": history,
           "omitted_families": pd.read_parquet(scores / "omitted_families.parquet").assign(
               family_id=lambda t: [names[int(f)] for f in t["family"]]),
           "family_changes": family_changes(recalls, names, s.r7["training"]["arms"], s.r7["training"]["seeds"]),
           "family_balanced": pd.read_parquet(scores / "family_balanced.parquet"),
           "additional_views": pd.read_parquet(scores / "expanded.parquet")}
    for x in (WIDE, EIGHT):
        if receipt(s, f"compared-{x}") is not None:
            out[f"effects_{x.lower()}"] = pd.read_parquet(scores / f"extension_{x}.parquet")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Costs and the index of what stays on scratch
# ---------------------------------------------------------------------------------------------------------------------


def cost_tables(s: Settings) -> dict[str, pd.DataFrame]:
    """GPU units with their duration, CPU steps, and latency per angle.

    .. code-block:: python

        cost_tables(s)["latency"]
    """
    folder, started, rows = s.layout.accounting, {}, []
    for r in lines(folder / "gpu_units.jsonl"):
        key = r["job"], r["unit"]
        if r["state"] == "start":
            started[key] = r["time"]
        elif key in started:
            rows.append({"job": r["job"], "unit": r["unit"], "outcome": r["state"],
                         "seconds": round(r["time"] - started.pop(key), 1)})
    steps = [{"stage": x, **{k: r.get(k) for k in ("step", "seconds", "job", "largest_process_bytes",
                                                   "cpu_seconds_so_far")}}
             for x in ("prepare", "post") for r in lines(folder / f"{x}.jsonl")]
    t = pd.read_parquet(folder / "latency.parquet")
    latency = t.groupby("alpha_mrad", as_index=False).agg(
        frames=("network_ms", "size"), **{f"{k}_{q}": (k, v) for k in ("network_ms", "decoder_ms", "end_to_end_ms")
                                          for q, v in (("median", "median"), ("p90", lambda x: x.quantile(0.9)))},
        maxima_median=("maxima", "median"))
    return {"gpu_units": pd.DataFrame(rows, columns=["job", "unit", "outcome", "seconds"]),
            "cpu_steps": pd.DataFrame(steps), "latency": latency}


def scratch_index(s: Settings) -> pd.DataFrame:
    """Every file that a receipt vouches for, with its receipt, size, rows and hash; paths are relative to the run.

    .. code-block:: python

        scratch_index(s)["bytes"].sum()
    """
    rows = {}
    for path in sorted(s.layout.stages.glob("*.json")):
        for rel, meta in read_json(path)["outputs"].items():
            file = s.layout.root / rel
            if file.is_file():
                rows[rel] = {"path": rel, "receipt": path.stem, "bytes": meta["bytes"], "sha256": meta["sha256"],
                             "rows": pq.read_metadata(file).num_rows if file.suffix == ".parquet" else np.nan}
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["path"]))


def write_tables(s: Settings, folder: Path) -> Mapping[str, pd.DataFrame]:
    """Write all tables of the package and return them by name.

    .. code-block:: python

        write_tables(s, s.package)["effects"]
    """
    tables = data_tables(s) | score_tables(s) | cost_tables(s)
    tables |= {k: pd.read_parquet(s.layout.diagnostics / f"{k}.parquet") for k in DIAGNOSTIC}
    tables["scratch_index"] = scratch_index(s)
    for name, table in tables.items():
        write_csv(table, folder / "tables" / f"{name}.csv.gz")
    return tables


__all__ = ["DIAGNOSTIC", "cost_tables", "data_tables", "family_changes", "input_window", "lines",
           "registration_summary", "score_tables", "scratch_index", "write_csv", "write_tables"]
