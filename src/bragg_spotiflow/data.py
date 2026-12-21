"""Catalog, stack audit, leakage families, split and the deterministic frame manifest.

Terms used throughout: a *catalog row* is one (specimen, convergence angle) simulation in ``master_simulation.pkl``; a
*specimen* is one ``uuid`` (one structure); a *stack* is one ``<uuid>/<sim_id>_training.h5`` file holding 25 depths;
a *frame* is one depth plane of one stack; a *family* is the transitive closure of specimens linked by formula,
Materials Project ID, reduced composition, structure-file digest, orientation parent or alias.

.. code-block:: python

    catalog = read_catalog(cfg)
    stacks = audit_stacks(cfg, catalog, full=True, workers=32)
    families = build_families(cfg, catalog)
    manifest, record = build_manifest(cfg, catalog, stacks, families)
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from bragg_spotiflow import a7
from bragg_spotiflow.config import frame_table_sha256, json_sha256, sha256_file

SPLITS = ("train", "validation", "test")
MANIFEST_HASH_COLUMNS = ["frame_id", "uuid", "sim_id", "depth_index", "family_id", "split"]


# ---------------------------------------------------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------------------------------------------------


def reduced_composition(atomic_numbers: Sequence[int]) -> str:
    """Cell composition divided by the GCD of its counts, ``"Z:n;Z:n"`` sorted by Z (V2 registry rule).

    .. code-block:: python

        reduced_composition([12, 27, 27, 8, 8, 8, 8])   # '8:4;12:1;27:2'
    """
    counts = Counter(int(z) for z in atomic_numbers)
    divisor = reduce(math.gcd, counts.values())
    return ";".join(f"{z}:{n // divisor}" for z, n in sorted(counts.items()))


def read_catalog(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """One row per catalog entry with string identifiers, the stack's relative path and its nominal recipe.

    Raises
    ------
    ValueError
        If a catalog row's output name is not ``<uuid>/<sim_id>_prismatic.h5`` or (uuid, alpha) is duplicated.

    .. code-block:: python

        catalog = read_catalog(cfg)
        catalog[["uuid", "sim_id", "alpha_mrad", "rel_path"]].head()
    """
    root = Path(cfg["paths"]["data_root"])
    raw = pd.read_pickle(root / cfg["data"]["catalog"])
    out = pd.DataFrame({
        "catalog_row": np.arange(len(raw)),
        "uuid": raw["uuid"].astype(str).to_numpy(),
        "alpha_mrad": raw["probeSemiangle"].astype(int).to_numpy(),
        "mat_id": raw["mat_id"].astype(str).to_numpy(),
        "pretty_formula": raw["pretty_formula"].astype(str).to_numpy(),
        "space_group_system": raw["space_group_system"].astype(str).to_numpy(),
        "space_group_number": raw["space_group_number"].astype(int).to_numpy(),
        "composition": [reduced_composition(z) for z in raw["atomic_numbers"]],
        "structure_rel": [str(Path(*Path(str(p)).parts[-3:])) for p in raw["structure_save_name"]],
        "simulation_seed": raw["simulation_seed"].astype(np.int64).to_numpy(),
    })
    out_names = [Path(str(p)) for p in raw["filenameOutput"]]
    sim_ids = []
    for uuid, name in zip(out["uuid"], out_names, strict=True):
        if name.parent.name != uuid or not name.name.endswith("_prismatic.h5"):
            raise ValueError(f"unexpected output name {name} for {uuid}")
        sim_ids.append(name.name.removesuffix("_prismatic.h5"))
    out["sim_id"] = sim_ids
    out["rel_path"] = [f"{u}/{s}_training.h5" for u, s in zip(out["uuid"], out["sim_id"], strict=True)]
    recipe = cfg["data"]["recipe"]
    ok = np.ones(len(raw), bool)
    for key, value in recipe.items():
        ok &= raw[key].astype(str).to_numpy() == str(value)
    out["recipe_ok"] = ok
    if out.duplicated(["uuid", "alpha_mrad"]).any() or out["sim_id"].duplicated().any():
        raise ValueError("duplicated (uuid, alpha) or sim_id in the catalog")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Stack audit
# ---------------------------------------------------------------------------------------------------------------------


def _plane_digest(plane: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(plane).tobytes(), digest_size=8).hexdigest()


def inspect_stack(root: str, rel_path: str, alpha_mrad: int, full: bool) -> dict[str, Any]:
    """Integrity, geometry and pairing facts of one stack; ``full`` also reads both 25-plane arrays.

    The record never raises: an unreadable or malformed stack returns ``ok=False`` and the reasons.

    .. code-block:: python

        row = inspect_stack(cfg["paths"]["data_root"], "uuid/sim_training.h5", 2, full=True)
        row["ok"], row["reasons"]
    """
    rec: dict[str, Any] = {"rel_path": rel_path, "ok": False, "reasons": ""}
    reasons: list[str] = []
    path = Path(root) / rel_path
    try:
        rec["bytes"] = path.stat().st_size
        with h5py.File(path, "r") as f:
            shapes = {k: tuple(f[k].shape) for k in ("dataMeas", "dataPots", "dataProbe", "qx", "qy", "thicknesses")}
            dtypes = {k: str(f[k].dtype) for k in ("dataMeas", "dataPots", "dataProbe")}
            thick = f["thicknesses"][()].astype(np.int64)
            qx, qy = f["qx"][()].ravel(), f["qy"][()].ravel()
            probe = f["dataProbe"][()]
            if full:
                meas, pots = f["dataMeas"][()], f["dataPots"][()]
    except Exception as exc:
        rec["reasons"] = f"unreadable: {type(exc).__name__}: {exc}"
        return rec
    if shapes["dataMeas"] != (256, 256, 25) or shapes["dataPots"] != (256, 256, 25):
        reasons.append(f"shape meas {shapes['dataMeas']} pots {shapes['dataPots']}")
    if shapes["dataProbe"] != (256, 256):
        reasons.append(f"probe shape {shapes['dataProbe']}")
    if dtypes["dataMeas"] != "float32" or dtypes["dataPots"] != "float32":
        reasons.append(f"dtype {dtypes}")
    for name, q in (("qx", qx), ("qy", qy)):
        if q.shape != a7.EXPECTED_Q.shape or not np.allclose(q, a7.EXPECTED_Q, rtol=0, atol=1e-9):
            reasons.append(f"{name} grid differs from zero at 128 and 0.02/A")
    expected_t = 20 * np.arange(1, 26)
    if thick.shape != (25,) or not np.array_equal(thick, expected_t):
        reasons.append(f"thicknesses {thick.tolist()}")
    rec["thicknesses"] = ",".join(map(str, thick.tolist()))
    rec["probe_sum"] = float(probe.sum(dtype=np.float64))
    rows, cols = np.indices(probe.shape)
    radius = np.hypot(rows - 128, cols - 128)
    above = probe > 0.5 * probe.max() if probe.max() > 0 else np.zeros_like(probe, bool)
    rec["probe_radius_half_max_px"] = float(radius[above].max()) if above.any() else float("nan")
    rec["probe_peak_row"], rec["probe_peak_col"] = map(int, np.unravel_index(int(probe.argmax()), probe.shape))
    if full and not reasons:
        rec["meas_nonfinite"] = int((~np.isfinite(meas)).sum())
        rec["pots_nonfinite"] = int((~np.isfinite(pots)).sum())
        rec["meas_negative"] = int((meas < 0).sum())
        rec["pots_negative"] = int((pots < 0).sum())
        if rec["meas_nonfinite"] or rec["pots_nonfinite"]:
            reasons.append("nonfinite values")
        if rec["pots_negative"]:
            reasons.append("negative dataPots")
        rec["meas_max"] = ",".join(f"{v:.6g}" for v in meas.max(axis=(0, 1)))
        rec["meas_sum"] = ",".join(f"{v:.6g}" for v in meas.sum(axis=(0, 1), dtype=np.float64))
        # Pairing evidence: the potential's global maximum must sit at the zero-q pixel of the same grid.
        argmax = [np.unravel_index(int(pots[:, :, t].argmax()), (256, 256)) for t in range(25)]
        rec["pots_argmax_at_center"] = int(sum(a == (128, 128) for a in argmax))
        rec["meas_digests"] = ",".join(_plane_digest(meas[:, :, t]) for t in range(25))
        rec["pots_digests"] = ",".join(_plane_digest(pots[:, :, t]) for t in range(25))
        if len(set(rec["meas_digests"].split(","))) != 25:
            reasons.append("repeated dataMeas planes within the stack")
    rec["ok"] = not reasons
    rec["reasons"] = "; ".join(reasons)
    return rec


def audit_stacks(cfg: Mapping[str, Any], catalog: pd.DataFrame, full: bool, workers: int = 1,
                 subset: Sequence[str] | None = None) -> pd.DataFrame:
    """Inspect every catalog stack (or ``subset`` of relative paths) and join the catalog row.

    .. code-block:: python

        stacks = audit_stacks(cfg, catalog, full=False, workers=8, subset=catalog.rel_path[:6])
    """
    root = cfg["paths"]["data_root"]
    rows = catalog if subset is None else catalog[catalog["rel_path"].isin(list(subset))]
    args = [(root, r, a, full) for r, a in zip(rows["rel_path"], rows["alpha_mrad"], strict=True)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(inspect_stack, *zip(*args, strict=True), chunksize=8))
    else:
        records = [inspect_stack(*a) for a in args]
    table = rows.merge(pd.DataFrame(records), on="rel_path", how="left", validate="one_to_one")
    bad_recipe = ~table["recipe_ok"]
    table.loc[bad_recipe, "reasons"] = table.loc[bad_recipe, "reasons"].fillna("").map(
        lambda s: "; ".join([x for x in (s, "recipe differs from nominal") if x]))
    table["ok"] = table["ok"].fillna(False).astype(bool) & table["recipe_ok"]
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Families and split
# ---------------------------------------------------------------------------------------------------------------------


def _union_find(links: pd.DataFrame, members: Sequence[str]) -> dict[str, str]:
    parent = {m: m for m in members}

    def root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, group in links.dropna(subset=["value"]).groupby(["key", "value"])["entity"]:
        first = root(group.iloc[0])
        for other in group.iloc[1:]:
            parent[root(other)] = first
    groups: dict[str, list[str]] = {}
    for m in members:
        groups.setdefault(root(m), []).append(m)
    family = {}
    for spec in groups.values():
        # Same identifier rule as the V2 registry: a hash of the sorted specimen members.
        fid = "fam-" + hashlib.sha256(",".join(sorted(spec)).encode()).hexdigest()[:12]
        family.update({m: fid for m in spec})
    return family


def build_families(cfg: Mapping[str, Any], catalog: pd.DataFrame) -> pd.DataFrame:
    """Specimen-level leakage families with crystal system, prior split and prior V2 role.

    Links: formula, Materials Project ID, reduced composition, SHA-256 of the structure file, the V2 orientation
    parents (any two specimens sharing a rotated child), the V2 registry family, and aliases (simulation IDs).

    Returns
    -------
    pd.DataFrame
        One row per specimen: ``uuid, family_id, system, prior_17_split, v2_family_id, v2_role, xyz_sha256``.

    .. code-block:: python

        families = build_families(cfg, catalog)
        families.groupby("family_id").uuid.nunique().max()
    """
    root = Path(cfg["paths"]["data_root"])
    spec = catalog.drop_duplicates("uuid").set_index("uuid")
    xyz = {u: (sha256_file(root / r) if (root / r).is_file() else None) for u, r in spec["structure_rel"].items()}
    links = [spec.reset_index()[["uuid", k]].rename(columns={"uuid": "entity", k: "value"}).assign(key=k)
             for k in ("pretty_formula", "mat_id", "composition")]
    links.append(pd.DataFrame({"entity": list(xyz), "value": list(xyz.values()), "key": "xyz_sha256"}))
    links.append(catalog[["uuid", "sim_id"]].rename(columns={"uuid": "entity", "sim_id": "value"}).assign(key="alias"))
    ent = pd.read_csv(cfg["paths"]["v2_entities"], dtype=str)
    v2_fam = ent[ent["kind"] == "specimen"].set_index("entity")["family_id"]
    links.append(pd.DataFrame({"entity": v2_fam.index, "value": v2_fam.to_numpy(), "key": "v2_family"}))
    orient = ent[(ent["kind"] == "orientation") & ent["parent_uuid"].notna()]
    for parents in orient["parent_uuid"].map(lambda s: str(s).strip("[]").replace("'", "").split(",")):
        parents = [p.strip() for p in parents if p.strip()]
        links.append(pd.DataFrame({"entity": parents, "value": "|".join(sorted(parents)), "key": "parent"}))
    links = pd.concat(links, ignore_index=True)
    links = links[links["entity"].isin(spec.index)].astype({"value": str})
    family = _union_find(links, list(spec.index))
    prior = pd.read_parquet(cfg["paths"]["prior_manifest"], columns=["uuid", "split"]).drop_duplicates()
    prior_split = prior.groupby("uuid")["split"].agg(lambda s: ",".join(sorted(set(s))))
    roles = pd.read_csv(cfg["paths"]["v2_roles"], dtype=str).set_index("family_id")["role"]
    out = pd.DataFrame({"uuid": spec.index, "family_id": [family[u] for u in spec.index],
                        "system": spec["space_group_system"].to_numpy(), "xyz_sha256": [xyz[u] for u in spec.index]})
    out["prior_17_split"] = out["uuid"].map(prior_split)
    out["v2_family_id"] = out["uuid"].map(v2_fam)
    out["v2_role"] = out["v2_family_id"].map(roles)
    return out.sort_values("uuid").reset_index(drop=True)


def assign_split(cfg: Mapping[str, Any], families: pd.DataFrame) -> pd.DataFrame:
    """Specimen split under the configured policy, with withheld reserved families marked ``withheld``.

    Raises
    ------
    ValueError
        If a family spans more than one prior split, a specimen has no prior split, or the policy is unknown.

    .. code-block:: python

        split = assign_split(cfg, families)   # columns uuid, family_id, split, split_reason
    """
    s = cfg["split"]
    if s["policy"] != "prior_17_split":
        raise ValueError(f"unsupported split policy {s['policy']!r}")
    out = families.copy()
    if out["prior_17_split"].isna().any() or out["prior_17_split"].str.contains(",").any():
        raise ValueError("a specimen has no single prior split")
    per_family = out.groupby("family_id")["prior_17_split"].nunique()
    if (per_family > 1).any():
        raise ValueError(f"{int((per_family > 1).sum())} families span several prior splits")
    out["split"] = out["prior_17_split"].map(s["rename"])
    out["split_reason"] = "prior_17_split"
    withheld_fam = set(out.loc[out["v2_role"].isin(s["withheld_v2_roles"]), "family_id"])
    held = out["family_id"].isin(withheld_fam)
    out.loc[held, "split"] = "withheld"
    out.loc[held, "split_reason"] = "reserved DINO V2 holdout (" + out.loc[held, "v2_role"].fillna("linked") + ")"
    return out


def build_manifest(cfg: Mapping[str, Any], catalog: pd.DataFrame, stacks: pd.DataFrame, split: pd.DataFrame
                   ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministic frame manifest (sorted by ``frame_id``) and the split record with its hashes and checks.

    Excluded stacks (failed audit) contribute no frames; their reasons are kept in the record. Withheld families are
    kept with ``split='withheld'`` so their exclusion is visible, and are never read by later stages.

    .. code-block:: python

        manifest, record = build_manifest(cfg, catalog, stacks, split)
        manifest.groupby("split").size()
    """
    joined = stacks.merge(split[["uuid", "family_id", "system", "split", "split_reason", "v2_role", "prior_17_split"]],
                          on="uuid", how="left", validate="many_to_one")
    excluded = joined[~joined["ok"]][["uuid", "sim_id", "alpha_mrad", "rel_path", "reasons"]]
    usable = joined[joined["ok"]]
    depth = np.arange(int(cfg["data"]["n_depths"]))
    frames = usable.loc[usable.index.repeat(len(depth))].copy()
    frames["depth_index"] = np.tile(depth, len(usable))
    frames["thickness_A"] = 20 * (frames["depth_index"] + 1)
    frames["frame_id"] = (frames["uuid"] + "/" + frames["sim_id"] + "/t" + frames["depth_index"].map("{:02d}".format))
    if "meas_digests" in frames:
        frames["meas_digest"] = [d.split(",")[t] for d, t in zip(frames["meas_digests"], frames["depth_index"],
                                                                     strict=True)]
        frames["pots_digest"] = [d.split(",")[t] for d, t in zip(frames["pots_digests"], frames["depth_index"],
                                                                     strict=True)]
        frames["meas_max"] = [float(d.split(",")[t]) for d, t in zip(frames["meas_max"], frames["depth_index"],
                                                                         strict=True)]
    frames["pairing"] = "dataMeas[:,:,t] and dataPots[:,:,t] of the same stack; thickness = thicknesses[t]"
    keep = ["frame_id", "uuid", "sim_id", "rel_path", "depth_index", "thickness_A", "alpha_mrad", "family_id",
            "system", "pretty_formula", "mat_id", "split", "split_reason", "prior_17_split", "v2_role", "probe_sum",
            "pairing"] + [c for c in ("meas_digest", "pots_digest", "meas_max") if c in frames]
    manifest = frames[keep].sort_values("frame_id").reset_index(drop=True)
    record = split_record(cfg, manifest, excluded)
    return manifest, record


def split_record(cfg: Mapping[str, Any], manifest: pd.DataFrame, excluded: pd.DataFrame) -> dict[str, Any]:
    """Counts, ratios, disjointness checks, prior exposure and hashes of a manifest.

    Raises
    ------
    ValueError
        If a family, specimen or measured plane occurs in two scored splits.

    .. code-block:: python

        record = split_record(cfg, manifest, excluded)
        record["split_sha256"]
    """
    scored = manifest[manifest["split"].isin(SPLITS)]
    checks = {}
    for key in ("family_id", "uuid", "frame_id"):
        n = scored.groupby(key)["split"].nunique()
        checks[f"{key}_in_one_split"] = bool((n <= 1).all())
    if "meas_digest" in scored:
        n = scored.groupby("meas_digest")["split"].nunique()
        checks["no_cross_split_duplicate_meas"] = bool((n <= 1).all())
        checks["duplicate_meas_planes_total"] = int(scored["meas_digest"].duplicated().sum())
    if not all(v for k, v in checks.items() if k != "duplicate_meas_planes_total"):
        raise ValueError(f"split disjointness failed: {checks}")
    counts = {}
    for name, g in manifest.groupby("split"):
        counts[name] = {"families": int(g["family_id"].nunique()), "specimens": int(g["uuid"].nunique()),
                        "stacks": int(g["sim_id"].nunique()), "frames": len(g),
                        "systems": {k: int(v) for k, v in g.drop_duplicates("family_id")["system"].value_counts()
                                    .sort_index().items()}}
    n_fam = sum(counts[s]["families"] for s in SPLITS if s in counts)
    ratios = {s: counts[s]["families"] / n_fam for s in SPLITS if s in counts}
    exposure = (manifest.drop_duplicates("family_id").groupby(["split", "prior_17_split"]).size()
                .rename("families").reset_index().to_dict("records"))
    roles = (manifest.drop_duplicates("family_id").assign(v2_role=lambda d: d["v2_role"].fillna("none"))
             .groupby(["split", "v2_role"]).size().rename("families").reset_index().to_dict("records"))
    hashed = manifest.sort_values("frame_id")
    return {
        "policy": cfg["split"]["policy"],
        "counts": counts,
        "family_ratios_scored": ratios,
        "checks": checks,
        "prior_exposure_by_17_split": exposure,
        "prior_v2_roles": roles,
        "excluded_stacks": excluded.to_dict("records"),
        "split_hash_columns": MANIFEST_HASH_COLUMNS,
        "split_sha256": frame_table_sha256(hashed, MANIFEST_HASH_COLUMNS),
        "manifest_sha256": frame_table_sha256(hashed, list(hashed.columns)),
        "config_split_sha256": json_sha256(cfg["split"]),
        "notes": [("test families are the 17_DINOexplora test split, previously inspected in that project's "
                   "evaluation: results on them are labelled exploratory with respect to prior inspection"),
                  "withheld families are reserved DINO V2 holdouts and are never labelled, fitted or scored here"],
    }


def disk_radius_px(alpha_mrad: float) -> float:
    """Geometric CBED disk radius ``alpha / (lambda dq)`` in detector pixels (300 kV, 0.02 1/A per pixel).

    .. code-block:: python

        round(disk_radius_px(2.0), 3)   # 5.079
    """
    return float(alpha_mrad * 1e-3 / a7.WAVELENGTH_A / a7.DQ)
