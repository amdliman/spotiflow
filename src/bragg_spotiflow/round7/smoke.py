"""A synthetic archive and the end-to-end miniature of Round 7, on the CPU and without any real array.

The archive has the layout, catalogs and side tables of the real one: flagged and clean parents in one family, a
repeated material ID, a partial view, an extra unrotated folder and a parent without a free view. The stacks of
reserved, test and withheld specimens are unreadable text files, so opening one by mistake fails loudly. The patterns
are lattices of blurred spots (``dataPots``) and of disks (``dataMeas``). The numbers of the miniature mean nothing.

.. code-block:: bash

    eval "$(python -m bragg_spotiflow.round7 make-smoke <folder>)"
    python -m bragg_spotiflow.round7 run prepare && python -m bragg_spotiflow.round7 run gpu --device cpu
    python -m bragg_spotiflow.round7 run post && python -m bragg_spotiflow.round7 check-smoke
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.signal import fftconvolve

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import frame_masks, label_mean, mean_plane
from bragg_spotiflow.config import PROJECT_ROOT, frame_table_sha256, load_config, read_json, sha256_file
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS, _plane_digest, disk_radius_px, reduced_composition
from bragg_spotiflow.round7.settings import DEFAULT_ROUND7, KIND_NAMES, KINDS, Settings

ANGLES = (1, 2, 4)
DEPTHS = 4
# name, role, crystal system, distorted cell, zone views, free views, family
PARENTS = (
    ("d0", "detector", "cubic", False, 2, 2, "fam-d0"), ("d1", "detector", "tetragonal", False, 1, 1, "fam-d1"),
    ("d1x", "detector", "tetragonal", True, 1, 1, "fam-d1"), ("h0", "head", "cubic", False, 1, 1, "fam-h0"),
    ("v0", "validation", "cubic", False, 2, 1, "fam-v0"), ("v1", "validation", "orthorhombic", False, 1, 2, "fam-v1"),
    ("v2", "validation", "tetragonal", False, 1, 1, "fam-v2"), ("v3", "validation", "cubic", False, 1, 0, "fam-v3"),
    ("t0", "test", "cubic", False, 1, 1, "fam-t0"), ("w0", "withheld", "cubic", False, 1, 1, "fam-w0"))


def identifier(*parts: Any) -> str:
    """A reproducible UUID for a named object of the synthetic archive.

    .. code-block:: python

        identifier("v0", "Z", 0)
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(map(str, parts))))


# ---------------------------------------------------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------------------------------------------------


def synthetic_probe(angle: int) -> np.ndarray:
    """A centered top-hat probe of the nominal radius.

    .. code-block:: python

        synthetic_probe(4).sum()
    """
    rows, cols = np.indices(a7.SHAPE)
    return (np.hypot(rows - 128, cols - 128) <= disk_radius_px(angle)).astype(np.float32) * 0.9


def synthetic_view(seed: int, depths: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """``(dataMeas, dataPots)`` of a view at the three angles: one random lattice with some close pairs of spots.

    .. code-block:: python

        meas, pots = synthetic_view(0, 4)[2]
    """
    rng = np.random.default_rng(seed)
    turn, length = rng.uniform(0, np.pi), rng.uniform(12, 17)
    a = length * np.array([np.sin(turn), np.cos(turn)])
    turn += np.deg2rad(rng.uniform(75, 105))
    b = length * rng.uniform(0.9, 1.3) * np.array([np.sin(turn), np.cos(turn)])
    h, k = (x.ravel() for x in np.meshgrid(np.arange(-14, 15), np.arange(-14, 15)))
    g = h[:, None] * a + k[:, None] * b
    g = g[(np.abs(g) < 120).all(axis=1)]
    strength = np.exp(-np.hypot(*g.T) / 100 + rng.normal(0, 0.4, len(g)))
    twin = rng.random(len(g)) < 0.15                       # a second spot of similar strength 2.6 to 3.9 px away
    way = rng.uniform(0, 2 * np.pi, twin.sum())
    step = rng.uniform(2.6, 3.9, twin.sum())[:, None] * np.column_stack([np.sin(way), np.cos(way)])
    g = np.concatenate([g, g[twin] + step]) + 128
    strength = np.concatenate([strength, strength[twin] * rng.uniform(0.6, 1.0, twin.sum())])
    phase = rng.uniform(0, 2 * np.pi, len(g))
    axis = np.arange(256)
    spread_r, spread_c = (np.exp(-(axis[:, None] - g[:, i]) ** 2 / (2 * 0.8**2)) for i in (0, 1))
    out = {}
    for angle in ANGLES:
        probe = synthetic_probe(angle)
        probe = probe / probe.sum()
        meas, pots = (np.zeros((*a7.SHAPE, depths), np.float32) for _ in range(2))
        for t in range(depths):
            weight = strength * (1.1 + np.sin(phase + 0.7 * t)) * rng.normal(1, 0.03, len(g))
            spots = (spread_r * weight) @ spread_c.T
            noise = rng.random((2, *a7.SHAPE))
            pots[:, :, t] = spots * 1e-2 + 2e-6 * (1 + noise[0])
            # The probe is centered on pixel 128, so that part of the full convolution keeps the spots in place.
            disks = np.maximum(fftconvolve(spots, probe)[128:384, 128:384], 0)
            meas[:, :, t] = disks * 0.25 + 2e-4 * (1 + 0.2 * noise[1])
        out[angle] = meas, pots
    return out


def write_stack(path: Path, meas: np.ndarray, pots: np.ndarray, angle: int) -> None:
    """One HDF5 stack with the data sets of the archive.

    .. code-block:: python

        write_stack(folder / f"{sim}_training.h5", meas, pots, 2)
    """
    q = a7.EXPECTED_Q
    with h5py.File(path, "w") as f:
        for name, value in {"dataMeas": meas, "dataPots": pots, "dataProbe": synthetic_probe(angle),
                            "qx": q.reshape(256, 1, 1), "qy": q.reshape(1, 256, 1),
                            "thicknesses": 20 * np.arange(1, meas.shape[2] + 1)}.items():
            f.create_dataset(name, data=value)


# ---------------------------------------------------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------------------------------------------------


def _side_table(child: str, row_id: int, kind: str, material: str) -> pd.DataFrame:
    """The simulation table of one folder, with the index and object types of the real ones."""
    sims = [identifier(child, a) for a in ANGLES]
    recipe = {"E0": 300, "probeDefocus": 0, "numFP": 1, "sliceThickness": 2, "numSlices": 10, "potBound": 2,
              "realspacePixelSizeX": 0.09765625, "realspacePixelSizeY": 0.09765625, "algorithm": "multislice",
              "simulation_program": "pyprismatic"}
    return pd.DataFrame({
        "uuid": [uuid.UUID(child)] * 3, "row_id": row_id, "mat_id": material,
        "rotation_type": "unrotated" if kind == "U" else KIND_NAMES[kind], "probeSemiangle": ANGLES,
        "alphaBeamMax": [2, 4, 8], "no_pixels": [[512, 512]] * 3, "cell_size": [[50, 50, 500]] * 3,
        "filenameOutput": [Path(f"/data/{child}/{m}_prismatic.h5") for m in sims],
        **{k: [v] * 3 for k, v in recipe.items()}}, index=sims)


def make_archive(home: Path, parents: Sequence[tuple[Any, ...]] = PARENTS, depths: int = DEPTHS) -> dict[str, Any]:
    """Write both archives, the audit tables and the older run records below ``home``; returns counts and prints.

    .. code-block:: python

        make_archive(tmp_path)["counts"]["clean_parents"]
    """
    layout = yaml.safe_load(DEFAULT_ROUND7.read_text())["data"]
    roots = {k: home / "data" / v for k, v in layout["roots"].items()}
    runs = home / "runs"
    for folder in (*roots.values(), home / "lattice", (home / "data" / layout["registry"]).parent,
                   *(runs / f"sf-bragg-{x}" for x in ("v2/audit", "v2/manifest", "round5", "round6", "a8-v1/sites",
                                                      "a8-v1/ignore"))):
        folder.mkdir(parents=True, exist_ok=True)
    rule = yaml.safe_load((PROJECT_ROOT / "configs" / "a8.yaml").read_text())["rule"]
    catalog, entities, families, cells, audit, frames = [], [], [], [], [], []
    readable = [r in ("detector", "validation") and not bad for _, r, _, bad, z, f, _ in parents
                for _ in range(1 + z + f)]
    with ProcessPoolExecutor(8) as pool:
        waiting = {i: pool.submit(synthetic_view, i, depths) for i, good in enumerate(readable) if good}
        patterns = {i: job.result() for i, job in waiting.items()}
    seed = 0
    for row_id, (name, role, system, distorted, zones, frees, family) in enumerate(parents, start=100):
        parent, material = identifier(name), f"mp-{family}"
        facts = {"row_id": row_id, "mat_id": material, "pretty_formula": f"X{family}", "full_formula": f"X{family}2",
                 "space_group_number": 1 + row_id, "space_group_symbol": "P1", "space_group_system": system,
                 "atomic_numbers": [11 + int(family[-1]), 17, ord(family[4])]}
        views = [("U", parent)]
        views += [(k, identifier(name, k, i)) for k, n in (("Z", zones), ("F", frees)) for i in range(n)]
        cell = np.array([[4.0, 0, 0], [0, 5.0, 0], [1.0 if distorted else 0.0, 0, 6.0]])
        cells.append({"uuid": parent, **{f"M{i}{j}": cell[i, j] for i in range(3) for j in range(3)}})
        audit.append({"uuid": parent, "distorted": distorted, "system_changed": distorted})
        split = role if role not in ("detector", "head") else "train"
        families.append({"uuid": parent, "family_id": family, "system": system, "xyz_sha256": identifier(name, "xyz"),
                         "split": split, "group": role})
        for i, (kind, child) in enumerate(views):
            zone = {"u": 1.0, "v": 1.0, "w": float(i)} if kind == "Z" else dict.fromkeys("uvw", np.nan)
            catalog.append({"uuid": uuid.UUID(child), "rotation_type": "unrotated" if kind == "U" else KIND_NAMES[kind],
                            **facts, **zone, "theta_1": 0.1 * i, "phi": 0.2, "theta_2": 0.3, "rotation_seed": seed,
                            "seed": seed, "structure_save_name": f"/data/{child}/structure.xyz"})
            if kind != "U":
                same = [identifier(p[0]) for p in parents if p[6] == family]
                entities.append({"entity": child, "kind": "orientation", "parent_uuid": ";".join(sorted(same))})
            folder = roots["unrotated_main" if kind == "U" else "rotated_main"] / child
            folder.mkdir()
            table = _side_table(child, row_id, kind, material)
            table.to_pickle(folder / layout["sidecar"])
            data = patterns.get(seed, {})
            seed += 1
            for angle, sim in zip(ANGLES, table.index, strict=True):
                path = folder / f"{sim}_training.h5"
                if data:
                    write_stack(path, *data[angle], angle)
                else:
                    path.write_text("closed: this file must never be opened\n")
                if kind == "U":
                    digests = [[_plane_digest(x[:, :, t]) for t in range(depths)] for x in data[angle]] if data \
                        else [["closed"] * depths] * 2
                    frames += [{"frame_id": f"{child}/{sim}/t{t:02d}", "uuid": child, "sim_id": sim, "depth_index": t,
                                "alpha_mrad": angle, "family_id": family, "split": split, "meas_digest": m,
                                "pots_digest": p} for t, (m, p) in enumerate(zip(*digests, strict=True))]
            if kind == "U" and data:
                _archive_labels(runs / "sf-bragg-a8-v1", child, data, rule)
    _special_folders(roots["rotated_main"], layout["sidecar"], parents)
    table = pd.DataFrame(catalog)
    table.to_pickle(roots["unrotated_main"] / layout["rotation_catalog"])
    original = table[table["rotation_type"] == "unrotated"]
    original.to_pickle(roots["unrotated_main"] / layout["unrotated_catalog"])
    # The simulation catalog has one row per angle and an integer index.
    pd.concat([original] * 3, ignore_index=True).to_pickle(roots["unrotated_main"] / layout["simulation_catalog"])
    pd.DataFrame(entities).to_csv(home / "data" / layout["registry"], index=False)
    pd.DataFrame(cells).to_csv(home / "lattice" / "lattice_scan.csv", index=False)
    pd.DataFrame(audit).to_csv(home / "lattice" / "lattice_audit.csv", index=False)
    known = pd.DataFrame(families)
    known.drop(columns="group").to_csv(runs / "sf-bragg-v2" / "audit" / "families.csv", index=False)
    inner = known.loc[known["split"] == "train", ["family_id", "group"]].drop_duplicates()
    for old in ("round5", "round6"):
        inner.to_csv(runs / f"sf-bragg-{old}" / "inner_split.csv", index=False)
    manifest = pd.DataFrame(frames)
    manifest.to_parquet(runs / "sf-bragg-v2" / "manifest" / "frames.parquet", index=False)
    (runs / "sf-bragg-v2" / "manifest" / "split.json").write_text(json.dumps({
        "split_sha256": frame_table_sha256(manifest, MANIFEST_HASH_COLUMNS), "manifest_sha256": "synthetic"}))
    return {"parents": parents, "roots": roots, "runs": runs, "compositions": [
        reduced_composition(z) for z in original["atomic_numbers"]]}


def _archive_labels(root: Path, child: str, data: Mapping[int, tuple[np.ndarray, np.ndarray]], rule: dict[str, Any]
                    ) -> None:
    """Labels of an original specimen in the files of the archived A8 run."""
    from bragg_spotiflow.round7.arrays import site_table

    depths = data[1][1].shape[2]
    packed = np.zeros((depths, 3, 256, 32), np.uint8)
    tables = []
    for t in range(depths):
        sites = label_mean(mean_plane([np.ascontiguousarray(data[a][1][:, :, t]) for a in ANGLES]), rule)
        tables.append(site_table(sites, t))
        for k, a in enumerate(ANGLES):
            packed[t, k] = np.packbits(frame_masks(sites, a, rule["ignore_radius_px"])[0], axis=1)
    pd.concat(tables, ignore_index=True).to_parquet(root / "sites" / f"{child}.parquet", index=False)
    np.save(root / "ignore" / f"{child}.npy", packed)


def _special_folders(rotated: Path, sidecar: str, parents: Sequence[tuple[Any, ...]]) -> None:
    """An extra unrotated simulation in the rotated archive, a scratch folder, and a view that lost one stack."""
    extra = identifier("extra")
    (rotated / extra).mkdir()
    _side_table(extra, 999, "U", "mp-extra").to_pickle(rotated / extra / sidecar)
    (rotated / "dask-worker-space").mkdir()
    # The second free view of the first detector parent becomes a partial view.
    name = next(p[0] for p in parents if p[5] > 1)
    child = identifier(name, "F", 1)
    (rotated / child / f"{identifier(child, 2)}_training.h5").unlink()


# ---------------------------------------------------------------------------------------------------------------------
# Miniature
# ---------------------------------------------------------------------------------------------------------------------


def expected_counts(parents: Sequence[tuple[Any, ...]] = PARENTS) -> dict[str, int]:
    """The reconciliation numbers of the synthetic archive, written down from its description and not measured.

    .. code-block:: python

        expected_counts()["flagged_parents"]        # 1
    """
    of = {r: {p[6] for p in parents if p[1] == r} for r in ("detector", "head", "validation", "test", "withheld")}
    zones, frees = sum(p[4] for p in parents), sum(p[5] for p in parents)
    flagged = [p for p in parents if p[3]]
    clean = len(parents) - len(flagged)
    flagged_views = sum(p[4] + p[5] for p in flagged)
    clean_views = zones + frees - 1 - flagged_views                                        # one view is partial
    return {"parents": len(parents), "families": len({p[6] for p in parents}),
            **{f"families_{r}": len(v) for r, v in of.items()}, "present_Z": zones, "present_F": frees,
            "complete_Z": zones, "complete_F": frees - 1, "extra_unrotated": 1, "partial_rotated": 1,
            "flagged_parents": len(flagged), "flagged_views": flagged_views, "clean_parents": clean,
            "clean_views": clean_views, "frames_U": clean * 75, "frames_ZF": clean_views * 75}


def smoke_config(home: Path, depths: int = DEPTHS) -> dict[str, Any]:
    """The Round 7 configuration with small samples and the identity of the synthetic archive.

    .. code-block:: python

        smoke_config(tmp_path)["training"]["triplet_multiple"]        # 8
    """
    from bragg_spotiflow.round7.census import inventory_sha256, list_archive

    r7 = yaml.safe_load(DEFAULT_ROUND7.read_text())
    d, roots = r7["data"], {k: home / "data" / v for k, v in r7["data"]["roots"].items()}
    split = read_json(home / "runs" / "sf-bragg-v2" / "manifest" / "split.json")
    r7["census"]["fingerprints"] = {
        "rotation_catalog": sha256_file(roots["unrotated_main"] / d["rotation_catalog"]),
        "simulation_catalog": sha256_file(roots["unrotated_main"] / d["simulation_catalog"]),
        "registry": sha256_file(home / "data" / d["registry"]),
        "rotated_inventory": inventory_sha256(list_archive(roots["rotated_main"])), "split": split["split_sha256"],
        "manifest": split["manifest_sha256"],
        "inner_split": sha256_file(home / "runs" / "sf-bragg-round6" / "inner_split.csv")}
    r7["census"]["expected"] = expected_counts()
    r7["integrity"]["pilot"] |= {"views_per_system_and_kind": 1, "depth_indices": [0, depths - 1]}
    r7["integrity"]["near_duplicate"]["depth_indices"] = [1, depths - 1]
    r7["integrity"]["registration"]["min_depths"] = 2
    for name, n in (("progress", 2), ("diagnostic", 2), ("training", 2)):
        r7["panels"][name]["frames"] = n
    r7["training"] |= {"triplet_multiple": 8, "checkpoint_every_updates": 2}
    r7["evaluation"] |= {"family_support_sites": 1, "family_support_families": 1, "bootstrap": {"draws": 40, "seed": 0}}
    r7["diagnostics"] |= {"null_draws": 2, "phases_per_side": 2, "synthetic_directions_deg": [0.0],
                          "matcher_sizes": [[30, 10]]}
    r7["resources"] |= {"decode_workers": 4, "timed_updates": 2, "warmup_updates": 1, "pace_check_updates": 2,
                        "min_free_disk_gb": 1, "prepare_cpus": 8, "post_cpus": 8}
    r7["v2_overrides"] = {"data": {"n_depths": depths},
                          "train": {"effective_batch": 8, "microbatch": 8, "num_workers": 0}}
    r7["package"], r7["smoke"] = str(home / "package"), True
    return r7


def make_smoke(home: Path) -> dict[str, str]:
    """Create the miniature in an empty folder and return the environment that points at it.

    .. code-block:: python

        make_smoke(tmp_path / "mini")["BRAGG_ROUND7_CONFIG"]
    """
    real = load_config()["paths"]["checkpoint_cache"]               # the cached layer layout; nothing is downloaded
    home = Path(home).resolve()
    if home.exists() and any(home.iterdir()):
        raise FileExistsError(f"{home} is not empty")
    home.mkdir(parents=True, exist_ok=True)
    make_archive(home)
    # The cache is named below the runs folder, as in a real run. The package shortens the names of its known folders
    # only, and a path outside them would stay absolute.
    cache = home / "runs" / "cache" / "spotiflow"
    cache.parent.mkdir()
    cache.symlink_to(real)
    config = home / "round7_smoke.yaml"
    config.write_text(yaml.safe_dump(smoke_config(home), sort_keys=False))
    return {"BRAGG_ROUND7_CONFIG": str(config), "BRAGG_ROUND7_DATA": str(home / "data"),
            "BRAGG_ROUND7_LATTICE": str(home / "lattice"), "BRAGG_SPOTIFLOW_RUNS": str(home / "runs"),
            "SPOTIFLOW_CACHE_DIR": str(cache)}


def check_smoke(s: Settings) -> dict[str, Any]:
    """What only the miniature can show: the planned cohort, no read of a closed file, and a verified package.

    .. code-block:: python

        check_smoke(load_settings())["files_opened"]
    """
    from bragg_spotiflow.round7.guard import access_summary

    if not s.r7.get("smoke"):
        raise RuntimeError("check-smoke applies to the miniature only")
    access = access_summary(s.layout.accounting / "access")
    if access["roles"] != ["detector", "validation"]:
        raise AssertionError(f"roles that were opened: {access['roles']}")
    final = pd.read_parquet(s.layout.manifest / "final_views.parquet")
    panel = final.groupby("panel").size().to_dict()
    matched = final[final["panel"].isin(["train", "primary"])].groupby("panel")["kind"].value_counts().to_dict()
    if any(matched[p, k] != n for p, n in (("train", 2), ("primary", 3)) for k in KINDS):
        raise AssertionError(f"unexpected panels: {matched}")
    verification = read_json(s.package / "metadata" / "verification.json")
    if verification["problems"]:
        raise AssertionError(verification["problems"])
    return {"files_opened": access["files"], "panels": panel, "package": str(s.package)}


__all__ = ["DEPTHS", "PARENTS", "check_smoke", "expected_counts", "identifier", "make_archive", "make_smoke",
           "smoke_config", "synthetic_probe", "synthetic_view", "write_stack"]
