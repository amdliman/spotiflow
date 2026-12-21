"""Environment report, data audit, A7 fixture parity, visual pair checks and per-split caches.

.. code-block:: python

    env = environment_report(cfg)
    audit = run_audit(cfg, layout, full=True, workers=32)
    prepare_split(cfg, layout, "train", workers=32)
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from bragg_spotiflow import a7, data
from bragg_spotiflow.config import Layout, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.inputs import build_input_cache, log_window
from bragg_spotiflow.labels import geometric_mask, split_labels

PACKAGES = ("spotiflow", "torch", "torchvision", "lightning", "numpy", "scipy", "pandas", "h5py", "pyarrow",
            "py4DSTEM", "scikit-image", "scikit-learn", "matplotlib", "csbdeep", "pyyaml")


def environment_report(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Interpreter, upstream package location, versions, GPU and CUDA runtime; fails on a version mismatch.

    Raises
    ------
    RuntimeError
        If spotiflow or torch differ from the pinned versions, or spotiflow is imported from the checkout.

    .. code-block:: python

        environment_report(cfg)["spotiflow_file"]
    """
    import spotiflow
    import torch

    env = cfg["environment"]
    out = {"sys_executable": sys.executable, "python": platform.python_version(), "platform": platform.platform(),
           "spotiflow_file": spotiflow.__file__, "spotiflow_version": spotiflow.__version__,
           "versions": {p: _version(p) for p in PACKAGES}, "torch_cuda_runtime": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available(),
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    problems = []
    if out["spotiflow_version"] != env["spotiflow_version"]:
        problems.append(f"spotiflow {out['spotiflow_version']} != {env['spotiflow_version']}")
    if torch.__version__ != env["torch_version"]:
        problems.append(f"torch {torch.__version__} != {env['torch_version']}")
    if "site-packages" not in out["spotiflow_file"]:
        problems.append(f"spotiflow imported from {out['spotiflow_file']} (not the installed package)")
    if Path(sys.prefix).resolve() != Path(env["prefix"]).resolve():
        problems.append(f"interpreter prefix {sys.prefix} != {env['prefix']}")
    out["problems"] = problems
    if problems:
        raise RuntimeError("; ".join(problems))
    return out


def _version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


# ---------------------------------------------------------------------------------------------------------------------
# A7 fixtures and pairing checks
# ---------------------------------------------------------------------------------------------------------------------


def _reference_a7(path: str) -> Any:
    spec = importlib.util.spec_from_file_location("reference_a7", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def a7_fixture_check(cfg: Mapping[str, Any], catalog: pd.DataFrame) -> dict[str, Any]:
    """Reproduce the legacy A7 fixtures from the original files and compare with the source module bitwise.

    Returns per fixture: accepted count, expected count, maximum ULP difference against the legacy export, and
    whether this port and the read-only source module give identical arrays.

    .. code-block:: python

        a7_fixture_check(cfg, catalog)["P46204"]["accepted"]   # 278
    """
    expected = pd.read_csv(cfg["paths"]["a7_fixture_csv"])
    ref_mod = _reference_a7(cfg["paths"]["a7_reference_source"])
    out: dict[str, Any] = {"fixture_csv_sha256": sha256_file(cfg["paths"]["a7_fixture_csv"]),
                           "reference_source_sha256": sha256_file(cfg["paths"]["a7_reference_source"])}
    for fx in cfg["a7"]["fixtures"]:
        row = catalog[(catalog["uuid"] == fx["uuid"]) & (catalog["alpha_mrad"] == fx["alpha_mrad"])].iloc[0]
        if row["sim_id"] != fx["sim_id"]:
            raise ValueError(f"{fx['sample_id']}: catalog sim_id {row['sim_id']} != {fx['sim_id']}")
        with h5py.File(Path(cfg["paths"]["data_root"]) / row["rel_path"], "r") as f:
            plane = np.ascontiguousarray(f["dataPots"][:, :, fx["t_index"]])
            qx, qy = f["qx"][()].ravel(), f["qy"][()].ravel()
            thick = int(f["thicknesses"][fx["t_index"]])
        mine = a7.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=float(fx["alpha_mrad"]), energy_kV=300.0)
        theirs = ref_mod.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=float(fx["alpha_mrad"]), energy_kV=300.0)
        exp = expected[expected["sample_id"] == fx["sample_id"]].sort_values("rank")
        got = mine.peaks.reset_index(drop=True)
        ulp = {}
        if len(got) == len(exp):
            for c in ("row", "col", "z", "I_G"):
                a, b = got[c].to_numpy(np.float64), exp[c].to_numpy(np.float64)
                ulp[c] = float(np.max(np.abs(a - b) / np.spacing(np.maximum(np.abs(a), np.abs(b))))) if len(a) else 0
        out[fx["sample_id"]] = {
            "uuid": fx["uuid"], "sim_id": fx["sim_id"], "alpha_mrad": fx["alpha_mrad"], "t_index": fx["t_index"],
            "thickness_A_file": thick, "thickness_A_expected": fx["thickness_A"], "accepted": len(got),
            "expected": fx["accepted"], "export_rows": len(exp), "max_ulp": ulp,
            "ulp_ok": bool(ulp) and max(ulp.values()) <= cfg["a7"]["max_ulp"],
            "identical_to_source_module": bool(got.equals(theirs.peaks.reset_index(drop=True)) and np.array_equal(
                mine.ignore_mask, theirs.ignore_mask)),
            "ignored_pixels": int(mine.ignore_mask.sum())}
        out[fx["sample_id"]]["ok"] = bool(len(got) == fx["accepted"] == len(exp) and out[fx["sample_id"]]["ulp_ok"]
                                          and out[fx["sample_id"]]["identical_to_source_module"]
                                          and thick == fx["thickness_A"])
    return out


def pairing_figure(cfg: Mapping[str, Any], manifest: pd.DataFrame, path: Path, n: int = 6) -> pd.DataFrame:
    """Visual check of several training pairs: measured window with A7 centers, and the potential plane.

    Frames are picked deterministically (hash order) across the three angles. Also returns, per frame, the fraction
    of A7 centers that sit within 2 px of a local maximum of the measured image (alignment evidence).

    .. code-block:: python

        table = pairing_figure(cfg, manifest, layout.audit / "pairs.png")
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree

    train = manifest[manifest["split"] == "train"].copy()
    train["key"] = [json_sha256(["pairs", f]) for f in train["frame_id"]]
    picks = pd.concat([g.sort_values("key").head(n // 3) for _, g in train.groupby("alpha_mrad")])
    fig, axes = plt.subplots(len(picks), 2, figsize=(8, 4 * len(picks)))
    rows = []
    for ax, (_, r) in zip(np.atleast_2d(axes), picks.iterrows(), strict=True):
        with h5py.File(Path(cfg["paths"]["data_root"]) / r["rel_path"], "r") as f:
            meas = f["dataMeas"][:, :, r["depth_index"]]
            pots = f["dataPots"][:, :, r["depth_index"]]
            qx, qy = f["qx"][()].ravel(), f["qy"][()].ravel()
        res = a7.detect_a7(np.ascontiguousarray(pots), qx=qx, qy=qy, alpha_mrad=float(r["alpha_mrad"]),
                           energy_kV=300.0)
        w = log_window(meas, cfg["inputs"]["log_offset"], cfg["inputs"]["log_ceiling"])
        peaks = res.peaks[["row", "col"]].to_numpy()
        lm = np.argwhere((maximum_filter(meas, size=5) == meas) & geometric_mask(float(r["alpha_mrad"])))
        near = (cKDTree(lm).query(peaks)[0] <= 2.0).mean() if len(peaks) and len(lm) else np.nan
        rows.append({"frame_id": r["frame_id"], "alpha_mrad": r["alpha_mrad"], "thickness_A": r["thickness_A"],
                     "a7_peaks": len(peaks), "fraction_peaks_near_meas_maximum": float(near)})
        ax[0].imshow(w, cmap="gray", origin="upper")
        ax[0].scatter(peaks[:, 1], peaks[:, 0], s=12, facecolors="none", edgecolors="lime", linewidths=0.6)
        ax[0].set_title(f"dataMeas window + A7 ({r['alpha_mrad']} mrad, {r['thickness_A']} A)", fontsize=8)
        ax[1].imshow(np.log1p(pots), cmap="magma", origin="upper")
        ax[1].set_title(f"log1p dataPots, {len(peaks)} A7 centers; near meas max {near:.2f}", fontsize=8)
        for a in ax:
            a.set_xlabel("column (qy)")
            a.set_ylabel("row (qx)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Audit and per-split caches
# ---------------------------------------------------------------------------------------------------------------------


def run_audit(cfg: Mapping[str, Any], layout: Layout, full: bool, workers: int,
              subset_stacks: Sequence[str] | None = None) -> dict[str, Any]:
    """Catalog and stack audit, families, split, frame manifest, architecture comparison and A7 fixtures.

    With ``subset_stacks`` only those stacks are audited (a bounded login-node check); the manifest is then written
    as ``frames_subset.parquet`` and never used for training.

    .. code-block:: python

        record = run_audit(cfg, layout, full=True, workers=32)
    """
    from bragg_spotiflow.model import compare_architectures

    layout.audit.mkdir(parents=True, exist_ok=True)
    catalog = data.read_catalog(cfg)
    stacks = data.audit_stacks(cfg, catalog, full=full, workers=workers, subset=subset_stacks)
    families = data.build_families(cfg, catalog)
    split = data.assign_split(cfg, families)
    manifest, record = data.build_manifest(cfg, catalog, stacks, split)
    subset = subset_stacks is not None
    stacks.drop(columns=[c for c in ("meas_digests", "pots_digests") if c in stacks]).to_csv(
        layout.audit / ("stacks_subset.csv" if subset else "stacks.csv"), index=False)
    families.merge(split[["uuid", "split", "split_reason"]], on="uuid").to_csv(layout.audit / "families.csv",
                                                                                  index=False)
    radius = stacks[["alpha_mrad", "probe_radius_half_max_px"]].groupby("alpha_mrad").agg(["min", "max"])
    geometry = {"disk_radius_px_formula": {a: data.disk_radius_px(a) for a in (1, 2, 4)},
                "probe_half_max_radius_px": {int(a): [float(v) for v in radius.loc[a].to_numpy()]
                                             for a in radius.index},
                "direct_beam_radius_px": {a: a7.direct_beam_radius_px(a) for a in (1, 2, 4)},
                "wavelength_A": a7.WAVELENGTH_A}
    out = {"full": full, "subset": subset, "catalog_rows": len(catalog), "specimens": int(catalog["uuid"].nunique()),
           "stacks_audited": len(stacks), "stacks_ok": int(stacks["ok"].sum()), "families": int(
               families["family_id"].nunique()), "recipe_ok_rows": int(catalog["recipe_ok"].sum()),
           "catalog_sha256": sha256_file(Path(cfg["paths"]["data_root"]) / cfg["data"]["catalog"]),
           "geometry": geometry, "split": record}
    if full and not subset:
        out["pots_argmax_at_center_frames"] = int(stacks["pots_argmax_at_center"].sum())
    out["architecture"] = compare_architectures(cfg)
    out["a7_fixtures"] = a7_fixture_check(cfg, catalog)
    if not subset:
        layout.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_parquet(layout.manifest_path, index=False)
        write_json(layout.split_record, record)
        pairs = pairing_figure(cfg, manifest, layout.audit / "pairs.png")
        pairs.to_csv(layout.audit / "pairs.csv", index=False)
        out["pairs"] = pairs.to_dict("records")
    else:
        manifest.to_parquet(layout.audit / "frames_subset.parquet", index=False)
    write_json(layout.audit / ("audit_subset.json" if subset else "audit.json"), out)
    return out


def prepare_split(cfg: Mapping[str, Any], layout: Layout, split: str, workers: int) -> dict[str, Any]:
    """Input cache and A7 label cache of ``train`` or ``validation``; on ``train`` also checks the window scale.

    Raises
    ------
    ValueError
        For ``test`` (opened only by the evaluation after the lock) or ``withheld``.

    .. code-block:: python

        prepare_split(cfg, layout, "train", workers=32)
    """
    if split not in ("train", "validation"):
        raise ValueError("prepare covers train and validation only; test opens after the lock")
    manifest = pd.read_parquet(layout.manifest_path)
    rec = build_input_cache(cfg, layout, manifest, split, workers=workers)
    refs, ignore = split_labels(cfg, layout, manifest, split, workers=workers)
    frames = manifest[manifest["split"] == split]
    rec["labels"] = {"references": len(refs), "ignore_pixels": len(ignore),
                     "frames_without_references": int(len(frames) - refs["frame_id"].nunique()),
                     "references_per_frame_mean": float(len(refs) / max(1, len(frames))),
                     "zero_strength_references": int((refs["I_G"] <= 0).sum()),
                     "nonfinite_strength": int((~np.isfinite(refs["I_G"])).sum())}
    if split == "train":
        hist = float(cfg["inputs"]["historical_train_max"])
        rec["window_check"] = {"train_max_intensity": rec["max_intensity"], "historical_train_max": hist,
                               "same_units": bool(abs(rec["max_intensity"] - hist) <= 1e-3 * hist),
                               "ceiling": cfg["inputs"]["log_ceiling"],
                               "train_pixels_clipped": rec["clipped_high_px"]}
    write_json(layout.inputs / f"{split}.json", rec | read_json(layout.inputs / f"{split}.json"))
    return rec
