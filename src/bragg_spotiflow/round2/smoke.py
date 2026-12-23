"""Isolated end-to-end smoke data: a miniature source run and configuration in a separate runs root.

Every frame comes from the v2 **train and validation** splits. The smoke "test" split is made of validation families,
so the chain (lock, test guard, test scoring) is exercised without opening real test data. Inputs, labels and v2
candidates are copied from the v2 run, which stays untouched.

.. code-block:: python

    env = make_smoke(load_settings())
    env["BRAGG_ROUND2_CONFIG"], env["BRAGG_SPOTIFLOW_RUNS"]
"""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bragg_spotiflow.config import frame_table_sha256, read_json, write_json
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS
from bragg_spotiflow.inputs import frame_order_sha256, open_inputs
from bragg_spotiflow.labels import _label_path
from bragg_spotiflow.round2.settings import Settings

DEPTHS = {"train": (4, 12, 20), "validation": (3, 12, 20), "test": (6, 18)}
SPECIMENS = {"train": 4, "validation": 4, "test": 3}


def _pick(manifest: pd.DataFrame, split: str, families: list[str], depths: tuple[int, ...]) -> pd.DataFrame:
    """All three angles of the first specimen of each family at a few thicknesses."""
    rows = manifest[(manifest["split"] == split) & manifest["family_id"].isin(families)]
    first = rows.groupby("family_id")["uuid"].min()
    return rows[rows["uuid"].isin(first) & rows["depth_index"].isin(depths)]


def make_smoke(s: Settings) -> dict[str, str]:
    """Create ``<runs>/sf-bragg-round2-smoke`` afresh and return the environment that points the chain at it.

    .. code-block:: python

        make_smoke(load_settings())
    """
    home = Path(s.v2["paths"]["runs_root"]) / f"{s.r2['experiment_id']}-smoke"
    marker = home / "SMOKE"
    if home.exists():
        if not marker.is_file():
            raise RuntimeError(f"{home} exists and was not made by the smoke test")
        shutil.rmtree(home)
    src, out = s.layout.source, home / "source"
    out.mkdir(parents=True)
    marker.write_text("created by the Round 2 smoke test; safe to delete\n")

    manifest = pd.read_parquet(src / "manifest" / "frames.parquet")
    fam = {k: sorted(manifest.loc[manifest["split"] == k, "family_id"].unique()) for k in ("train", "validation")}
    n = SPECIMENS
    parts = {"train": _pick(manifest, "train", fam["train"][:n["train"]], DEPTHS["train"]),
             "validation": _pick(manifest, "validation", fam["validation"][:n["validation"]], DEPTHS["validation"]),
             "test": _pick(manifest, "validation", fam["validation"][-n["test"]:], DEPTHS["test"])}
    origin = {"train": "train", "validation": "validation", "test": "validation"}
    small = pd.concat([p.assign(split=k) for k, p in parts.items()]).sort_index()
    (out / "manifest").mkdir()
    small.to_parquet(out / "manifest" / "frames.parquet")
    ordered = small.sort_values("frame_id")
    write_json(out / "manifest" / "split.json", {
        "split_sha256": frame_table_sha256(ordered, MANIFEST_HASH_COLUMNS),
        "manifest_sha256": frame_table_sha256(ordered, list(ordered.columns)), "note": "smoke subset"})

    (out / "inputs").mkdir()
    baseline = f"{s.r2['source']['baseline']}-s0"
    predictions = src / "evaluation" / "candidates" / f"{baseline}_validation.parquet"
    (out / "evaluation" / "candidates").mkdir(parents=True)
    for split, source in origin.items():
        whole = manifest[manifest["split"] == source].reset_index(drop=True)
        frames = small[small["split"] == split].reset_index(drop=True)
        pos = pd.Series(np.arange(len(whole)), index=whole["frame_id"]).loc[frames["frame_id"]].to_numpy()
        cache = open_inputs(s.layout, source, whole)
        with open(out / "inputs" / f"{split}.f32", "wb") as fh:
            np.save(fh, np.asarray(cache[pos]))
        write_json(out / "inputs" / f"{split}.json", {"frame_order_sha256": frame_order_sha256(frames)})
        if source == "validation" and predictions.is_file():
            c = pd.read_parquet(predictions)
            c = c[np.isin(c["frame"].to_numpy(), pos)].copy()
            c["frame"] = pd.Series(np.arange(len(pos)), index=pos).loc[c["frame"]].to_numpy()
            families = {f: i for i, f in enumerate(sorted(frames["family_id"].unique()))}
            c["family"] = frames["family_id"].map(families).to_numpy()[c["frame"]]
            c.sort_values(["frame", "rank"]).to_parquet(
                out / "evaluation" / "candidates" / f"{baseline}_{split}.parquet", index=False)
    small_layout = copy.copy(s.layout)
    object.__setattr__(small_layout, "source", out)
    version = s.v2["a7"]["label_version"]
    for rel in small["rel_path"].unique():
        dest = _label_path(small_layout, version, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_label_path(s.layout, version, rel), dest)
    fit = src / "fits" / baseline / "fit.json"
    if fit.is_file():
        write_json(out / "fits" / baseline / "fit.json", {"init": read_json(fit)["init"]})

    r2 = copy.deepcopy(s.r2)
    r2 |= {"experiment_id": "run", "publish": False, "v2_overrides": {
        "train": {"effective_batch": 6, "microbatch": 6, "num_workers": 2, "validation_subset_per_angle": 4}}}
    r2["source"] |= {"experiment_id": "source", "split_sha256": None, "manifest_sha256": None, "frames": {},
                     "families": {}}
    r2["training"] |= {"max_epochs": 3, "historical_update": 7, "min_epochs": 1, "checkpoint_every_updates": 3,
                       "panel_batch": 6, "map_epochs": [1, 2, 3]}
    r2["budget"] |= {"gpu_hours": 0.5, "reserve_minutes": 1, "fit_overhead_s": 5, "calibration_updates": 1,
                     "min_common_updates": 8}
    r2["evaluation"]["bootstrap"] = {"draws": 100, "seed": 0}
    r2["audit"] |= {"min_spacing_frames": 6, "review_panels": 20}
    r2["figures"] |= {"epochs": [1, 2, 3], "frames_per_angle": 2, "test_frames_per_angle": 1}
    config = home / "round2_smoke.yaml"
    config.write_text(yaml.safe_dump(r2, sort_keys=False))
    return {"BRAGG_SPOTIFLOW_RUNS": str(home), "BRAGG_ROUND2_CONFIG": str(config),
            "SPOTIFLOW_CACHE_DIR": s.v2["paths"]["checkpoint_cache"]}
