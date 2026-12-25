"""Isolated end-to-end smoke data: miniature source, A8 and E1 runs in a separate runs root.

Every frame comes from the **train and validation** splits. The smoke "test" split is made of validation families, so
the lock, the test guard and the late test labelling run without opening real test data. The late labels then have a
known answer: the frozen A8 labels of the same validation frames (:func:`check_test_labels`). Two of the named
validation examples stand in for the historical test examples. Existing runs are only read.

.. code-block:: python

    env = make_smoke(load_settings())
    env["BRAGG_ROUND3_CONFIG"], env["BRAGG_SPOTIFLOW_RUNS"]
"""

from __future__ import annotations

import copy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bragg_spotiflow.a8 import settings as A8
from bragg_spotiflow.a8.training_cache import ARRAYS, build_split
from bragg_spotiflow.config import frame_table_sha256, read_json, write_json
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS
from bragg_spotiflow.inputs import frame_order_sha256, open_inputs
from bragg_spotiflow.round3.frames import cache_directory, load_labels, split_frames
from bragg_spotiflow.round3.settings import Settings

EMPTY = "6705f9af-d004-4fd2-843a-880541611384"      # its first slice is a valid frame without any peak
CASES = {"train": ["D03", "D19"], "validation": ["D07", "D14"], "test": ["D15", "D18"]}
EXTRA_FAMILIES, EXTRA_DEPTHS = 3, (3, 12)           # further families of each split


def _choose(s: Settings, manifest: pd.DataFrame) -> pd.DataFrame:
    """Frames of the smoke splits: the example triplets, further specimens and one triplet without peaks."""
    cases = pd.read_csv(s.layout.project / "reports/sf-bragg-a8/visual_review_data/cases.csv", dtype={"case_id": str})
    parts, used = [], set()
    for split, ids in CASES.items():
        source = "train" if split == "train" else "validation"
        named = cases[cases["case_id"].isin(ids)]
        pairs = list(zip(named["uuid"], named["depth_index"], strict=True))
        if split == "train":
            pairs.append((EMPTY, 0))
        rows = manifest[manifest["split"] == source]
        taken = rows["uuid"].isin([u for u, _ in pairs] + cases["uuid"].tolist())
        used |= set(rows.loc[taken, "family_id"])
        more = [f for f in sorted(rows["family_id"].unique()) if f not in used][:EXTRA_FAMILIES]
        used |= set(more)
        pairs += [(u, d) for u in rows[rows["family_id"].isin(more)].groupby("family_id")["uuid"].min()
                  for d in EXTRA_DEPTHS]
        keep = pd.MultiIndex.from_frame(rows[["uuid", "depth_index"]]).isin(pairs)
        parts.append(rows[keep].assign(split=split))
    return pd.concat(parts).sort_index()


def make_smoke(s: Settings) -> dict[str, str]:
    """Create ``<runs>/sf-bragg-round3-smoke`` afresh and return the environment that points the chain at it.

    .. code-block:: python

        make_smoke(load_settings())
    """
    runs = Path(s.v2["paths"]["runs_root"])
    home = runs / f"{s.r3['experiment_id']}-smoke"
    marker = home / "SMOKE"
    if home.exists():
        if not marker.is_file():
            raise RuntimeError(f"{home} exists and was not made by the smoke test")
        shutil.rmtree(home)
    source, a8_root = home / "source", home / "a8"
    (source / "manifest").mkdir(parents=True)
    (source / "inputs").mkdir()
    a8_root.mkdir()
    marker.write_text("created by the Round 3 smoke test; safe to delete\n")

    manifest = pd.read_parquet(s.layout.manifest_path)
    small = _choose(s, manifest)
    small.to_parquet(source / "manifest" / "frames.parquet")
    ordered = small.sort_values("frame_id")
    write_json(source / "manifest" / "split.json", {
        "split_sha256": frame_table_sha256(ordered, MANIFEST_HASH_COLUMNS),
        "manifest_sha256": frame_table_sha256(ordered, list(ordered.columns)), "note": "smoke subset"})
    a8 = A8.load_settings()
    table = pd.read_parquet(a8.root / "tables" / "frames.parquet")
    for name in ("sites", "ignore"):
        (a8_root / name).symlink_to(a8.root / name)
    shutil.copy2(a8.root / "labels.json", a8_root / "labels.json")
    positions = {}
    for split in CASES:
        origin = "train" if split == "train" else "validation"
        whole = manifest[manifest["split"] == origin].reset_index(drop=True)
        frames = small[small["split"] == split].reset_index(drop=True)
        pos = pd.Series(np.arange(len(whole)), index=whole["frame_id"]).loc[frames["frame_id"]].to_numpy()
        positions[split] = pos
        with open(source / "inputs" / f"{split}.f32", "wb") as fh:
            np.save(fh, np.asarray(open_inputs(s.layout, origin, whole)[pos]))
        write_json(source / "inputs" / f"{split}.json", {"frame_order_sha256": frame_order_sha256(frames)})
        if split != "test":
            build_split(replace(a8, root=a8_root), split, frames, table[table["frame_id"].isin(frames["frame_id"])], 8)

    # The E1 replay: the checkpoint itself, and its saved maxima renumbered to the smoke validation frames.
    fit, tag = s.r3["diagnosis"]["e1_checkpoint"].rsplit("-", 1)
    old, new = runs / "sf-bragg-round2", home / "sf-bragg-round2"
    (new / "fits" / fit / "epochs").mkdir(parents=True)
    (new / "evaluation" / "predictions").mkdir(parents=True)
    (new / "fits" / fit / "epochs" / f"{tag}.pt").symlink_to(old / "fits" / fit / "epochs" / f"{tag}.pt")
    name = f"{fit}-{tag}_validation_raw.parquet"
    lookup = pd.Series(np.arange(len(positions["validation"])), index=positions["validation"])
    saved = pd.read_parquet(old / "evaluation" / "predictions" / name,
                            filters=[("frame", "in", positions["validation"].tolist())])
    saved.assign(frame=saved["frame"].map(lookup).astype(np.int32)).sort_values("frame", kind="stable").to_parquet(
        new / "evaluation" / "predictions" / name, index=False)

    r3 = copy.deepcopy(s.r3)
    r3 |= {"experiment_id": "run", "package": str(home / "package"), "v2_overrides": {
        "train": {"effective_batch": 6, "microbatch": 3, "num_workers": 2, "validation_subset_per_angle": 3}}}
    r3["source"] |= {"experiment_id": "source", "split_sha256": None, "manifest_sha256": None, "frames": {},
                     "families": {}}
    r3["a8"] |= {"experiment_id": "a8", "content_sha256": None}
    r3["training"] |= {"max_epochs": 3, "min_epochs": 1, "checkpoint_every_updates": 2, "panel_batch": 3,
                       "map_epochs": [1, 2]}
    r3["calibration"] |= {"timed_updates": 2, "warmup_updates": 1, "gradient_batches": 2, "gradient_updates": 3}
    r3["budget"] |= {"gpu_hours": 1.0, "reserve_minutes": 1, "fit_overhead_s": 5}
    r3["evaluation"]["bootstrap"] = {"draws": 100, "seed": 0}
    r3["diagnosis"] |= {"real_frames_per_split": 9, "e1_panel_per_angle": 2, "phases_per_side": 2}
    r3["timing"] = {"frames": 4, "rounds": 2}
    r3["cases"] |= {k: CASES[v] for k, v in (("train", "train"), ("validation", "validation"),
                                             ("historical_test", "test"))}
    # Six frames cannot carry the statistical checks; their limits are opened here and only here.
    r3["fcunet"]["panel"] |= {"thicknesses_A": sorted(small.loc[small["split"].eq("validation") & small[
        "depth_index"].isin(EXTRA_DEPTHS), "thickness_A"].unique().tolist()), "per_cell": 1}
    r3["fcunet"]["accept"] |= {"orientation_comparisons": 0, "correct_probe_fraction": 0.0,
                               "correct_probe_each_angle": 0.0, "origin_fraction": 0.5, "repeats": 2,
                               "repeat_distance_ratio": 1.5, "spread_ratio": [0.5, 2.0], "map_statistic_z": 50.0,
                               "peak_ap_difference": 0.2}
    config = home / "round3_smoke.yaml"
    config.write_text(yaml.safe_dump(r3, sort_keys=False))
    return {"BRAGG_SPOTIFLOW_RUNS": str(home), "BRAGG_ROUND3_CONFIG": str(config),
            "SPOTIFLOW_CACHE_DIR": s.v2["paths"]["checkpoint_cache"]}


def check_test_labels(s: Settings, original: Settings) -> int:
    """Compare the late labels of the smoke "test" split with the frozen A8 cache; returns the frames compared.

    .. code-block:: python

        check_test_labels(load_settings(smoke_config), load_settings(DEFAULT_ROUND3))
    """
    manifest = pd.read_parquet(s.layout.manifest_path)
    frames = split_frames(manifest, "test")
    whole = split_frames(pd.read_parquet(original.layout.manifest_path), "validation")
    known, fresh = load_labels(original, "validation", whole), load_labels(s, "test", frames)
    pos = pd.Series(np.arange(len(whole)), index=whole["frame_id"]).loc[frames["frame_id"]].to_numpy()
    for i, k in enumerate(pos):
        for kind in ("peak", "unresolved"):
            a, b = (np.asarray(x.cache.array(f"{kind}_offsets")) for x in (fresh, known))
            for name in (n for n in ARRAYS if n.startswith(kind) and not n.endswith("offsets")):
                got, want = fresh.cache.array(name)[a[i]:a[i + 1]], known.cache.array(name)[b[k]:b[k + 1]]
                if not np.array_equal(got, want):
                    raise AssertionError(f"{frames['frame_id'][i]}: {name} differs from the frozen A8 labels")
        if not np.array_equal(fresh.cache.array("ignore_bits")[i], known.cache.array("ignore_bits")[k]):
            raise AssertionError(f"{frames['frame_id'][i]}: ignore mask differs from the frozen A8 labels")
    if not cache_directory(s, "test").is_relative_to(s.layout.root):
        raise AssertionError("test labels must stay inside the Round 3 run")
    if read_json(cache_directory(s, "test") / "cache.json")["frames"] != len(frames):
        raise AssertionError("coverage")
    return len(frames)
