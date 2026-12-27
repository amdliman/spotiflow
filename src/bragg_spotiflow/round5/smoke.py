"""Isolated end-to-end smoke data: miniature source, A8 and Round 4 runs in a runs root of their own.

Every frame comes from the **train and validation** splits. The smoke "test" split is made of validation families, so
the lock, the test guard and the late test labelling run without opening real test data, and the late labels have a
known answer. Limits are changed so that each variant takes one branch of the decision tree:

``context``   the gate passes, a width is selected, the penalty arms run and D is the width detector with new heads;
``penalty``   the same, but D is the continuation of the width detector with the penalty;
``skip``      the gate fails, no width is eligible, the primary-pair endpoint is unsupported and nothing is combined;
``limit``     as ``context``, but the job is too short for the penalty arms and the combination.

Existing runs are only read. Every output is marked by its experiment identifier and the ``SMOKE`` file; its numbers
mean nothing.

.. code-block:: bash

    eval "$(python -m bragg_spotiflow.round5 make-smoke --variant context)"
    python -m bragg_spotiflow.round5 run-gpu --device cpu && python -m bragg_spotiflow.round5 run-cpu
    python -m bragg_spotiflow.round5 check-smoke
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bragg_spotiflow.a8 import settings as A8
from bragg_spotiflow.a8.training_cache import ARRAYS, build_split
from bragg_spotiflow.config import frame_table_sha256, read_json, write_json
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS
from bragg_spotiflow.inputs import frame_order_sha256, open_inputs
from bragg_spotiflow.round3.frames import LabelCache, cache_directory
from bragg_spotiflow.round5.settings import DEFAULT_ROUND5, Settings, load_settings

EMPTY = "6705f9af-d004-4fd2-843a-880541611384"      # its first slice is a valid frame without any peak
# Named cases per smoke split; D18 plays the historical test case.
NAMED = {"train": ("D03", "D16", "D19"), "validation": ("D07", "D14", "D15"), "test": ("D18",)}
EXTRA = {"train": (5, (3, 12)), "validation": (1, (3,)), "test": (4, (3, 12))}       # further families, depths
ID = "sf-bragg-round5-smoke"
VARIANTS = ("context", "penalty", "skip", "limit")
LOOSE = {"safeguard": 1.0, "pair_gain": -1.0, "weak_gain_r0": -1.0, "weak_gain_r1": -1.0, "bright_reduction": -1e6,
         "bright_reduction_control": -1e6}


def _choose(s: Settings, manifest: pd.DataFrame) -> pd.DataFrame:
    """Complete triplets: the named cases, one without peaks, and further families per split (never shared)."""
    cases = pd.read_csv(s.layout.project / "reports/sf-bragg-a8/visual_review_data/cases.csv", dtype={"case_id": str})
    used = set(manifest.loc[manifest["uuid"].isin([*cases["uuid"].tolist(), EMPTY]), "family_id"])
    parts = []
    for split, ids in NAMED.items():
        chosen = cases[cases["case_id"].isin(ids)]
        pairs = list(zip(chosen["uuid"], chosen["depth_index"].astype(int), strict=True))
        if split == "train":
            pairs.append((EMPTY, 0))
        rows = manifest[manifest["split"] == ("train" if split == "train" else "validation")]
        count, depths = EXTRA[split]
        more = [f for f in sorted(rows["family_id"].unique()) if f not in used][:count]
        used |= set(more)
        pairs += [(u, d) for u in rows[rows["family_id"].isin(more)].groupby("family_id")["uuid"].min()
                  for d in depths]
        keep = pd.MultiIndex.from_frame(rows[["uuid", "depth_index"]]).isin(pairs)
        parts.append(rows[keep].assign(split=split))
    return pd.concat(parts).sort_index()


def make_smoke(s: Settings, variant: str = "context") -> dict[str, str]:
    """Create ``<runs>/sf-bragg-round5-smoke-<variant>`` afresh and return the environment that points at it.

    .. code-block:: python

        make_smoke(load_settings(), "skip")["BRAGG_ROUND5_CONFIG"]
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    home = Path(s.v2["paths"]["runs_root"]) / f"{ID}-{variant}"
    marker = home / "SMOKE"
    if home.exists():
        if not marker.is_file():
            raise RuntimeError(f"{home} exists and was not made by the smoke test")
        shutil.rmtree(home)
    source, a8_root = home / s.r3["source"]["experiment_id"], home / s.r3["a8"]["experiment_id"]
    (source / "manifest").mkdir(parents=True)
    (source / "inputs").mkdir()
    a8_root.mkdir()
    marker.write_text("synthetic smoke run of Round 5: not a result; safe to delete\n")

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
    maxima = home / s.r5["round4"]["experiment_id"] / "maxima"
    maxima.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        origin = "train" if split == "train" else "validation"
        whole = manifest[manifest["split"] == origin].reset_index(drop=True)
        frames = small[small["split"] == split].reset_index(drop=True)
        position = pd.Series(np.arange(len(whole)), index=whole["frame_id"]).loc[frames["frame_id"]].to_numpy()
        with open(source / "inputs" / f"{split}.f32", "wb") as fh:
            np.save(fh, np.asarray(open_inputs(s.layout, origin, whole)[position]))
        write_json(source / "inputs" / f"{split}.json", {"frame_order_sha256": frame_order_sha256(frames)})
        if split != "test":
            build_split(replace(a8, root=a8_root), split, frames, table[table["frame_id"].isin(frames["frame_id"])], 8)
        if split == "validation":
            # Historical maxima of the same frames; M7 seed 1 stays absent to exercise a missing record.
            for name in ("M0-s0", "M0-s1", "M7-s0"):
                old = pd.read_parquet(s.layout.round4 / "maxima" / f"{name}_validation.parquet",
                                      filters=[("frame", "in", position.tolist())])
                new = pd.Series(np.arange(len(position)), index=position).loc[old["frame"]].to_numpy()
                old.assign(frame=new.astype(np.int32)).sort_values(["frame", "site"]).to_parquet(
                    maxima / f"{name}_validation.parquet", index=False)

    r5 = json.loads(json.dumps(s.r5))
    r5 |= {"experiment_id": ID, "package": str(home / "package" / ID)}
    r5["v2_overrides"] = {"paths": {"runs_root": str(home)}, "train": {
        "effective_batch": 6, "microbatch": 3, "num_workers": 0, "validation_subset_per_angle": 4}}
    r5["r3_overrides"] = {"source": {"split_sha256": None, "manifest_sha256": None, "frames": {}, "families": {}},
                          "a8": {"content_sha256": None}}
    r5["inner_split"] |= {"head_families": 2}
    r5["schedule"] = {"epochs": 3, "capture_epochs": [1, 2, 3], "branch_epoch": 1, "checkpoint_every_updates": 3}
    r5["gate"] |= {"min_fp_per_frame": 0.0, "min_eligible_fraction": 0.0, "min_families": 1, "min_mixed_frames": 0,
                   "gradient_batches": 1}
    r5["audit"] |= {"phases_per_side": 2, "real_frames_per_angle": 3}
    r5["heads"] |= {"epochs": 2, "frames_per_batch": 2}
    r5["evaluation"]["bootstrap"] |= {"draws": 200}
    r5["rules"] |= LOOSE
    if variant == "penalty":
        r5["rules"]["weak_gain_r1"] = 1.0
    if variant == "skip":
        r5["gate"]["min_families"] = 10**6
        r5["rules"] = s.r5["rules"] | {"weak_gain_r1": 1.0}
        r5["evaluation"] |= {"pair_primary_px": [1.0e-6, 2.0e-6], "fp_marks": [10, 25, 50, 100, 100000]}
    r5["examples"] |= {"development": {k: list(NAMED[k]) for k in ("train", "validation")}, "historical_case": "D18",
                       "min_weak": 1}
    r5["timing"] = {"frames": 4, "rounds": 1, "warmup_rounds": 0}
    r5["resources"] |= {"decode_workers": 4, "background_workers": 3, "test_processes": 4, "timed_updates": 2,
                        "gpu_hours_ceiling": 1e6, "max_step_seconds": 1e6, "reserve_minutes": 1,
                        "max_job_hours": 2 if variant == "limit" else 1e5}
    config = home / "round5_smoke.yaml"
    config.write_text(yaml.safe_dump(r5, sort_keys=False))
    return {"BRAGG_ROUND5_CONFIG": str(config), "SPOTIFLOW_CACHE_DIR": s.v2["paths"]["checkpoint_cache"]}


def check_smoke(s: Settings) -> dict[str, Any]:
    """Checks only a smoke run can make: its late test labels equal the frozen A8 labels, the package verifies, and
    the decisions took the branch of the variant.

    .. code-block:: python

        check_smoke(load_settings())["labels_compared"]
    """
    home = s.layout.root.parent
    if s.r5["experiment_id"] != ID or not (home / "SMOKE").is_file():
        raise RuntimeError("check-smoke applies to a smoke run only")
    variant = home.name.removeprefix(f"{ID}-")
    frozen = load_settings(DEFAULT_ROUND5)
    whole = pd.read_parquet(frozen.layout.manifest_path)
    whole = whole[whole["split"] == "validation"].reset_index(drop=True)
    small = pd.read_parquet(s.layout.manifest_path)
    frames = small[small["split"] == "test"].reset_index(drop=True)
    position = pd.Series(np.arange(len(whole)), index=whole["frame_id"]).loc[frames["frame_id"]].to_numpy()
    known, fresh = LabelCache(cache_directory(frozen, "validation")), LabelCache(cache_directory(s, "test"))
    for i, k in enumerate(position):
        for kind in ("peak", "unresolved"):
            a, b = (np.asarray(c.array(f"{kind}_offsets")) for c in (fresh, known))
            for name in (n for n in ARRAYS if n.startswith(kind) and not n.endswith("offsets")):
                if not np.array_equal(fresh.array(name)[a[i]:a[i + 1]], known.array(name)[b[k]:b[k + 1]]):
                    raise AssertionError(f"{frames['frame_id'][i]}: late {name} differs from the frozen A8 labels")
    decided = {n: read_json(s.layout.decisions / f"{n}.json") for n in ("gate", "penalty", "width", "combination")}
    taken = (decided["gate"]["passed"], decided["penalty"]["runs"], decided["width"]["selected"] is not None,
             decided["combination"]["kind"], decided["combination"]["justified"] is not None)
    wanted = {"context": (True, True, True, "context", True), "penalty": (True, True, True, "penalty", True),
              "skip": (False, False, False, None, False), "limit": (True, False, True, None, True)}
    if taken != wanted[variant]:
        raise AssertionError(f"variant {variant} took the branch {taken} instead of {wanted[variant]}")
    summary = json.loads((s.package / "round5_summary.json").read_text())
    verification = read_json(s.package / "metadata" / "verification.json")
    if not summary["verified"]:
        raise AssertionError(f"the smoke package is not verified: {verification['problems']}")
    return {"variant": variant, "labels_compared": len(frames), "verified": True,
            "questions": {k: v["verdict"] for k, v in summary["questions"].items()}, "package": str(s.package)}
