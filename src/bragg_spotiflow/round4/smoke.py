"""Isolated end-to-end smoke data: miniature source, A8 and Round 3 runs in a runs root of their own.

Every frame comes from the **train and validation** splits. The smoke "test" split is made of validation families, so
the lock, the test guard and the late test labelling run without opening real test data, and the late labels have a
known answer (the frozen A8 labels of the same frames). The verified E4 checkpoints are linked in; their "archived"
maxima are recomputed on the smoke frames with Round 3's own inference code on the smoke device (A100 results cannot
be reproduced bit for bit on a CPU), so the M0 replay, parity and reuse path run for real. Existing runs are only
read. Every output is marked synthetic by its experiment identifier and the ``SMOKE`` file; its numbers mean nothing.

.. code-block:: bash

    eval "$(python -m bragg_spotiflow.round4 make-smoke)"
    python -m bragg_spotiflow.round4 run-gpu --device cpu && python -m bragg_spotiflow.round4 run-cpu
    python -m bragg_spotiflow.round4 check-smoke
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from bragg_spotiflow.a8 import settings as A8
from bragg_spotiflow.a8.training_cache import ARRAYS, build_split
from bragg_spotiflow.config import (
    PROJECT_ROOT,
    frame_table_sha256,
    json_sha256,
    read_json,
    sha256_file,
    write_json,
)
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS
from bragg_spotiflow.inputs import frame_order_sha256, open_inputs
from bragg_spotiflow.round3.frames import LabelCache, cache_directory
from bragg_spotiflow.round3.predict import load_checkpoint, spotiflow_table
from bragg_spotiflow.round3.settings import load_settings as load_round3
from bragg_spotiflow.round3.settings import package_digest
from bragg_spotiflow.round4.settings import Settings, science_sha256, utc
from bragg_spotiflow.train import decode_pool

EMPTY = "6705f9af-d004-4fd2-843a-880541611384"      # its first slice is a valid frame without any peak
EXTRA = {"train": (2, (3, 12)), "validation": (1, (3,)), "test": (4, (3, 12))}       # further families, depths
ID = "sf-bragg-round4-smoke"


def _choose(s: Settings, manifest: pd.DataFrame) -> pd.DataFrame:
    """Complete triplets: the named cases, one without peaks, and further families per split (never shared)."""
    cases = pd.read_csv(s.layout.project / "reports/sf-bragg-a8/visual_review_data/cases.csv", dtype={"case_id": str})
    named = {"train": s.r4["examples"]["train"], "validation": s.r4["examples"]["validation"], "test": []}
    used = set(manifest.loc[manifest["uuid"].isin([*cases["uuid"].tolist(), EMPTY]), "family_id"])
    parts = []
    for split, ids in named.items():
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


def _copy_round3(s: Settings, target: Path, inputs: dict[str, np.ndarray], alphas: dict[str, np.ndarray],
                 device: str) -> None:
    """The E4 pair: plan, lock and records copied, checkpoints linked, maxima recomputed on the smoke frames."""
    source = s.layout.round3
    (target / "lock").mkdir(parents=True)
    (target / "maxima").mkdir()
    shutil.copy2(source / "plan.json", target / "plan.json")
    shutil.copy2(source / "lock" / "lock.json", target / "lock" / "lock.json")
    arm = s.r4["round3"]["reuse_arm"]
    with decode_pool(4) as pool:
        for seed in s.r4["seeds"]:
            old, new = source / "fits" / f"{arm}-s{seed}", target / "fits" / f"{arm}-s{seed}"
            new.mkdir(parents=True)
            for name in ("done.json", "history.csv"):
                shutil.copy2(old / name, new / name)
            (new / "epochs").symlink_to(old / "epochs", target_is_directory=True)
            # Round 3's own loader and inference: the reference shares no model code with Round 4.
            checkpoint = old / "epochs" / f"e{read_json(old / 'done.json')['epochs']:03d}.pt"
            model, head = load_checkpoint(s, checkpoint, device)
            record = read_json(source / "maxima" / f"{arm}-s{seed}_validation.json")
            for split in ("validation", "test"):
                maxima = spotiflow_table(s, model, head, inputs[split], alphas[split], device, pool)
                path = target / "maxima" / f"{arm}-s{seed}_{split}.parquet"
                maxima.to_parquet(path, index=False)
                write_json(path.with_suffix(".json"), record | {"sha256": sha256_file(path), "rows": len(maxima),
                                                                "frames": len(inputs[split]), "note": "smoke subset"})


def make_smoke(s: Settings, device: str = "cpu") -> dict[str, str]:
    """Create ``<runs>/sf-bragg-round4-smoke-home`` afresh and return the environment that points at it.

    ``device`` must be the one the smoke ``run-gpu`` will use, or the M0 parity check fails.

    .. code-block:: python

        make_smoke(load_settings())["BRAGG_ROUND4_CONFIG"]
    """
    runs = Path(s.v2["paths"]["runs_root"])
    home = runs / f"{ID}-home"
    marker = home / "SMOKE"
    if home.exists():
        if not marker.is_file():
            raise RuntimeError(f"{home} exists and was not made by the smoke test")
        shutil.rmtree(home)
    source, a8_root = home / s.r3["source"]["experiment_id"], home / s.r3["a8"]["experiment_id"]
    (source / "manifest").mkdir(parents=True)
    (source / "inputs").mkdir()
    a8_root.mkdir()
    marker.write_text("synthetic smoke run of Round 4: not a result; safe to delete\n")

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
    positions, inputs, alphas = {}, {}, {}
    for split in ("train", "validation", "test"):
        origin = "train" if split == "train" else "validation"
        whole = manifest[manifest["split"] == origin].reset_index(drop=True)
        frames = small[small["split"] == split].reset_index(drop=True)
        position = pd.Series(np.arange(len(whole)), index=whole["frame_id"]).loc[frames["frame_id"]].to_numpy()
        positions[split] = position
        inputs[split] = np.asarray(open_inputs(s.layout, origin, whole)[position])
        alphas[split] = frames["alpha_mrad"].to_numpy(np.float64)
        with open(source / "inputs" / f"{split}.f32", "wb") as fh:
            np.save(fh, inputs[split])
        write_json(source / "inputs" / f"{split}.json", {"frame_order_sha256": frame_order_sha256(frames)})
        if split != "test":
            build_split(replace(a8, root=a8_root), split, frames, table[table["frame_id"].isin(frames["frame_id"])], 8)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no GPU is visible; use --device cpu")
    _copy_round3(s, home / s.r4["round3"]["experiment_id"], inputs, alphas, device)

    r4 = json.loads(json.dumps(s.r4))
    n_train = len(positions["train"])
    r4 |= {"experiment_id": ID, "package": str(home / "package" / ID)}
    r4["v2_overrides"] = {"paths": {"runs_root": str(home)}, "train": {
        "effective_batch": 6, "microbatch": 3, "num_workers": 0, "validation_subset_per_angle": 4}}
    r4["r3_overrides"] = {"source": {"split_sha256": None, "manifest_sha256": None, "frames": {}, "families": {}},
                          "a8": {"content_sha256": None}}
    r4["schedule"] = {"epochs": 4, "updates_per_epoch": n_train // 6, "screen_epochs": 1, "confirm_epochs": 2,
                      "capture_epochs": [1, 2], "checkpoint_every_updates": 3}
    # The longest path of the confirmation on every smoke run: the winner is M7 on a gated parent, so the second seed's
    # parent, teacher and compact test maps are exercised. The other arms are still screened.
    r4["screen"] |= {"parent_pool": ["M5"], "candidates": ["M7"]}
    r4["parity"] |= {"require_schedule": False}
    r4["timing"] = {"frames": 32, "rounds": 1, "warmup_rounds": 0}
    r4["resources"] |= {"score_workers": 4, "background_workers": 2, "cpu_score_workers": 6, "timed_updates": 2,
                        "train_frames": n_train, "gpu_hours_ceiling": 1e6, "max_step_ratio": 1e6,
                        "max_job_hours": 24, "reserve_minutes": 1}
    config = home / "round4_smoke.yaml"
    config.write_text(yaml.safe_dump(r4, sort_keys=False))
    return {"BRAGG_ROUND4_CONFIG": str(config), "SPOTIFLOW_CACHE_DIR": s.v2["paths"]["checkpoint_cache"]}


def gpu_gate(s: Settings, device: str) -> dict[str, Any] | None:
    """Run the miniature experiment on the job's own GPU before any full fit.

    Every GPU code path (fits of all arms, parity replay, controls, latency, teacher, lock, test pass) runs once on
    development frames; nothing of the project test split is opened. A pass is recorded for this code and
    configuration, so a resumed job does not repeat it. Returns ``None`` on a CPU and inside the smoke run itself.

    .. code-block:: python

        gpu_gate(s, "cuda")["seconds"]
    """
    if s.r4["experiment_id"] == ID or not device.startswith("cuda"):
        return None
    sources = sorted(f"round4/{p.name}" for p in Path(__file__).parent.glob("*.py"))
    key = json_sha256({"code": package_digest(*sources), "science": science_sha256(s)})
    record = s.layout.root / "gpu_smoke.json"
    if record.is_file() and read_json(record)["key"] == key:
        return read_json(record)
    start = time.time()
    env = os.environ | make_smoke(s, device)
    log = s.layout.logs / "gpu_smoke.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        done = subprocess.run([sys.executable, "-m", "bragg_spotiflow.round4", "run-gpu", "--device", device],
                              env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
    if done.returncode:
        raise RuntimeError(f"the GPU smoke run failed with code {done.returncode}; see {log}")
    out = {"key": key, "seconds": time.time() - start, "utc": utc(), "log": str(log)}
    write_json(record, out)
    return out


def check_smoke(s: Settings) -> dict[str, Any]:
    """Checks only the smoke run can make: its late test labels equal the frozen A8 labels, and the handoff verifies.

    .. code-block:: python

        check_smoke(load_settings())["labels_compared"]
    """
    if s.r4["experiment_id"] != ID or not (s.layout.root.parent / "SMOKE").is_file():
        raise RuntimeError("check-smoke applies to the smoke run only")
    frozen = load_round3(PROJECT_ROOT / s.r4["round3"]["config"])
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
        if not np.array_equal(fresh.array("ignore_bits")[i], known.array("ignore_bits")[k]):
            raise AssertionError(f"{frames['frame_id'][i]}: late ignore mask differs from the frozen A8 labels")
    verification = read_json(s.package / "metadata" / "verification.json")
    summary = json.loads((s.package / "round4_summary.json").read_text())
    return {"labels_compared": len(frames), "verified": verification["verified"],
            "problems": verification["problems"], "decision_on_synthetic_data": summary["checks"][0]["value"],
            "parent": summary["parent"], "challenger": summary["challenger"],
            "package": str(s.package)}
