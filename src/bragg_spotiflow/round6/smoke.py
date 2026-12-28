"""Isolated end-to-end miniature of Round 6 below ``<runs>/sf-bragg-round6-smoke``, on the CPU.

Round 5's smoke builder makes the small source, A8 and Round 4 runs from training and validation frames; its "test"
split consists of validation families, so no real test data are opened. Round 5's own code then trains a two-epoch B0
for seed 0. Round 6 must accept that archive as MS4, train MS4 for seed 1 and MS16 for both seeds, pause and resume,
lock, score, export and recount. The numbers mean nothing.

.. code-block:: bash

    eval "$(python -m bragg_spotiflow.round6 make-smoke)"
    python -m bragg_spotiflow.round6 launch prepare
    python -m bragg_spotiflow.round6 run-gpu --device cpu && python -m bragg_spotiflow.round6 run-cpu
    python -m bragg_spotiflow.round6 check-smoke
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bragg_spotiflow.config import read_json
from bragg_spotiflow.round5 import settings as R5
from bragg_spotiflow.round5 import smoke as smoke5
from bragg_spotiflow.round6.settings import DEFAULT_ROUND6, Settings

ID = "sf-bragg-round6-smoke"
EPOCHS = 2


def make_smoke(s: Settings) -> dict[str, str]:
    """Create the miniature afresh and return the environment that points at it.

    .. code-block:: python

        make_smoke(load_settings())["BRAGG_ROUND6_CONFIG"]
    """
    base = R5.load_settings(R5.DEFAULT_ROUND5)
    v2 = copy.deepcopy(base.v2)
    # The builder deletes and rebuilds its folder, so it gets a runs root of its own.
    v2["paths"]["runs_root"] = str(Path(base.v2["paths"]["runs_root"]) / ID)
    old_config = Path(smoke5.make_smoke(replace(base, v2=v2), "context")["BRAGG_ROUND5_CONFIG"])
    r5 = yaml.safe_load(old_config.read_text())
    r5["schedule"] |= {"epochs": EPOCHS, "capture_epochs": [1, EPOCHS]}
    old_config.write_text(yaml.safe_dump(r5, sort_keys=False))
    archive_baseline(R5.load_settings(old_config))

    home = old_config.parent
    r6 = yaml.safe_load(DEFAULT_ROUND6.read_text())
    r6 |= {"experiment_id": ID, "smoke": True, "package": str(home / "package" / ID), "full_epochs": EPOCHS,
           "capture_epochs": [1], "checkpoint_every_updates": 2,
           "plans": [{"seeds": [0, 1], "epochs": EPOCHS, "role": "miniature"},
                     {"seeds": [0, 1], "epochs": 1, "role": "shorter miniature"}],
           "latency": {"frames": 2, "rounds": 1, "warmup_rounds": 0}}
    r6["round5"] |= {"config": str(old_config), "experiment_id": r5["experiment_id"]}
    r6["reuse"]["frames_per_angle"] = 2
    r6["diagnostics"] |= {"frames_per_angle": 3, "phases_per_side": 2, "separations_px": [2.0, 3.0, 5.0],
                          "gradient_batches": 1, "heatmap_frames_per_angle": 2, "final_gradient_frames": 2}
    r6["examples"] |= {"development": {k: list(smoke5.NAMED[k]) for k in ("train", "validation")},
                       "historical_case": "D18"}
    r6["resources"] |= {"cpu_cpus": 8, "decode_workers": 4, "background_workers": 3, "test_processes": 4,
                        "timed_updates": 2, "pace_check_updates": 2, "min_free_disk_gb": 1}
    config = home / "round6_smoke.yaml"
    config.write_text(yaml.safe_dump(r6, sort_keys=False))
    return {"BRAGG_ROUND6_CONFIG": str(config), "SPOTIFLOW_CACHE_DIR": base.v2["paths"]["checkpoint_cache"]}


def archive_baseline(old: R5.Settings) -> None:
    """Round 5's own kernels, B0 fit of seed 0 and validation proposals inside the miniature."""
    from bragg_spotiflow.round5.gpu import GpuJob
    from bragg_spotiflow.round5.steps import run_step
    from bragg_spotiflow.train import decode_pool

    old.layout.root.mkdir(parents=True, exist_ok=True)
    run_step(old, "measure", None, None, 4)
    job = GpuJob(old, "cpu", time.time(), time.time() + 1e6)
    with decode_pool(4) as pool:
        job.pool = pool
        job.preflight()
        job.fit("B0", 0, EPOCHS)
        job.proposals("B0", 0, "validation")


def check_smoke(s: Settings) -> dict[str, Any]:
    """Checks only the miniature can make: known late test labels, both origins of MS4, one resumed fit, a verified
    package.

    .. code-block:: python

        check_smoke(load_settings())["labels_compared"]
    """
    from bragg_spotiflow.a8.training_cache import ARRAYS
    from bragg_spotiflow.round3.frames import LabelCache, cache_directory

    if not s.r6.get("smoke"):
        raise RuntimeError("check-smoke applies to the miniature only")
    frozen = R5.load_settings(R5.DEFAULT_ROUND5)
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
    archived = {k: read_json(s.layout.fits / f"MS4-s{k}" / "done.json").get("archived") for k in (0, 1)}
    if archived[0] is None or archived[1] is not None:
        raise AssertionError(f"MS4 should be archived for seed 0 and new for seed 1: {archived}")
    if not json.loads((s.package / "round6_summary.json").read_text())["verified"]:
        raise AssertionError(read_json(s.package / "metadata" / "verification.json")["problems"])
    return {"labels_compared": len(frames), "archived_seed": 0, "verified": True, "package": str(s.package)}


__all__ = ["check_smoke", "make_smoke"]
