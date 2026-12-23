"""Synthetic Round 2 data: spots drawn at known centers, no dataset access.

.. code-block:: python

    s = tiny_settings(cfg, tmp_path)
    data = synthetic_split(12, seed=0, n_families=3)
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bragg_spotiflow.config import PROJECT_ROOT, write_json
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round2.settings import DEFAULT_ROUND2, Round2Layout, Settings
from bragg_spotiflow.train import SplitData, _assemble


def tiny_settings(cfg: dict[str, Any], root: Path, **training: Any) -> Settings:
    """Round 2 settings writing below ``root`` with a 4-frame effective batch in two microbatches."""
    v2 = copy.deepcopy(cfg)
    v2["train"] |= {"effective_batch": 4, "microbatch": 2, "num_workers": 0}
    r2 = yaml.safe_load(DEFAULT_ROUND2.read_text())
    r2["training"] |= {"historical_update": 4, "min_epochs": 1, "checkpoint_every_updates": 2, "panel_batch": 4}
    r2["training"] |= training
    r2["budget"] |= {"calibration_updates": 1, "min_common_updates": 4}
    r2["source"] |= {"split_sha256": None, "manifest_sha256": None, "frames": {}, "families": {}}
    v2["experiment_id"] = r2["source"]["streams"]
    layout = Round2Layout(Path(root) / "round2", PROJECT_ROOT, Path(root) / "v2")
    write_json(layout.split_record, {"split_sha256": "s", "manifest_sha256": "m"})
    write_json(layout.root / "strength_scale.json", {"scale": 0.5, "bin_edges": [0, 0.1, 0.5, 1.0, float("inf")]})
    return Settings(v2, r2, layout)


def synthetic_split(n: int, seed: int, n_families: int = 3, peaks: int = 14, prefix: str = "t") -> SplitData:
    """``n`` frames with Gaussian spots at subpixel centers, rejected sites, and strengths over two decades."""
    rng = np.random.default_rng(seed)
    grid = np.mgrid[:256, :256].astype(np.float64)
    frames, refs, ignore, images = [], [], [], []
    for i in range(n):
        alpha = (1, 2, 4)[i % 3]
        sites = np.argwhere(geometric_mask(float(alpha)))
        sites = sites[(sites > 6).all(axis=1) & (sites < 249).all(axis=1)]
        pts: list[np.ndarray] = []
        for p in sites[rng.permutation(len(sites))[:400]]:
            if all(np.hypot(*(p - q)) > 9 for q in pts) and len(pts) < peaks:
                pts.append(p + rng.uniform(-0.45, 0.45, 2))
        rc, strength = np.array(pts), 10 ** rng.uniform(-1.5, 0.5, len(pts))
        img = 0.03 * rng.random((256, 256))
        for (r, c), g in zip(rc, strength, strict=True):
            img += 0.5 * g**0.25 * np.exp(-0.5 * ((grid[0] - r) ** 2 + (grid[1] - c) ** 2) / 1.5**2)
        images.append(img.astype(np.float32))
        fid = f"{prefix}{i:03d}|0"
        frames.append({"frame_id": fid, "uuid": f"{prefix}{i // 3:03d}", "sim_id": f"{prefix}{i:03d}",
                       "rel_path": f"{prefix}{i:03d}_training.h5", "depth_index": 0, "thickness_A": 20 * (1 + i % 4),
                       "alpha_mrad": alpha, "family_id": f"{prefix}F{i % n_families}"})
        refs.append(pd.DataFrame({"frame_id": fid, "ordinal": np.arange(len(rc)), "row": rc[:, 0], "col": rc[:, 1],
                                  "z": 20.0, "I_G": strength}))
        ign = sites[rng.choice(len(sites), 200, replace=False)]
        near = np.min(np.linalg.norm(ign[:, None] - rc[None], axis=2), axis=1) if len(rc) else np.full(200, 99.0)
        ignore.append(pd.DataFrame({"frame_id": fid, "row": ign[near > 1.5, 0], "col": ign[near > 1.5, 1]}))
    return _assemble(pd.DataFrame(frames), pd.concat(refs), pd.concat(ignore), np.array(images))
