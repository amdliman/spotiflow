"""The synthetic end-to-end run of Round B on the CPU: Round 7's miniature with readable head families.

Round 7 closes the head stacks of its miniature with text, because it must never open them. Round B must, so they get
real patterns, digests and archived labels here. Test and withheld stacks stay unreadable, so opening one still fails.
The numbers of the miniature mean nothing.

.. code-block:: bash

    eval "$(python -m bragg_spotiflow.roundb make-smoke <folder>)"
    for step in prepare "gpu --device cpu" post; do python -m bragg_spotiflow.round7 run $step; done
    python -m bragg_spotiflow.roundb run plan --stages ranking,refine,context --approve "synthetic run"
    for step in prepare "gpu --device cpu" post; do python -m bragg_spotiflow.roundb run $step --stages ...; done
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from bragg_spotiflow.config import PROJECT_ROOT, frame_table_sha256, load_config
from bragg_spotiflow.data import MANIFEST_HASH_COLUMNS, _plane_digest
from bragg_spotiflow.round7 import smoke as S7
from bragg_spotiflow.roundb.settings import DEFAULT, read_config


def open_head_families(home: Path) -> None:
    """Replace the closed stacks of the reserved families by synthetic patterns, with their digests and labels.

    .. code-block:: python

        make_archive(home); open_head_families(home)
    """
    layout = yaml.safe_load(S7.DEFAULT_ROUND7.read_text())["data"]["roots"]
    rule = yaml.safe_load((PROJECT_ROOT / "configs" / "a8.yaml").read_text())["rule"]
    folder = home / "runs" / "sf-bragg-v2" / "manifest"
    frames = pd.read_parquet(folder / "frames.parquet")
    parents = [(i, p) for i, p in enumerate(S7.PARENTS) if p[1] == "head"]
    for number, (name, _, _, _, zones, frees, _) in parents:
        views = [("U", S7.identifier(name))]
        views += [(k, S7.identifier(name, k, i)) for k, n in (("Z", zones), ("F", frees)) for i in range(n)]
        for i, (kind, child) in enumerate(views):
            data = S7.synthetic_view(1000 + 10 * number + i, S7.DEPTHS)
            root = home / "data" / layout["unrotated_main" if kind == "U" else "rotated_main"] / child
            for angle, (meas, pots) in data.items():
                sim = S7.identifier(child, angle)
                (root / f"{sim}_training.h5").unlink()
                S7.write_stack(root / f"{sim}_training.h5", meas, pots, angle)
                if kind == "U":
                    own = frames["sim_id"] == sim
                    at = frames.loc[own, "depth_index"]
                    frames.loc[own, "meas_digest"] = [_plane_digest(meas[:, :, t]) for t in at]
                    frames.loc[own, "pots_digest"] = [_plane_digest(pots[:, :, t]) for t in at]
            if kind == "U":
                S7._archive_labels(home / "runs" / "sf-bragg-a8-v1", child, data, rule)
    frames.to_parquet(folder / "frames.parquet", index=False)
    split = json.loads((folder / "split.json").read_text())
    split["split_sha256"] = frame_table_sha256(frames, MANIFEST_HASH_COLUMNS)
    (folder / "split.json").write_text(json.dumps(split))


def smoke_config(path: Path = DEFAULT) -> dict[str, Any]:
    """A Round B configuration with small networks, few updates and an audit that always passes.

    .. code-block:: python

        smoke_config()["set"]["width"]        # 32
    """
    cfg = read_config(path)
    cfg["set"] |= {"width": 32, "layers": 1, "feed_forward": 32}
    cfg["refine"] |= {"width": 16, "epochs": 2, "frames_per_batch": 4}
    cfg["bright"]["audit"] = dict.fromkeys(cfg["bright"]["audit"], 0)
    cfg["resources"] |= {"decode_workers": 4, "matcher_threads": 4, "timed_updates": 2, "warmup_updates": 1,
                         "checkpoint_every_updates": 2, "pace_check_updates": 2, "min_free_disk_gb": 1}
    return cfg


def make_smoke(home: Path, config: Path = DEFAULT) -> dict[str, str]:
    """Create the synthetic archive and both configurations in an empty folder; returns the environment for them.

    .. code-block:: python

        make_smoke(tmp_path / "mini")["BRAGG_ROUNDB_CONFIG"]
    """
    home = Path(home).resolve()
    if home.exists() and any(home.iterdir()):
        raise FileExistsError(f"{home} is not empty")
    home.mkdir(parents=True, exist_ok=True)
    S7.make_archive(home)
    open_head_families(home)
    a, own = home / "round7_smoke.yaml", home / "roundb_smoke.yaml"
    # Round 7 refuses a package with paths outside its known folders, so the runs folder links to the layer layout.
    (home / "runs" / "cache").symlink_to(Path(load_config()["paths"]["checkpoint_cache"]).parent)
    a.write_text(yaml.safe_dump(S7.smoke_config(home), sort_keys=False))
    own.write_text(yaml.safe_dump(smoke_config(config), sort_keys=False))
    return {"BRAGG_ROUND7_CONFIG": str(a), "BRAGG_ROUNDB_CONFIG": str(own), "BRAGG_ROUND7_DATA": str(home / "data"),
            "BRAGG_ROUND7_LATTICE": str(home / "lattice"), "BRAGG_SPOTIFLOW_RUNS": str(home / "runs"),
            "SPOTIFLOW_CACHE_DIR": str(home / "runs" / "cache" / "spotiflow")}


__all__ = ["make_smoke", "open_head_families", "smoke_config"]
