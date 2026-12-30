"""A synthetic archive for the rotated study; no real array is needed and the numbers mean nothing.

It is the miniature of Round 7 with more test families. Every unrotated stack is unreadable text, so a single attempt
to open one fails loudly. The same holds for reserved and withheld families, and for the test families until
:func:`open_test_families` puts their patterns in place between the two runs.

.. code-block:: python

    env = make_smoke(tmp_path / "mini")        # environment variables that point every command at the archive
    open_test_families(tmp_path / "mini")      # after Run 1 was frozen
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.config import load_config
from bragg_spotiflow.rotated.settings import DEFAULT
from bragg_spotiflow.round7 import smoke as S7

DEPTHS = S7.DEPTHS
PARENTS = (*S7.PARENTS, ("t1", "test", "tetragonal", False, 1, 2, "fam-t1"),
           ("t2", "test", "orthorhombic", False, 1, 1, "fam-t2"))
CLOSED = b"closed: this file must never be opened\n"


def smoke_config(path: Path = DEFAULT) -> dict[str, Any]:
    """The configuration of the study with small networks, few updates and the counts of the synthetic archive.

    The counts are written down from the description of the archive, not measured: two usable training parents with
    four depths, and three validation families with one zone and one free view.

    .. code-block:: python

        smoke_config()["set"]["width"]        # 32
    """
    cfg = yaml.safe_load(path.read_text())
    cfg["smoke"] = True
    cfg["data"] |= {"round7_primary": None, "expected": {
        "train_parents": 2, "train_families": 2, "primary_parents": 3, "primary_families": 3, "primary_Z": 36,
        "primary_F": 36, "triplets": 8, "dropped": 0, "updates_per_pass": 3}}
    cfg["set"] |= {"width": 32, "layers": 1, "feed_forward": 32}
    cfg["set"]["start_check"]["frames_per_group"] = 4
    cfg["set"]["contrastive"]["gradient_every"] = 2
    cfg["fcunet"]["panel"] |= {"per_cell": 1, "thicknesses_A": {"Z": [20, 60], "F": [40, 80]}}
    cfg["evaluation"]["bootstrap"]["draws"] = 40
    cfg["panels"]["progress"]["frames"], cfg["panels"]["crowded"] = 2, 8
    cfg["resources"] |= {"decode_workers": 4, "matcher_threads": 4, "timed_updates": 4, "warmup_updates": 1,
                         "checkpoint_every_updates": 2, "pace_check_updates": 2, "min_free_disk_gb": 1}
    return cfg


def _views(role: str) -> list[tuple[int, str, str, int]]:
    """``(row number of the parent, kind, child, number of the view)`` of all rotated views of a role."""
    return [(i, kind, S7.identifier(p[0], kind, k), k) for i, p in enumerate(PARENTS) if p[1] == role
            for kind, n in (("Z", p[4]), ("F", p[5])) for k in range(n)]


def make_smoke(home: Path) -> dict[str, str]:
    """Create the synthetic archive and both configurations in an empty folder; returns the environment for them.

    .. code-block:: python

        make_smoke(tmp_path / "mini")["BRAGG_ROTATED_CONFIG"]
    """
    home = Path(home).resolve()
    if home.exists() and any(home.iterdir()):
        raise FileExistsError(f"{home} is not empty")
    home.mkdir(parents=True, exist_ok=True)
    S7.make_archive(home, PARENTS, DEPTHS)
    roots = yaml.safe_load(S7.DEFAULT_ROUND7.read_text())["data"]["roots"]
    for path in (home / "data" / roots["unrotated_main"]).glob("*/*_training.h5"):
        path.write_bytes(CLOSED)
    # The patterns of the test families wait outside the archive. A closed file has the size of the real one, because
    # the fingerprint of the archive covers file sizes.
    for i, kind, child, k in _views("test"):
        folder = home / "held" / child
        folder.mkdir(parents=True)
        for angle, (meas, pots) in S7.synthetic_view(2000 + 10 * i + 5 * (kind == "F") + k, DEPTHS).items():
            name = f"{S7.identifier(child, angle)}_training.h5"
            S7.write_stack(folder / name, meas, pots, angle)
            closed = home / "data" / roots["rotated_main"] / child / name
            closed.write_bytes(CLOSED)
            os.truncate(closed, (folder / name).stat().st_size)
    (home / "runs" / "cache").symlink_to(Path(load_config()["paths"]["checkpoint_cache"]).parent)
    r7 = S7.smoke_config(home, DEPTHS)
    r7["census"]["expected"] = S7.expected_counts(PARENTS)
    a, own = home / "round7_smoke.yaml", home / "rotated_smoke.yaml"
    a.write_text(yaml.safe_dump(r7, sort_keys=False))
    own.write_text(yaml.safe_dump(smoke_config() | {"package": str(home / "package")}, sort_keys=False))
    return {"BRAGG_ROUND7_CONFIG": str(a), "BRAGG_ROTATED_CONFIG": str(own), "BRAGG_ROUND7_DATA": str(home / "data"),
            "BRAGG_ROUND7_LATTICE": str(home / "lattice"), "BRAGG_SPOTIFLOW_RUNS": str(home / "runs"),
            "SPOTIFLOW_CACHE_DIR": str(home / "runs" / "cache" / "spotiflow")}


def open_test_families(home: Path) -> int:
    """Put the patterns of the test families in place of the closed files; returns their number.

    .. code-block:: python

        open_test_families(home)        # 21
    """
    root, held = Path(home) / "data" / yaml.safe_load(S7.DEFAULT_ROUND7.read_text())["data"]["roots"][
        "rotated_main"], sorted((Path(home) / "held").glob("*/*_training.h5"))
    for path in held:
        os.replace(path, root / path.parent.name / path.name)
    return len(held)


__all__ = ["CLOSED", "DEPTHS", "PARENTS", "make_smoke", "open_test_families", "smoke_config"]
