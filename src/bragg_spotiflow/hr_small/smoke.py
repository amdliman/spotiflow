"""A synthetic archive for this study; no real array is needed and the numbers mean nothing.

It is the archive of the rotated smoke study: every unrotated stack and every stack of test, reserved and withheld
families is unreadable text, so a single attempt to open one fails loudly.

.. code-block:: python

    env = make_smoke(tmp_path / "mini")        # environment variables that point every command at the archive
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from bragg_spotiflow.hr_small.settings import DEFAULT
from bragg_spotiflow.rotated import smoke as SR


def smoke_config(path: Path = DEFAULT) -> dict[str, Any]:
    """The configuration of the study with tiny backbones, few updates and the counts of the synthetic archive.

    The counts are written down from the description of the archive, not measured: two usable training parents with
    five complete views at three angles and four depths (a sixth lacks an angle on purpose), and three validation
    families with one zone and one free view.

    .. code-block:: python

        smoke_config()["backbone"]["widths"]        # [32, 64, 8, 8]
    """
    cfg = yaml.safe_load(path.read_text())
    cfg["smoke"] = True
    cfg["data"] |= {
        "round7_primary": None, "expected": SR.smoke_config()["data"]["expected"],
        "protocol": {"train_views": 5, "train_frames": 60, "primary_views": 6, "primary_frames": 72}}
    cfg["backbone"] |= {"stem": 8, "bottleneck": {"inner": 4, "outer": 8, "blocks": 1}, "widths": [32, 64, 8, 8],
                        "modules": [1, 1, 1], "blocks": 1}               # the FiLM layers fix the first two widths
    cfg["backbone"]["hrvmamba_s"]["ssm_ratio"] = 1
    cfg["training"] |= {"passes": [2, 1], "target_passes": 2, "gradient_every": 2, "batches": [2, 1],
                        "prediction_batches": [5, 1]}                    # 72 frames leave an incomplete last batch
    cfg["panels"]["normalization"]["frames"] = 5                      # 30 frames: six batches of five
    cfg["evaluation"]["bootstrap"]["draws"] = 40
    cfg["panels"]["progress"]["frames"], cfg["panels"]["crowded"] = 1, 4
    cfg["panels"]["film"]["triplets"] = 2
    cfg["resources"] |= {"decode_workers": 4, "timed_updates": 1, "warmup_updates": 1, "checkpoint_every_updates": 2,
                         "pace_check_updates": 2, "min_free_disk_gb": 1}
    return cfg


def make_smoke(home: Path) -> dict[str, str]:
    """Create the synthetic archive and its configurations in an empty folder; returns the environment for them.

    .. code-block:: python

        make_smoke(tmp_path / "mini")["BRAGG_HR_SMALL_CONFIG"]
    """
    env, home = SR.make_smoke(home), Path(home).resolve()
    own = home / "hr_small_smoke.yaml"
    own.write_text(yaml.safe_dump(smoke_config() | {"package": str(home / "package")}, sort_keys=False))
    return env | {"BRAGG_HR_SMALL_CONFIG": str(own)}


__all__ = ["make_smoke", "smoke_config"]
