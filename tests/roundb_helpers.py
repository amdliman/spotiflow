"""A tiny Round A run with matching Round B settings for the unit tests; nothing here touches a real array.

.. code-block:: python

    w = tiny_world(tmp_path)
    w.b, w.plan, w.data
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from round7_helpers import tiny_part, tiny_round7, with_kernels

from bragg_spotiflow.config import sha256_file
from bragg_spotiflow.round7 import sampler as S
from bragg_spotiflow.round7 import training as T7
from bragg_spotiflow.round7.settings import Round7Layout
from bragg_spotiflow.roundb.arms import site_examples
from bragg_spotiflow.roundb.settings import RoundB, RoundBLayout, load_roundb

PATTERN = {"Original": ["U", "U", "U", "U"], "Mixed": ["U", "Z", "U", "F"]}


@dataclass
class TinyWorld:
    """Settings of both rounds, the resolved plan and the training data with site lists."""

    b: RoundB
    plan: dict[str, Any]
    data: T7.FitData
    part: Any


def tiny_roundb(root: Path, config: Path | None = None) -> RoundB:
    """Round B settings on :func:`round7_helpers.tiny_round7`: small decoder, a checkpoint after every update.

    .. code-block:: python

        tiny_roundb(tmp_path).a.layout.root
    """
    b = load_roundb(config)
    a, cfg = with_kernels(tiny_round7(root)), copy.deepcopy(b.cfg)
    cfg["set"] |= {"width": 32, "layers": 1, "feed_forward": 32}
    cfg["refine"] |= {"width": 16, "epochs": 2, "frames_per_batch": 4}
    cfg["resources"] |= {"checkpoint_every_updates": 1, "pace_check_updates": 1, "matcher_threads": 2}
    known = {f.name: getattr(a.layout, f.name) for f in fields(Round7Layout)}
    layout = RoundBLayout(**known | {"root": root / "roundb"}, parent=a.layout.root)
    return RoundB(a, replace(a, layout=layout), cfg, b.path)


def tiny_world(root: Path, fits: bool = True, arm: str = "Original") -> TinyWorld:
    """Four parents at one depth, two updates of two frames per pass, and the finished reference fit of seed 0.

    .. code-block:: python

        tiny_world(tmp_path).data.schedule.slots        # 4
    """
    b = tiny_roundb(root)
    part = tiny_part(b.a)
    kept = pd.DataFrame({"parent_uuid": [f"p{i}" for i in range(4)], "depth_index": 0, "phase": range(4)})
    schedule = S.Schedule(kept, part.frames, PATTERN, "sf-bragg-round7", angles=(1,))
    data = T7.make_fit_data(b.a, part, schedule, "synthetic")
    plan = {"identity_sha256": "tiny", "reference": {"arm": arm}, "queries": {"value": 60},
            "identity": {"checkpoints": {}}}
    if fits:
        done = T7.run_fit(b.a, arm, 0, data, "cpu")
        folder = b.a.layout.fit_dir(arm, 0)
        plan["identity"]["checkpoints"][f"{arm}-s0"] = {
            f"pass-{j}.pt": sha256_file(folder / f"pass-{j}.pt") for j in (2, 4)} | {
                "passes": 4, "updates_per_pass": done["updates_per_pass"]}
    b.root.mkdir(parents=True, exist_ok=True)
    (b.root / "plan.json").write_text(json.dumps(plan))
    return TinyWorld(b, plan, replace(data, examples=site_examples(b, part)), part)


def weights(path: Path) -> dict[str, torch.Tensor]:
    """Model weights of a checkpoint."""
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


def same_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    """Whether two states agree bit by bit."""
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
