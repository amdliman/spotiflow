"""Helpers of the tests of the backbone comparison; nothing here touches a real array.

.. code-block:: python

    s = tiny_study(tmp_path)                       # small backbones, all output below tmp_path
    data = tiny_data(s, side=64)                   # synthetic frames, cut to 64 x 64 pixels
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import fields, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from round7_helpers import tiny_part, tiny_round7, with_kernels

from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small.settings import SYSTEMS, HRLayout, HRStudy, load_study, receipt, write_receipt
from bragg_spotiflow.hr_small.smoke import smoke_config
from bragg_spotiflow.hr_small.training import FitData
from bragg_spotiflow.rotated.sampler import SiblingSchedule
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round7.settings import Round7Layout
from bragg_spotiflow.targets import build_targets

CUT = 32                                          # first row and column of a cut frame; far from the direct beam
AGREES = {"frames": 12, "logit_rms": 1e-4, "logit_max": 2e-3, "flow_rms": 2e-5, "flow_max": 3e-4, "same_maxima": 1.0}


def tiny_study(root: Path, **backbone: Any) -> HRStudy:
    """The study with the backbones of the synthetic run, updates of two frames and all output below ``root``.

    .. code-block:: python

        tiny_study(tmp_path, modules=[1, 2, 1])
    """
    s, a, cfg = load_study(), tiny_round7(root), smoke_config()
    cfg["training"]["gradient_every"], cfg["package"] = 1, str(root / "package")
    cfg["backbone"] |= backbone
    cfg["resources"] |= {"checkpoint_every_updates": 1, "pace_check_updates": 1}
    known = {f.name: getattr(a.layout, f.name) for f in fields(Round7Layout)}
    # The label cache of the synthetic frames is written below `a8_root`: it must never be the real one.
    return with_kernels(replace(s, v2=a.v2, a8_root=a.a8_root, layout=HRLayout(**known | {"root": root / "study"}),
                                cfg=cfg, package=root / "package"))


def cut(item: Mapping[str, torch.Tensor], side: int) -> dict[str, torch.Tensor]:
    """A window of ``side`` pixels of every image-shaped field, on all four grids.

    .. code-block:: python

        cut(examples[0], 64)["heatmap_lv1"].shape        # (1, 32, 32)
    """
    out = dict(item)
    for k, v in item.items():
        if v.dim() >= 2:
            step = 256 // v.shape[-1]
            window = slice(CUT // step, (CUT + side) // step)
            out[k] = v[..., window, window].clone()
    return out


class CutExamples(torch.utils.data.Dataset):
    """Training examples cut to a small window, so that a whole fit takes seconds.

    .. code-block:: python

        CutExamples(examples, 64)[0]["img"].shape        # (1, 64, 64)
    """

    def __init__(self, inner: DetectorExamples, side: int) -> None:
        self.inner, self.side = inner, side

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        return cut(self.inner[k], self.side)


def tiny_data(s: HRStudy, side: int | None = 64) -> FitData:
    """Synthetic training frames; the schedule holds two parents: six slots, so three updates of two per pass.

    .. code-block:: python

        tiny_data(tiny_study(tmp_path)).schedule.slots        # 6
    """
    part = tiny_part(s)
    plain = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), np.arange(len(part.frames)))
    triplets = pd.DataFrame({"parent_uuid": [f"p{i}" for i in range(2)], "depth_index": 0})
    schedule = SiblingSchedule(triplets, part.frames[part.frames["kind"] != "U"], "order", s.cfg["experiment_id"])
    return FitData(part, plain if side is None else CutExamples(plain, side), schedule, {"frames": "synthetic"})


def small_batch(n: int, side: int = 64, seed: int = 0) -> dict[str, torch.Tensor]:
    """``n`` noisy images with the native targets of random sites, some of them masked, cut to ``side`` pixels.

    .. code-block:: python

        small_batch(2)["flow"].shape        # (2, 3, 64, 64)
    """
    rng, items = np.random.default_rng(seed), []
    for i in range(n):
        points, ignored = rng.uniform(CUT, CUT + side, (6 + 3 * i, 2)), rng.uniform(CUT, CUT + side, (2 + i, 2))
        alpha = (1.0, 2.0, 4.0)[i % 3]
        item = {k: torch.from_numpy(np.asarray(v)) for k, v in build_targets(points, alpha, ignored, 4, 1.0).items()}
        item["img"] = item["heatmap_lv0"].float() + 0.1 * torch.from_numpy(rng.random((1, 256, 256), np.float32))
        items.append(cut(item, side) | {"angle": torch.tensor(alpha)})
    return {k: torch.stack([v[k] for v in items]) for k in items[0]}


def sliced(batch: Mapping[str, torch.Tensor], *sizes: int) -> list[dict[str, torch.Tensor]]:
    """A batch in consecutive parts of the given sizes.

    .. code-block:: python

        sliced(batch, 1, 3)
    """
    return [{k: v[a:b] for k, v in batch.items()} for a, b in pairwise(np.cumsum([0, *sizes]))]


def signed_models(s: HRStudy) -> dict[str, dict[str, str]]:
    """Receipts of three finished fits with their statistics, 40 validation frames, and a plan if there is none yet.

    .. code-block:: python

        signed_models(s)["spotiflow"]["checkpoint_sha256"]        # 'weights of spotiflow'
    """
    out = {k: {"checkpoint_sha256": f"weights of {k}", "statistics_sha256": f"statistics of {k}"} for k in SYSTEMS}
    if receipt(s, "plan") is None:
        write_receipt(s, "plan", "hr-schedule", [], {"passes": 1, "policy": {"precision": "fp32", "predict": 8}})
    s.layout.manifest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame_id": [f"frame {i}" for i in range(40)]}).to_parquet(s.layout.manifest / "primary.parquet")
    for k, own in out.items():
        write_receipt(s, f"fit-{k}-s0", "hr-training", [], {"checkpoint_sha256": own["checkpoint_sha256"]})
        write_receipt(s, f"normalization-{k}-s0", "hr-inference", [], own, after=[f"fit-{k}-s0"])
    return out


def save_check(s: HRStudy, rows: Any = None, sign: bool = True) -> dict[str, Any]:
    """The final check of batched prediction as the GPU job saves it; it passes unless other ``rows`` are given.

    .. code-block:: python

        save_check(s, {k: AGREES | {"logit_rms": 0.05} for k in SYSTEMS}, sign=False)["problems"]
    """
    models = signed_models(s)
    rows = {k: dict(AGREES) for k in SYSTEMS} if rows is None else rows
    check = A.save(s, rows, models, A.expected(s)["frames"], "1002")
    if sign:
        sign_check(s)
    return check


def sign_check(s: HRStudy) -> None:
    """A valid receipt for whatever the file of the check holds, and for the latency table if there is one.

    .. code-block:: python

        sign_check(s)
    """
    times = s.layout.accounting / "latency.parquet"
    write_receipt(s, A.UNIT, "hr-inference", [A.path(s), *([times] if times.is_file() else [])], {},
                  after=[f"normalization-{k}-s0" for k in SYSTEMS])


def copied(state: Any) -> Any:
    """A deep copy of tensors and containers.

    .. code-block:: python

        before = copied(model.state_dict())
    """
    return copy.deepcopy(state)
