"""Helpers of the tests of the rotated study; nothing here touches a real array.

.. code-block:: python

    env = make_smoke(tmp_path / "mini")
    stand_in(monkeypatch)                # a small network in place of FCU-Net, and no TensorFlow
"""

from __future__ import annotations

import copy
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from round7_helpers import tiny_part, tiny_round7, with_kernels
from torch.nn import functional as nnf

from bragg_spotiflow.config import write_json
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated.sampler import SiblingSchedule
from bragg_spotiflow.rotated.settings import RotatedLayout, Study, load_study, write_receipt
from bragg_spotiflow.rotated.training import FitData
from bragg_spotiflow.round3 import fcunet as F3
from bragg_spotiflow.round3.fcunet_port import average_passes
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round7.settings import Round7Layout
from bragg_spotiflow.roundb.arms import site_examples


class StandIn(torch.nn.Module):
    """Correlation of the pattern with its probe above the local mean, with seeded noise in place of dropout.

    .. code-block:: python

        StandIn()(meas, probe).shape        # (n, 256, 256)
    """

    def __init__(self, error: float = 0.0) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0 + error), requires_grad=False)
        self.dropout, self.dtype = torch.nn.Module(), torch.float32
        self.dropout.generators = None

    @classmethod
    def from_weights(cls, path: Path) -> StandIn:
        with np.load(path) as z:
            return cls(float(z["error"]))

    def forward(self, meas: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
        x, p = (torch.fft.fft2(torch.fft.ifftshift(v.float(), dim=(-2, -1))) for v in (meas, probe))
        y = torch.fft.fftshift(torch.fft.ifft2(x * p.conj()).real, dim=(-2, -1))
        y = y - nnf.avg_pool2d(y[:, None], 15, 1, 7)[:, 0]
        y = self.scale * y / y.abs().amax(dim=(1, 2), keepdim=True)
        if self.dropout.generators is not None:
            y = y * (1 + 0.02 * torch.stack([torch.randn(y.shape[1:], generator=g, device=y.device)
                                             for g in self.dropout.generators]))
        return y


def stand_in(monkeypatch: pytest.MonkeyPatch, error: float = 0.0, contract: bool = True) -> list[str]:
    """Replace the released model and its port; returns the list of TensorFlow calls that are made from now on.

    ``error`` spoils the port, so that it fails its parity checks. Without ``contract`` the release fails its own.

    .. code-block:: python

        calls = stand_in(monkeypatch, error=0.1)        # leads to the CPU route
    """
    calls: list[str] = []

    def run_tf(s: Any, action: str, out: Path, inputs: Path | None = None, repeats: int = 4) -> None:
        calls.append(action)
        if action == "weights":
            np.savez(out, error=error)
            return
        net, passes = StandIn(), int(s.r3["fcunet"]["passes"])
        with np.load(inputs) as z:
            v = {k: torch.from_numpy(z[k]) if z[k].dtype.kind == "f" else z[k].tolist() for k in z.files}
        ids = v["frame_id"]
        if action == "average":
            mean, std = average_passes(net, v["meas"], v["probe"], ids, passes)
            np.savez(out, mean=mean.numpy(), std=std.numpy())
            write_json(out.with_suffix(".json"), {"frames": len(ids)})
            return
        # Other repeats than those of the port, because the release has no seeds.
        runs = [average_passes(net, v["meas"], v["probe"], ids, passes, 100 + r) for r in range(repeats)]
        wrong = average_passes(net, v["meas"], v["wrong_probe"], ids, passes, 200)[0]
        plain = [net(v["meas"], v[k]).numpy() for k in ("probe", "wrong_probe")]
        np.savez(out, mean=np.stack([m.numpy() for m, _ in runs], 1), std=np.stack([d.numpy() for _, d in runs], 1),
                 wrong_mean=wrong.numpy(), plain=plain[0], wrong_plain=plain[1])
        write_json(out.with_suffix(".json"), {"seconds_per_pass_median": 0.01, "checks": {
            "layer_parity": {"passed": contract}, "lambda_parity": {"passed": True}, "dropout_active": True,
            "weights_unchanged": True}})

    monkeypatch.setattr(F3, "run_tf", run_tf)
    monkeypatch.setattr(F3, "verify_archive", lambda s: {"sha256": "stand-in"})
    monkeypatch.setattr(F, "FCUNet", StandIn)
    return calls


def tiny_study(root: Path, queries: int = 60) -> Study:
    """The settings of the study with a small decoder, batches of two frames and all output below ``root``.

    .. code-block:: python

        tiny_study(tmp_path).layout.root
    """
    s, a = load_study(), tiny_round7(root)
    cfg = copy.deepcopy(s.cfg)
    cfg["set"] |= {"width": 32, "layers": 1, "feed_forward": 32}
    cfg["set"]["contrastive"]["gradient_every"] = 1
    cfg["resources"] |= {"checkpoint_every_updates": 1, "pace_check_updates": 1, "matcher_threads": 2}
    known = {f.name: getattr(a.layout, f.name) for f in fields(Round7Layout)}
    # The label cache of the synthetic frames is written below `a8_root`: it must never be the real one.
    s = replace(s, v2=a.v2, a8_root=a.a8_root, layout=RotatedLayout(**known | {"root": root / "rotated"}), cfg=cfg,
                package=root / "package")
    write_receipt(s, "capacity", "prepare", [], {"queries": {"value": queries}})
    return with_kernels(s)


def tiny_data(s: Study) -> FitData:
    """Synthetic training frames; the schedule holds two parents: six slots, so three updates per pass.

    .. code-block:: python

        tiny_data(tiny_study(tmp_path)).schedule.slots        # 6
    """
    part = tiny_part(s)
    plain = DetectorExamples(s, part.windows, part.labels, detector_spec(s, "B0"), np.arange(len(part.frames)))
    triplets = pd.DataFrame({"parent_uuid": [f"p{i}" for i in range(2)], "depth_index": 0})
    return FitData(part, plain, site_examples(s.centers, part), SiblingSchedule(
        triplets, part.frames[part.frames["kind"] != "U"], "order", s.cfg["experiment_id"]), {"frames": "synthetic"})
