"""Helpers of the tests of the rotated study; nothing here touches a real array.

.. code-block:: python

    env = make_smoke(tmp_path / "mini")
    stand_in(monkeypatch)                # a small network in place of FCU-Net, and no TensorFlow
"""

from __future__ import annotations

import copy
import os
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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
from bragg_spotiflow.rotated import arms as A
from bragg_spotiflow.rotated import fcunet as F
from bragg_spotiflow.rotated.positions import refine
from bragg_spotiflow.rotated.sampler import SiblingSchedule
from bragg_spotiflow.rotated.settings import CENTERS, RotatedLayout, Study, load_study, write_receipt
from bragg_spotiflow.rotated.training import FitData
from bragg_spotiflow.round3 import fcunet as F3
from bragg_spotiflow.round3.fcunet_port import average_passes
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round7.settings import Round7Layout
from bragg_spotiflow.roundb import setmodel as M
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


def copy_runs(home: Path, out: Path) -> None:
    """The runs folder of a synthetic study on its own copy. Links are made anew: copying the times of a link asks
    for the times of its target, which the write guard refuses for the shared checkpoint cache.

    .. code-block:: python

        copy_runs(root, tmp_path / "runs")
    """
    links: list[Path] = []

    def ignore(folder: str, names: list[str]) -> list[str]:
        found = [n for n in names if Path(folder, n).is_symlink()]
        links.extend(Path(folder, n) for n in found)
        return found

    shutil.copytree(home / "runs", out, ignore=ignore)
    for link in links:
        (out / link.relative_to(home / "runs")).symlink_to(os.readlink(link))


def plain_attention(self: M.QueryAttention, h: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """The attention between queries written out in 32-bit floats."""
    q, k, v = (f(z).unflatten(2, (self.heads, -1)).transpose(1, 2)
               for f, z in ((self.query, h + position), (self.key, h + position), (self.value, h)))
    weight = (q @ k.transpose(2, 3) / q.shape[-1] ** 0.5).softmax(dim=-1)
    return self.output((weight @ v).transpose(1, 2).flatten(2))


@contextmanager
def strict_reference() -> Iterator[None]:
    """32-bit floats everywhere: no TF32, plain attention, and the assignment without the parallel path.

    .. code-block:: python

        with strict_reference():
            arm.step([batch], 0)
    """
    flags, attention, assign = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32), \
        M.QueryAttention.forward, A.assign_beside
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    M.QueryAttention.forward, A.assign_beside = plain_attention, A.start_assignment
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags
        M.QueryAttention.forward, A.assign_beside = attention, assign


def one_update(arm: Any, state: tuple[Any, Any], batch: Mapping[str, torch.Tensor], update: int) -> dict[str, Any]:
    """Deployed outputs, positions, losses, gradients and changed weights of one update from a saved state."""
    s, system, names, device = arm.s, getattr(arm, "system", "spotiflow"), getattr(arm, "names", None), arm.device
    arm.model.load_state_dict(state[0])
    arm.optimizer.load_state_dict(copy.deepcopy(state[1]))
    x, angle = batch["img"].to(device), batch["angle"].to(device)
    alpha, limits = batch["angle"].numpy(), (float(s.v2["loss"]["sigma_px"]), float(s.v2["decode"]["max_offset_px"]))
    arm.model.eval()
    if system in CENTERS:
        out = [v.float().cpu().numpy() for v in arm.predict(x, angle, names[batch["index"].numpy()].tolist())]
        logit, raw, vectors = out
        anchor, dense = np.rint(np.clip(raw, 0, 255)), out[2]
    else:
        with torch.no_grad():
            found = arm.forward(arm.to_device(batch))
        logit = found["heatmaps"][0].float().cpu().numpy()[:, 0]
        dense = found["flow"].float().cpu().numpy()
        # The 1,000 highest pixels of the target take the place of the queries: the same ones in both formats.
        top = np.argsort(-batch["heatmap_lv0"].numpy().reshape(len(logit), -1), axis=1, kind="stable")[:, :1000]
        raw = np.stack(np.unravel_index(top, (256, 256)), -1).astype(np.float32)
        anchor, vectors = raw, np.take_along_axis(dense.reshape(len(dense), 3, -1), top[:, None], 2).swapaxes(1, 2)
    moved = [refine(r, a, v, float(k), *limits) for r, a, v, k in zip(raw, anchor, vectors, alpha, strict=True)]
    arm.model.train()
    before = {k: v.detach().clone() for k, v in arm.model.named_parameters()}
    arm.optimizer.zero_grad(set_to_none=True)
    if system in CENTERS:
        terms, _ = arm.terms(batch, update)
        loss = terms["loss"] + terms.get("auxiliary", 0.0)
    else:
        own = arm.to_device(batch)
        terms = arm.losses(arm.forward(own), own, A.denominators(batch, A.LEVELS))
        loss = terms["loss"]
    loss.backward()
    groups: dict[str, list[torch.Tensor]] = {"flow head": [], "image network": [], "center decoder": []}
    for k, p in arm.model.named_parameters():
        part = "flow head" if "_flow" in k else "image network" if system not in CENTERS or k.startswith("image.") \
            else "center decoder"
        if p.grad is not None:
            groups[part].append(p.grad.flatten().double())
    gradients = {k: torch.cat(v) for k, v in groups.items() if v}
    arm.optimizer.step()
    change = torch.cat([(p.detach() - before[k]).flatten().double() for k, p in arm.model.named_parameters()])
    return {"logit": logit, "raw": raw, "flow": dense, "refined": np.stack([m for m, _ in moved]),
            "status": np.stack([k for _, k in moved]), "gradients": gradients, "change": change,
            "losses": {k: float(terms[k].detach()) for k in ("heatmap", "set", "flow", "auxiliary") if k in terms}}


def precision_gaps(s: Study, system: str, start: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor],
                   names: Any, queries: int, warm: int) -> dict[str, float]:
    """Largest differences between an update in the number formats of a GPU job and the strict 32-bit reference.

    Both begin with the weights and the optimizer after ``warm`` updates on the batch: the outputs of a new center
    decoder are constants, which would agree in any format. Outputs and positions: largest absolute difference. Losses:
    relative. Gradients and the changed weights: L2 norm of the difference over that of the reference; ``cosine``
    belongs to all gradients together.

    .. code-block:: python

        precision_gaps(s, "diffusion", start, batch, names, 2000, 100)["flow head gradient"]
    """
    arm = A.make_arm(s, system, 0, 1000, "cuda", queries if system in CENTERS else None, start, names)
    for u in range(warm):
        arm.step([batch], u)
    state = copy.deepcopy((arm.model.state_dict(), arm.optimizer.state_dict()))
    own = one_update(arm, state, batch, warm)
    with strict_reference():
        reference = one_update(arm, state, batch, warm)
    same = own["status"] == reference["status"]
    out = {f"{k} (max)": float(np.nanmax(np.abs(own[k] - reference[k]))) for k in ("logit", "raw", "flow")}
    near = np.linalg.norm(own["refined"] - reference["refined"], axis=-1)[same]
    out |= {"refined px (p99)": float(np.quantile(near, 0.99)), "refined px (max)": float(near.max()),
            "other flow status": float((own["status"] != reference["status"]).mean())}
    out |= {f"{k} loss": abs(v / own["losses"][k] - 1) for k, v in reference["losses"].items()}
    a, b = own["gradients"], reference["gradients"]
    out |= {f"{k} gradient": float((a[k] - b[k]).norm() / b[k].norm()) for k in b}
    x, y = (torch.cat(list(g.values())) for g in (a, b))
    return out | {"cosine": float(x @ y / x.norm() / y.norm()),
                  "changed weights": float((own["change"] - reference["change"]).norm() / reference["change"].norm())}


def tiny_study(root: Path, queries: int = 60) -> Study:
    """The settings of the study with a small decoder, batches of two frames and all output below ``root``.

    .. code-block:: python

        tiny_study(tmp_path).layout.root
    """
    s, a = load_study(), tiny_round7(root)
    cfg = copy.deepcopy(s.cfg)
    cfg["set"] |= {"width": 32, "layers": 1, "feed_forward": 32}
    cfg["training"]["gradient_every"] = 1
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
