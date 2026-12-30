"""The three detectors. They differ in the network that turns a pattern into four feature maps, and in nothing else.

Every detector has ``features(image, angle)`` with 32, 32, 64 and 128 channels at 256, 128, 64 and 32 pixels, the four
supervised heatmap heads and the flow head of Spotiflow, and the angle conditioning of the project at three places. The
finest heatmap and the flow read the same finest feature map.

Heads, flow head, angle encoder and FiLM projections of all three come from the same random streams as in the earlier
rounds, so they start with equal values in separate storage. The new backbones draw from streams of their own. The
fifth heatmap head of Spotiflow never took part in training or prediction here; it is removed from all three.

.. code-block:: python

    model = build_model(s, "hrformer_s")
    out = model(image, angle)        # {"heatmaps": [4 maps], "flow": (B, 3, 256, 256), "extra": {}}
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.hr_small import operators as O
from bragg_spotiflow.hr_small.hrformer import TransformerBlock
from bragg_spotiflow.hr_small.hrvmamba import DeformableConv, StateSpaceBlock
from bragg_spotiflow.hr_small.layers import HRBackbone, initialize
from bragg_spotiflow.hr_small.settings import BASE, LEVELS, SYSTEMS, HRStudy
from bragg_spotiflow.model import state_sha256, stream_seed
from bragg_spotiflow.round4.models import Detector
from bragg_spotiflow.round5.predict import ARCHITECTURE

SITES = ("encoder0", "encoder1", "decoder")         # FiLM projections, named after their places in the U-Net
MATCHED = ("net._post", "net._flow", "condition", "films")


class Heads:
    """The forward pass that all three detectors share.

    .. code-block:: python

        model(image, angle, supervised=1)["heatmaps"][0]        # deployment: only the finest heatmap
    """

    def forward(self, image: torch.Tensor, angle: torch.Tensor, supervised: int = LEVELS) -> dict[str, Any]:
        """Heatmap logits of the first ``supervised`` levels and the unit flow field.

        ``angle`` holds the convergence semiangle of every image in mrad and reaches only the FiLM layers.
        """
        features = self.features(image, angle)
        post = self.net._post
        maps = [post.last_convs[k](post.heads[k](features[k])) for k in range(supervised)]
        flow = self.net._flow(features[0])
        # Losses and decoding use 32-bit floats, whatever precision the layers ran in.
        with torch.autocast(image.device.type, enabled=False):
            return {"heatmaps": [z.float() for z in maps], "flow": F.normalize(flow.float(), dim=1), "extra": {}}


def _four_heads(net: nn.Module) -> dict[str, int]:
    """Remove the unused coarsest heatmap head; returns what was removed with its number of parameters."""
    post, removed = net._post, {}
    while len(post.heads) > LEVELS:
        k = len(post.heads) - 1
        removed[f"heatmap head {k}"] = sum(p.numel() for m in (post.heads[k], post.last_convs[k])
                                           for p in m.parameters())
        del post.heads[k], post.last_convs[k]
    return removed


class UNetDetector(Heads, Detector):
    """The Spotiflow detector of the earlier rounds with exactly four heatmap heads.

    .. code-block:: python

        UNetDetector(s).features(image, angle)[0].shape        # (B, 32, 256, 256)
    """

    def __init__(self, s: HRStudy) -> None:
        super().__init__(s, ARCHITECTURE, int(s.cfg["training"]["seeds"][0]))
        self.removed = _four_heads(self.net)

    def features(self, image: torch.Tensor, angle: torch.Tensor) -> list[torch.Tensor]:
        return self._unet(image, self.condition(angle, None))[:LEVELS]


class HRDetector(Heads, nn.Module):
    """A Small high-resolution backbone on the image itself, with the heads and the conditioning of the U-Net detector.

    No part of the U-Net's encoder or decoder is kept.

    .. code-block:: python

        HRDetector(s, "hrvmamba_s").features(image, angle)
    """

    def __init__(self, s: HRStudy, system: str) -> None:
        super().__init__()
        seed = int(s.cfg["training"]["seeds"][0])
        donor = UNetDetector(s)
        self.net = nn.Module()
        self.net._post, self.net._flow = donor.net._post, donor.net._flow
        self.condition, self.films = donor.condition, donor.films
        self.removed = donor.removed | {"U-Net encoder and decoder": sum(p.numel() for p in
                                                                         donor.net._backbone.parameters())}
        self.init_seed = stream_seed(s.cfg["experiment_id"], seed, "backbone", system) % 2**63
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.init_seed)
            self.backbone = HRBackbone(s.cfg["backbone"], block_factory(s.cfg["backbone"], system))
            initialize(self.backbone)
        for m in self.backbone.modules():
            if isinstance(m, DeformableConv) and (m.offsets.weight.any() or m.offsets.bias.any()):
                raise RuntimeError("the offsets of DCNv4 must start at zero after all initializers have run")
        self.backbone.to(memory_format=torch.channels_last)

    def features(self, image: torch.Tensor, angle: torch.Tensor) -> list[torch.Tensor]:
        return self.backbone(image, self.films, self.condition(angle, None))


def block_factory(cfg: Mapping[str, Any], system: str) -> Callable[[int, float], nn.Module]:
    """The branch block of a system: ``factory(level, drop_path_rate)``.

    .. code-block:: python

        block_factory(s.cfg["backbone"], "hrformer_s")(3, 0.1)        # 256 channels, 8 heads
    """
    widths, own = cfg["widths"], cfg[system]
    if system == "hrformer_s":
        return lambda level, rate: TransformerBlock(widths[level], own["heads"][level], own["window"],
                                                    own["mlp_ratio"], rate)
    return lambda level, rate: StateSpaceBlock(widths[level], own, rate)


def build_model(s: HRStudy, system: str) -> nn.Module:
    """A detector at its initial state, on the CPU, with every parameter trainable.

    .. code-block:: python

        build_model(s, "spotiflow")
    """
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system}")
    model = UNetDetector(s) if system == BASE else HRDetector(s, system)
    return model.requires_grad_(True).train()


def save_memory(model: nn.Module, on: bool) -> None:
    """Switch the recomputation of blocks in the backward pass; the U-Net has none.

    .. code-block:: python

        save_memory(model, True)
    """
    if hasattr(model, "backbone"):
        model.backbone.save_memory = bool(on)


# ---------------------------------------------------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------------------------------------------------


def matched_hashes(model: nn.Module) -> dict[str, str]:
    """State hashes of the parts that all three detectors have in common.

    .. code-block:: python

        matched_hashes(a) == matched_hashes(b)        # True before training
    """
    return {name: state_sha256(model.get_submodule(name)) for name in MATCHED}


def identity(model: nn.Module) -> dict[str, Any]:
    """Hash of the full state, hashes of the matched parts and the seed of the backbone.

    .. code-block:: python

        identity(build_model(s, "hrformer_s"))["matched"]
    """
    seed = getattr(model, "init_seed", None)
    return {"state_sha256": state_sha256(model), "matched": matched_hashes(model),
            "backbone_seed": model.info["init_seed"] if seed is None else seed}


def _count(modules: Sequence[nn.Module]) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def parameter_rows(model: nn.Module) -> list[dict[str, Any]]:
    """Trainable parameters by component, and whether prediction uses them.

    .. code-block:: python

        sum(r["parameters"] for r in parameter_rows(model) if r["deployed"])
    """
    post = model.net._post
    if hasattr(model, "backbone"):
        b = model.backbone
        parts = {"stem and stage 1": [b.stem, b.stage1], "transitions": [b.enter, b.deepen],
                 "branch blocks": [m.branches for stage in b.stages for m in stage],
                 "fusions": [m.fuse for stage in b.stages for m in stage], "output adapters": [b.adapters]}
    else:
        b = model.net._backbone
        parts = {"encoder": [b.down_blocks, b.middle], "decoder": [b.up_blocks]}
    rows = [{"component": k, "parameters": _count(v), "deployed": True} for k, v in parts.items()]
    rows += [{"component": f"heatmap head {k}", "parameters": _count([post.heads[k], post.last_convs[k]]),
              "deployed": k == 0} for k in range(LEVELS)]
    rows += [{"component": "flow head", "parameters": _count([model.net._flow]), "deployed": True},
             {"component": "angle encoder", "parameters": _count([model.condition]), "deployed": True},
             {"component": "FiLM projections", "parameters": _count([model.films]), "deployed": True}]
    if sum(r["parameters"] for r in rows) != sum(p.numel() for p in model.parameters()):
        raise RuntimeError("the component table does not cover every parameter")
    return rows


def trace(model: nn.Module, image: torch.Tensor, angle: torch.Tensor) -> dict[str, Any]:
    """Run the model once and report which branch blocks, fusions and kernels were executed on which grids.

    .. code-block:: python

        trace(model, image, angle)["blocks"]        # {"256": 14, "128": 14, "64": 12, "32": 4}
    """
    blocks: dict[str, int] = {}
    counts = {"fusions": 0, "dcnv4": 0}

    def block(_: nn.Module, inputs: tuple[torch.Tensor, ...], __: torch.Tensor) -> None:
        key = "x".join(map(str, inputs[0].shape[-2:]))
        blocks[key] = blocks.get(key, 0) + 1

    def counter(name: str) -> Callable[..., None]:
        def add(*_: Any) -> None:
            counts[name] += 1
        return add

    from bragg_spotiflow.hr_small.layers import Fuse

    handles = [m.register_forward_hook(block) for m in model.modules()
               if isinstance(m, TransformerBlock | StateSpaceBlock)]
    handles += [m.register_forward_hook(counter("fusions")) for m in model.modules() if isinstance(m, Fuse)]
    handles += [m.register_forward_hook(counter("dcnv4")) for m in model.modules() if isinstance(m, DeformableConv)]
    O.CALLS.clear()
    try:
        with torch.no_grad():
            out = model(image, angle)
    finally:
        for h in handles:
            h.remove()
    return {"blocks": blocks, **counts, "kernels": dict(O.CALLS),
            "outputs": [list(z.shape[-2:]) for z in out["heatmaps"]]}


__all__ = ["MATCHED", "SITES", "HRDetector", "UNetDetector", "block_factory", "build_model", "identity",
           "matched_hashes", "parameter_rows", "save_memory", "trace"]
