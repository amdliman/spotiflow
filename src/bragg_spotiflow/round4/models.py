"""The Round 4 detectors: the E4 U-Net, its conditioning, the compact encoder, pixel-wise experts and auxiliary heads.

Every detector keeps the decoder, heatmap heads and flow head of the pinned Spotiflow model of the same seed, so arms
differ only in what their row of the brief names. New modules draw from their own random streams; conditioning
projections and the gate output start at zero, so an added part leaves the output unchanged at initialization.

- ``M0``/``M1``: the unchanged U-Net (``forward`` equals ``model(x)``).
- ``M2``/``M3``: ``(1 + delta_gamma) * F + beta`` after the last normalization and before the activation of the first
  two encoder levels and of the finest decoder block, from the angle and (``M3``) probe embeddings.
- ``M4``/``M5``: a compact full-resolution ConvNeXt-style encoder into the same decoder, with three scale branches at
  the 128 x 128 stage fused equally (``M4``) or by a softmax at every pixel (``M5``).

The model sees only the input window, the measured vacuum probe and the convergence semiangle.

.. code-block:: python

    model = build_detector(s, arm_spec(s, "M5"), seed=0)
    out, features = model(image, angle, model.embed_probe(probe), supervised=2)
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.model import build_model, state_sha256, stream_seed
from bragg_spotiflow.round2.network import strength_head
from bragg_spotiflow.round4.settings import Settings

FINEST_CHANNELS = 32


def _seeded(s: Settings, seed: int, stream: str, factory: Any) -> nn.Module:
    """Build a module under its own random stream, leaving the global RNG untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stream_seed(s.r4["experiment_id"], seed, "module", stream) % (2**63))
        return factory()


# ---------------------------------------------------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------------------------------------------------


class ProbeEncoder(nn.Module):
    """Three stride-2 convolutions, a small spatial pooling grid and a linear map to one vector per probe.

    No batch statistics, so encoding the distinct probes of a batch once equals encoding every frame's probe.

    .. code-block:: python

        ProbeEncoder([8, 16, 32], 4, 32)(torch.zeros(3, 1, 256, 256)).shape     # (3, 32)
    """

    def __init__(self, widths: list[int], pool: int, out: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = 1
        for width in widths:
            layers += [nn.Conv2d(last, width, 3, stride=2, padding=1), nn.GroupNorm(4, width), nn.SiLU()]
            last = width
        # Equal windows of the 256 x 256 frame; unlike adaptive pooling its backward pass is deterministic on CUDA.
        self.body = nn.Sequential(*layers, nn.AvgPool2d(256 // 2 ** len(widths) // pool))
        self.project = nn.Linear(last * pool * pool, out)

    def forward(self, probe: torch.Tensor) -> torch.Tensor:
        return self.project(self.body(probe).flatten(1))


class Conditioner(nn.Module):
    """``[angle embedding, probe embedding]``; without a probe encoder the probe half is zero.

    .. code-block:: python

        c = Conditioner(s.r4["conditioning"], use_probe=False, angle=a_mlp)
        c(torch.tensor([1.0, 4.0]), None).shape      # (2, 64)
    """

    def __init__(self, cfg: Mapping[str, Any], angle: nn.Module, probe: nn.Module | None) -> None:
        super().__init__()
        self.reference = float(cfg["angle_reference_mrad"])
        self.width = int(cfg["embedding"])
        self.angle, self.probe = angle, probe

    def scalar(self, angle_mrad: torch.Tensor) -> torch.Tensor:
        """``log2(alpha / reference)``: -1, 0 and 1 for 1, 2 and 4 mrad."""
        return torch.log2(angle_mrad.float() / self.reference)[:, None]

    def forward(self, angle_mrad: torch.Tensor, probe_vector: torch.Tensor | None) -> torch.Tensor:
        a = self.angle(self.scalar(angle_mrad))
        if self.probe is None:
            p = a.new_zeros(len(a), self.width)
        else:
            if probe_vector is None:
                raise ValueError("this detector needs the measured probe")
            p = probe_vector
        return torch.cat([a, p], dim=1)


class FiLM(nn.Module):
    """``(1 + delta_gamma) * F + beta`` from the conditioning vector; identity at initialization.

    .. code-block:: python

        film = FiLM(64, 32)
        torch.equal(film(features, cond), features)      # True before any update
    """

    def __init__(self, conditioning: int, channels: int) -> None:
        super().__init__()
        self.project = nn.Linear(conditioning, 2 * channels)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, features: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.project(cond)[:, :, None, None].chunk(2, dim=1)
        return (1.0 + gamma) * features + beta


def _angle_mlp(cfg: Mapping[str, Any]) -> nn.Module:
    hidden = int(cfg["angle_hidden"])
    return nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, int(cfg["embedding"])))


# ---------------------------------------------------------------------------------------------------------------------
# Compact encoder and pixel-wise experts
# ---------------------------------------------------------------------------------------------------------------------


class ChannelNorm(nn.Module):
    """Layer normalization over the channels of every pixel.

    .. code-block:: python

        ChannelNorm(16)(torch.randn(2, 16, 8, 8)).mean(1).abs().max()      # ~0
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    """Depthwise 7 x 7, channel norm (then optional FiLM), pointwise expansion, GELU, projection, residual.

    .. code-block:: python

        Block(32, 2, conditioning=None)(x, None)
    """

    def __init__(self, channels: int, expansion: int, conditioning: int | None) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = ChannelNorm(channels)
        self.expand = nn.Conv2d(channels, expansion * channels, 1)
        self.project = nn.Conv2d(expansion * channels, channels, 1)
        self.film = None if conditioning is None else FiLM(conditioning, channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None) -> torch.Tensor:
        h = self.norm(self.depthwise(x))
        if self.film is not None:
            h = self.film(h, cond)
        return x + self.project(F.gelu(self.expand(h)))


class Experts(nn.Module):
    """Three scale branches with a residual, fused by one weight per branch and pixel.

    Branches: depthwise 3 x 3, 7 x 7 and 3 x 3 with dilation 5, each followed by channel norm and a pointwise
    projection. ``gate`` sets the weights: ``None`` keeps all logits zero, i.e. exactly 1/3 everywhere.

    .. code-block:: python

        fused, weights = experts(features, cond)     # weights (B, 3, 128, 128), summing to 1
    """

    def __init__(self, channels: int, dilation: int, gate: nn.Module | None) -> None:
        super().__init__()
        shapes = ((3, 1), (7, 1), (3, int(dilation)))
        self.depthwise = nn.ModuleList(nn.Conv2d(channels, channels, k, padding=d * (k // 2), dilation=d,
                                                 groups=channels) for k, d in shapes)
        self.norm = nn.ModuleList(ChannelNorm(channels) for _ in shapes)
        self.pointwise = nn.ModuleList(nn.Conv2d(channels, channels, 1) for _ in shapes)
        self.gate = gate

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None, equal: bool = False
                ) -> tuple[torch.Tensor, torch.Tensor]:
        branches = [p(n(d(x))) for d, n, p in zip(self.depthwise, self.norm, self.pointwise, strict=True)]
        if self.gate is None or equal:
            logits = x.new_zeros(len(x), len(branches), *x.shape[-2:])
        else:
            local = torch.cat([x, cond[:, :, None, None].expand(-1, -1, *x.shape[-2:])], dim=1)
            logits = self.gate(local)
        weights = torch.softmax(logits, dim=1)
        return x + (torch.stack(branches, dim=1) * weights[:, :, None]).sum(dim=1), weights


def _gate(channels: int, conditioning: int, hidden: int) -> nn.Module:
    out = nn.Conv2d(hidden, 3, 1)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return nn.Sequential(nn.Conv2d(channels + conditioning, hidden, 1), nn.GELU(), out)


class CompactEncoder(nn.Module):
    """Stride-1 stem and residual blocks at 256, 128, 64, 32 and 16 px with 1 x 1 adapters to the decoder widths.

    ``forward`` returns the four skip features (finest first) and the bottleneck with the channels of the U-Net.

    .. code-block:: python

        skips, bottleneck = encoder(x, cond)
        [k.shape[1] for k in skips], bottleneck.shape[1]      # [32, 64, 128, 256], 256
    """

    SKIPS = (32, 64, 128, 256)
    BOTTLENECK = 256

    def __init__(self, cfg: Mapping[str, Any], conditioning: int) -> None:
        super().__init__()
        widths, depths = [int(w) for w in cfg["widths"]], [int(d) for d in cfg["depths"]]
        self.branch_level = int(cfg["branch_level"])
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, padding=1), ChannelNorm(widths[0]))
        self.levels = nn.ModuleList(
            nn.ModuleList(Block(w, int(cfg["expansion"]), conditioning if level < 2 else None) for _ in range(d))
            for level, (w, d) in enumerate(zip(widths, depths, strict=True)))
        self.down = nn.ModuleList(
            nn.Sequential(ChannelNorm(a), nn.Conv2d(a, b, 2, stride=2)) for a, b in itertools.pairwise(widths))
        self.adapters = nn.ModuleList(nn.Conv2d(w, out, 1) for w, out in
                                      zip(widths, (*self.SKIPS, self.BOTTLENECK), strict=True))

    def forward(self, x: torch.Tensor, cond: torch.Tensor, experts: Experts, equal: bool = False
                ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        features, weights = [], None
        for level, blocks in enumerate(self.levels):
            if level:
                h = self.down[level - 1](h)
            for block in blocks:
                h = block(h, cond)
            if level == self.branch_level:
                h, weights = experts(h, cond, equal)
            features.append(self.adapters[level](h))
        return features[:4], features[4], weights


# ---------------------------------------------------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------------------------------------------------


def _conv_block(block: nn.Module, x: torch.Tensor, film: FiLM | None, cond: torch.Tensor | None) -> torch.Tensor:
    """A Spotiflow ``ConvBlock`` (convolution, batch norm, ReLU) with FiLM between normalization and activation."""
    conv, norm, activation = block.block[0], block.block[1], block.block[2]
    h = norm(conv(x))
    if film is not None:
        h = film(h, cond)
    return activation(h)


class Detector(nn.Module):
    """One Spotiflow decoder with its heads, one of two encoders and optional conditioning and coverage head.

    ``forward`` returns ``({"heatmaps": [...], "flow": ...}, features)``; ``features`` are the finest decoder features
    that feed the finest heatmap, the flow, the strength readout and the coverage head. ``supervised`` limits which
    heatmap heads are evaluated (the rest of the network is unchanged): 4 and 2 in training, 1 in deployment.

    .. code-block:: python

        out, features = model(x, angle, probe_vector, supervised=1)
    """

    def __init__(self, s: Settings, spec: Mapping[str, Any], seed: int) -> None:
        super().__init__()
        self.spec = dict(spec)
        base, info = build_model(s.v2, "random", seed)
        self.info = {"init_seed": info["init_seed"], "unet_sha256": info["state_sha256"]}
        cfg = s.r4["conditioning"]
        dim = 2 * int(cfg["embedding"])
        self.compact = spec["encoder"] == "compact"
        if self.compact:
            compact = s.r4["compact"]
            width = int(compact["widths"][int(compact["branch_level"])])
            self.encoder = _seeded(s, seed, "compact_encoder", lambda: CompactEncoder(compact, dim))
            gate = (_seeded(s, seed, "gate", lambda: _gate(width, dim, int(compact["gate_hidden"])))
                    if spec["fusion"] == "gated" else None)
            self.experts = _seeded(s, seed, "experts", lambda: Experts(width, int(compact["dilation"]), gate))
            backbone = base._backbone
            self.upsamples, self.up_blocks = backbone.upsamples, backbone.up_blocks
            self.heads, self.flow = base._post, base._flow
        else:
            self.net = base
            self.heads, self.flow = None, None
        self.condition = None
        if spec["condition"] != "none":
            probe = (_seeded(s, seed, "probe_encoder", lambda: ProbeEncoder(
                [int(w) for w in cfg["probe_widths"]], int(cfg["probe_pool"]), int(cfg["embedding"])))
                     if spec["condition"] == "angle_probe" else None)
            self.condition = Conditioner(cfg, _seeded(s, seed, "angle_mlp", lambda: _angle_mlp(cfg)), probe)
            names = ["decoder"] if self.compact else ["encoder0", "encoder1", "decoder"]
            channels = {"encoder0": 32, "encoder1": 64, "decoder": FINEST_CHANNELS}
            self.films = _seeded(s, seed, "film", lambda: nn.ModuleDict({n: FiLM(dim, channels[n]) for n in names}))
        self.coverage_head = None
        if spec.get("coverage"):
            self.coverage_head = _seeded(s, seed, "coverage_head", lambda: nn.Sequential(
                nn.Conv2d(FINEST_CHANNELS, FINEST_CHANNELS, 3, padding=1), nn.ReLU(),
                nn.Conv2d(FINEST_CHANNELS, int(s.r4["coverage"]["classes"]), 1)))
        self.gate_weights: torch.Tensor | None = None

    @property
    def needs_probe(self) -> bool:
        return self.condition is not None and self.condition.probe is not None

    def embed_probe(self, probe: torch.Tensor) -> torch.Tensor | None:
        """Probe vectors of ``(K, 1, 256, 256)`` normalized probes (``None`` if this detector takes no probe)."""
        return self.condition.probe(probe) if self.needs_probe else None

    def forward(self, x: torch.Tensor, angle: torch.Tensor | None = None, probe_vector: torch.Tensor | None = None,
                supervised: int = 1, equal_gates: bool = False) -> tuple[dict[str, Any], torch.Tensor]:
        cond = None
        if self.condition is not None:
            if angle is None:
                raise ValueError("this detector needs the convergence semiangle")
            cond = self.condition(angle, probe_vector)
        if self.compact:
            pyramid = self._compact(x, cond, equal_gates)
            heads, flow = self.heads, self.flow
        else:
            pyramid = self._unet(x, cond)
            heads, flow = self.net._post, self.net._flow
        heatmaps = [heads.last_convs[i](heads.heads[i](pyramid[i])) for i in range(supervised)]
        out = {"heatmaps": heatmaps, "flow": F.normalize(flow(pyramid[0]), dim=1)}
        return out, pyramid[0]

    def _decode(self, skips: list[torch.Tensor], x: torch.Tensor, up_blocks: nn.ModuleList,
                upsamples: nn.ModuleList, cond: torch.Tensor | None) -> list[torch.Tensor]:
        pyramid = [x]
        for level in reversed(range(len(skips))):
            x = torch.cat([upsamples[level](x), skips[level]], dim=1)
            blocks = up_blocks[level]
            if level == 0 and cond is not None:
                for block in blocks[:-1]:
                    x = block(x)
                x = _conv_block(blocks[-1], x, self.films["decoder"], cond)
            else:
                x = blocks(x)
            pyramid.append(x)
        return pyramid[::-1]

    def _unet(self, x: torch.Tensor, cond: torch.Tensor | None) -> list[torch.Tensor]:
        backbone = self.net._backbone
        x = self.net._bg_remover(x)
        skips = []
        for level in range(backbone.levels - 1):
            blocks = backbone.down_blocks[level]
            if cond is not None and level < 2:
                for block in blocks[:-1]:
                    x = block(x)
                x = _conv_block(blocks[-1], x, self.films[f"encoder{level}"], cond)
            else:
                x = blocks(x)
            skips.append(x)
            x = backbone.max_pools[level](x)
        x = backbone.middle(x)
        return self._decode(skips, x, backbone.up_blocks, backbone.upsamples, cond)

    def _compact(self, x: torch.Tensor, cond: torch.Tensor, equal_gates: bool) -> list[torch.Tensor]:
        skips, bottleneck, weights = self.encoder(x, cond, self.experts, equal_gates)
        self.gate_weights = weights
        return self._decode(skips, bottleneck, self.up_blocks, self.upsamples, cond)


def build_detector(s: Settings, spec: Mapping[str, Any], seed: int) -> Detector:
    """A detector of the arm ``spec`` at its original initialization for ``seed``.

    .. code-block:: python

        model = build_detector(s, arm_spec(s, "M3"), 0)
    """
    return Detector(s, spec, seed)


def build_readout(s: Settings, seed: int) -> nn.Module:
    """The Round 3 strength readout with the state E4 started from.

    .. code-block:: python

        head = build_readout(s, 0)
    """
    seed_ = stream_seed(s.v2["experiment_id"], seed, "strength_head", s.r4["round3"]["experiment_id"])
    return strength_head(FINEST_CHANNELS, int(s.r3["strength"]["hidden"]), seed_)


def initial_hashes(model: Detector, head: nn.Module) -> dict[str, str]:
    """State hashes of the shared and the added parts at initialization (for pairing checks).

    .. code-block:: python

        initial_hashes(model, head)["unet"]
    """
    out = {"unet": model.info["unet_sha256"], "head": state_sha256(head), "detector": state_sha256(model)}
    for name, module in model.named_children():
        if name != "net":
            out[name] = state_sha256(module)
    if model.condition is not None:
        out["angle_mlp"] = state_sha256(model.condition.angle)
        if model.condition.probe is not None:
            out["probe_encoder"] = state_sha256(model.condition.probe)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Accounting
# ---------------------------------------------------------------------------------------------------------------------


def parameter_table(model: Detector, head: nn.Module) -> dict[str, int]:
    """Trainable parameters by part; ``deployed`` is what inference evaluates (finest head, flow and strength readout).

    .. code-block:: python

        parameter_table(model, head)["deployed"]
    """
    def count(*modules: nn.Module | None) -> int:
        return sum(p.numel() for m in modules if m is not None for p in m.parameters())

    if model.compact:
        heads = model.heads
        encoder, decoder, flow = count(model.encoder), count(model.up_blocks), count(model.flow)
        experts = count(model.experts) - count(model.experts.gate)
        gate = count(model.experts.gate)
    else:
        net = model.net
        heads = net._post
        encoder = count(net._backbone.down_blocks, net._backbone.middle)
        decoder, flow, experts, gate = count(net._backbone.up_blocks), count(net._flow), 0, 0
    finest = count(heads.heads[0], heads.last_convs[0])
    condition = count(model.condition.angle) if model.condition is not None else 0
    probe = count(model.condition.probe) if model.condition is not None else 0
    films = count(model.films) if model.condition is not None else 0
    out = {"encoder": encoder, "decoder": decoder, "experts": experts, "gate": gate, "finest_head": finest,
           "flow_head": flow, "coarse_heads": count(heads) - finest, "angle_mlp": condition, "probe_encoder": probe,
           "film": films, "strength_readout": count(head), "coverage_head": count(model.coverage_head)}
    deployed = ("encoder", "decoder", "experts", "gate", "finest_head", "flow_head", "angle_mlp", "probe_encoder",
                "film", "strength_readout")
    out["deployed"] = sum(out[k] for k in deployed)
    out["total_trainable"] = sum(p.numel() for p in model.parameters()) + count(head)
    return out


def multiply_accumulates(model: Detector, head: nn.Module, supervised: int = 1) -> float:
    """Billions of convolution and linear multiply-accumulates of one 256 x 256 frame (deployed path).

    .. code-block:: python

        multiply_accumulates(model, head)      # ~15 for the U-Net
    """
    total = [0.0]

    def hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
            total[0] += k * output.numel()
        else:
            total[0] += module.in_features * output.numel()

    handles = [m.register_forward_hook(hook) for part in (model, head) for m in part.modules()
               if isinstance(m, nn.Conv2d | nn.Linear)]
    device = next(model.parameters()).device
    was = model.training, head.training
    model.eval()
    head.eval()
    with torch.no_grad():
        x = torch.zeros(1, 1, 256, 256, device=device)
        angle = torch.full((1,), 2.0, device=device)
        _, features = model(x, angle, model.embed_probe(x), supervised)
        head(features)
    for h in handles:
        h.remove()
    model.train(was[0])
    head.train(was[1])
    return total[0] / 1e9


def check_scalar(angle_mrad: float) -> float:
    """``log2(alpha / 2)``; used by the tests to state the unit convention.

    .. code-block:: python

        check_scalar(1.0), check_scalar(4.0)      # (-1.0, 1.0)
    """
    return math.log2(angle_mrad / 2.0)
