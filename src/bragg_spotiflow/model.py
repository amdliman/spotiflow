"""Official checkpoints, the random model from the same configuration, architecture comparison and state hashes.

Pretrained models are instantiated with ``Spotiflow.from_pretrained`` (strict ``load_state_dict`` inside upstream
``Spotiflow.load``). The random model is ``Spotiflow(SpotiflowModelConfig(**common))`` built under a forked torch RNG
seeded from the fit's initialization stream: no trained parameter or buffer is loaded.

.. code-block:: python

    model, info = build_model(cfg, "general", seed=0)
    report = compare_architectures(cfg)
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml
from spotiflow.model import Spotiflow, SpotiflowModelConfig
from spotiflow.model.pretrained import get_pretrained_model_path

from bragg_spotiflow.config import sha256_file


def stream_seed(experiment_id: str, seed: int, stream: str, *key: Any) -> int:
    """64-bit seed of an independent named random stream (SHA-256 of ``experiment:stream:seed:key...``).

    .. code-block:: python

        stream_seed("sf-bragg-v1", 0, "init", "random")
    """
    text = ":".join([experiment_id, stream, str(int(seed)), *map(str, key)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def state_sha256(module_or_state: torch.nn.Module | Mapping[str, torch.Tensor]) -> str:
    """SHA-256 over the sorted names, dtypes, shapes and bytes of every parameter and buffer.

    .. code-block:: python

        state_sha256(model) == state_sha256(model.state_dict())
    """
    state = module_or_state.state_dict() if isinstance(module_or_state, torch.nn.Module) else module_or_state
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def checkpoint_dir(cfg: Mapping[str, Any], name: str) -> Path:
    """Folder of a cached official checkpoint (downloaded on first use into the scratch cache).

    .. code-block:: python

        checkpoint_dir(cfg, "general") / "best.pt"
    """
    return Path(get_pretrained_model_path(name, cache_dir=Path(cfg["paths"]["checkpoint_cache"]) / "models"))


def load_pretrained(cfg: Mapping[str, Any], name: str) -> Spotiflow:
    """``Spotiflow.from_pretrained(name)`` on CPU in training mode, from the scratch cache.

    .. code-block:: python

        model = load_pretrained(cfg, "synth_complex")
    """
    return Spotiflow.from_pretrained(name, inference_mode=False, which="best", map_location="cpu",
                                     cache_dir=Path(cfg["paths"]["checkpoint_cache"]) / "models", verbose=False)


def common_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The shared model configuration of the official checkpoints (``config.yaml`` of the first one).

    .. code-block:: python

        SpotiflowModelConfig(**common_config(cfg))
    """
    first = checkpoint_dir(cfg, cfg["model"]["pretrained"][0])
    with open(first / "config.yaml") as fh:
        raw = yaml.safe_load(fh)
    raw.setdefault("downsample_factor", 2)
    raw["downsample_factors"] = tuple(tuple(x) for x in raw["downsample_factors"])
    raw["kernel_sizes"] = tuple(tuple(x) for x in raw["kernel_sizes"])
    return raw


def random_model(cfg: Mapping[str, Any], init_seed: int) -> Spotiflow:
    """Freshly initialized Spotiflow with the common configuration; the global torch RNG is left untouched.

    .. code-block:: python

        a, b = random_model(cfg, 7), random_model(cfg, 7)
        assert state_sha256(a) == state_sha256(b)
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(init_seed) % (2**63))
        model = Spotiflow(SpotiflowModelConfig(**common_config(cfg)))
    return model.train()


def build_model(cfg: Mapping[str, Any], init: str, seed: int) -> tuple[Spotiflow, dict[str, Any]]:
    """The fit's starting model and its identity record (all layers trainable).

    .. code-block:: python

        model, info = build_model(cfg, "random", 1)
        info["state_sha256"]
    """
    if init == "random":
        init_seed = stream_seed(cfg["experiment_id"], seed, "init", "random")
        model = random_model(cfg, init_seed)
        info = {"init": init, "init_seed": init_seed}
    else:
        model = load_pretrained(cfg, init)
        best = checkpoint_dir(cfg, init) / "best.pt"
        info = {"init": init, "checkpoint": str(best), "checkpoint_sha256": sha256_file(best)}
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    info |= {"state_sha256": state_sha256(model), "parameters": sum(p.numel() for p in model.parameters()),
             "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
             "config": {k: (list(map(list, v)) if k in ("downsample_factors", "kernel_sizes") else v)
                        for k, v in vars(model.config).items()}}
    return model, info


def compare_architectures(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Field-by-field comparison of both official checkpoints and the random model, with forward shapes.

    Raises
    ------
    ValueError
        On any difference in the compared configuration fields, state-dict keys or tensor shapes, forward output
        shapes, or a non-strict checkpoint load.

    .. code-block:: python

        report = compare_architectures(cfg)
        report["parameters"]   # {'general': 11826115, 'synth_complex': 11826115, 'random': 11826115}
    """
    fields = cfg["model"]["compare_fields"]
    models = {n: load_pretrained(cfg, n) for n in cfg["model"]["pretrained"]}
    models["random"] = random_model(cfg, stream_seed(cfg["experiment_id"], 0, "init", "random"))
    out: dict[str, Any] = {"fields": {}, "parameters": {}, "buffers": {}, "files": {}, "strict_load": {},
                           "forward_shapes": {}, "state_sha256": {}}
    for name, m in models.items():
        c = vars(m.config)
        out["fields"][name] = {f: (list(map(list, c[f])) if isinstance(c[f], tuple) and c[f] and
                                   isinstance(c[f][0], tuple) else (list(c[f]) if isinstance(c[f], tuple) else c[f]))
                               for f in fields}
        out["parameters"][name] = sum(p.numel() for p in m.parameters())
        out["buffers"][name] = {k: list(v.shape) for k, v in m.state_dict().items()
                                if k not in dict(m.named_parameters())}
        out["state_sha256"][name] = state_sha256(m)
        m.eval()
        with torch.inference_mode():
            y = m(torch.zeros(1, int(c["in_channels"]), 256, 256))
        out["forward_shapes"][name] = {"heatmaps": [list(h.shape) for h in y["heatmaps"]],
                                       "flow": list(y["flow"].shape)}
        if name != "random":
            d = checkpoint_dir(cfg, name)
            out["files"][name] = {f.name: sha256_file(f) for f in sorted(d.iterdir()) if f.is_file()}
            state = torch.load(d / "best.pt", map_location="cpu", weights_only=True)["state_dict"]
            missing, unexpected = Spotiflow(m.config).load_state_dict(state, strict=False)
            out["strict_load"][name] = {"missing": list(missing), "unexpected": list(unexpected)}
            if missing or unexpected:
                raise ValueError(f"{name}: non-strict checkpoint {missing} {unexpected}")
    names = list(models)
    diffs = [f"{f}: " + ", ".join(f"{n}={out['fields'][n][f]}" for n in names)
             for f in fields if len({repr(out["fields"][n][f]) for n in names}) > 1]
    shapes = {n: {k: list(v.shape) for k, v in models[n].state_dict().items()} for n in names}
    if any(shapes[n] != shapes[names[0]] for n in names[1:]):
        diffs.append("state-dict keys or shapes differ")
    if any(out["forward_shapes"][n] != out["forward_shapes"][names[0]] for n in names[1:]):
        diffs.append("forward shapes differ")
    out["differences"] = diffs
    out["compatible"] = not diffs
    if diffs:
        raise ValueError("incompatible architectures: " + "; ".join(diffs))
    return out
