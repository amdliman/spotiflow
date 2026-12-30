"""The training-only auxiliary task of the DiffuDINO-inspired detector: near and far points of known sites.

Around up to 32 accepted sites of a frame, one point is drawn within 1 px (positive) and one 2 to 5 px away (negative).
The decoder sees each pair alone, at time zero, with the same image features and weights as the main task. It must score
the positive high and move it onto its site, and score the negative low. Signs, sources and labels never enter the
decoder, and the pairs take no part in the assignment or in the inference.

.. code-block:: python

    pairs = draw_pairs(accepted, unresolved, valid, names, cfg, "sf-bragg-rotated-r4-seed0", seed=0, update=17)
    logit, center = decode_pairs(model, features, pairs["points"].to(device))
    auxiliary_loss(logit, center, pairs, cfg)["auxiliary"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist

from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.roundb.diffusion import LAST, MIDDLE
from bragg_spotiflow.roundb.setmodel import SetDetector, sine_code


def _around(source: np.ndarray, inner: float, outer: float, shape: tuple[int, int], rng: np.random.Generator
            ) -> np.ndarray:
    """Points uniform by area in the annulus ``(inner, outer]`` around each source, ``(sources, attempts, 2)``."""
    radius = np.sqrt(outer**2 - rng.random(shape) * (outer**2 - inner**2))
    turn = 2 * np.pi * rng.random(shape)
    return source[:, None] + radius[..., None] * np.stack([np.sin(turn), np.cos(turn)], axis=-1)


def _supervised(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Whether the pixel nearest to each point is inside the detector and supervised."""
    pixel = np.rint(points).astype(np.int64)
    inside = ((points >= 0) & (points <= LAST)).all(axis=-1)
    pixel = np.where(inside[..., None], pixel, 0)
    return inside & valid[pixel[..., 0], pixel[..., 1]]


def frame_pairs(accepted: np.ndarray, unresolved: np.ndarray, valid: np.ndarray, cfg: Mapping[str, Any],
                rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Valid pairs of one frame: ``points`` (n, 2, 2), the slot of the ``positive`` and its ``source``.

    A pair is kept at its first attempt in which both points are valid. The source must be the only site within
    ``clear_px`` of the positive and its strictly nearest one; no site may lie within ``clear_px`` of the negative.

    .. code-block:: python

        frame_pairs(accepted, unresolved, valid, cfg, np.random.default_rng(0))["points"].shape
    """
    tries, clear = int(cfg["attempts"]), float(cfg["clear_px"])
    own = rng.permutation(len(accepted))[:int(cfg["sources"])]
    source, sites = accepted[own], np.concatenate([accepted, unresolved])
    shape = (len(own), tries)
    near = _around(source, 0.0, float(cfg["positive_px"]), shape, rng)
    far = _around(source, *map(float, cfg["negative_px"]), shape, rng)
    if not len(own):
        return {"points": np.empty((0, 2, 2)), "positive": np.empty(0, np.int64), "source": source,
                "asked": 0, "attempts": 0}

    def distances(points: np.ndarray) -> np.ndarray:
        return cdist(points.reshape(-1, 2), sites).reshape(*shape, len(sites))

    to_near = distances(near)
    mine = to_near[np.arange(len(own)), :, own]                            # its own source
    to_near[np.arange(len(own)), :, own] = np.inf
    rival = to_near.min(axis=2)
    good = _supervised(near, valid) & (rival > clear) & (mine < rival)
    good &= _supervised(far, valid) & (distances(far).min(axis=2) > clear)
    first, found = good.argmax(axis=1), good.any(axis=1)
    slot = rng.integers(0, 2, len(own))                                    # position of the positive in its pair
    points = np.stack([near[np.arange(len(own)), first], far[np.arange(len(own)), first]], axis=1)
    points = np.where(slot[:, None, None] == 0, points, points[:, ::-1])
    return {"points": points[found], "positive": slot[found], "source": source[found], "asked": len(own),
            "attempts": int(np.where(found, first + 1, tries).sum())}


def draw_pairs(accepted: Sequence[np.ndarray], unresolved: Sequence[np.ndarray], valid: np.ndarray,
               names: Sequence[str], cfg: Mapping[str, Any], text: str, seed: int, update: int) -> dict[str, Any]:
    """Pairs of a batch, padded to the same number per frame. Every frame, seed and update has a stream of its own.

    ``points`` is ``(B, P, 2, 2)`` in pixels, ``use`` marks real pairs. The streams are not those of the diffusion
    noise, so the main task of both diffusion detectors sees identical random numbers.

    .. code-block:: python

        draw_pairs(accepted, unresolved, valid, names, cfg, "sf-bragg-rotated-r4-seed0", 0, 17)["use"].sum()
    """
    count = int(cfg["sources"])
    size = len(names)
    points = np.full((size, count, 2, 2), MIDDLE, np.float32)
    source, use = np.full((size, count, 2), MIDDLE, np.float32), np.zeros((size, count), bool)
    positive, asked = np.zeros((size, count), np.int64), np.zeros(size, np.int64)
    attempts = 0
    for i, name in enumerate(names):
        rng = np.random.default_rng(stream_seed(text, seed, "contrastive", update, name))
        found = frame_pairs(np.asarray(accepted[i], np.float64), np.asarray(unresolved[i], np.float64), valid[i], cfg,
                            rng)
        n = len(found["points"])
        points[i, :n], source[i, :n], positive[i, :n] = found["points"], found["source"], found["positive"]
        use[i, :n], asked[i] = True, found["asked"]
        attempts += found["attempts"]
    return {"points": torch.from_numpy(points), "source": torch.from_numpy(source), "use": torch.from_numpy(use),
            "positive": torch.from_numpy(positive), "asked": asked, "attempts": attempts}


def decode_pairs(model: SetDetector, features: torch.Tensor, points: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """The decoder on isolated pairs at time zero: logits ``(B, P, 2)`` and centers ``(B, P, 2, 2)``.

    The same as :meth:`SetDetector.decode` on a frame with these two queries only. The query mixing sees every pair as
    a frame of its own; the image sampling, which mixes no queries, sees all pairs of a frame together.

    .. code-block:: python

        decode_pairs(model, model.features(x, angle), pairs["points"].to(x.device))[0].shape
    """
    size, count = points.shape[:2]
    centers = points.flatten(1, 2)

    def alone(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(size * count, 2, -1)

    position = model.place(sine_code(centers - MIDDLE, model.width, 4.0, 4 * LAST))
    time = model.clock(sine_code(points.new_zeros(size, 1), model.width, 2.0, 400.0))
    h = model.content(model.finest(features, centers))
    for layer in model.layers:
        h = h + layer.mix(alone(layer.norms[0](h)), alone(position)).reshape(h.shape)
        scale, shift = layer.time(time)[:, None].chunk(2, dim=-1)
        h = h * (1 + scale) + shift
        h = h + layer.image(layer.norms[1](h), centers, features)
        h = h + layer.last(layer.norms[2](h))
    h = model.norm(h)
    logit, center = model.confidence(h)[..., 0], centers + 4.0 * model.move(h)
    return logit.view(size, count, 2), center.view(size, count, 2, 2)


def auxiliary_loss(logit: torch.Tensor, center: torch.Tensor, pairs: Mapping[str, Any], cfg: Mapping[str, Any]
                   ) -> dict[str, torch.Tensor]:
    """``weight * (mean cross-entropy of both points + center loss of the positives)``; zero for a batch of no pairs.

    ``cfg`` is the set configuration: the center loss has the units and the beta of the main objective.

    .. code-block:: python

        auxiliary_loss(logit, center, pairs, s.cfg["set"])["auxiliary"].backward()
    """
    use, positive, source = (pairs[k].to(logit.device) for k in ("use", "positive", "source"))
    target = F.one_hot(positive, 2).to(logit.dtype)
    count = use.sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    confidence = (bce * use[..., None]).sum() / (2 * count)
    moved = center.gather(2, positive[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    shift = (moved - source) / float(cfg["unit_px"])
    smooth = F.smooth_l1_loss(shift, torch.zeros_like(shift), beta=float(cfg["smooth_l1_beta"]), reduction="none")
    place = (smooth * use[..., None]).sum() / count
    return {"auxiliary": float(cfg["contrastive"]["weight"]) * (confidence + place), "pair_confidence": confidence,
            "pair_center": place}


__all__ = ["auxiliary_loss", "decode_pairs", "draw_pairs", "frame_pairs"]
