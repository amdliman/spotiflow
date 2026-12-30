"""The four further-trained systems of a seed: one training step each, all from the same shared Spotiflow state.

``spotiflow`` is the unchanged training step of Round 7. The three center detectors are the Round B decoder on the
whole trainable U-Net of the shared fit. They differ from Round B in their clock, in the random streams, which follow
the stable ID of a frame instead of its place in a batch, and, for ``advanced``, in the auxiliary task.

.. code-block:: python

    arm = make_arm(s, "advanced", 0, 4008, "cuda", queries=2000, start=shared_state, names=train.frames.frame_id)
    arm.step([batch], 0)["auxiliary"]
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from bragg_spotiflow.model import state_sha256, stream_seed
from bragg_spotiflow.rotated.contrastive import auxiliary_loss, decode_pairs, draw_pairs
from bragg_spotiflow.rotated.settings import CENTERS, SHARED, Study
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.round7.training import SYSTEM
from bragg_spotiflow.roundb import diffusion as D
from bragg_spotiflow.roundb.arms import SetArm
from bragg_spotiflow.roundb.setloss import Waiting, finish_assignment, set_loss, start_assignment
from bragg_spotiflow.train import lr_at


def start_centers(queries: int, names: Sequence[str], text: str, seed: int, draw: int = 0) -> torch.Tensor:
    """Uniform starting centers ``(B, Q, 2)``; every frame ID, seed and draw has a stream of its own.

    .. code-block:: python

        start_centers(2000, ["rotated_main/<child>/<sim>/t00"], "sf-bragg-rotated-v1", 0).shape
    """
    streams = [torch.Generator().manual_seed(stream_seed(text, seed, "start-centers", n, draw) % 2**63) for n in names]
    return torch.stack([torch.rand((queries, 2), generator=g) * D.LAST for g in streams])


def assign_beside(logit: torch.Tensor, center: torch.Tensor, sites: Sequence[torch.Tensor], cfg: Mapping[str, Any],
                  pool: Executor) -> Waiting:
    """The pairs of :func:`~bragg_spotiflow.roundb.setloss.start_assignment`, without stopping the GPU for the costs.

    The costs of a batch go to page-locked memory while the next evaluation runs. The threads wait for them.

    .. code-block:: python

        finish_assignment(assign_beside(logit, center, sites, cfg, pool), "cuda")
    """
    w, queries = cfg["cost"], logit.shape[1]
    with torch.no_grad():
        flat = torch.cat([(float(w["center"]) / float(cfg["unit_px"]) * torch.linalg.vector_norm(
            c[:, None] - g[None], dim=-1) - float(w["class"]) * z.sigmoid()[:, None]).flatten()
            for z, c, g in zip(logit.float(), center.float(), sites, strict=True)])
        host = torch.empty(len(flat), pin_memory=True).copy_(flat, non_blocking=True)
    arrived = torch.cuda.Event()
    arrived.record()
    ends = np.cumsum([queries * len(g) for g in sites])

    def solve(end: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        arrived.synchronize()
        table = host[end - queries * count:end].numpy().reshape(queries, count)
        if not np.isfinite(table).all():
            raise FloatingPointError("a matching cost is not finite")
        return linear_sum_assignment(table)

    return [pool.submit(solve, int(e), len(g)) for e, g in zip(ends, sites, strict=True)]


class CenterArm(SetArm):
    """A center detector with the clock, the streams and the auxiliary task of this study.

    ``names`` are the frame IDs behind the positions in the training cache; inference passes its own.

    .. code-block:: python

        CenterArm(s, "diffusion", 0, 4008, "cuda", 2000, shared_state, names).step([batch], 0)["loss"]
    """

    def __init__(self, s: Study, arm: str, seed: int, horizon: int, device: str, queries: int,
                 encoder_state: Mapping[str, torch.Tensor], names: Sequence[str] = ()) -> None:
        super().__init__(s.centers, arm, seed, horizon, device, queries, encoder_state)
        self.names, self.text = np.asarray(names, object), s.cfg["experiment_id"]
        self.contrastive = self.cfg["contrastive"] if self.model.spec["contrastive"] else None
        self.system = arm

    def noise(self, sites: Sequence[torch.Tensor], names: Sequence[str], update: int
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Noisy centers ``(E, B, Q, 2)`` and times ``(E, B)``: one time per frame in each part of [0, 1].

        The stream belongs to seed, update and frame ID. Both diffusion detectors therefore see the same noise, and the
        place of a frame in the batch or the auxiliary task has no influence.
        """
        noisy, times = [], []
        for own, name in zip(sites, names, strict=True):
            g = torch.Generator().manual_seed(stream_seed(self.text, self.seed, "center-noise", update, name) % 2**63)
            t = D.training_times(1, len(self.times), g)                     # (E, 1)
            rows = []
            for now in t:
                clean = D.padded_slots([own], self.queries, g)
                rows.append(self.process.noisy(clean, now, torch.randn(clean.shape, generator=g)))
            noisy.append(torch.cat(rows))
            times.append(t[:, 0])
        return torch.stack(noisy, dim=1).to(self.device), torch.stack(times, dim=1).to(self.device)

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch: encode once, decode three times, assign beside the GPU, one optimizer step."""
        if len(microbatches) != 1:
            raise ValueError("the counts of the set loss need the whole effective batch at once")
        batch, = microbatches
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(self.s.v2, update, self.horizon)
        self.optimizer.zero_grad(set_to_none=True)
        terms, extra = self.terms(batch, update)
        if self.contrastive and update % int(self.contrastive["gradient_every"]) == 0:
            extra |= self.gradient_share(terms)
        (terms["loss"] if "auxiliary" not in terms else terms["loss"] + terms["auxiliary"]).backward()
        values = dict(zip(terms, torch.stack([v.detach().float() for v in terms.values()]).tolist(), strict=True))
        if not all(map(math.isfinite, values.values())):
            raise FloatingPointError(f"{self.system}-s{self.seed}: non-finite loss at update {update}: {values}")
        self.optimizer.step()
        return values | extra

    def terms(self, batch: Mapping[str, torch.Tensor], update: int
              ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Main loss (mean over the three evaluations), its parts, the auxiliary loss and the counts of the pairs."""
        sites, names = self.sites(batch), self.names[batch["index"].numpy()]
        x, angle, valid = (batch[k].to(self.device, non_blocking=True) for k in ("img", "angle", "valid_lv0"))
        here = [g.to(self.device) for g in sites]
        assign = assign_beside if x.is_cuda else start_assignment
        drawn = self.threads.submit(self.pairs, batch, sites, names, update) if self.contrastive else None
        features = self.model.features(x, angle)
        if self.denoise:
            noisy, times = self.noise(sites, names, update)
        else:
            centers = self.even.expand(len(x), -1, -1)
        results = []
        for k, now in enumerate(self.times):
            if self.denoise:
                logit, center = self.model.decode(features, noisy[k], times[k])
            else:
                logit, center = self.model.decode(features, centers, x.new_full((len(x),), now))
                centers = center.detach().clamp(0.0, D.LAST)
            results.append((logit, center, assign(logit, center, here, self.cfg, self.threads)))
        extra: dict[str, float] = {}
        added: dict[str, torch.Tensor] = {}
        if drawn:
            added, extra = self.auxiliary(batch, drawn.result(), features)
        parts = [set_loss(z, c, here, valid, finish_assignment(w, self.device), self.cfg) for z, c, w in results]
        out = {k: torch.stack([p[k] for p in parts]).mean() for k in parts[0]}
        out |= {f"{k}_{i}": p[k].detach() for i, p in enumerate(parts) for k in ("confidence", "center")}
        return out | added, extra

    def pairs(self, batch: Mapping[str, torch.Tensor], sites: Sequence[torch.Tensor], names: Sequence[str],
              update: int) -> dict[str, Any]:
        """Near and far points of a batch for the auxiliary task."""
        edges = batch["unresolved_offsets"].tolist()
        unresolved = [batch["unresolved"][a:b].numpy() for a, b in itertools.pairwise(edges)]
        valid = batch["valid_lv0"][:, 0].numpy().astype(bool)
        return draw_pairs([g.numpy() for g in sites], unresolved, valid, names,
                          self.contrastive, self.text, self.seed, update)

    def auxiliary(self, batch: Mapping[str, torch.Tensor], pairs: Mapping[str, Any], features: torch.Tensor
                  ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Loss of the isolated near and far points, and how many pairs each angle asked for and got."""
        logit, center = decode_pairs(self.model, features, pairs["points"].to(self.device))
        angle, got = batch["angle"].numpy(), pairs["use"].sum(dim=1).numpy()
        counts = {"pair_attempts": float(pairs["attempts"])}
        for a in self.s.r5["angles"]:
            counts |= {f"pairs_asked_{a}": float(pairs["asked"][angle == a].sum()),
                       f"pairs_used_{a}": float(got[angle == a].sum())}
        return auxiliary_loss(logit, center, pairs, self.cfg), counts

    def gradient_share(self, terms: Mapping[str, torch.Tensor]) -> dict[str, float]:
        """Norms of the gradients of both losses over all shared weights. Neither changes the training step."""
        weights = [p for p in self.model.parameters() if p.requires_grad]

        def norm(loss: torch.Tensor) -> float:
            found = torch.autograd.grad(loss, weights, retain_graph=True, allow_unused=True)
            return float(torch.stack([g.pow(2).sum() for g in found if g is not None]).sum().sqrt())

        return {"gradient_main": norm(terms["loss"]), "gradient_auxiliary": norm(terms["auxiliary"])}

    @torch.no_grad()
    def predict(self, x: torch.Tensor, angle: torch.Tensor, frames: Sequence[str], draw: int = 0,
                keep: list[tuple[torch.Tensor, torch.Tensor]] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Final logits and centers of a batch; ``keep`` receives the output of every evaluation.

        ``frames`` are frame IDs. They select the starting centers of the diffusion detectors, which therefore do not
        depend on the batch. No label is read.
        """
        features = self.model.features(x, angle)
        if self.denoise:
            centers = start_centers(self.queries, frames, self.text, self.seed, draw).to(self.device)
        else:
            centers = self.even.expand(len(x), -1, -1)
        for k, now in enumerate(self.times):
            logit, clean = self.model.decode(features, centers, x.new_full((len(x),), now))
            if keep is not None:
                keep.append((logit, clean))
            if k + 1 < len(self.times):
                centers = self.process.step(centers, clean, now, self.times[k + 1]) if self.denoise \
                    else clean.clamp(0.0, D.LAST)
        return logit, clean


def make_arm(s: Study, system: str, seed: int, horizon: int, device: str, queries: int | None = None,
             start: Mapping[str, torch.Tensor] | None = None, names: Sequence[str] = ()) -> GridArm | CenterArm:
    """A system at its declared starting point with a new AdamW state and its own cosine horizon.

    The shared fit starts from the random weights of its seed. Every other system starts from ``start``, the final
    weights of the shared fit; ``spotiflow`` keeps the heatmap and flow heads, the center detectors get a decoder
    whose random weights depend on the seed and the name of the part, not on the system.

    .. code-block:: python

        make_arm(s, "shared", 0, 4008, "cpu").init["detector"][:12]
    """
    if (start is None) != (system == SHARED):
        raise ValueError(f"{system}: only the shared fit starts from random weights")
    if system in CENTERS:
        return CenterArm(s, system, seed, horizon, device, int(queries), start, names)
    arm = GridArm(s, SYSTEM, seed, horizon, device)
    if start is not None:
        arm.model.load_state_dict(start)
        arm.init = {"detector": state_sha256(arm.model)}
    return arm


__all__ = ["CenterArm", "assign_beside", "make_arm", "start_centers"]
