"""The four further-trained systems of a seed: one training step each, all from the same shared Spotiflow state.

``spotiflow`` keeps both heads and the training step of Round 7. The three center detectors are the Round B decoder on
the whole trainable U-Net and the flow head of the shared fit. They differ from Round B in this flow head, in their
clock, in the random streams, which follow the stable ID of a frame instead of its place in a batch, and, for
``advanced``, in the auxiliary task. All four add the same flow term once to the loss of their detections
(:func:`bragg_spotiflow.rotated.detector.flow_loss`). The shared fit uses the native loss of Round 7.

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

from bragg_spotiflow.loss import denominators
from bragg_spotiflow.model import state_sha256, stream_seed
from bragg_spotiflow.rotated.contrastive import auxiliary_loss, decode_pairs, draw_pairs
from bragg_spotiflow.rotated.detector import CenterDetector, flow_loss
from bragg_spotiflow.rotated.positions import at_queries
from bragg_spotiflow.rotated.settings import CENTERS, SHARED, Study
from bragg_spotiflow.round6.network import LEVELS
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


def gradient_norms(terms: Mapping[str, torch.Tensor], model: torch.nn.Module) -> dict[str, float]:
    """Norm of the gradient of every term over all trained weights. The training step is not changed.

    .. code-block:: python

        gradient_norms({"flow": terms["flow"]}, arm.model)        # {'gradient_flow': 0.02}
    """
    weights, out = [p for p in model.parameters() if p.requires_grad], {}
    for name, loss in terms.items():
        found = torch.autograd.grad(loss, weights, retain_graph=True, allow_unused=True)
        out[f"gradient_{name}"] = float(torch.stack([g.pow(2).sum() for g in found if g is not None]).sum().sqrt())
    return out


class MapArm(GridArm):
    """Spotiflow after the fork: the native heatmap loss with its weights, and the common flow term.

    .. code-block:: python

        MapArm(s, SYSTEM, 0, 4008, "cuda").step([batch], 0)["flow"]
    """

    def __init__(self, s: Study, seed: int, horizon: int, device: str) -> None:
        super().__init__(s, SYSTEM, seed, horizon, device)
        self.every, self.shares, self.measure = int(s.cfg["training"]["gradient_every"]), {}, False

    def losses(self, out: Mapping[str, Any], batch: Mapping[str, torch.Tensor], den: Mapping[str, Any],
               extra: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None) -> dict[str, torch.Tensor]:
        """The native terms with the flow term replaced once, in ``flow``, ``loss`` and ``reference``."""
        terms = super().losses(out, batch, den, extra)
        flow = flow_loss(out["flow"], batch, den["flow"], self.s.v2["loss"])
        if self.measure:
            self.shares = gradient_norms({"heatmap": terms["heatmap"], "flow": flow}, self.model)
        return terms | {"flow": flow, "loss": terms["heatmap"] + flow,
                        "reference": terms["reference"] - terms["flow"].detach() + flow.detach()}

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch as in Round 7, with the gradient norms of both terms now and then."""
        self.measure = update % self.every == 0 and len(microbatches) == 1
        values = super().step(microbatches, update)
        found, self.shares, self.measure = self.shares, {}, False
        return values | found


class CenterArm(SetArm):
    """A center detector with the flow head, the clock, the streams and the auxiliary task of this study.

    ``names`` are the frame IDs behind the positions in the training cache; inference passes its own.

    .. code-block:: python

        CenterArm(s, "diffusion", 0, 4008, "cuda", 2000, shared_state, names).step([batch], 0)["loss"]
    """

    def __init__(self, s: Study, arm: str, seed: int, horizon: int, device: str, queries: int,
                 encoder_state: Mapping[str, torch.Tensor], names: Sequence[str] = ()) -> None:
        super().__init__(s.centers, arm, seed, horizon, device, queries, encoder_state)
        # Round B builds a detector without flow head, so the model and its optimizer are made again.
        self.model = CenterDetector(s.centers, arm, seed, encoder_state)
        self.init = {"detector": state_sha256(self.model)}
        self.model.to(device).train()
        t = s.v2["train"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                           weight_decay=t["weight_decay"])
        self.every = int(s.cfg["training"]["gradient_every"])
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
        if update % self.every == 0:
            extra |= gradient_norms({k: terms[k] for k in ("set", "flow", "auxiliary") if k in terms}, self.model)
        (terms["loss"] if "auxiliary" not in terms else terms["loss"] + terms["auxiliary"]).backward()
        values = dict(zip(terms, torch.stack([v.detach().float() for v in terms.values()]).tolist(), strict=True))
        if not all(map(math.isfinite, values.values())):
            raise FloatingPointError(f"{self.system}-s{self.seed}: non-finite loss at update {update}: {values}")
        self.optimizer.step()
        return values | extra

    def terms(self, batch: Mapping[str, torch.Tensor], update: int
              ) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        """Loss of the base detector with its parts, the auxiliary loss and the counts of the pairs.

        ``loss`` is the mean set loss of the three evaluations (``set``) plus the flow term, which is added once.
        """
        sites, names = self.sites(batch), self.names[batch["index"].numpy()]
        x, angle, valid = (batch[k].to(self.device, non_blocking=True) for k in ("img", "angle", "valid_lv0"))
        target = {k: batch[k].to(self.device, non_blocking=True) for k in ("heatmap_lv0", "flow")}
        here = [g.to(self.device) for g in sites]
        assign = assign_beside if x.is_cuda else start_assignment
        drawn = self.threads.submit(self.pairs, batch, sites, names, update) if self.contrastive else None
        features, field = self.model.encode(x, angle)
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
        flow = flow_loss(field, target | {"valid_lv0": valid}, denominators(batch, LEVELS)["flow"], self.s.v2["loss"])
        out |= {"set": out["loss"], "flow": flow, "loss": out["loss"] + flow}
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

    @torch.no_grad()
    def predict(self, x: torch.Tensor, angle: torch.Tensor, frames: Sequence[str], draw: int = 0,
                keep: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Final logits, continuous centers and the flow at the pixel of each.

        ``keep`` receives the output of every evaluation (``steps``) and the dense flow (``flow``).

        ``frames`` are frame IDs. They select the starting centers of the diffusion detectors, which therefore do not
        depend on the batch. No label is read. The flow moves no query here: see
        :mod:`bragg_spotiflow.rotated.positions`.
        """
        features, field = self.model.encode(x, angle)
        steps: list[tuple[torch.Tensor, torch.Tensor]] = []
        if self.denoise:
            centers = start_centers(self.queries, frames, self.text, self.seed, draw).to(self.device)
        else:
            centers = self.even.expand(len(x), -1, -1)
        for k, now in enumerate(self.times):
            logit, clean = self.model.decode(features, centers, x.new_full((len(x),), now))
            steps.append((logit, clean))
            if k + 1 < len(self.times):
                centers = self.process.step(centers, clean, now, self.times[k + 1]) if self.denoise \
                    else clean.clamp(0.0, D.LAST)
        if keep is not None:
            keep |= {"steps": steps, "flow": field}
        return logit, clean, at_queries(field, clean.float())


def make_arm(s: Study, system: str, seed: int, horizon: int, device: str, queries: int | None = None,
             start: Mapping[str, torch.Tensor] | None = None, names: Sequence[str] = ()) -> GridArm | CenterArm:
    """A system at its declared starting point with a new AdamW state and its own cosine horizon.

    The shared fit starts from the random weights of its seed. Every other system starts from ``start``, the final
    weights of the shared fit; ``spotiflow`` keeps the heatmap and flow heads. The center detectors keep the flow head
    and get a decoder whose random weights depend on the seed and the name of the part, not on the system.

    .. code-block:: python

        make_arm(s, "shared", 0, 4008, "cpu").init["detector"][:12]
    """
    if (start is None) != (system == SHARED):
        raise ValueError(f"{system}: only the shared fit starts from random weights")
    if system in CENTERS:
        return CenterArm(s, system, seed, horizon, device, int(queries), start, names)
    if start is None:
        return GridArm(s, SYSTEM, seed, horizon, device)
    arm = MapArm(s, seed, horizon, device)
    arm.model.load_state_dict(start)
    arm.init = {"detector": state_sha256(arm.model)}
    return arm


__all__ = ["CenterArm", "MapArm", "assign_beside", "gradient_norms", "make_arm", "start_centers"]
