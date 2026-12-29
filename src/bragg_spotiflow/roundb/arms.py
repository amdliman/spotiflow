"""One trainable arm of every stage: a model, its optimizer and one training step on an effective batch.

``ContextArm`` and ``PenaltyArm`` are the training step of Round 7 with another network or another weight on mined
errors. ``SetArm`` trains the movable centers of D0 to D3. All arms see the frames that the schedule of the reference
arm delivers, with its optimizer, learning rates and batch size.

.. code-block:: python

    arm = ContextArm(b, "attention", 0, 4008, "cuda")
    logs = arm.step([batch], update=0)
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.loss import denominators, merge_denominators
from bragg_spotiflow.model import state_sha256, stream_seed
from bragg_spotiflow.round5.data import DetectorExamples
from bragg_spotiflow.round5.loss import detector_loss
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round5.mining import Miner
from bragg_spotiflow.round5.settings import detector_spec
from bragg_spotiflow.round6.network import LEVELS
from bragg_spotiflow.round6.training import GridArm
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.training import SYSTEM
from bragg_spotiflow.roundb import diffusion as D
from bragg_spotiflow.roundb.context import context_model
from bragg_spotiflow.roundb.setloss import finish_assignment, set_loss, start_assignment
from bragg_spotiflow.roundb.setmodel import SetDetector
from bragg_spotiflow.roundb.settings import RoundB
from bragg_spotiflow.train import lr_at

# ---------------------------------------------------------------------------------------------------------------------
# Examples with their site lists
# ---------------------------------------------------------------------------------------------------------------------


class LabelSites:
    """Accepted and unresolved centers of a frame from the label arrays, in the form that the penalty protects.

    Round 5 also protected sites of a two-map stability test. That test exists for original views only, so it cannot
    be used here without treating the kinds of view differently.

    .. code-block:: python

        accepted, unresolved = LabelSites(part).sites(0, 2.0)
    """

    def __init__(self, part: Part) -> None:
        cache = part.labels.cache
        self.accepted, self.unresolved = ((np.asarray(cache.array(f"{k}_offsets")), cache.array(f"{k}_rc"))
                                          for k in ("peak", "unresolved"))

    def sites(self, frame: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        return tuple(np.asarray(rc[o[frame]:o[frame + 1]], np.float64) for o, rc in (self.accepted, self.unresolved))


def site_examples(b: RoundB, part: Part, positions: np.ndarray | None = None) -> DetectorExamples:
    """The Round 7 examples of a part with the lists ``accepted`` and ``unresolved`` in every batch.

    .. code-block:: python

        site_examples(b, load_part(b.a, "train"))[0]["accepted"].shape
    """
    at = np.arange(len(part.frames)) if positions is None else positions
    return DetectorExamples(b.a, part.windows, part.labels, detector_spec(b.a, "B0") | {"penalty": "mined"}, at,
                            LabelSites(part))


# ---------------------------------------------------------------------------------------------------------------------
# Heatmap detectors
# ---------------------------------------------------------------------------------------------------------------------


class ContextArm(GridArm):
    """The Round 7 detector with one more encoder block; loss, optimizer and step are untouched.

    .. code-block:: python

        ContextArm(b, "conv", 0, 4008, "cuda").step([batch], 0)["loss"]
    """

    def __init__(self, b: RoundB, kind: str, seed: int, horizon: int, device: str) -> None:
        super().__init__(b.a, SYSTEM, seed, horizon, device)
        self.model = context_model(b, seed, kind)
        self.init = self.init | {"detector": state_sha256(self.model)}
        self.model.to(device).train()
        t = b.a.v2["train"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                           weight_decay=t["weight_decay"])


class PenaltyArm(GridArm):
    """The Round 7 detector with more weight on its present bright false detections, or the same weights shuffled.

    The extra weight only multiplies the finest cross-entropy at eligible pixels, which lie away from every accepted
    and unresolved site. Shuffling permutes the weights among the eligible pixels of a frame: the control has the same
    number of weighted pixels and the same total weight, but no relation to brightness.

    .. code-block:: python

        PenaltyArm(b, kernels, "targeted", 0, 4008, 1002, "cuda").step([batch], 2004)["increment"]
    """

    def __init__(self, b: RoundB, kernels: Kernels, kind: str, seed: int, horizon: int, per_pass: int, device: str
                 ) -> None:
        if kind not in ("targeted", "shuffled"):
            raise ValueError(f"unknown penalty {kind!r}")
        super().__init__(b.a, SYSTEM, seed, horizon, device)
        self.kind, self.per_pass, self.miner = kind, int(per_pass), Miner(b.a, kernels, device)

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch; mining uses the predictions of the same forward pass and is not differentiated."""
        den = merge_denominators([denominators(x, LEVELS) for x in microbatches])
        loss = self.s.v2["loss"]
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(self.s.v2, update, self.horizon)
        self.optimizer.zero_grad(set_to_none=True)
        logs: dict[str, Any] = {}
        mined: dict[str, float] = {}
        for batch in microbatches:
            here = self.to_device(batch)
            out = self.forward(here)
            extra, counts = self.miner.weights(out["heatmaps"][0][:, 0], out["flow"], batch, seed=self.seed,
                                               epoch=update // self.per_pass, update=update,
                                               permute=self.kind == "shuffled")
            terms = detector_loss(out, here, den, float(loss["pos_weight"]), float(loss["positive_threshold"]), extra)
            terms["loss"].backward()
            for k, v in terms.items():
                logs[k] = logs.get(k, 0.0) + v.detach()
            mined = {k: mined.get(k, 0.0) + v for k, v in counts.items()}
        values = finite(logs, f"{self.kind}-s{self.seed}", update)
        self.optimizer.step()
        return values | {f"mined_{k}": v for k, v in mined.items()}


def finite(logs: Mapping[str, torch.Tensor], name: str, update: int) -> dict[str, float]:
    """The logged terms as numbers in one transfer; a value that is not finite stops the fit before its step.

    .. code-block:: python

        finite({"loss": loss.detach()}, "D1-s0", 12)["loss"]
    """
    values = dict(zip(logs, torch.stack([v.float() for v in logs.values()]).tolist(), strict=True))
    if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError(f"{name}: non-finite loss at update {update}: {values}")
    return values


# ---------------------------------------------------------------------------------------------------------------------
# Movable centers
# ---------------------------------------------------------------------------------------------------------------------


class SetArm:
    """D0 to D3: the set detector with ordinary iterative refinement or with denoising of centers.

    All arms evaluate the decoder ``evaluations`` times per image and update, for the same number of loss terms.
    Ordinary refinement passes its own output on, without a gradient through the center. Denoising draws one time from
    each third of [0, 1] per image, so that every update covers the whole range of noise. The evaluations of a training
    step go from little to much noise, those of the inference the other way; ``noise_px_<k>`` logs the level.

    The two families differ in more than the noise: starting centers, inputs in training, time schedule and boundary
    rule (clamped or reflected). D3 against D1 and D2 against D0 measure all of that together.

    .. code-block:: python

        arm = SetArm(b, "D3", 0, 4008, "cuda", queries=2000, encoder_state=state)
        arm.step([batch], 0)["matched"]
    """

    def __init__(self, b: RoundB, arm: str, seed: int, horizon: int, device: str, queries: int,
                 encoder_state: Mapping[str, torch.Tensor]) -> None:
        self.b, self.s, self.arm, self.seed, self.horizon, self.device = b, b.a, arm, int(seed), int(horizon), device
        self.cfg, self.queries = b.cfg["set"], int(queries)
        self.times = [float(t) for t in self.cfg["diffusion"]["times"]]
        if len(self.times) != int(self.cfg["evaluations"]) or self.times != sorted(self.times, reverse=True):
            raise ValueError("one decreasing time per decoder evaluation is needed")
        self.process = D.Process.build(self.cfg["diffusion"])
        self.model = SetDetector(b, arm, seed, encoder_state)
        self.denoise = bool(self.model.spec["denoise"])
        # Nominal noise of the three inputs in inference; D0 and D1 get their own previous centers instead.
        self.input_noise_px = [float(self.process.level(torch.tensor(t))[1]) for t in self.times] if self.denoise \
            else None
        self.init = {"detector": state_sha256(self.model)}
        self.model.to(device).train()
        t = b.a.v2["train"]
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], betas=tuple(t["betas"]),
                                           weight_decay=t["weight_decay"])
        self.even = D.even_centers(self.queries).to(device)
        self.threads = ThreadPoolExecutor(int(b.cfg["resources"]["matcher_threads"]))
        self.geometry = {a: torch.from_numpy(geometric_mask(float(a)).copy()).to(device) for a in b.a.r5["angles"]}

    def sites(self, batch: Mapping[str, torch.Tensor]) -> list[torch.Tensor]:
        """Accepted centers of every frame of a CPU batch."""
        edges = batch["accepted_offsets"].tolist()
        return [batch["accepted"][a:z].float() for a, z in itertools.pairwise(edges)]

    def inputs(self, sites: Sequence[torch.Tensor], update: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Noisy centers ``(E, B, Q, 2)`` and times ``(E, B)`` of a denoising update, from a stream of their own.

        D2 and D3 of a seed get the same noise at the same update, whatever else used random numbers before.
        """
        g = torch.Generator().manual_seed(stream_seed(self.b.cfg["experiment_id"], self.seed, "center-noise", update)
                                          % 2**63)
        times = D.training_times(len(sites), len(self.times), g)
        out = []
        for t in times:
            clean = D.padded_slots(sites, self.queries, g)
            out.append(self.process.noisy(clean, t, torch.randn(clean.shape, generator=g)))
        return torch.stack(out).to(self.device), times.to(self.device)

    def step(self, microbatches: Sequence[Mapping[str, torch.Tensor]], update: int) -> dict[str, float]:
        """One effective batch: encode once, decode three times, assign beside the GPU, one optimizer step."""
        if len(microbatches) != 1:
            raise ValueError("the counts of the set loss need the whole effective batch at once")
        batch, = microbatches
        sites = self.sites(batch)
        x, angle, valid = (batch[k].to(self.device, non_blocking=True) for k in ("img", "angle", "valid_lv0"))
        for g in self.optimizer.param_groups:
            g["lr"] = lr_at(self.s.v2, update, self.horizon)
        self.optimizer.zero_grad(set_to_none=True)
        terms = self.losses(x, angle, valid, sites, update)
        terms["loss"].backward()
        values = finite({k: v.detach() for k, v in terms.items()}, f"{self.arm}-s{self.seed}", update)
        self.optimizer.step()
        return values

    def losses(self, x: torch.Tensor, angle: torch.Tensor, valid: torch.Tensor, sites: Sequence[torch.Tensor],
               update: int) -> dict[str, torch.Tensor]:
        """Mean loss over the evaluations, and the terms of each evaluation under ``<term>_<k>``."""
        here = [g.to(self.device) for g in sites]
        features = self.model.features(x, angle)
        if self.denoise:
            noisy, times = self.inputs(sites, update)
        else:
            centers = self.even.expand(len(x), -1, -1)
        results = []
        for k, now in enumerate(self.times):
            if self.denoise:
                logit, center = self.model.decode(features, noisy[k], times[k])
            else:
                logit, center = self.model.decode(features, centers, x.new_full((len(x),), now))
                centers = center.detach().clamp(0.0, D.LAST)
            results.append((logit, center, start_assignment(logit, center, here, self.cfg, self.threads)))
        parts = [set_loss(z, c, here, valid, finish_assignment(w, self.device), self.cfg) for z, c, w in results]
        out = {k: torch.stack([p[k] for p in parts]).mean() for k in parts[0]}
        if self.denoise:
            out |= {f"noise_px_{k}": self.process.level(t)[1].mean() for k, t in enumerate(times)}
        return out | {f"{k}_{i}": p[k].detach() for i, p in enumerate(parts) for k in ("confidence", "center")}

    @torch.no_grad()
    def predict(self, x: torch.Tensor, angle: torch.Tensor, frames: Sequence[int], draw: int = 0,
                keep: list[tuple[torch.Tensor, torch.Tensor]] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Final logits and centers of a batch; ``keep`` receives the output of every evaluation.

        ``frames`` are the numbers of the frames in their part. They select the starting noise of the denoising arms,
        which therefore does not depend on how frames are batched.
        """
        features = self.model.features(x, angle)
        if self.denoise:
            centers = D.start_centers(self.process, self.queries, frames, self.b.cfg["experiment_id"], self.seed,
                                      draw).to(self.device)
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


def center_table(logit: np.ndarray, center: np.ndarray, alpha: float, radius: float = 2.0) -> dict[str, np.ndarray]:
    """The queries of one frame as a proposal table of Round 7, in rank order.

    Queries whose nearest pixel is outside the detector, in the beam or in the border are left out, as the heatmap
    decoder leaves out such pixels. ``suppressor_2`` marks a query less than 2 px from a better one: the rule of the
    heatmap detectors, here on the real centers, because queries have no pixel of their own. The flow columns are NaN.

    .. code-block:: python

        center_table(logit[0], center[0], 2.0)["score"]
    """
    pixel = np.rint(center)
    inside = np.isfinite(center).all(axis=1) & ((center >= 0) & (center <= D.LAST)).all(axis=1)
    pixel = np.where(inside[:, None], pixel, 0).astype(np.int64)
    keep = np.flatnonzero(inside & np.isfinite(logit) & geometric_mask(float(alpha))[pixel[:, 0], pixel[:, 1]])
    order = keep[np.lexsort((center[keep, 1], center[keep, 0], -logit[keep]))]
    rows, cols = center[order].astype(np.float64).T
    nan = np.full(len(order), np.nan, np.float32)
    return {"anchor_row": pixel[order, 0].astype(np.int16), "anchor_col": pixel[order, 1].astype(np.int16),
            "row": rows.astype(np.float32), "col": cols.astype(np.float32),
            "status": np.zeros(len(order), np.int8), "score": logit[order].astype(np.float32),
            f"suppressor_{radius:g}": suppress_points(rows, cols, radius), "flow_z": nan, "flow_y": nan, "flow_x": nan}


def center_tables(job: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[dict[str, np.ndarray]]:
    """:func:`center_table` for a batch of ``(logits, centers, alphas)`` (a pool task).

    .. code-block:: python

        center_tables((logits, centers, np.array([1.0, 4.0])))[1]["row"]
    """
    return [center_table(z, c, float(a)) for z, c, a in zip(*job, strict=True)]


def suppress_points(rows: np.ndarray, cols: np.ndarray, radius: float) -> np.ndarray:
    """Greedy suppression of real-valued centers in rank order: the best survivor closer than ``radius``, or -1.

    For integer positions the result equals :func:`bragg_spotiflow.round3.maxima.suppressors`.

    .. code-block:: python

        suppress_points(np.array([5.0, 5.5]), np.array([5.0, 5.0]), 2.0)        # [-1, 0]
    """
    out = np.full(len(rows), -1, np.int32)
    if len(rows) < 2:
        return out
    pairs = cKDTree(np.column_stack([rows, cols])).query_pairs(np.nextafter(radius, 0), output_type="ndarray")
    # Pairs in the order of their better member: when it is visited, its own fate is already settled.
    for better, other in pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].tolist():
        if out[better] < 0 and out[other] < 0:
            out[other] = better
    return out


__all__ = ["ContextArm", "LabelSites", "PenaltyArm", "SetArm", "center_table", "center_tables", "finite",
           "site_examples", "suppress_points"]
