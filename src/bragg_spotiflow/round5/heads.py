"""Candidate heads on frozen proposals: independent (R1), with a lattice cue (R2) and with attention (R3).

Every head returns ``score = raw logit + delta`` with ``delta = 0`` at initialization. Inputs are the logit, the
decoder vector at the anchor, the local intensity and contrast with availability bits, and the angle. No absolute
position, label, thickness or identity enters. R3 also sees displacements between the candidates of one frame: each
candidate attends to itself, its 32 nearest and the 16 highest-scoring ones. A candidate list has no cap.

.. code-block:: python

    head = fit_head(s, "R3", 0, train_tokens, stats, "cuda")
    scores = score_tokens(s, head, tokens, stats, "cuda")
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round5.settings import Settings, fit_name

HEADS = ("R1", "R2", "R3")
BITS = ("valid_I", "valid_C")
Hidden = list[torch.Tensor]


# ---------------------------------------------------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Tokens:
    """Candidates of a set of frames in table order, sorted by frame; labels live in :func:`head_targets` only.

    ``values`` holds the continuous features (NaN = unavailable), ``bits`` their availability.

    .. code-block:: python

        t = Tokens.build(table, vectors, alphas, offset=7.55e-5)
        t.values.shape, t.offsets[:3]
    """

    values: np.ndarray
    bits: np.ndarray
    lattice: np.ndarray
    logit: np.ndarray
    angle: np.ndarray
    anchor: np.ndarray
    position: np.ndarray
    offsets: np.ndarray

    @classmethod
    def build(cls, table: pd.DataFrame, vectors: np.ndarray, alphas: np.ndarray, offset: float) -> Tokens:
        if len(table) != len(vectors):
            raise ValueError("features and proposals differ in length")
        frame = table["frame"].to_numpy()
        # Both statistics are compressed like the network input, keeping the sign of the contrast.
        intensity = np.log1p(np.clip(table["I"].to_numpy(np.float64), 0, None) / offset)
        contrast = table["C"].to_numpy(np.float64)
        contrast = np.sign(contrast) * np.log1p(np.abs(contrast) / offset)
        logit = table["score"].to_numpy(np.float32)
        lattice = table["lattice_px"].to_numpy(np.float32)
        return cls(np.column_stack([logit, intensity, contrast, vectors]).astype(np.float32),
                   table[list(BITS)].to_numpy(np.float32), lattice, logit,
                   np.searchsorted([1, 2, 4], np.asarray(alphas)[frame]).astype(np.int64),
                   table[["anchor_row", "anchor_col"]].to_numpy(np.int64),
                   table[["row", "col"]].to_numpy(np.float32), np.searchsorted(frame, np.arange(len(alphas) + 1)))


@dataclass
class Standardizer:
    """Means and standard deviations over the head-fitting candidates; a missing value becomes the mean (zero).

    .. code-block:: python

        Standardizer.fit(tokens).apply(tokens, slice(0, 10), lattice=False).shape
    """

    mean: np.ndarray
    std: np.ndarray
    lattice: tuple[float, float]

    @classmethod
    def fit(cls, t: Tokens) -> Standardizer:
        ok = t.lattice[np.isfinite(t.lattice)].astype(np.float64)
        spread = float(ok.std()) if len(ok) else 0.0
        std = np.nanstd(t.values.astype(np.float64), axis=0)
        return cls(np.nanmean(t.values.astype(np.float64), axis=0), np.where(std > 0, std, 1.0),
                   (float(ok.mean()) if len(ok) else 0.0, spread if spread > 0 else 1.0))

    def apply(self, t: Tokens, rows: Any, lattice: bool) -> np.ndarray:
        x = (t.values[rows] - self.mean) / self.std
        parts = [np.nan_to_num(x, nan=0.0), t.bits[rows]]
        if lattice:
            z = (t.lattice[rows] - self.lattice[0]) / self.lattice[1]
            parts += [np.nan_to_num(z, nan=0.0)[:, None], np.isfinite(t.lattice[rows])[:, None]]
        return np.concatenate(parts, axis=1).astype(np.float32)


def neighbours(anchor: torch.Tensor, position: torch.Tensor, logit: torch.Tensor, nearest: int, highest: int
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention partners of every candidate of one frame: ``(index, mask)`` of shape ``(n, 1 + nearest + highest)``.

    Column 0 is the candidate itself, then its nearest ones by refined distance, then the highest original scores. A
    partner that occurs earlier in the row is masked out. Ties follow anchor row, then column, whatever the input order.

    .. code-block:: python

        index, mask = neighbours(anchor, position, logit, 32, 16)
    """
    n, device = len(logit), logit.device
    canonical = torch.argsort(anchor[:, 0] * 4096 + anchor[:, 1], stable=True)
    row, col = position[canonical].double().T
    # Written out because the exact mode of torch.cdist is ten times slower on a GPU.
    distance = (row[:, None] - row).square_().add_((col[:, None] - col).square_())
    distance.fill_diagonal_(torch.inf)
    near = torch.sort(distance, dim=1, stable=True).indices[:, :min(nearest, n - 1)]
    top = torch.sort(logit[canonical], descending=True, stable=True).indices[:min(highest, n)]
    own = torch.arange(n, device=device)
    index = torch.full((n, 1 + nearest + highest), -1, dtype=torch.long, device=device)
    index[:, 0] = own
    index[:, 1:1 + near.shape[1]] = near
    index[:, 1 + nearest:1 + nearest + len(top)] = top
    mask = index >= 0
    # Highest-score partners that are already present as self or as a near neighbor count once.
    earlier = index[:, :1 + nearest]
    repeated = (index[:, 1 + nearest:, None] == earlier[:, None]).any(dim=2)
    mask[:, 1 + nearest:] &= ~repeated
    back = torch.empty_like(canonical)
    back[canonical] = own
    return canonical[index.clamp(min=0)][back], mask[back]


@dataclass
class Batch:
    """Candidates of several frames in one flat list; ``index`` addresses rows of the batch.

    .. code-block:: python

        b = make_batch(s, tokens, stats, [0, 5, 9], "R3", "cuda")
    """

    x: torch.Tensor
    angle: torch.Tensor
    logit: torch.Tensor
    position: torch.Tensor
    index: torch.Tensor | None
    mask: torch.Tensor | None
    counts: list[int]


def make_batch(s: Settings, t: Tokens, stats: Standardizer, frames: Sequence[int], kind: str, device: str,
               cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None) -> Batch:
    """Features and attention partners of some frames; partner lists are kept in ``cache`` between epochs."""
    cfg = s.r5["heads"]
    spans = [(int(t.offsets[f]), int(t.offsets[f + 1])) for f in frames]
    rows = np.concatenate([np.arange(a, b) for a, b in spans]) if spans else np.empty(0, np.int64)

    def put(v: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.array(v)).to(device)

    index = mask = None
    if kind == "R3":
        parts, masks, start, base = [], [], 0, None
        for f, (a, b) in zip(frames, spans, strict=True):
            if b > a:
                if cache is None or f not in cache:
                    if base is None:                                      # one transfer for the whole batch
                        base = [put(v[rows]) for v in (t.anchor, t.position, t.logit)]
                    found = neighbours(*(v[start:start + b - a] for v in base), int(cfg["nearest"]),
                                       int(cfg["highest"]))
                    if cache is not None:
                        cache[f] = (found[0].to(torch.int16), found[1])
                else:
                    found = cache[f]
                parts.append(found[0].long() + start)
                masks.append(found[1])
            start += b - a
        width = 1 + int(cfg["nearest"]) + int(cfg["highest"])
        index = torch.cat(parts) if parts else torch.empty((0, width), dtype=torch.long, device=device)
        mask = torch.cat(masks) if masks else torch.empty((0, width), dtype=torch.bool, device=device)
    return Batch(put(stats.apply(t, rows, kind == "R2")), put(t.angle[rows]), put(t.logit[rows]),
                 put(t.position[rows]), index, mask, [b - a for a, b in spans])


# ---------------------------------------------------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------------------------------------------------


def _mlp(width: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))


class IndependentBlock(nn.Module):
    """Two pre-normalized residual MLPs per candidate: the parameter-matched counterpart of attention plus MLP.

    .. code-block:: python

        IndependentBlock(64, 128)(x)
    """

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(width), nn.LayerNorm(width)])
        self.first, self.second = _mlp(width, hidden), _mlp(width, hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.first(self.norms[0](h))
        return h + self.second(self.norms[1](h))


class AttentionBlock(nn.Module):
    """Pre-normalized sparse attention with a learned bias from signed displacements, then an MLP.

    ``context`` replaces the key and value content of all partners but the candidate itself (R3x).

    .. code-block:: python

        AttentionBlock(64, 4, 128, 32)(h, index, mask, displacement)[0].shape
    """

    def __init__(self, width: int, heads: int, hidden: int, bias_hidden: int) -> None:
        super().__init__()
        self.heads, self.size = heads, width // heads
        self.norms = nn.ModuleList([nn.LayerNorm(width), nn.LayerNorm(width)])
        self.query, self.key, self.value, self.output = (nn.Linear(width, width) for _ in range(4))
        self.bias = nn.Sequential(nn.Linear(2, bias_hidden), nn.SiLU(), nn.Linear(bias_hidden, heads))
        self.mlp = _mlp(width, hidden)

    def forward(self, h: torch.Tensor, index: torch.Tensor, mask: torch.Tensor, displacement: torch.Tensor,
                context: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        n, k = index.shape
        x = self.norms[0](h)
        shape = (n, k, self.heads, self.size)
        query = self.query(x).view(n, self.heads, self.size)
        key, value = self.key(x)[index].view(shape), self.value(x)[index].view(shape)
        if context is not None:
            other = self.norms[0](context)
            own = torch.zeros((1, k, 1, 1), dtype=torch.bool, device=h.device)
            own[:, 0] = True
            key = torch.where(own, key, self.key(other).view(shape))
            value = torch.where(own, value, self.value(other).view(shape))
        weight = torch.einsum("nhd,nkhd->nkh", query, key) / math.sqrt(self.size) + self.bias(displacement)
        weight = weight.masked_fill(~mask[..., None], -torch.inf).softmax(dim=1)
        h = h + self.output(torch.einsum("nkh,nkhd->nhd", weight, value).reshape(n, self.heads * self.size))
        return h + self.mlp(self.norms[1](h)), weight


class Head(nn.Module):
    """One candidate head; the last projection starts at zero, so the original ranking is the starting point.

    .. code-block:: python

        head = Head(s, "R1", features=37)
        torch.equal(head(batch), batch.logit)             # True before any update
    """

    def __init__(self, s: Settings, kind: str, features: int) -> None:
        super().__init__()
        c = s.r5["heads"]
        width = int(c["width"])
        self.kind, self.scale = kind, float(c["bias_scale_px"])
        self.angle = nn.Embedding(3, int(c["angle_embedding"]))
        self.enter = nn.Linear(features + int(c["angle_embedding"]), width)
        if kind == "R3":
            blocks = [AttentionBlock(width, int(c["heads"]), int(c["feed_forward"]), int(c["bias_hidden"]))
                      for _ in range(int(c["blocks"]))]
        else:
            blocks = [IndependentBlock(width, int(c["feed_forward"])) for _ in range(int(c["blocks"]))]
        self.blocks = nn.ModuleList(blocks)
        self.norm, self.leave = nn.LayerNorm(width), nn.Linear(width, 1)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def forward(self, b: Batch, context: Hidden | None = None, keep: dict[str, Any] | None = None) -> torch.Tensor:
        """Revised scores. ``context`` holds donor content per block; ``keep`` receives hidden states and weights."""
        h = self.enter(torch.cat([b.x, self.angle(b.angle)], dim=1))
        displacement = None
        if self.kind == "R3":
            displacement = (b.position[b.index] - b.position[:, None]) / self.scale
        for k, block in enumerate(self.blocks):
            if keep is not None:
                keep.setdefault("hidden", []).append(h)
            if self.kind == "R3":
                h, weight = block(h, b.index, b.mask, displacement, None if context is None else context[k])
                if keep is not None:
                    keep.setdefault("weights", []).append(weight)
            else:
                h = block(h)
        return b.logit + self.leave(self.norm(h))[:, 0]


def build_head(s: Settings, kind: str, seed: int, features: int) -> Head:
    """A head at its initialization; heads of one seed share the initialization stream.

    .. code-block:: python

        build_head(s, "R3", 0, 37)
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(stream_seed(s.r5["experiment_id"], seed, "head-init") % 2**63)
        return Head(s, kind, features)


def parameters(module: nn.Module) -> int:
    """Number of trainable values.

    .. code-block:: python

        parameters(build_head(s, "R1", 0, 37))
    """
    return sum(p.numel() for p in module.parameters())


# ---------------------------------------------------------------------------------------------------------------------
# Labels, training, scoring
# ---------------------------------------------------------------------------------------------------------------------


def head_targets(s: Settings, ctx: SC.Context, table: pd.DataFrame, pool: Any = None
                 ) -> tuple[np.ndarray, dict[str, Any]]:
    """1 for a true positive, 0 for a counted false positive, -1 for what the loss ignores, in table order.

    Ignored are detections absorbed by an unresolved site and false positives beside an already claimed site.

    .. code-block:: python

        target, counts = head_targets(s, ctx, table)
    """
    ev = SC.match_events(s, ctx, table, pool=pool)
    start = np.searchsorted(table["frame"].to_numpy(), ev["frame"].to_numpy())
    row = start + ev["site"].to_numpy()
    if not np.array_equal(table["site"].to_numpy()[row], ev["site"].to_numpy()):
        raise RuntimeError("events and proposals are misaligned")
    status, duplicate = ev["status"].to_numpy(), ev["duplicate"].to_numpy(bool)
    target = np.full(len(table), -1, np.int8)
    target[row] = np.where(status == SC.TP, 1, np.where((status == SC.FP) & ~duplicate, 0, -1))
    used = np.zeros(len(ctx.frames), bool)
    used[table["frame"].to_numpy()[target >= 0]] = True
    return target, {"positive": int((target == 1).sum()), "negative": int((target == 0).sum()),
                    "ignored_unresolved": int((status == SC.IGNORED).sum()),
                    "ignored_duplicate": int(((status == SC.FP) & duplicate).sum()), "frames": len(ctx.frames),
                    "supervised_frames": int(used.sum())}


def head_loss(score: torch.Tensor, target: torch.Tensor, counts: Sequence[int], frames: float) -> torch.Tensor:
    """Mean over supervised frames of the mean BCE over a frame's supervised candidates.

    ``frames`` is the number of supervised frames of the whole effective batch.

    .. code-block:: python

        head_loss(torch.zeros(4), torch.tensor([1, 0, -1, 1]), [2, 2], 2.0)        # log 2
    """
    keep = target >= 0
    owner = torch.repeat_interleave(torch.arange(len(counts), device=score.device),
                                    torch.tensor(counts, device=score.device))[keep]
    if not len(owner):
        return score.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(score[keep], target[keep].to(score.dtype), reduction="none")
    share = 1.0 / torch.bincount(owner, minlength=len(counts)).to(score.dtype)
    return (bce * share[owner]).sum() / frames


def fit_head(s: Settings, kind: str, seed: int, t: Tokens, target: np.ndarray, stats: Standardizer, device: str
             ) -> tuple[Head, pd.DataFrame]:
    """Train one head for the fixed epochs; all heads of a seed see the frames in the same order.

    Raises
    ------
    FloatingPointError
        If the loss becomes non-finite: a failed unit, never a null result.

    .. code-block:: python

        head, history = fit_head(s, "R1", 0, tokens, target, stats, "cuda")
    """
    c = s.r5["heads"]
    features = stats.apply(t, slice(0, 1), kind == "R2").shape[1]
    head = build_head(s, kind, seed, features).to(device).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    n, size, epochs = len(t.offsets) - 1, int(c["frames_per_batch"]), int(c["epochs"])
    per_epoch = math.ceil(n / size)
    total = epochs * per_epoch
    labels = torch.from_numpy(target.astype(np.int64)).to(device)
    supervised = np.array([(target[a:b] >= 0).any() for a, b in zip(t.offsets[:-1], t.offsets[1:], strict=True)])
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    rows, update = [], 0
    for epoch in range(epochs):
        order = np.random.default_rng(stream_seed(s.r5["experiment_id"], seed, "head-order", epoch)).permutation(n)
        losses = []
        for a in range(0, n, size):
            frames = [int(f) for f in order[a:a + size]]
            lr = c["min_lr"] + 0.5 * (c["lr"] - c["min_lr"]) * (1 + math.cos(math.pi * update / max(1, total - 1)))
            for g in optimizer.param_groups:
                g["lr"] = float(lr)
            batch = make_batch(s, t, stats, frames, kind, device, cache)
            y = torch.cat([labels[t.offsets[f]:t.offsets[f + 1]] for f in frames])
            loss = head_loss(head(batch), y, batch.counts, max(1.0, float(supervised[frames].sum())))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            update += 1
        value = float(torch.stack(losses).mean())
        if not math.isfinite(value):
            raise FloatingPointError(f"{kind}-s{seed}: non-finite head loss in epoch {epoch + 1}")
        rows.append({"head": kind, "seed": seed, "epoch": epoch + 1, "updates": update, "loss": value, "lr": lr})
    return head.eval().requires_grad_(False), pd.DataFrame(rows)


def load_head(s: Settings, system: str, seed: int, device: str = "cpu") -> tuple[Head, Standardizer]:
    """A fitted head in evaluation mode with the standardization of its detector's candidates.

    .. code-block:: python

        head, stats = load_head(s, "B0.R3", 0)
    """
    saved = torch.load(s.layout.heads / f"{fit_name(system, seed)}.pt", map_location="cpu", weights_only=False)
    inputs = saved["model"]["enter.weight"].shape[1] - int(s.r5["heads"]["angle_embedding"])
    head = build_head(s, saved["kind"], seed, inputs)
    head.load_state_dict(saved["model"])
    return head.to(device).eval().requires_grad_(False), Standardizer(**saved["stats"])


def frame_groups(offsets: np.ndarray, budget: int) -> list[list[int]]:
    """Consecutive frames whose candidates fit a token budget (one frame at least).

    .. code-block:: python

        frame_groups(np.array([0, 5, 9, 20]), 10)       # [[0, 1], [2]]
    """
    out: list[list[int]] = [[]]
    used = 0
    for f, n in enumerate(np.diff(offsets).tolist()):
        if out[-1] and used + n > budget:
            out.append([])
            used = 0
        out[-1].append(f)
        used += n
    return [g for g in out if g]


@torch.no_grad()
def score_tokens(s: Settings, head: Head, t: Tokens, stats: Standardizer, device: str) -> np.ndarray:
    """Revised score of every candidate in table order (float32).

    .. code-block:: python

        score_tokens(s, head, tokens, stats, "cuda").shape
    """
    out = [head(make_batch(s, t, stats, g, head.kind, device)).float().cpu().numpy()
           for g in frame_groups(t.offsets, int(s.r5["heads"]["tokens_per_batch"]))]
    return np.concatenate(out) if out else np.empty(0, np.float32)


def donors(frames: pd.DataFrame, counts: np.ndarray, seed_text: str) -> np.ndarray:
    """For every frame a frame of the same angle and another family with the closest candidate count (ties by hash).

    .. code-block:: python

        donors(validation_frames, np.diff(tokens.offsets), "sf-bragg-round5")
    """
    key = np.array([stream_seed(seed_text, 0, "donor", f) for f in frames["frame_id"]], np.uint64)
    alpha, family = frames["alpha_mrad"].to_numpy(), frames["family"].to_numpy()
    out = np.full(len(frames), -1, np.int64)
    for a in np.unique(alpha):
        rows = np.flatnonzero(alpha == a)
        for i in rows:
            allowed = rows[(family[rows] != family[i]) & (counts[rows] > 0)]
            if len(allowed):
                out[i] = allowed[np.lexsort((key[allowed], np.abs(counts[allowed] - counts[i])))[0]]
    return out


@torch.no_grad()
def disrupted_scores(s: Settings, head: Head, t: Tokens, stats: Standardizer, donor: np.ndarray, device: str
                     ) -> tuple[np.ndarray, dict[str, Any]]:
    """R3 scores when every other candidate's key and value content comes from the donor frame (diagnostic only).

    Queries, the candidate itself, displacements, masks and the score order stay. A partner of original rank ``r``
    takes the content of the donor's rank ``r`` candidate (its last one if the donor has fewer), at every block from
    the donor's own undisturbed pass.

    .. code-block:: python

        scores, coverage = disrupted_scores(s, head, tokens, stats, donors(...), "cuda")
    """
    out, clipped, used = [], 0, 0
    counts = np.diff(t.offsets)
    for f in range(len(counts)):
        if not counts[f]:
            continue
        own = make_batch(s, t, stats, [f], "R3", device)
        if donor[f] < 0:
            out.append(head(own))
            continue
        other = make_batch(s, t, stats, [int(donor[f])], "R3", device)
        kept: dict[str, Any] = {}
        head(other, keep=kept)
        by_rank = [torch.argsort(b.logit, descending=True, stable=True) for b in (own, other)]
        rank = torch.empty_like(by_rank[0])
        rank[by_rank[0]] = torch.arange(len(rank), device=device)
        clipped += int((rank >= len(by_rank[1])).sum())
        partner = by_rank[1][rank.clamp(max=len(by_rank[1]) - 1)][own.index]
        out.append(head(own, context=[h[partner] for h in kept["hidden"]]))
        used += 1
    difference = np.abs(counts - counts[np.clip(donor, 0, None)])[donor >= 0]
    return torch.cat(out).float().cpu().numpy(), {
        "frames_with_donor": used, "frames_without_donor": int((donor < 0).sum()),
        "clipped_ranks": clipped, "candidates": int(counts.sum()),
        "median_count_difference": float(np.median(difference)) if len(difference) else None}


@torch.no_grad()
def isolated_scores(s: Settings, head: Head, t: Tokens, stats: Standardizer, device: str) -> np.ndarray:
    """R3 scores when every candidate attends to itself only (diagnostic only).

    .. code-block:: python

        isolated_scores(s, head, tokens, stats, "cuda")
    """
    out = []
    for g in frame_groups(t.offsets, int(s.r5["heads"]["tokens_per_batch"])):
        batch = make_batch(s, t, stats, g, "R3", device)
        batch.mask[:, 1:] = False
        out.append(head(batch).float().cpu().numpy())
    return np.concatenate(out)
