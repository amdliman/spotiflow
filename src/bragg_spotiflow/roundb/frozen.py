"""Stages 5 and 7: candidate scorers and refiners on top of a frozen Round A detector.

Both are fitted on the reserved head families, which the detector has never seen, and applied to the proposals that
Round A saved for the primary panel. Proposals, their identifiers and their suppression stay as they are: a scorer only
replaces the score, a refiner only the center. Matching is repeated afterwards.

.. code-block:: python

    model = frozen_detector(b, plan, 0, "cuda")
    vectors = decoder_vectors(model, part.windows, alphas, table, "cuda")
    fit_scorers(b, plan, 0, tokens, target, "cuda")
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import write_json
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round4 import scoring as SC4
from bragg_spotiflow.round5 import heads as H
from bragg_spotiflow.round5.measure import Kernels
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.predict import BATCH, load_model, proposals_path
from bragg_spotiflow.roundb import refine as R
from bragg_spotiflow.roundb.evaluate import reference_table
from bragg_spotiflow.roundb.headpart import alphas_of
from bragg_spotiflow.roundb.settings import RoundB
from bragg_spotiflow.roundb.training import PASSES, load_reference


def frozen_detector(b: RoundB, plan: Mapping[str, Any], seed: int, device: str) -> torch.nn.Module:
    """The final reference detector of a seed in evaluation mode.

    .. code-block:: python

        frozen_detector(b, plan, 1, "cuda").training        # False
    """
    return load_model(b.a, load_reference(b, plan, seed, PASSES), seed, device)


def frame_bounds(table: pd.DataFrame, frames: int) -> np.ndarray:
    """First row of every frame of a sorted table, and its end.

    .. code-block:: python

        frame_bounds(table, 10).shape        # (11,)
    """
    return np.searchsorted(table["frame"].to_numpy(), np.arange(frames + 1))


@torch.no_grad()
def forward_batches(model: torch.nn.Module, windows: np.ndarray, alphas: np.ndarray, groups: Sequence[np.ndarray],
                    device: str) -> Iterator[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Frames, input, finest logit and finest decoder features of every group of frames; the next one is read ahead.

    .. code-block:: python

        for rows, x, logit, features in forward_batches(model, part.windows, alphas, groups, "cuda"): ...
    """
    def read(rows: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(windows[rows], np.float32))[:, None]
        return x.pin_memory() if device.startswith("cuda") else x

    with ThreadPoolExecutor(2) as reader:
        ahead = [reader.submit(read, g) for g in groups[:3]]
        for k, rows in enumerate(groups):
            x = ahead.pop(0).result().to(device, non_blocking=True)
            if k + 3 < len(groups):
                ahead.append(reader.submit(read, groups[k + 3]))
            angle = torch.as_tensor(alphas[rows].astype(np.float32), device=device)
            out, features = model(x, angle, None, supervised=1)
            yield rows, x, out["heatmaps"][0], features


def decoder_vectors(model: torch.nn.Module, windows: np.ndarray, alphas: np.ndarray, table: pd.DataFrame, device: str
                    ) -> np.ndarray:
    """The 32 finest decoder features at the anchor of every proposal, in table order.

    Reading them at saved anchors keeps the proposals of Round A byte for byte, whatever this pass would find.

    .. code-block:: python

        decoder_vectors(model, part.windows, alphas, table, "cuda").shape        # (len(table), 32)
    """
    bounds = frame_bounds(table, len(alphas))
    rows, cols = (table[f"anchor_{k}"].to_numpy(np.int64) for k in ("row", "col"))
    groups = [np.arange(a, min(a + BATCH, len(alphas))) for a in range(0, len(alphas), BATCH)]
    out = []
    for frames, _, _, features in forward_batches(model, windows, alphas, groups, device):
        span = slice(bounds[frames[0]], bounds[frames[-1] + 1])
        owner = np.repeat(np.arange(len(frames)), np.diff(bounds[frames[0]:frames[-1] + 2]))
        at = [torch.as_tensor(v, device=device) for v in (owner, rows[span], cols[span])]
        out.append(features[at[0], :, at[1], at[2]].float().cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, 32), np.float32)


def measure_table(part: Part, table: pd.DataFrame, kernels: Kernels, threads: int = 8) -> pd.DataFrame:
    """Proposals with the frozen measurements I and C at their anchors; the lattice column stays empty on purpose.

    .. code-block:: python

        measure_table(load_head_part(b), table, kernels)[["I", "C", "lattice_px"]]
    """
    alphas, bounds = alphas_of(part).astype(int), frame_bounds(table, len(part.frames))
    rows, cols = (table[f"anchor_{k}"].to_numpy(np.int64) for k in ("row", "col"))
    with ThreadPoolExecutor(threads) as pool:
        found = list(pool.map(lambda i: kernels.at(part.window(i), int(alphas[i]), rows[bounds[i]:bounds[i + 1]],
                                                   cols[bounds[i]:bounds[i + 1]]), range(len(alphas))))
    values = {k: np.concatenate([f[k] for f in found]) for k in ("I", "C", "valid_I", "valid_C")}
    return table.assign(I=values["I"].astype(np.float32), C=values["C"].astype(np.float32),
                        valid_I=values["valid_I"].astype(bool), valid_C=values["valid_C"].astype(bool),
                        lattice_px=np.float32(np.nan))


def head_context(b: RoundB, part: Part) -> SC4.Context:
    """The matching context of the whole head part.

    .. code-block:: python

        head_context(b, load_head_part(b)).frames.shape
    """
    return SC4.build_context(b.a, "head", None, part.labels)


def candidate_targets(b: RoundB, ctx: SC4.Context, table: pd.DataFrame, pool: Executor | None = None
                      ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Class of every candidate for the scorers and the correction in pixels of every matched one for the refiners.

    The class is 1 (matched), 0 (counted error) or -1 (absorbed by an unresolved site, duplicate or suppressed). A
    correction is the accepted center minus the predicted center, NaN without a match.

    .. code-block:: python

        target, shift, counts = candidate_targets(b, ctx, table)
    """
    target, counts = H.head_targets(b.a, ctx, table, pool)
    ev = SC4.match_events(b.a, ctx, table, pool=pool)
    hit = ev[ev["status"].to_numpy() == SC4.TP]
    row = np.searchsorted(table["frame"].to_numpy(), hit["frame"].to_numpy()) + hit["site"].to_numpy()
    shift = np.full((len(table), 2), np.nan, np.float32)
    shift[row] = ctx.refs[["row", "col"]].to_numpy()[hit["ref"].to_numpy()] - table[["row", "col"]].to_numpy()[row]
    return target, shift, counts


# ---------------------------------------------------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------------------------------------------------


def tokens_of(b: RoundB, table: pd.DataFrame, vectors: np.ndarray, alphas: np.ndarray) -> H.Tokens:
    """The inputs of the scorers: logit, intensity, contrast, decoder features and angle; no lattice, no identity.

    Raises
    ------
    ValueError
        If the table carries lattice distances. The shared code of Round 5 has a column for them; it must stay empty.

    .. code-block:: python

        tokens_of(b, table, vectors, alphas).values.shape
    """
    if np.isfinite(table["lattice_px"].to_numpy(np.float64)).any():
        raise ValueError("a scorer must not see lattice distances")
    return H.Tokens.build(table, vectors, alphas, float(b.a.v2["inputs"]["log_offset"]))


def fit_scorers(b: RoundB, seed: int, tokens: H.Tokens, target: np.ndarray, device: str, folder: Path
                ) -> dict[str, tuple[H.Head, H.Standardizer]]:
    """Fit the independent and the attention scorer of a seed on identical candidates in identical order.

    Raises
    ------
    RuntimeError
        If the two differ by more parameters than the tolerance of Round 5 allows.

    .. code-block:: python

        fit_scorers(b, 0, tokens, target, "cuda", folder)["R3"]
    """
    stats, out, sizes, rows = H.Standardizer.fit(tokens), {}, {}, []
    folder.mkdir(parents=True, exist_ok=True)
    for kind in b.cfg["ranking"]["arms"]:
        head, history = H.fit_head(b.a, kind, seed, tokens, target, stats, device)
        out[kind], sizes[kind] = (head, stats), H.parameters(head)
        rows.append(history)
        torch.save({"kind": kind, "model": head.state_dict(), "stats": vars(stats)}, folder / f"{kind}-s{seed}.pt")
    gap = max(sizes.values()) / min(sizes.values()) - 1
    if gap > float(b.a.r5["heads"]["parameter_tolerance"]):
        raise RuntimeError(f"the scorers differ in capacity: {sizes}")
    pd.concat(rows).assign(parameters=lambda t: t["head"].map(sizes)).to_csv(folder / f"history-s{seed}.csv",
                                                                             index=False)
    return out


def rescored(b: RoundB, table: pd.DataFrame, scorer: tuple[H.Head, H.Standardizer], tokens: H.Tokens, device: str
             ) -> pd.DataFrame:
    """The frozen proposals with revised scores; the suppression by the original score stays.

    .. code-block:: python

        rescored(b, table, scorers["R1"], tokens, "cuda")["score"]
    """
    return table.assign(score=H.score_tokens(b.a, scorer[0], tokens, scorer[1], device))


# ---------------------------------------------------------------------------------------------------------------------
# Refiners
# ---------------------------------------------------------------------------------------------------------------------


def patches_of(b: RoundB, x: torch.Tensor, logit: torch.Tensor, features: torch.Tensor, owner: torch.Tensor,
               center: torch.Tensor) -> torch.Tensor:
    """Patches of features, logit and input window around the frozen centers of a batch.

    .. code-block:: python

        patches_of(b, x, logit, features, owner, center).shape        # (n, 34, 9, 9)
    """
    return R.cut_patches(torch.cat([features, logit, x], dim=1).float(), owner, center,
                         int(b.cfg["refine"]["patch_px"]))


def _rows(bounds: np.ndarray, frames: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the kept candidates of some frames and the place of their frame in the batch."""
    parts = [np.arange(bounds[f], bounds[f + 1])[keep[bounds[f]:bounds[f + 1]]] for f in frames]
    return np.concatenate(parts), np.repeat(np.arange(len(frames)), [len(p) for p in parts])


def fit_refiners(b: RoundB, seed: int, model: torch.nn.Module, part: Part, table: pd.DataFrame, shift: np.ndarray,
                 device: str, folder: Path) -> dict[str, R.Refiner]:
    """Fit all four refiners of a seed side by side: one frozen forward pass per batch serves all of them.

    They see the same patches in the same order. Each has an optimizer of its own, so none influences another.

    Raises
    ------
    FloatingPointError
        If a loss becomes non-finite.

    .. code-block:: python

        fit_refiners(b, 0, model, part, table, shift, "cuda", folder)["offset"]
    """
    cfg, alphas = b.cfg["refine"], alphas_of(part)
    text, bounds, matched = b.cfg["experiment_id"], frame_bounds(table, len(alphas)), np.isfinite(shift[:, 0])
    refiners = {k: R.Refiner(k, 34, cfg, text, seed).to(device).train() for k in cfg["arms"]}
    optimizers = {k: torch.optim.AdamW(r.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
                  for k, r in refiners.items()}
    useful = np.flatnonzero([matched[a:z].any() for a, z in itertools.pairwise(bounds)])
    size, epochs = int(cfg["frames_per_batch"]), int(cfg["epochs"])
    centers = table[["row", "col"]].to_numpy(np.float32)
    total, update, rows = epochs * -(-len(useful) // size), 0, []
    for epoch in range(epochs):
        order = np.random.default_rng(stream_seed(text, seed, "refiner-order", epoch)).permutation(useful)
        groups, sums, seen = [order[a:a + size] for a in range(0, len(order), size)], dict.fromkeys(refiners, 0.0), 0
        for frames, x, logit, features in forward_batches(model, part.windows, alphas, groups, device):
            row, owner = _rows(bounds, frames, matched)
            put = [torch.from_numpy(v).to(device) for v in (owner, centers[row], shift[row])]
            patches = patches_of(b, x, logit, features, put[0], put[1])
            for k, refiner in refiners.items():
                for g in optimizers[k].param_groups:
                    g["lr"] = R.learning_rate(cfg, update, total)
                loss = R.refine_loss(k, refiner(patches), put[2], cfg)
                optimizers[k].zero_grad(set_to_none=True)
                loss.backward()
                optimizers[k].step()
                sums[k] = sums[k] + loss.detach() * len(row)
            seen, update = seen + len(row), update + 1
        means = {k: float(v) / max(seen, 1) for k, v in sums.items()}
        if not np.isfinite(list(means.values())).all():
            raise FloatingPointError(f"refiners of seed {seed}: non-finite loss in epoch {epoch + 1}: {means}")
        rows += [{"arm": k, "seed": seed, "epoch": epoch + 1, "updates": update, "matches": seen, "loss": v}
                 for k, v in means.items()]
    folder.mkdir(parents=True, exist_ok=True)
    for k, r in refiners.items():
        r.eval().requires_grad_(False)
        torch.save({"kind": k, "model": r.state_dict()}, folder / f"{k}-s{seed}.pt")
    pd.DataFrame(rows).to_csv(folder / f"history-s{seed}.csv", index=False)
    return refiners


@torch.no_grad()
def refined_tables(b: RoundB, model: torch.nn.Module, refiners: Mapping[str, R.Refiner], windows: np.ndarray,
                   alphas: np.ndarray, table: pd.DataFrame, device: str) -> dict[str, pd.DataFrame]:
    """The frozen proposals with corrected centers, one table per refiner; ``status`` says where a correction failed.

    .. code-block:: python

        refined_tables(b, model, refiners, part.windows, alphas, table, "cuda")["offset"]["status"].value_counts()
    """
    cfg, bounds = b.cfg["refine"], frame_bounds(table, len(alphas))
    centers = table[["row", "col"]].to_numpy(np.float32)
    keep = table["suppressor_2"].to_numpy() < 0              # a suppressed maximum is never matched or shown
    out = {k: centers.copy() for k in refiners}
    status = {k: np.zeros(len(table), np.int8) for k in refiners}
    groups = [np.arange(a, min(a + BATCH, len(alphas))) for a in range(0, len(alphas), BATCH)]
    for frames, x, logit, features in forward_batches(model, windows, alphas, groups, device):
        row, owner = _rows(bounds, frames, keep)
        center = torch.from_numpy(centers[row]).to(device)
        patches = patches_of(b, x, logit, features, torch.from_numpy(owner).to(device), center)
        for k, refiner in refiners.items():
            moved, code = R.corrected(k, refiner(patches), center, cfg)
            out[k][row], status[k][row] = moved.cpu().numpy(), code.cpu().numpy()
    return {k: table.assign(row=v[:, 0], col=v[:, 1], status=status[k]) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------------------------------


def ranking_stage(b: RoundB, plan: Mapping[str, Any], seed: int, head: Part, primary: Part, table: pd.DataFrame,
                  targets: Future, device: str, side: Executor) -> list[Path]:
    """Fit R1 and R3 on the head part and rescore the saved proposals of the primary panel.

    ``table`` are the proposals of the head part, ``targets`` the result of :func:`candidate_targets` for them. The
    measurements run in ``side`` while the device reads the decoder features.

    .. code-block:: python

        ranking_stage(b, plan, 0, head, primary, table, targets, "cuda", threads)
    """
    folder, own = b.s.layout.heads / "ranking", reference_table(b, plan, seed)
    kernels, pairs = Kernels.load(b.a.layout.measure / "kernels.npz"), ((head, table), (primary, own))
    measured = [side.submit(measure_table, p, t, kernels) for p, t in pairs]
    model = frozen_detector(b, plan, seed, device)
    vectors = [decoder_vectors(model, p.windows, alphas_of(p), t, device) for p, t in pairs]
    fit, use = (tokens_of(b, m.result(), v, alphas_of(p))
                for m, v, (p, _) in zip(measured, vectors, pairs, strict=True))
    target, _, counts = targets.result()
    scorers = fit_scorers(b, seed, fit, target, device, folder)
    for kind, scorer in scorers.items():
        atomic_parquet(rescored(b, own, scorer, use, device), proposals_path(b.s, kind, seed, "primary"))
    write_json(folder / f"targets-s{seed}.json", counts)
    return [folder / f"targets-s{seed}.json", folder / f"history-s{seed}.csv",
            *(folder / f"{k}-s{seed}.pt" for k in scorers)]


def refine_stage(b: RoundB, plan: Mapping[str, Any], seed: int, head: Part, primary: Part, table: pd.DataFrame,
                 targets: Future, device: str) -> list[Path]:
    """Fit the four refiners on the head part and correct the saved proposals of the primary panel.

    .. code-block:: python

        refine_stage(b, plan, 0, head, primary, table, targets, "cuda")
    """
    folder, model = b.s.layout.heads / "refine", frozen_detector(b, plan, seed, device)
    refiners = fit_refiners(b, seed, model, head, table, targets.result()[1], device, folder)
    own = reference_table(b, plan, seed)
    for k, t in refined_tables(b, model, refiners, primary.windows, alphas_of(primary), own, device).items():
        atomic_parquet(t, proposals_path(b.s, k, seed, "primary"))
    return [folder / f"history-s{seed}.csv", *(folder / f"{k}-s{seed}.pt" for k in refiners)]


__all__ = ["candidate_targets", "decoder_vectors", "fit_refiners", "fit_scorers", "forward_batches", "frame_bounds",
           "frozen_detector", "head_context", "measure_table", "patches_of", "ranking_stage", "refine_stage",
           "refined_tables", "rescored", "tokens_of"]
