"""Where a reference is lost: target formation, local maxima, suppression, refinement, cutoff, competition.

Three studies before training and one accounting used for every scored list:

- synthetic isolated pairs, 1 to 5 px apart, through the real target builder and the real decoder;
- the same with the real A8 centers of fixed training and validation frames;
- an exact replay of the Round 2 model E1 on a fixed validation panel. The maxima saved in Round 2 hold no offsets
  or strengths for suppressed points, so the panel is inferred again and nothing is filled in. E1 is descriptive only.

Stages of a reference (matching radius R = 2 px), each a condition on the raw maxima of its frame:
``no_raw_maximum`` (no maximum whose anchor or refined position is within R), ``moved_by_refinement`` (an anchor is,
its refined position is not), ``suppressed_by_nms``, ``below_cutoff``, ``matched_elsewhere`` (a detection above the
cutoff is within R but belongs to another peak), ``found``.

.. code-block:: python

    synthetic_pairs(s).groupby(["direction_deg", "separation_px"])["two_raw_maxima"].mean()
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from bragg_spotiflow.a8.scoring import match_three_classes
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3 import scoring as SC
from bragg_spotiflow.round3.frames import Labels, hashed, load_labels, load_manifest, split_frames, take_frames
from bragg_spotiflow.round3.maxima import concat_frames, select, spotiflow_maxima
from bragg_spotiflow.round3.predict import decoder, spotiflow_table
from bragg_spotiflow.round3.settings import Settings
from bragg_spotiflow.targets import build_targets

STAGES = ("found", "matched_elsewhere", "below_cutoff", "suppressed_by_nms", "moved_by_refinement", "no_raw_maximum")


def ideal_maxima(points: np.ndarray, alpha: float, radii: Sequence[float], sigma: float, max_offset: float
                 ) -> dict[str, np.ndarray]:
    """Raw maxima of the perfect prediction: the training target of ``points`` itself, decoded as a network output.

    The score is the target height (1 at a center on a pixel), which orders maxima as its logit would.

    .. code-block:: python

        ideal_maxima(np.array([[100.0, 60.0], [100.0, 62.5]]), 4.0, (2.0, 3.0), 1.0, 2**0.5)["row"]
    """
    t = build_targets(points, alpha, np.empty((0, 2)), 1, sigma)
    # Zero background is one large plateau; it is no prediction, so only positive target pixels may be maxima.
    heat = t["heatmap_lv0"][0]
    return spotiflow_maxima(heat, t["flow"], np.zeros_like(heat), geometric_mask(alpha) & (heat > 0), radii, sigma,
                            max_offset)


def _members_found(members: np.ndarray, detections: np.ndarray, limit: float) -> tuple[bool, bool]:
    """Whether each member has a detection within 2 px, and whether both have distinct ones within ``limit``."""
    out = match_three_classes(detections, members, np.empty((0, 2)), 2.0, 2.0)
    hit = out["peak"] >= 0
    return len(np.unique(out["peak"][hit])) == 2, int((out["distance"][hit] <= limit).sum()) == 2


def synthetic_pairs(s: Settings) -> pd.DataFrame:
    """Ideal decoding of isolated equal pairs over separation, direction and a grid of subpixel positions.

    Columns: number of raw maxima, whether both centers have their own raw maximum (before suppression), and per NMS
    setting whether both survive, are matched one-to-one within 2 px, and pass the tighter ``min(2, d / 2)`` check.

    .. code-block:: python

        synthetic_pairs(s)["both_close_nms_2"].mean()
    """
    d, (radii, sigma, max_offset) = s.r3["diagnosis"], decoder(s)
    side = int(d["phases_per_side"])
    phases = (np.arange(side) + 0.5) / side - 0.5
    rows = []
    for angle in d["directions_deg"]:
        step = np.array([np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))])
        for separation in d["separations_px"]:
            limit = min(2.0, separation / 2)
            for pr in phases:
                for pc in phases:
                    a = np.array([60.0 + pr, 60.0 + pc])
                    pair = np.stack([a, a + separation * step])
                    m = ideal_maxima(pair, 1.0, radii, sigma, max_offset)
                    anchor = np.column_stack([m["anchor_row"], m["anchor_col"]]).astype(np.float64)
                    refined = np.column_stack([m["row"], m["col"]]).astype(np.float64)
                    row = {"direction_deg": angle, "separation_px": separation, "phase_row": pr, "phase_col": pc,
                           "raw_maxima": len(anchor), "two_raw_maxima": len(anchor) >= 2
                           and _members_found(pair, anchor, 2.0)[0]}
                    for r in radii:
                        keep = m[f"suppressor_{r:g}"] < 0
                        row[f"survivors_nms_{r:g}"] = int(keep.sum())
                        row[f"both_nms_{r:g}"], row[f"both_close_nms_{r:g}"] = _members_found(pair, refined[keep],
                                                                                             limit)
                    rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Stage accounting
# ---------------------------------------------------------------------------------------------------------------------


def _stage_chunk(jobs: list[tuple[np.ndarray, ...]], radius: float) -> list[np.ndarray]:
    out = []
    for refs, found, anchor, refined, survives, above in jobs:
        def near(points: np.ndarray, refs: np.ndarray = refs) -> np.ndarray:
            return cKDTree(points).query(refs)[0] <= radius if len(points) else np.zeros(len(refs), bool)

        # The first condition that holds decides, from the end of the pipeline backwards.
        conditions = [found, near(refined[survives & above]), near(refined[survives]), near(refined), near(anchor)]
        out.append(np.select(conditions, range(5), 5).astype(np.int8) if len(refs) else np.empty(0, np.int8))
    return out


def loss_stages(maxima: pd.DataFrame, ev: pd.DataFrame, refs: pd.DataFrame, n_frames: int, nms: float, cutoff: float,
                score: str = "score", radius: float = 2.0, pool: Executor | None = None) -> np.ndarray:
    """Stage code (index into :data:`STAGES`) of every reference for one decoder setting and cutoff.

    .. code-block:: python

        stage = loss_stages(maxima, ev, refs, n, 3.0, -np.inf)
        np.bincount(stage, minlength=6)
    """
    found = np.isfinite(SC.matched_references(ev, len(refs), cutoff))
    cb, rb = (SC.frame_bounds(t["frame"].to_numpy(), n_frames) for t in (maxima, refs))
    anchor = maxima[["anchor_row", "anchor_col"]].to_numpy(np.float64)
    refined = maxima[["row", "col"]].to_numpy(np.float64)
    survives = maxima[f"suppressor_{nms:g}"].to_numpy() < 0
    above = maxima[score].to_numpy(np.float64) >= cutoff
    rc = refs[["row", "col"]].to_numpy(np.float64)
    jobs = [(rc[a:b], found[a:b], anchor[c:d], refined[c:d], survives[c:d], above[c:d])
            for (a, b), (c, d) in zip(rb, cb, strict=True)]
    chunks = [jobs[k:k + 100] for k in range(0, n_frames, 100)]
    radii = [radius] * len(chunks)
    parts = [x for c in (pool.map(_stage_chunk, chunks, radii) if pool else map(_stage_chunk, chunks, radii))
             for x in c]
    return np.concatenate(parts) if parts else np.empty(0, np.int8)


def two_raw_maxima(pairs: pd.DataFrame, maxima: pd.DataFrame, refs: pd.DataFrame, n_frames: int, radius: float = 2.0
                   ) -> np.ndarray:
    """Whether the frame's raw anchors can be assigned one-to-one so that both members of a pair own one.

    The whole frame is assigned at once (:func:`match_three_classes` on the anchors in rank order), so a maximum that
    belongs to a third peak is not counted for the pair.

    .. code-block:: python

        two_raw_maxima(pairs, maxima, refs, n_frames).mean()
    """
    anchors = maxima[["frame", "site", "anchor_row", "anchor_col", "score"]].rename(
        columns={"anchor_row": "row", "anchor_col": "col"})
    ev = SC.match_split(anchors.assign(logit=anchors["score"], rank=anchors["site"]), refs,
                        pd.DataFrame({"frame": [], "row": [], "col": []}).astype({"frame": int}), n_frames, radius,
                        radius)
    own = np.isfinite(SC.matched_references(ev, len(refs), -np.inf))
    return own[pairs["a"].to_numpy()] & own[pairs["b"].to_numpy()]


def stage_table(stage: np.ndarray, refs: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """References per stage, overall or per value of a reference column; stages always sum to the references.

    .. code-block:: python

        stage_table(stage, refs, "alpha_mrad")
    """
    key = refs[by].to_numpy() if by else np.zeros(len(refs), np.int64)
    table = pd.crosstab(pd.Series(key, name=by or "all"), pd.Series(np.asarray(STAGES)[stage], name="stage"))
    return table.reindex(columns=list(STAGES), fill_value=0).assign(references=lambda t: t.sum(axis=1)).reset_index()


def account(s: Settings, maxima: pd.DataFrame, labels: Labels, name: str, pool: Executor | None = None
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage counts by angle and close-pair counts by separation bin of one maxima table, without a cutoff.

    .. code-block:: python

        stages, pairs = account(s, maxima, labels, "E1 panel")
    """
    e, we, n = s.r3["evaluation"], s.v2["evaluation"], len(labels.frames)
    refs = SC.reference_attributes(labels.references, labels.frames, we["weak_percentile"], we["strong_percentile"])
    pairs = SC.close_pairs(refs, n, e["pair_max_px"], e["pair_edges_px"])
    distinct = two_raw_maxima(pairs, maxima, refs, n)
    stage_rows, pair_rows = [], []
    for nms in decoder(s)[0]:
        ev = SC.match_split(SC.ranked(select(maxima, nms), "score"), refs, labels.unresolved, n, e["match_radius_px"],
                            e["ignore_radius_px"], pool)
        stage = loss_stages(maxima, ev, refs, n, nms, -np.inf, pool=pool)
        stage_rows += [stage_table(stage, refs, "alpha_mrad").assign(subset="all"),
                       stage_table(stage[refs["weak"]], refs[refs["weak"]], "alpha_mrad").assign(subset="weak")]
        for t in stage_rows[-2:]:
            t.insert(0, "nms_px", nms)
        both = SC.pair_outcomes(pairs, SC.matched_references(ev, len(refs), -np.inf), e["match_radius_px"])
        t = pairs.assign(alpha_mrad=refs["alpha_mrad"].to_numpy()[pairs["a"].to_numpy()], two_raw_maxima=distinct,
                         both_matched=both["both_matched"].to_numpy(), both=both["both"].to_numpy())
        pair_rows.append(t.groupby(["alpha_mrad", "bin"]).agg(
            pairs=("both", "size"), two_raw_maxima=("two_raw_maxima", "sum"), both_matched=("both_matched", "sum"),
            both=("both", "sum")).reset_index().assign(nms_px=nms))
    return (pd.concat(stage_rows, ignore_index=True).assign(source=name),
            pd.concat(pair_rows, ignore_index=True).assign(source=name))


# ---------------------------------------------------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------------------------------------------------


def _ideal_chunk(jobs: list[tuple[np.ndarray, float]], radii: tuple[float, ...], sigma: float, max_offset: float
                 ) -> list[dict[str, np.ndarray]]:
    return [ideal_maxima(p, a, radii, sigma, max_offset) for p, a in jobs]


def fixed_frames(labels: Labels, per_angle: int, text: str) -> np.ndarray:
    """Positions of ``per_angle`` frames of each angle in the order of their ID hash.

    .. code-block:: python

        fixed_frames(validation, 40, "round3-e1-panel")
    """
    key, alpha = hashed(labels.frames["frame_id"], text), labels.frames["alpha_mrad"].to_numpy()
    return np.sort(np.concatenate([(i := np.flatnonzero(alpha == a))[np.argsort(key[i])][:per_angle]
                                   for a in np.unique(alpha)]))


def ideal_split(s: Settings, labels: Labels, pool: Executor | None) -> pd.DataFrame:
    """Raw maxima of the ideal target of every frame of ``labels``.

    .. code-block:: python

        ideal_split(s, take_frames(labels, positions), pool)
    """
    bounds = SC.frame_bounds(labels.references["frame"].to_numpy(), len(labels.frames))
    rc = labels.references[["row", "col"]].to_numpy()
    jobs = [(rc[a:b], float(alpha)) for (a, b), alpha in zip(bounds, labels.frames["alpha_mrad"], strict=True)]
    chunks = [jobs[k:k + 20] for k in range(0, len(jobs), 20)]
    args = [[v] * len(chunks) for v in decoder(s)]
    parts = pool.map(_ideal_chunk, chunks, *args) if pool else map(_ideal_chunk, chunks, *args)
    return concat_frames([t for p in parts for t in p], range(len(jobs)))


def replay_e1(s: Settings, labels: Labels, inputs: np.ndarray, device: str, pool: Executor | None) -> pd.DataFrame:
    """All raw maxima of E1 on the fixed panel, with offsets and strengths (new inference, no training).

    .. code-block:: python

        maxima = replay_e1(s, panel, windows, "cpu", pool)
    """
    from bragg_spotiflow.model import build_model
    from bragg_spotiflow.round2.network import strength_head

    fit, tag = s.r3["diagnosis"]["e1_checkpoint"].rsplit("-", 1)
    ck = torch.load(s.layout.root.parent / "sf-bragg-round2" / "fits" / fit / "epochs" / f"{tag}.pt",
                    map_location="cpu", weights_only=False)
    model, _ = build_model(s.v2, "random", int(ck["seed"]))
    head = strength_head(int(model._backbone.out_channels_list[0]), int(s.r3["strength"]["hidden"]), 0)
    model.load_state_dict(ck["model"])
    head.load_state_dict(ck["head"])
    return spotiflow_table(s, model.to(device), head.to(device), inputs, labels.frames["alpha_mrad"].to_numpy(),
                           device, pool, batch=8)


def saved_e1_maxima(s: Settings, labels: Labels, positions: np.ndarray, replay: pd.DataFrame) -> dict[str, Any]:
    """What Round 2 saved for E1, and whether its anchors on the panel equal those of the replay.

    .. code-block:: python

        saved_e1_maxima(s, labels, positions, maxima)["same_anchors"]
    """
    path = (s.layout.root.parent / "sf-bragg-round2" / "evaluation" / "predictions"
            / f"{s.r3['diagnosis']['e1_checkpoint']}_validation_raw.parquet")
    saved = pd.read_parquet(path, columns=["frame", "row", "col", "logit", "kept"],
                            filters=[("frame", "in", positions.tolist())])
    lookup = pd.Series(np.arange(len(positions)), index=positions)
    a = saved.assign(frame=saved["frame"].map(lookup)).rename(columns={"row": "anchor_row", "col": "anchor_col"})
    both = a.merge(replay, on=["frame", "anchor_row", "anchor_col"], how="outer", indicator=True)
    same = both["_merge"] == "both"
    return {"columns_saved_in_round2": ["row", "col", "logit", "kept", "suppressor"],
            "missing_for_suppressed_points": ["flow offset", "refined position", "predicted strength"],
            "saved_maxima_on_panel": len(a), "replayed_maxima": len(replay), "same_anchors": int(same.sum()),
            "largest_logit_difference": float((both["logit"] - both["score"])[same].abs().max())}


def run_diagnosis(s: Settings, device: str, pool: Executor | None) -> dict[str, Any]:
    """All three studies; returns tables and the record of the E1 replay (written by the ``checks`` stage).

    .. code-block:: python

        run_diagnosis(s, "cpu", pool)["synthetic"]
    """
    from bragg_spotiflow.inputs import open_inputs

    d, manifest = s.r3["diagnosis"], load_manifest(s)
    synthetic = synthetic_pairs(s)
    stages, pairs = [], []
    for split in ("train", "validation"):
        labels = load_labels(s, split, split_frames(manifest, split))
        some = take_frames(labels, fixed_frames(labels, int(d["real_frames_per_split"]) // 3, "round3-ideal"))
        a, b = account(s, ideal_split(s, some, pool), some, f"ideal target, {split}", pool)
        stages.append(a)
        pairs.append(b)
    # ``labels`` is the validation split here.
    positions = fixed_frames(labels, int(d["e1_panel_per_angle"]), "round3-e1-panel")
    panel, inputs = take_frames(labels, positions), open_inputs(s.layout, "validation", labels.frames)
    maxima = replay_e1(s, panel, np.asarray(inputs[positions]), device, pool)
    a, b = account(s, maxima, panel, "E1 replay, validation panel", pool)
    return {"synthetic": synthetic, "stages": pd.concat([*stages, a], ignore_index=True),
            "pairs": pd.concat([*pairs, b], ignore_index=True), "e1_maxima": maxima,
            "e1_record": saved_e1_maxima(s, labels, positions, maxima) | {
                "panel_frames": panel.frames["frame_id"].tolist(),
                "note": "descriptive only; E1 was trained with A7 labels and takes no part in any selection"}}
