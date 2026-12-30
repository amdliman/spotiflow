"""What is frozen from the training frames before any fit: queries, start check, schedule and fixed panels.

The number of queries follows the rule of Round B on the unique rotated training frames. The start check compares the
uniform starting centers of the inference with the noisiest inputs of the training, padding included.

.. code-block:: python

    freeze_capacity(s, workers=32)["queries"]["value"]
    freeze_schedule(s)["updates_per_pass"]           # 1002
"""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from bragg_spotiflow.config import json_sha256, write_json
from bragg_spotiflow.rotated.arms import start_centers
from bragg_spotiflow.rotated.arrays import check_expected, load_part, sites_per_frame, spread
from bragg_spotiflow.rotated.sampler import SiblingSchedule, schedule_record
from bragg_spotiflow.rotated.settings import KINDS, Study, receipt, write_receipt
from bragg_spotiflow.round7.arrays import Part
from bragg_spotiflow.round7.census import ANGLES, Blocked, write_table
from bragg_spotiflow.round7.sampler import make_triplets
from bragg_spotiflow.roundb import diffusion as D
from bragg_spotiflow.roundb.parents import choose_queries


def describe(centers: np.ndarray, cells: int, edge: float) -> tuple[np.ndarray, float, float]:
    """Counts per grid cell, share near the border and median nearest-neighbor spacing of the centers of one frame.

    .. code-block:: python

        describe(np.random.rand(2000, 2) * 255, 8, 8.0)[1]        # about 0.12
    """
    counts = np.histogram2d(*centers.T, bins=cells, range=[[0, D.LAST]] * 2)[0]
    near = float((np.minimum(centers, D.LAST - centers).min(axis=1) < edge).mean())
    return counts, near, float(np.median(cKDTree(centers).query(centers, 2)[0][:, 1]))


def start_group(job: tuple[Study, str, int, list[str], list[np.ndarray], int]) -> dict[str, Any]:
    """Training inputs at t = 1 against inference starts for the frames of one kind and angle (a pool task).

    .. code-block:: python

        start_group((s, "Z", 1, frame_ids, sites, 2000))["material"]
    """
    s, kind, angle, names, sites, queries = job
    torch.set_num_threads(1)
    c = s.cfg["set"]["start_check"]
    p, g = D.Process.build(s.cfg["set"]["diffusion"]), torch.Generator().manual_seed(angle)
    clean = D.padded_slots([torch.from_numpy(x) for x in sites], queries, g)
    last = p.noisy(clean, torch.ones(len(clean)), torch.randn(clean.shape, generator=g)).numpy()
    start = start_centers(queries, names, s.cfg["experiment_id"], 0).numpy()
    row: dict[str, Any] = {"kind": kind, "angle": angle, "frames": len(sites),
                           "sites_per_frame": float(np.mean([len(x) for x in sites]))}
    for name, x in (("train", last), ("start", start)):
        cells, edge, spacing = zip(*(describe(v, c["cells"], c["edge_px"]) for v in x), strict=True)
        density = np.sum(cells, axis=0) * c["cells"]**2 / x[..., 0].size
        row |= {f"{name}_cell": float(np.abs(density - 1).max()), f"{name}_edge": float(np.mean(edge)),
                f"{name}_spacing": float(np.mean(spacing))}
    row |= {"edge_change": row["train_edge"] / row["start_edge"] - 1,
            "spacing_change": row["train_spacing"] / row["start_spacing"] - 1}
    row["material"] = bool(row["train_cell"] > c["cell"] or abs(row["edge_change"]) > c["edge"]
                           or abs(row["spacing_change"]) > c["spacing"])
    return row


def freeze_capacity(s: Study, workers: int) -> dict[str, Any]:
    """The number of queries of all center detectors, with its overflow table and the start check.

    Raises
    ------
    Blocked
        If no option is large enough; the message names the required number.

    .. code-block:: python

        freeze_capacity(s, 32)["queries"]["value"]
    """
    done = receipt(s, "capacity", hashes=True)
    if done is not None:
        return done["record"]
    part, c = load_part(s, "train", tables=False), s.cfg["set"]
    accepted, unresolved = sites_per_frame(part)
    kind, angle = part.frames["kind"].to_numpy(), part.frames["alpha_mrad"].to_numpy()
    groups = {f"{k} {a}": (kind == k) & (angle == a) for k, a in itertools.product(KINDS, ANGLES)}
    rule = (float(c["capacity"]["ceiling"]), int(c["capacity"]["spare"]))
    chosen = choose_queries({n: (accepted + unresolved)[m] for n, m in groups.items()}, c["queries"], *rule)
    if chosen["value"] is None:
        needed = next(q for q in itertools.count(max(c["queries"]) + 100, 100) if choose_queries(
            {n: (accepted + unresolved)[m] for n, m in groups.items()}, [q], *rule)["value"])
        raise Blocked(f"no option holds the required share of sites; {needed} queries would, at about "
                      f"{(needed / max(c['queries'])) ** 2:.1f} times the attention cost of the largest option")
    queries = chosen["value"]
    chosen["groups"] = {n: {"frames": int(m.sum()), "accepted_max": int(accepted[m].max()),
                            "accepted_mean": float(accepted[m].mean()),
                            "with_unresolved_max": int((accepted + unresolved)[m].max()),
                            "frames_over_capacity": int((accepted[m] > queries).sum())} for n, m in groups.items()}
    rng, jobs = np.random.default_rng(0), []
    offsets, rc = np.asarray(part.labels.cache.array("peak_offsets")), part.labels.cache.array("peak_rc")
    for name, m in groups.items():
        at = np.flatnonzero(m)
        at = np.sort(rng.choice(at, min(int(c["start_check"]["frames_per_group"]), len(at)), replace=False))
        jobs.append((s, name.split()[0], int(name.split()[1]), part.frames["frame_id"].iloc[at].tolist(),
                     [np.array(rc[offsets[i]:offsets[i + 1]], np.float32) for i in at], queries))
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        starts = list(pool.map(start_group, jobs))
    record = {"queries": chosen, "start_check": starts, "starts_differ": any(r["material"] for r in starts)}
    write_json(s.layout.manifest / "capacity.json", record)
    write_receipt(s, "capacity", "prepare", [s.layout.manifest / "capacity.json"], record, after=["labels"])
    return record


def make_schedule(s: Study, part: Part) -> SiblingSchedule:
    """The frozen triplets of the training part as a schedule.

    .. code-block:: python

        make_schedule(s, load_part(s, "train", tables=False)).slots        # 16032
    """
    kept = pd.read_parquet(s.layout.manifest / "triplets.parquet")
    return SiblingSchedule(kept, part.frames, s.cfg["data"]["sibling_text"], s.cfg["experiment_id"])


def freeze_schedule(s: Study) -> dict[str, Any]:
    """Retained triplets, the digest of every stream and the fixed frame panels.

    .. code-block:: python

        freeze_schedule(s)["plans"]["4+4"]["updates"]        # 40080
    """
    done = receipt(s, "schedule", hashes=True)
    if done is not None:
        return done["record"]
    out = s.layout.manifest
    frames = {p: pd.read_parquet(out / f"{p}.parquet") for p in ("train", "primary")}
    train, batch = frames["train"], int(s.v2["train"]["effective_batch"])
    kept, dropped = make_triplets(train["parent_uuid"].drop_duplicates().tolist(), int(s.v2["data"]["n_depths"]),
                                  int(s.r7["training"]["triplet_multiple"]), s.r7["panels"])
    schedule = SiblingSchedule(kept, train, s.cfg["data"]["sibling_text"], s.cfg["experiment_id"])
    record = schedule_record(schedule, train, dropped, batch, s.seeds, s.cfg["training"]["schedules"])
    check_expected({"triplets": len(kept), "dropped": len(dropped), "updates_per_pass": record["updates_per_pass"]},
                   s.cfg["data"]["expected"])
    record["siblings"] = {k: {str(n): int(m) for n, m in train[train["kind"] == k].groupby("parent_uuid")[
        "child_uuid"].nunique().value_counts().sort_index().items()} for k in KINDS}
    outputs = [write_table(out / "triplets.parquet", kept[["parent_uuid", "depth_index"]]),
               write_table(out / "dropped_triplets.parquet", dropped)]
    bands = s.r5["evaluation"]["thickness_bands_A"]
    for name in ("progress", "examples"):
        cfg = s.cfg["panels"][name]
        rows = spread(frames["primary"], cfg["text"], int(cfg["frames"]), bands)
        table = frames["primary"].iloc[rows][["frame", "frame_id", "kind", "alpha_mrad", "thickness_A", "family_id"]]
        outputs.append(write_table(out / f"{name}.parquet", table))
        record[f"{name}_panel"] = {"frames": len(table), "families": int(table["family_id"].nunique()),
                                   "sha256": json_sha256(table["frame_id"].tolist())}
    write_json(out / "schedule.json", record)
    write_receipt(s, "schedule", "prepare", [*outputs, out / "schedule.json"], record, after=["labels"])
    return record


__all__ = ["describe", "freeze_capacity", "freeze_schedule", "make_schedule", "start_group"]
