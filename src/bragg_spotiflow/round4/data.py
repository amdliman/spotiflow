"""Split checks, vacuum probes, triplets, the fixed panel and the training examples of Round 4.

One example is one measured frame, its own vacuum probe and its convergence semiangle. Labels only build targets and
scores; nothing derived from ``dataPots`` reaches a model input.

.. code-block:: python

    frames = split_frames(load_manifest(s), "train")
    bank = ProbeBank.load(s, "train", frames)
    ds = Examples(s, open_inputs(s.layout, "train", frames), load_labels(s, "train", frames), bank, 19.5, levels=2)
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.round2.network import u_from_strength
from bragg_spotiflow.round3.frames import Labels, load_manifest, split_frames
from bragg_spotiflow.round4.settings import Settings, require_open
from bragg_spotiflow.targets import SHAPE, build_targets
from bragg_spotiflow.train import validation_subset

CENTER = (128.0, 128.0)
CENTER_KEYS = ("center_rc", "center_u")
LIST_KEYS = ("cons_ref", "cons_target", "cons_mask")


# ---------------------------------------------------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------------------------------------------------


def split_checks(s: Settings) -> dict[str, Any]:
    """Frozen manifest, disjoint families, specimens and simulations, complete triplets; metadata only.

    Raises
    ------
    RuntimeError
        On any difference from the recorded split or an overlap between splits.

    .. code-block:: python

        split_checks(s)["frames"]["withheld"]      # 3225, counted from the manifest only
    """
    manifest = load_manifest(s)
    problems = []
    for key in ("family_id", "uuid", "sim_id", "frame_id"):
        shared = manifest.groupby(key)["split"].nunique()
        if (shared > 1).any():
            problems.append(f"{int((shared > 1).sum())} {key} values occur in two splits")
    open_rows = manifest[manifest["split"] != "withheld"]
    triplets = open_rows.groupby(["uuid", "depth_index"])["alpha_mrad"].agg(lambda a: tuple(sorted(a)))
    broken = int((triplets != tuple(s.r4["angles"])).sum())
    if broken and s.r3["source"]["split_sha256"]:
        problems.append(f"{broken} incomplete or repeated angle triplets")
    if problems:
        raise RuntimeError("split check failed: " + "; ".join(problems))
    count = manifest.groupby("split").agg(frames=("frame_id", "size"), families=("family_id", "nunique"))
    return {"frames": {k: int(v) for k, v in count["frames"].items()},
            "families": {k: int(v) for k, v in count["families"].items()}, "triplets": len(triplets)}


def triplet_positions(frames: pd.DataFrame, angles: Sequence[int] = (1, 2, 4)) -> np.ndarray:
    """``(n_triplets, 3)`` positions of the 1, 2 and 4 mrad members of every specimen slice (-1 = absent).

    .. code-block:: python

        t = triplet_positions(frames)
        frames["uuid"].iloc[t[0]].nunique()       # 1
    """
    index = frames.reset_index(drop=True).assign(position=np.arange(len(frames)))
    table = index.pivot(index=["uuid", "depth_index"], columns="alpha_mrad", values="position")
    return table.reindex(columns=list(angles)).fillna(-1).to_numpy(np.int64)


def partner_positions(frames: pd.DataFrame, shift: int, angles: Sequence[int] = (1, 2, 4)) -> np.ndarray:
    """Position of the aligned triplet partner ``shift`` steps along the angle cycle 1 -> 2 -> 4 -> 1.

    .. code-block:: python

        partner_positions(panel_frames, +1)      # a 1 mrad frame points to its 2 mrad partner
    """
    table = triplet_positions(frames, angles)
    out = np.full(len(frames), -1, np.int64)
    for k in range(len(angles)):
        have = table[:, k] >= 0
        out[table[have, k]] = table[have, (k + shift) % len(angles)]
    if (out < 0).any():
        raise ValueError("every frame needs its aligned partners")
    return out


def panel_positions(s: Settings, frames: pd.DataFrame) -> np.ndarray:
    """The fixed validation panel: per angle the first frames by ID hash (the panel of the E4 learning curves).

    .. code-block:: python

        panel_positions(s, validation_frames)     # 3 x 256 positions, ascending
    """
    return validation_subset(s.v2, frames)


# ---------------------------------------------------------------------------------------------------------------------
# Vacuum probes
# ---------------------------------------------------------------------------------------------------------------------


def check_probe(probe: np.ndarray, tolerance: float) -> tuple[float, float]:
    """Finite, nonnegative, native shape and centred; returns the centroid ``(row, col)``.

    Raises
    ------
    ValueError
        For any probe that cannot be used (no substitute is ever chosen).

    .. code-block:: python

        check_probe(probe, 0.02)        # (128.0, 128.0)
    """
    p = np.asarray(probe)
    if p.shape != SHAPE:
        raise ValueError(f"probe shape {p.shape} is not {SHAPE}")
    if not np.isfinite(p).all() or (p < 0).any() or not p.max() > 0:
        raise ValueError("probe must be finite, nonnegative and have a positive maximum")
    total = float(p.sum(dtype=np.float64))
    rows, cols = np.indices(SHAPE)
    centre = float((rows * p).sum() / total), float((cols * p).sum() / total)
    if max(abs(centre[0] - CENTER[0]), abs(centre[1] - CENTER[1])) > tolerance:
        raise ValueError(f"probe centroid {centre} is not at {CENTER}")
    return centre


@dataclass
class ProbeBank:
    """Distinct probes of a split and the probe of every frame, identified by content.

    ``probes`` holds the measured values (float32); the model input divides each by its own positive maximum.

    .. code-block:: python

        bank = ProbeBank.load(s, "validation", frames)
        bank.probes.shape, bank.index.shape       # (3, 256, 256), (6525,)
    """

    probes: np.ndarray
    ids: list[str]
    index: np.ndarray

    def normalized(self) -> torch.Tensor:
        """``(K, 1, 256, 256)`` network input of every distinct probe.

        .. code-block:: python

            bank.normalized().amax()      # tensor(1.)
        """
        p = torch.from_numpy(np.array(self.probes, np.float32))
        return (p / p.flatten(1).amax(1)[:, None, None])[:, None]

    @classmethod
    def load(cls, s: Settings, split: str, frames: pd.DataFrame, workers: int = 8) -> ProbeBank:
        """Read (once) and check the probe of every file of a split; cached by content in the run folder.

        Raises
        ------
        PermissionError
            For test probes before the lock.

        .. code-block:: python

            ProbeBank.load(s, "train", frames)
        """
        require_open(s, split)
        cache = s.layout.cache / "probes" / f"{split}.npz"
        files = sorted(frames["rel_path"].unique())
        if cache.is_file():
            z = np.load(cache)
            if z["files"].tolist() == files:
                lookup = dict(zip(z["files"].tolist(), z["file_probe"].tolist(), strict=True))
                return cls(z["probes"], z["ids"].tolist(), frames["rel_path"].map(lookup).to_numpy(np.int64))
        root = Path(s.v2["paths"]["data_root"])

        def read(rel: str) -> np.ndarray:
            with h5py.File(root / rel, "r") as f:
                return f["dataProbe"][()].astype(np.float32)

        with ThreadPoolExecutor(workers) as pool:
            planes = list(pool.map(read, files))
        ids, probes, file_probe = [], [], []
        for rel, plane in zip(files, planes, strict=True):
            key = hashlib.sha256(np.ascontiguousarray(plane).tobytes()).hexdigest()[:16]
            if key not in ids:
                try:
                    check_probe(plane, float(s.r4["conditioning"]["probe_registration_px"]))
                except ValueError as error:
                    raise ValueError(f"{rel}: {error}") from error
                ids.append(key)
                probes.append(plane)
            file_probe.append(ids.index(key))
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez(tmp, probes=np.stack(probes), ids=np.array(ids), files=np.array(files),
                 file_probe=np.array(file_probe))
        tmp.replace(cache)
        lookup = dict(zip(files, file_probe, strict=True))
        return cls(np.stack(probes), ids, frames["rel_path"].map(lookup).to_numpy(np.int64))


def probe_audit(bank: ProbeBank, frames: pd.DataFrame) -> dict[str, Any]:
    """Distinct probes per angle and the largest difference within an angle.

    With one template per angle, the probe identifies only the angle: its separate effect cannot be measured.

    .. code-block:: python

        probe_audit(bank, frames)["one_template_per_angle"]
    """
    out: dict[str, Any] = {"distinct": len(bank.ids), "angles": {}}
    for alpha, part in pd.DataFrame({"alpha": frames["alpha_mrad"].to_numpy(), "probe": bank.index}).groupby("alpha"):
        used = sorted(part["probe"].unique())
        spread = max((float(np.abs(bank.probes[a] - bank.probes[b]).max()) for a in used for b in used), default=0.0)
        out["angles"][str(int(alpha))] = {
            "distinct": len(used), "ids": [bank.ids[k] for k in used], "max_within_angle_difference": spread,
            "pixels_at_half_maximum": [int((bank.probes[k] >= 0.5 * bank.probes[k].max()).sum()) for k in used]}
    out["one_template_per_angle"] = all(v["distinct"] == 1 for v in out["angles"].values())
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Training examples
# ---------------------------------------------------------------------------------------------------------------------


def strength_scale(labels: Labels, positions: np.ndarray | None = None) -> float:
    """Median positive ``I_G`` of the training peaks (of the given frames).

    .. code-block:: python

        strength_scale(load_labels(s, "train"))      # 19.557350158691406
    """
    if labels.split != "train":
        raise ValueError("the strength scale is fitted on train only")
    x = np.asarray(labels.cache.array("peak_strength"), np.float64)
    if positions is not None:
        offsets = np.asarray(labels.cache.array("peak_offsets"))
        keep = np.zeros(len(offsets) - 1, bool)
        keep[positions] = True
        x = x[np.repeat(keep, np.diff(offsets))]
    return float(np.median(x[x > 0]))


class Examples(torch.utils.data.Dataset):
    """One measured frame with its probe index, angle, A8 targets and, for auxiliary arms, the auxiliary targets.

    ``positions`` selects frames of the split (all by default). ``coverage`` is a ``(N, 256, 256)`` uint8 class map of
    the split and ``teacher`` the sparse consistency cache of the split.

    .. code-block:: python

        item = Examples(s, inputs, labels, bank, scale, levels=2)[0]
        item["img"].shape, item["heatmap_lv1"].shape, int(item["probe_id"])
    """

    def __init__(self, s: Settings, inputs: np.ndarray, labels: Labels, bank: ProbeBank, scale: float, levels: int,
                 positions: np.ndarray | None = None, coverage: np.ndarray | None = None,
                 teacher: Mapping[str, np.ndarray] | None = None) -> None:
        if len(inputs) != len(labels.cache) or len(bank.index) != len(inputs):
            raise ValueError("inputs, labels and probes must cover the same frames")
        self.inputs, self.cache, self.probe = inputs, labels.cache, bank.index
        self.positions = np.arange(len(inputs)) if positions is None else np.asarray(positions, np.int64)
        self.angle_index = np.asarray(labels.cache.array("angle_index"))
        self.angles = labels.cache.record["angles_mrad"]
        self.levels, self.sigma = int(levels), float(s.v2["loss"]["sigma_px"])
        self.power, self.scale = float(s.r3["strength"]["power"]), float(scale)
        self.coverage, self.teacher = coverage, teacher

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        i = int(self.positions[k])
        points, strength, ignored = self.cache.frame(i)
        alpha = self.angles[self.angle_index[i]]
        item = {name: torch.from_numpy(v)
                for name, v in build_targets(points, alpha, ignored, self.levels, self.sigma).items()}
        item["img"] = torch.from_numpy(np.array(self.inputs[i], dtype=np.float32, copy=True))[None]
        item["index"] = torch.tensor(i, dtype=torch.int64)
        item["angle"] = torch.tensor(float(alpha), dtype=torch.float32)
        item["probe_id"] = torch.tensor(int(self.probe[i]), dtype=torch.int64)
        item["center_rc"] = torch.from_numpy(points.reshape(-1, 2))
        item["center_u"] = torch.from_numpy(u_from_strength(strength, self.scale, self.power).astype(np.float32))
        if self.coverage is not None:
            item["coverage"] = torch.from_numpy(np.array(self.coverage[i], np.int64))
        if self.teacher is not None:
            a, b = self.teacher["offsets"][i], self.teacher["offsets"][i + 1]
            item["cons_ref"] = torch.from_numpy(np.array(self.teacher["ref"][a:b], np.int64))
            item["cons_target"] = torch.from_numpy(np.array(self.teacher["target"][a:b], np.float32))
            item["cons_mask"] = torch.from_numpy(np.array(self.teacher["mask"][a:b], np.int64))
        return item


def collate(batch: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack image-shaped fields; concatenate per-center lists with their frame number.

    .. code-block:: python

        DataLoader(ds, batch_size=16, collate_fn=collate)
    """
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k not in CENTER_KEYS + LIST_KEYS}
    for keys, owner in ((CENTER_KEYS, "center_batch"), (LIST_KEYS, "cons_batch")):
        if keys[0] not in batch[0]:
            continue
        for k in keys:
            out[k] = torch.cat([b[k] for b in batch])
        out[owner] = torch.repeat_interleave(torch.arange(len(batch)), torch.tensor([len(b[keys[0]]) for b in batch]))
    return out


def split_tables(s: Settings, split: str) -> pd.DataFrame:
    """Frames of an open split in manifest order with ``frame`` and ``family``.

    .. code-block:: python

        split_tables(s, "validation")[["frame_id", "alpha_mrad", "family"]]
    """
    require_open(s, split)
    return split_frames(load_manifest(s), split)


def case_frames(s: Settings, cases: Mapping[str, Sequence[str]], frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Named development cases at every angle with their position in their split: ``case_id, angle, split, position``.

    Cases absent from the given frames are an error: the development panel is fixed.

    .. code-block:: python

        case_frames(s, {"train": ["D03"], "validation": ["D07"]}, {"train": train, "validation": val})
    """
    table = pd.read_csv(s.layout.project / "reports/sf-bragg-a8/visual_review_data/cases.csv", dtype={"case_id": str})
    rows = []
    for split, ids in cases.items():
        positions = pd.Series(np.arange(len(frames[split])), index=frames[split]["frame_id"].to_numpy())
        for case in ids:
            record = table[table["case_id"] == case].iloc[0]
            for angle in s.r4["angles"]:
                frame_id = record[f"frame_id_{angle}mrad"]
                if frame_id not in positions.index:
                    raise ValueError(f"{case}: {frame_id} is not a {split} frame")
                rows.append({"case_id": case, "angle": int(angle), "split": split, "frame_id": frame_id,
                             "position": int(positions[frame_id])})
    return pd.DataFrame(rows)
