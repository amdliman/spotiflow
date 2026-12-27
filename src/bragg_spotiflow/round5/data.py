"""Inner split of the training families, open splits and the detector training examples.

The 665 training families are divided once: 67 fit the candidate heads, 598 train the detectors. Triplets of one
specimen slice always stay together because the division is by family.

.. code-block:: python

    a = Assets(s)
    a.detector.shape, a.head.shape          # (47175,), (5175,) positions in the training split
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow.config import json_sha256
from bragg_spotiflow.data import read_catalog
from bragg_spotiflow.inputs import open_inputs
from bragg_spotiflow.round3.frames import Labels, load_labels, verify_cache
from bragg_spotiflow.round4.data import split_checks, split_tables
from bragg_spotiflow.round5.settings import Settings
from bragg_spotiflow.round5.targets import fine_target, site_widths
from bragg_spotiflow.targets import build_targets

LIST_KEYS = ("accepted", "unresolved")
LEVELS = 4                                    # supervised heatmap levels of every Round 5 detector


def inner_split(families: Sequence[str], text: str, head: int) -> pd.DataFrame:
    """Every family with its hash, rank and group (``head`` or ``detector``), in hash order.

    .. code-block:: python

        inner_split(["fam-a", "fam-b"], "round5-head-v1", 1)["group"].tolist()     # one 'head', one 'detector'
    """
    names = sorted(set(map(str, families)))
    if not 0 < head < len(names):
        raise ValueError(f"cannot reserve {head} of {len(names)} families")
    digest = [hashlib.sha256(f"{text}|{f}".encode()).hexdigest() for f in names]
    table = pd.DataFrame({"family_id": names, "sha256": digest}).sort_values(["sha256", "family_id"])
    table = table.reset_index(drop=True)
    return table.assign(rank=np.arange(len(table)), group=np.where(np.arange(len(table)) < head, "head", "detector"))


class Assets:
    """Frames, labels, input windows and the inner split, loaded on first use.

    .. code-block:: python

        Assets(s).verify()["inner_split"]["counts"]
    """

    def __init__(self, s: Settings) -> None:
        self.s = s
        self._labels: dict[str, Labels] = {}

    def frames(self, split: str) -> pd.DataFrame:
        return self.labels(split).frames

    def labels(self, split: str) -> Labels:
        if split not in self._labels:
            self._labels[split] = load_labels(self.s, split, split_tables(self.s, split))
        return self._labels[split]

    def inputs(self, split: str) -> np.ndarray:
        return open_inputs(self.s.layout, split, split_tables(self.s, split))

    @cached_property
    def train_frames(self) -> pd.DataFrame:
        return split_tables(self.s, "train")

    @cached_property
    def split(self) -> pd.DataFrame:
        cfg = self.s.r5["inner_split"]
        return inner_split(self.train_frames["family_id"].unique(), cfg["text"], int(cfg["head_families"]))

    def _positions(self, group: str) -> np.ndarray:
        families = set(self.split.loc[self.split["group"] == group, "family_id"])
        return np.flatnonzero(self.train_frames["family_id"].isin(families).to_numpy())

    @cached_property
    def detector(self) -> np.ndarray:
        """Positions of the detector-training frames in the training split."""
        return self._positions("detector")

    @cached_property
    def head(self) -> np.ndarray:
        """Positions of the head-fitting frames in the training split."""
        return self._positions("head")

    def split_record(self) -> dict[str, Any]:
        """Counts, digests and leakage checks of the inner split.

        Raises
        ------
        RuntimeError
            If a specimen or simulation occurs in both groups.
        """
        frames = self.train_frames
        group = np.full(len(frames), "detector", object)
        group[self.head] = "head"
        table = frames.assign(group=group)
        for key in ("family_id", "uuid", "sim_id"):
            if (table.groupby(key)["group"].nunique() > 1).any():
                raise RuntimeError(f"a {key} occurs in both inner groups")
        return {"text": self.s.r5["inner_split"]["text"],
                "mapping_sha256": json_sha256(self.split[["family_id", "group"]].to_numpy().tolist()),
                "families": {k: int(v) for k, v in self.split["group"].value_counts().items()},
                "counts": {g: {str(a): int(n) for a, n in part["alpha_mrad"].value_counts().sort_index().items()}
                           for g, part in table.groupby("group")},
                "frames": {"head": len(self.head), "detector": len(self.detector)}}

    def verify(self) -> dict[str, Any]:
        """Manifest, split, A8 cache and input order checks of the open splits (no test data)."""
        checks = split_checks(self.s)
        caches = {}
        for split in ("train", "validation"):
            frames = split_tables(self.s, split)
            record = verify_cache(self.s, split, frames)
            self.inputs(split)
            caches[split] = {k: record[k] for k in ("label_sha256", "labels_content_sha256", "frame_order_sha256")}
        return {"split": checks, "labels": caches, "inner_split": self.split_record(),
                "realizations": self.realizations()}

    def realizations(self) -> dict[str, Any]:
        """What the catalog records about the thermal realization of the three stacks of a training specimen.

        .. code-block:: python

            assets.realizations()["specimens_with_distinct_seeds"]
        """
        catalog = read_catalog(self.s.v2)
        catalog = catalog[catalog["uuid"].isin(self.train_frames["uuid"].unique())]
        by_specimen = catalog.groupby("uuid")["simulation_seed"]
        return {"stacks": len(catalog), "specimens": int(by_specimen.ngroups),
                "specimens_with_distinct_seeds": int((by_specimen.nunique() == by_specimen.size()).sum()),
                "seeds_used_twice": int(catalog["simulation_seed"].duplicated().sum()),
                "frozen_phonon_configurations_per_stack": int(self.s.v2["data"]["recipe"]["numFP"]),
                "dataMeas_and_dataPots_share_a_realization": None,
                "unknown": "the stacks carry no attributes; the catalog names one seed per output file and does not "
                           "say whether both arrays come from the same thermal displacements"}


class DetectorExamples(torch.utils.data.Dataset):
    """One measured frame with the four reference targets, the fine target of the arm and, for a penalty, its
    protected sites.

    ``heatmap_lv*``, ``flow`` and ``valid_lv*`` are always the reference targets with sigma 1. ``fine`` is present only
    if the arm changes the width of the finest map.

    .. code-block:: python

        item = DetectorExamples(s, inputs, labels, detector_spec(s, "A1"), positions)[0]
        item["fine"].shape, item["heatmap_lv0"].shape
    """

    def __init__(self, s: Settings, inputs: np.ndarray, labels: Labels, spec: Mapping[str, Any],
                 positions: np.ndarray, protected: Any = None) -> None:
        if len(inputs) != len(labels.cache):
            raise ValueError("inputs and labels must cover the same frames")
        if spec["penalty"] and protected is None:
            raise ValueError("a penalized detector needs the protected sites")
        self.inputs, self.cache, self.spec = inputs, labels.cache, dict(spec)
        self.positions = np.asarray(positions, np.int64)
        self.angle_index = np.asarray(labels.cache.array("angle_index"))
        self.angles = labels.cache.record["angles_mrad"]
        self.sigma = float(s.v2["loss"]["sigma_px"])
        self.levels = LEVELS
        self.protected = protected if spec["penalty"] else None

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, k: int) -> dict[str, torch.Tensor]:
        i = int(self.positions[k])
        points, _, ignored = self.cache.frame(i)
        alpha = self.angles[self.angle_index[i]]
        item = {name: torch.from_numpy(v)
                for name, v in build_targets(points, alpha, ignored, self.levels, self.sigma).items()}
        if self.spec["width"] != self.sigma:
            item["fine"] = torch.from_numpy(fine_target(points, site_widths(points, self.spec))[None])
        item["img"] = torch.from_numpy(np.array(self.inputs[i], dtype=np.float32, copy=True))[None]
        item["index"] = torch.tensor(i, dtype=torch.int64)
        item["angle"] = torch.tensor(float(alpha), dtype=torch.float32)
        if self.protected is not None:
            for name, sites in zip(LIST_KEYS, self.protected.sites(i, float(alpha)), strict=True):
                item[name] = torch.from_numpy(np.ascontiguousarray(sites, np.float64))
        return item


def collate(batch: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack image-shaped fields; concatenate site lists with ``<name>_offsets``.

    .. code-block:: python

        DataLoader(ds, batch_size=16, collate_fn=collate)
    """
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k not in LIST_KEYS}
    for name in (k for k in LIST_KEYS if k in batch[0]):
        out[name] = torch.cat([b[name] for b in batch])
        out[f"{name}_offsets"] = torch.tensor([0, *np.cumsum([len(b[name]) for b in batch]).tolist()])
    return out
