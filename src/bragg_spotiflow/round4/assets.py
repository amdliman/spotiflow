"""Data of the GPU job, loaded once: splits, probes, the fixed panels, auxiliary caches and per-arm fit data.

Test data are loaded only by :meth:`Assets.test`, which opens them through the lock.

.. code-block:: python

    a = Assets(s)
    data = a.fit_data(spec_of(s, "M3"), seed=0)
"""

from __future__ import annotations

from concurrent.futures import Executor
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import json_sha256, read_json, sha256_file
from bragg_spotiflow.inputs import frame_order_sha256, open_inputs
from bragg_spotiflow.round3.frames import Labels, load_labels, read_raw, verify_cache
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.controls import SHIFTS, Panel
from bragg_spotiflow.round4.coverage import build_coverage, class_weights
from bragg_spotiflow.round4.data import (
    Examples,
    ProbeBank,
    case_frames,
    panel_positions,
    partner_positions,
    probe_audit,
    split_checks,
    split_tables,
    strength_scale,
)
from bragg_spotiflow.round4.settings import Settings
from bragg_spotiflow.round4.training import FitData, Frames

LATENCY_FRAMES = 32


class Assets:
    """Lazily loaded and cached data of the job.

    .. code-block:: python

        a = Assets(s)
        a.train.labels.frames.shape, a.scale()
    """

    def __init__(self, s: Settings) -> None:
        self.s = s
        self._teachers: dict[int, dict[str, np.ndarray]] = {}

    # -----------------------------------------------------------------------------------------------------------------
    # Splits
    # -----------------------------------------------------------------------------------------------------------------

    def _split(self, split: str) -> Split:
        frames = split_tables(self.s, split)
        inputs = open_inputs(self.s.layout, split, frames)
        labels = None if split == "test" else load_labels(self.s, split, frames)
        return Split(frames, inputs, labels, ProbeBank.load(self.s, split, frames))

    @cached_property
    def train(self) -> Split:
        return self._split("train")

    @cached_property
    def validation(self) -> Split:
        return self._split("validation")

    @cached_property
    def test(self) -> Split:
        """Test inputs and probes; raises before the lock."""
        return self._split("test")

    def verify(self) -> dict[str, Any]:
        """Split, label caches, input caches and probes of the open splits, with their fingerprints.

        .. code-block:: python

            a.verify()["inputs"]["label_sha256"]
        """
        s = self.s
        checks = split_checks(s)
        records = {}
        for split in ("train", "validation"):
            frames = split_tables(s, split)
            records[split] = verify_cache(s, split, frames)
        audit = {split: probe_audit(getattr(self, split).bank, getattr(self, split).frames)
                 for split in ("train", "validation")}
        inputs = {"split_sha256": s.r3["source"]["split_sha256"], "manifest_sha256": s.r3["source"]["manifest_sha256"],
                  "label_sha256": records["train"]["label_sha256"],
                  "labels_content_sha256": records["train"]["labels_content_sha256"],
                  "manifest_file_sha256": sha256_file(s.layout.manifest_path),
                  "inputs": {split: read_json(s.layout.inputs / f"{split}.json") for split in ("train", "validation")},
                  "probes": {split: getattr(self, split).bank.ids for split in ("train", "validation")},
                  "frame_order": {split: frame_order_sha256(getattr(self, split).frames)
                                  for split in ("train", "validation")}}
        return {"split": checks, "label_caches": records, "probe_audit": audit, "inputs": inputs}

    # -----------------------------------------------------------------------------------------------------------------
    # Fixed quantities and panels
    # -----------------------------------------------------------------------------------------------------------------

    def scale(self) -> float:
        """Median positive training ``I_G``."""
        return strength_scale(self.train.labels)

    @cached_property
    def panel_positions(self) -> np.ndarray:
        return panel_positions(self.s, self.validation.frames)

    def panel_context(self, positions: np.ndarray) -> SC.Context:
        return SC.build_context(self.s, "validation", positions, self.validation.labels)

    @cached_property
    def development_cases(self) -> pd.DataFrame:
        cases = {"train": self.s.r4["examples"]["train"], "validation": self.s.r4["examples"]["validation"]}
        return case_frames(self.s, cases, {"train": self.train.frames, "validation": self.validation.frames})

    def development(self) -> Frames:
        """The fixed development panel (named cases), loaded into memory."""
        cases = self.development_cases
        inputs, probes, ids, alphas, names = [], [], [], [], []
        bank = {"train": self.train, "validation": self.validation}
        for row in cases.itertuples():
            split = bank[row.split]
            inputs.append(np.array(split.inputs[row.position]))
            alphas.append(row.angle)
            probes.append(split.bank.probes[split.bank.index[row.position]])
            ids.append(len(ids))
            names.append(f"{row.case_id}-{row.angle}mrad")
        planes = ProbeBank(np.stack(probes), names, np.arange(len(names)))
        return Frames(np.stack(inputs), np.array(alphas, np.float64), np.array(ids), planes.normalized(), names)

    def latency_frames(self) -> dict[str, np.ndarray]:
        """Raw frames and probes of the fixed timing panel (validation)."""
        positions = self.panel_positions[::max(1, len(self.panel_positions) // LATENCY_FRAMES)][:LATENCY_FRAMES]
        frames = self.validation.frames.iloc[positions]
        raw = read_raw(self.s, frames, ("dataMeas",))
        return {"meas": raw["dataMeas"], "probes": raw["dataProbe"],
                "alphas": frames["alpha_mrad"].to_numpy(np.float64), "frame_ids": frames["frame_id"].to_numpy()}

    def control_panel(self) -> tuple[Panel, SC.Context]:
        """The intervention panel with the angle and probe of each frame's aligned partners."""
        v, positions = self.validation, self.panel_positions
        alphas = v.frames["alpha_mrad"].to_numpy(np.float64)
        partners = [partner_positions(v.frames, k, self.s.r4["angles"]) for k in SHIFTS]
        panel = Panel(np.asarray(v.inputs[positions]), alphas[positions], v.bank.index[positions],
                      v.bank.normalized(), [alphas[p[positions]] for p in partners],
                      [v.bank.index[p[positions]] for p in partners])
        return panel, self.panel_context(positions)

    # -----------------------------------------------------------------------------------------------------------------
    # Auxiliary caches
    # -----------------------------------------------------------------------------------------------------------------

    def coverage(self, split: str, pool: Executor | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Coverage class maps of an open split (built once)."""
        part = getattr(self, split)
        folder = self.s.layout.cache / "coverage"
        record = build_coverage(folder, split, part.labels, part.bank,
                                float(self.s.r4["coverage"]["footprint_fraction"]), pool)
        return np.load(folder / f"{split}.npy", mmap_mode="r"), record

    def class_weights(self) -> np.ndarray:
        _, record = self.coverage("train")
        return class_weights(record["pixels_per_class"], float(self.s.r4["coverage"]["max_weight_ratio"]))

    def teacher(self, seed: int) -> dict[str, np.ndarray]:
        """The frozen consistency cache of a seed (built by the job's teacher step)."""
        if seed not in self._teachers:
            z = np.load(self.s.layout.cache / "teacher" / f"s{seed}.npz")
            self._teachers[seed] = {k: z[k] for k in z.files}
        return self._teachers[seed]

    # -----------------------------------------------------------------------------------------------------------------
    # One fit
    # -----------------------------------------------------------------------------------------------------------------

    def fit_data(self, spec: dict[str, Any], seed: int, pool: Executor | None = None) -> FitData:
        """Training examples, panel, development panel and the identity of the data of one fit.

        .. code-block:: python

            a.fit_data(spec_of(s, "M6"), 0, pool)
        """
        s, train, val = self.s, self.train, self.validation
        scale = self.scale()
        coverage = self.coverage("train", pool) if spec["coverage"] else (None, None)
        val_coverage = self.coverage("validation", pool) if spec["coverage"] else (None, None)
        teacher = self.teacher(seed) if spec["consistency"] else None
        levels = int(spec["levels"])
        dataset = Examples(s, train.inputs, train.labels, train.bank, scale, levels, None, coverage[0], teacher)
        panel = self.panel_positions
        panel_set = Examples(s, val.inputs, val.labels, val.bank, scale, levels, panel, val_coverage[0])
        signature: dict[str, Any] = {
            "train_frames": json_sha256(train.frames["frame_id"].tolist()),
            "panel_frames": json_sha256(val.frames["frame_id"].iloc[panel].tolist()),
            "label_sha256": train.labels.cache.record["label_sha256"], "probes": train.bank.ids}
        if spec["coverage"]:
            signature["coverage_sha256"] = [coverage[1]["sha256"], val_coverage[1]["sha256"]]
        if spec["consistency"]:
            signature["teacher_sha256"] = sha256_file(s.layout.cache / "teacher" / f"s{seed}.npz")
        ctx = self.panel_context(panel)
        inputs = np.asarray(val.inputs[panel])
        frames = Frames(inputs, val.frames["alpha_mrad"].to_numpy(np.float64)[panel], val.bank.index[panel],
                        val.bank.normalized())
        return FitData(dataset, train.bank.normalized(), panel_set, frames, ctx, self.development(), scale,
                       self.class_weights() if spec["coverage"] else None, signature)


class Split:
    """Frames, memory-mapped inputs, labels (``None`` for test) and probes of one split.

    .. code-block:: python

        a.validation.bank.ids
    """

    def __init__(self, frames: pd.DataFrame, inputs: np.ndarray, labels: Labels | None, bank: ProbeBank) -> None:
        self.frames, self.inputs, self.labels, self.bank = frames, inputs, labels, bank
