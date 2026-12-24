"""A8 ground truth as flat memory-mapped arrays for PyTorch training, one directory per split.

Frames keep the manifest order of the v2 input caches (``inputs/<split>.f32``), so index ``i`` is the same frame in
both; ``cache.json`` stores the same frame-order digest. Files of ``training_cache/<split>/`` (``N`` frames):

=========================  =========================  ==========================================================
``peak_offsets.npy``       int64 ``(N + 1,)``         frame ``i`` owns rows ``offsets[i]:offsets[i + 1]``
``peak_rc.npy``            float32 ``(P, 2)``         refined (row, col) of the peaks eligible for the frame
``peak_strength.npy``      float32 ``(P,)``           ``I_G`` on the mean
``peak_z.npy``             float32 ``(P,)``           score on the mean
``unresolved_offsets.npy`` int64 ``(N + 1,)``         as above, for unresolved sites
``unresolved_rc.npy``      float32 ``(U, 2)``         refined (row, col)
``unresolved_reason.npy``  int8 ``(U,)``              1 = score 3 to 5, 2 = shoulder
``ignore_bits.npy``        uint8 ``(N, 256, 32)``     packed 2 px ignore mask (:func:`unpack_mask` on any device)
``geometry_bits.npy``      uint8 ``(N_angles, 256, 32)``  packed beam and border geometry per angle
``angle_index.npy``        int8 ``(N,)``              row of ``geometry_bits``
``has_labels.npy``         bool ``(N,)``              False for frames of rejected triplets: do not train on them
=========================  =========================  ==========================================================

.. code-block:: python

    cache = LabelCache(s.root / "training_cache" / "train")
    loader = DataLoader(range(len(cache)), batch_size=16, collate_fn=cache.batch, num_workers=8, pin_memory=True)
    batch = {k: v.cuda(non_blocking=True) for k, v in next(iter(loader)).items()}
    supervised = unpack_mask(batch["geometry_bits"]) & ~unpack_mask(batch["ignore_bits"])
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bragg_spotiflow import a7
from bragg_spotiflow.a8.rule import ANGLES, PEAK, UNRESOLVED
from bragg_spotiflow.a8.settings import Settings
from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.inputs import frame_order_sha256
from bragg_spotiflow.labels import geometric_mask

if TYPE_CHECKING:
    import torch

ARRAYS = ("peak_offsets", "peak_rc", "peak_strength", "peak_z", "unresolved_offsets", "unresolved_rc",
          "unresolved_reason", "ignore_bits", "geometry_bits", "angle_index", "has_labels")


def build_split(s: Settings, split: str, frames: pd.DataFrame, table: pd.DataFrame, threads: int) -> dict[str, Any]:
    """Write the arrays of one split from the finished specimen files and return (and save) their record.

    Parameters
    ----------
    frames : pd.DataFrame
        All manifest frames of the split, in manifest order.
    table : pd.DataFrame
        ``tables/frames.parquet`` rows of the split (labelled frames only).

    .. code-block:: python

        build_split(s, "validation", frames[frames.split == "validation"], table, threads=16)
    """
    from bragg_spotiflow.a8.cohort import specimen_paths

    out = s.root / "training_cache" / split
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache.json").unlink(missing_ok=True)       # the record marks a complete cache and is written last
    frames = frames.reset_index(drop=True)
    n = len(frames)
    counts = table.set_index("frame_id")[["peaks", "unresolved"]].reindex(frames["frame_id"])
    has_labels = counts["peaks"].notna().to_numpy()
    offsets = {k: np.r_[0, counts[c].fillna(0).to_numpy(np.int64).cumsum()]
               for k, c in (("peak", "peaks"), ("unresolved", "unresolved"))}

    def create(name: str, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
        return np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    arrays = {
        "peak_rc": create("peak_rc", np.float32, (int(offsets["peak"][-1]), 2)),
        "peak_strength": create("peak_strength", np.float32, (int(offsets["peak"][-1]),)),
        "peak_z": create("peak_z", np.float32, (int(offsets["peak"][-1]),)),
        "unresolved_rc": create("unresolved_rc", np.float32, (int(offsets["unresolved"][-1]), 2)),
        "unresolved_reason": create("unresolved_reason", np.int8, (int(offsets["unresolved"][-1]),)),
        "ignore_bits": create("ignore_bits", np.uint8, (n, a7.SHAPE[0], a7.SHAPE[1] // 8)),
    }
    np.save(out / "peak_offsets.npy", offsets["peak"])
    np.save(out / "unresolved_offsets.npy", offsets["unresolved"])
    np.save(out / "geometry_bits.npy", np.stack([np.packbits(geometric_mask(a), axis=1) for a in ANGLES]))
    np.save(out / "angle_index.npy", frames["alpha_mrad"].map({a: k for k, a in enumerate(ANGLES)}).to_numpy(np.int8))
    np.save(out / "has_labels.npy", has_labels)

    depths, angles = frames["depth_index"].tolist(), frames["alpha_mrad"].tolist()

    def fill(item: tuple[str, np.ndarray]) -> None:
        uuid, positions = item[0], item[1][has_labels[item[1]]]
        if not len(positions):                         # every triplet rejected: there may be no files to read
            return
        sites_path, ignore_path, _ = specimen_paths(s.root, uuid)
        packed = np.load(ignore_path)
        # Plain arrays: selecting rows of a data frame for every file would take most of the time.
        sites = pq.read_table(sites_path).to_pandas()
        depth, label = sites["depth_index"].to_numpy(), sites["label"].to_numpy()
        eligible = {a: sites[f"eligible_{a}mrad"].to_numpy() for a in ANGLES}
        columns = {"peak": {"peak_rc": sites[["row", "col"]].to_numpy(np.float32),
                            "peak_strength": sites["I_G"].to_numpy(np.float32),
                            "peak_z": sites["z"].to_numpy(np.float32)},
                   "unresolved": {"unresolved_reason": sites["reason"].to_numpy(np.int8)}}
        columns["unresolved"]["unresolved_rc"] = columns["peak"]["peak_rc"]
        for i in positions:
            t, a = depths[i], angles[i]
            arrays["ignore_bits"][i] = packed[t, ANGLES.index(a)]
            here = (depth == t) & eligible[a]
            for name, code in (("peak", PEAK), ("unresolved", UNRESOLVED)):
                chosen = np.flatnonzero(here & (label == code))
                where = slice(offsets[name][i], offsets[name][i + 1])
                if len(chosen) != where.stop - where.start:
                    raise ValueError(f"{uuid} depth {t}: site table and frame table disagree")
                for target, values in columns[name].items():
                    arrays[target][where] = values[chosen]

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(fill, list(frames.groupby("uuid", sort=True).indices.items())))
    for a in arrays.values():
        a.flush()
    record = {"split": split, "frames": n, "frames_with_labels": int(has_labels.sum()),
              "peaks": int(offsets["peak"][-1]), "unresolved": int(offsets["unresolved"][-1]),
              "angles_mrad": list(ANGLES), "frame_order_sha256": frame_order_sha256(frames),
              "label_sha256": read_json(s.root / "labels.json")["label_sha256"],
              "labels_content_sha256": read_json(s.root / "labels.json")["content_sha256"],
              "packing": "np.packbits along columns, most significant bit first",
              "sha256": {k: sha256_file(out / f"{k}.npy") for k in ARRAYS},
              "bytes": sum((out / f"{k}.npy").stat().st_size for k in ARRAYS)}
    write_json(out / "cache.json", record)
    return record


def build_training_cache(s: Settings, frames: pd.DataFrame, threads: int) -> dict[str, Any]:
    """Caches of all configured splits; a split whose record matches the current labels is kept.

    .. code-block:: python

        build_training_cache(s, frames, threads=16)["train"]["peaks"]
    """
    labels = read_json(s.root / "labels.json")
    table = pd.read_parquet(s.root / "tables" / "frames.parquet")
    out = {}
    for split in s.a8["splits"]:
        path = s.root / "training_cache" / split / "cache.json"
        if path.is_file() and read_json(path)["labels_content_sha256"] == labels["content_sha256"]:
            out[split] = read_json(path)
        else:
            out[split] = build_split(s, split, frames[frames["split"] == split], table[table["split"] == split],
                                     threads)
    return out


class LabelCache:
    """Read-only access to one split's cache; workers open their own memory maps, so it pickles cheaply.

    .. code-block:: python

        cache = LabelCache(root / "train")
        points, strength, ignore_rc = cache.frame(0)
        targets = build_targets(points, 2.0, ignore_rc, levels=4, sigma=1.0)      # the existing target builder
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.record = read_json(self.directory / "cache.json")
        self._open: dict[str, np.ndarray] = {}

    def __getstate__(self) -> dict[str, Any]:
        return self.__dict__ | {"_open": {}}

    def __len__(self) -> int:
        return int(self.record["frames"])

    def array(self, name: str) -> np.ndarray:
        """One of :data:`ARRAYS` as a memory map.

        .. code-block:: python

            cache.array("peak_rc").shape
        """
        if name not in self._open:
            self._open[name] = np.load(self.directory / f"{name}.npy", mmap_mode="r")
        return self._open[name]

    def frame(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Peaks ``(n, 2)``, their strengths and the ignored pixels ``(k, 2)`` of one frame.

        .. code-block:: python

            points, strength, ignore_rc = cache.frame(5)
        """
        a, b = self.array("peak_offsets")[i:i + 2]
        ignored = np.argwhere(np.unpackbits(self.array("ignore_bits")[i], axis=1))
        return np.array(self.array("peak_rc")[a:b]), np.array(self.array("peak_strength")[a:b]), ignored

    def batch(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        """Fixed-shape tensors of several frames, usable directly as a ``DataLoader`` ``collate_fn``.

        ``points`` and ``strength`` are padded with NaN to the longest frame; ``n_points`` holds the true lengths.

        .. code-block:: python

            cache.batch([0, 7])["points"].shape   # (2, longest, 2)
        """
        import torch

        index = np.asarray(indices, dtype=np.int64)
        offsets = self.array("peak_offsets")
        starts, ends = offsets[index], offsets[index + 1]
        longest = int((ends - starts).max(initial=0))
        points = np.full((len(index), longest, 2), np.nan, np.float32)
        strength = np.full((len(index), longest), np.nan, np.float32)
        for k, (a, b) in enumerate(zip(starts, ends, strict=True)):
            points[k, :b - a] = self.array("peak_rc")[a:b]
            strength[k, :b - a] = self.array("peak_strength")[a:b]
        angle = self.array("angle_index")[index]
        out = {"index": index, "points": points, "strength": strength, "n_points": ends - starts,
               "ignore_bits": self.array("ignore_bits")[index], "geometry_bits": self.array("geometry_bits")[angle],
               "has_labels": self.array("has_labels")[index]}
        return {k: torch.from_numpy(np.array(v)) for k, v in out.items()}


def unpack_mask(bits: torch.Tensor) -> torch.Tensor:
    """Boolean ``(..., 256, 256)`` mask from ``(..., 256, 32)`` packed bytes, on the tensor's own device.

    .. code-block:: python

        ignored = unpack_mask(batch["ignore_bits"].cuda())
    """
    import torch

    shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=bits.device)
    return ((bits[..., None] >> shifts) & 1).flatten(-2).bool()
