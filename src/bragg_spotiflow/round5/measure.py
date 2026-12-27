"""Two fixed statistics of the raw measured frame: local intensity I and disk contrast C.

- ``I``: mean of ``dataMeas`` over the 3 x 3 pixels at an integer anchor; all nine must be valid.
- ``C``: mean over a fixed disk footprint minus the mean over the 2 px rim around it, both over valid pixels only, with
  at least 80 % of each support valid.

Valid pixels are the frame's label-free beam and border geometry. The footprint of an angle is the half-maximum
component around the origin of the median normalized vacuum probe of the detector-training files. Percentile tables come
from hashed valid pixels of the detector-training frames, equally many per frame, without any prediction.

.. code-block:: python

    k = Kernels.load(s.layout.measure / "kernels.npz")
    value = k.at(window, 2, rows, cols)               # I, C, valid_I, valid_C
    k.rank("I", 2, value["I"])                        # percentile rank in the training distribution
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from bragg_spotiflow.config import sha256_file, write_json
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round3.frames import read_raw
from bragg_spotiflow.round4.data import ProbeBank, probe_audit
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.settings import Settings

ORIGIN = 128


def invert_window(window: np.ndarray, offset: float, ceiling: float) -> np.ndarray:
    """Linear intensity (float64) from the cached log window; exact up to float32 rounding where nothing was clipped.

    .. code-block:: python

        invert_window(log_window(meas, 7.55e-5, 2.02), 7.55e-5, 2.02)
    """
    return offset * np.expm1(np.asarray(window, np.float64) * float(np.float32(math.log1p(ceiling / offset))))


def template(probe: np.ndarray, fraction: float, rim: float) -> tuple[np.ndarray, np.ndarray]:
    """Offsets ``(n, 2)`` from the origin of the disk footprint and of its surrounding rim.

    Raises
    ------
    ValueError
        If the origin is below the threshold or the footprint is not centered within half a pixel.

    .. code-block:: python

        disk, rim = template(probe, 0.5, 2.0)
    """
    p = np.asarray(probe, np.float64)
    labelled, _ = ndimage.label(p >= fraction * p.max(), structure=np.ones((3, 3)))
    if not labelled[ORIGIN, ORIGIN]:
        raise ValueError("the probe is below half maximum at the origin")
    disk = labelled == labelled[ORIGIN, ORIGIN]
    if np.abs(np.argwhere(disk).mean(axis=0) - ORIGIN).max() > 0.5:
        raise ValueError("the probe footprint is not centered on the origin")
    grown = ndimage.distance_transform_edt(~disk) <= rim
    return np.argwhere(disk) - ORIGIN, np.argwhere(grown & ~disk) - ORIGIN


SQUARE = np.argwhere(np.ones((3, 3), bool)) - 1


@dataclass
class Kernels:
    """The frozen footprints, percentile tables and thresholds of every angle.

    ``grids[kind][angle]`` holds equally spaced quantiles of the training distribution, so a rank is a position in it.

    .. code-block:: python

        k.threshold("I", 4, 0.90), k.visible[4]
    """

    offset: float
    ceiling: float
    support: float
    disks: dict[int, np.ndarray]
    rims: dict[int, np.ndarray]
    grids: dict[str, dict[int, np.ndarray]]
    visible: dict[int, float]

    def save(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {"window": np.array([self.offset, self.ceiling, self.support])}
        for a in self.disks:
            arrays |= {f"disk_{a}": self.disks[a], f"rim_{a}": self.rims[a], f"visible_{a}": np.array(self.visible[a]),
                       **{f"grid_{kind}_{a}": self.grids[kind][a] for kind in self.grids}}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Kernels:
        with np.load(path) as z:
            angles = sorted(int(k[5:]) for k in z.files if k.startswith("disk_"))
            return cls(*z["window"].tolist(), {a: z[f"disk_{a}"] for a in angles}, {a: z[f"rim_{a}"] for a in angles},
                       {k: {a: z[f"grid_{k}_{a}"] for a in angles} for k in ("I", "C")},
                       {a: float(z[f"visible_{a}"]) for a in angles})

    def supports(self, angle: int) -> dict[str, np.ndarray]:
        """Valid-pixel counts of the three windows at every pixel, and where I and C are defined."""
        return _supports(angle, self.support, self.disks[angle].tobytes(), self.rims[angle].tobytes())

    def at(self, window: np.ndarray, angle: int, rows: np.ndarray, cols: np.ndarray) -> dict[str, np.ndarray]:
        """I and C at integer pixels of one cached window; undefined values are NaN with a false flag.

        .. code-block:: python

            k.at(window, 1, np.array([60]), np.array([70]))["valid_C"]
        """
        angle = int(angle)
        rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
        support = self.supports(angle)
        geometry = geometric_mask(float(angle))
        reach = support["reach"]
        image = np.pad(np.where(geometry, invert_window(window, self.offset, self.ceiling), 0.0), reach)

        def mean(offsets: np.ndarray, count: np.ndarray) -> np.ndarray:
            total = image[rows[:, None] + offsets[:, 0] + reach, cols[:, None] + offsets[:, 1] + reach].sum(axis=1)
            n = count[rows, cols]
            return np.divide(total, n, out=np.full(len(rows), np.nan), where=n > 0)

        good_i, good_c = support["valid_I"][rows, cols], support["valid_C"][rows, cols]
        intensity = mean(SQUARE, support["square"])
        contrast = mean(self.disks[angle], support["disk"]) - mean(self.rims[angle], support["rim"])
        return {"I": np.where(good_i, intensity, np.nan), "C": np.where(good_c, contrast, np.nan),
                "valid_I": good_i, "valid_C": good_c}

    def rank(self, kind: str, angle: int, values: np.ndarray) -> np.ndarray:
        """Percentile rank in ``[0, 1]``; NaN stays NaN.

        .. code-block:: python

            k.rank("I", 2, np.array([k.threshold("I", 2, 0.9)]))       # >= 0.9
        """
        grid = self.grids[kind][int(angle)]
        values = np.asarray(values, np.float64)
        rank = np.clip(np.searchsorted(grid, values, side="right") - 1, 0, None) / (len(grid) - 1)
        return np.where(np.isfinite(values), rank, np.nan)

    def threshold(self, kind: str, angle: int, percentile: float) -> float:
        grid = self.grids[kind][int(angle)]
        return float(grid[round(percentile * (len(grid) - 1))])


@lru_cache(maxsize=12)
def _supports(angle: int, fraction: float, disk: bytes, rim: bytes) -> dict[str, np.ndarray]:
    geometry = geometric_mask(float(angle)).astype(np.int64)
    parts = {"square": SQUARE, "disk": np.frombuffer(disk, np.int64).reshape(-1, 2),
             "rim": np.frombuffer(rim, np.int64).reshape(-1, 2)}
    reach = max(int(np.abs(o).max()) for o in parts.values())
    padded = np.pad(geometry, reach)
    out: dict[str, Any] = {"reach": reach}
    rows, cols = np.indices(geometry.shape)
    for name, offsets in parts.items():
        count = np.zeros(geometry.shape, np.int64)
        for dr, dc in offsets:
            count += padded[rows + dr + reach, cols + dc + reach]
        out[name] = count
    out["valid_I"] = out["square"] == len(SQUARE)
    out["valid_C"] = ((out["disk"] >= fraction * len(parts["disk"])) & (out["rim"] >= fraction * len(parts["rim"]))
                      & (geometry > 0))
    return out


_STATE: dict[str, Any] = {}


def _sample_chunk(job: tuple[Settings, str, np.ndarray]) -> dict[str, np.ndarray]:
    """I and C at the hashed pixels of some detector-training frames, with the distance to the nearest A8 site."""
    s, kernel_path, positions = job
    if "assets" not in _STATE:
        assets = Assets(s)
        _STATE.update(assets=assets, inputs=assets.inputs("train"), kernels=Kernels.load(Path(kernel_path)))
    frames, inputs, kernels = _STATE["assets"].train_frames, _STATE["inputs"], _STATE["kernels"]
    cache = _STATE.setdefault("cache", _STATE["assets"].labels("train").cache)
    n = int(s.r5["measurement"]["samples_per_frame"])
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("angle", "I", "C", "distance", "per_frame")}
    for i in positions:
        angle = int(frames["alpha_mrad"].iloc[i])
        support = kernels.supports(angle)
        pixels = np.argwhere(support["valid_I"] & support["valid_C"])
        rng = np.random.default_rng(stream_seed(s.r5["experiment_id"], 0, "measure", frames["frame_id"].iloc[i]))
        chosen = pixels[rng.choice(len(pixels), min(n, len(pixels)), replace=False)]
        value = kernels.at(inputs[i], angle, chosen[:, 0], chosen[:, 1])
        a, b = cache.array("peak_offsets")[i:i + 2]
        c, d = cache.array("unresolved_offsets")[i:i + 2]
        sites = np.concatenate([cache.array("peak_rc")[a:b], cache.array("unresolved_rc")[c:d]])
        distance = cKDTree(sites).query(chosen)[0] if len(sites) else np.full(len(chosen), np.inf)
        control = int((distance >= float(s.r5["measurement"]["control_distance_px"])).sum())
        for name, v in (("angle", np.full(len(chosen), angle, np.int8)), ("I", value["I"]), ("C", value["C"]),
                        ("distance", distance.astype(np.float32)), ("per_frame", np.full(len(chosen), control))):
            parts[name].append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Smallest value whose cumulative weight reaches the fraction ``q``.

    .. code-block:: python

        weighted_quantile(np.array([3., 1., 2.]), np.ones(3), 0.5)      # 2.0
    """
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(cumulative, q * cumulative[-1]), len(values) - 1)])


def window_check(s: Settings, assets: Assets, per_angle: int = 4) -> dict[str, float]:
    """Largest error of the inverted window against the raw planes of hashed detector-training frames.

    Raises
    ------
    RuntimeError
        If a sample exceeds the window (clipping) or the relative error exceeds 1e-4 anywhere above the offset.
    """
    inp = s.v2["inputs"]
    frames = assets.train_frames.iloc[assets.detector]
    rng = np.random.default_rng(stream_seed(s.r5["experiment_id"], 0, "window-check"))
    chosen = np.sort(np.concatenate([rng.choice(assets.detector[(frames["alpha_mrad"] == a).to_numpy()],
                                                min(per_angle, int((frames["alpha_mrad"] == a).sum())), replace=False)
                                     for a in s.r5["angles"]]))
    raw = read_raw(s, assets.train_frames.iloc[chosen].reset_index(drop=True))["dataMeas"]
    window = np.asarray(assets.inputs("train")[chosen])
    if raw.max() > inp["log_ceiling"] or not np.array_equal(window, log_window(raw, inp["log_offset"],
                                                                               inp["log_ceiling"])):
        raise RuntimeError("the cached window is clipped or differs from the raw frames")
    back = invert_window(window, inp["log_offset"], inp["log_ceiling"])
    relative = np.abs(back - raw) / (np.abs(raw) + inp["log_offset"])
    if relative.max() > 1e-4:
        raise RuntimeError(f"inverting the window changes intensities by up to {relative.max():.1e}")
    return {"frames": len(chosen), "max_relative_error": float(relative.max()), "raw_min": float(raw.min()),
            "raw_max": float(raw.max()), "clipped_pixels": 0}


def build_kernels(s: Settings, pool: Executor | None) -> dict[str, Any]:
    """Freeze footprints, percentile tables and the visible-signal threshold from the detector-training frames.

    .. code-block:: python

        build_kernels(s, pool)["angles"]["4"]["I"]["p90"]
    """
    m, inp = s.r5["measurement"], s.v2["inputs"]
    assets = Assets(s)
    frames = assets.train_frames.iloc[assets.detector].reset_index(drop=True)
    bank = ProbeBank.load(s, "train", assets.train_frames)
    index = bank.index[assets.detector]
    disks, rims = {}, {}
    for angle in s.r5["angles"]:
        # One vote per file, so a specimen with several files counts as often as it was simulated.
        files = pd.DataFrame({"file": frames["rel_path"], "probe": index})[(frames["alpha_mrad"] == angle).to_numpy()]
        planes = bank.probes[files.drop_duplicates("file")["probe"].to_numpy()].astype(np.float64)
        median = np.median(planes / planes.max(axis=(1, 2), keepdims=True), axis=0) if len(
            np.unique(files["probe"])) > 1 else planes[0] / planes[0].max()
        disks[angle], rims[angle] = template(median, float(m["footprint_fraction"]), float(m["rim_px"]))
    empty = {k: {a: np.zeros(2) for a in disks} for k in ("I", "C")}
    kernels = Kernels(float(inp["log_offset"]), float(inp["log_ceiling"]), float(m["support_fraction"]), disks, rims,
                      empty, dict.fromkeys(disks, 0.0))
    path = s.layout.measure / "kernels.npz"
    draft = s.layout.measure / "draft.npz"
    kernels.save(draft)
    chunks = [(s, str(draft), c) for c in np.array_split(assets.detector, max(1, len(assets.detector) // 200))]
    parts = list((pool.map if pool else map)(_sample_chunk, chunks))
    sample = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    grid = np.linspace(0.0, 1.0, int(m["grid"]) + 1)
    record: dict[str, Any] = {"angles": {}, "window": window_check(s, assets), "probes": probe_audit(bank,
                                                                                                    assets.train_frames)}
    for angle in disks:
        here = sample["angle"] == angle
        control = here & (sample["distance"] >= float(m["control_distance_px"]))
        # Every frame contributes the same total weight to the controls, however many it has.
        kernels.visible[angle] = weighted_quantile(sample["C"][control], 1.0 / sample["per_frame"][control],
                                                   float(m["visible_control"])) if control.any() else math.inf
        entry: dict[str, Any] = {"disk_pixels": len(disks[angle]), "rim_pixels": len(rims[angle]),
                                 "samples": int(here.sum()), "controls": int(control.sum()),
                                 "visible_threshold_C": kernels.visible[angle]}
        for kind in ("I", "C"):
            kernels.grids[kind][angle] = np.quantile(sample[kind][here], grid, method="higher")
            entry[kind] = {f"p{round(100 * q)}": kernels.threshold(kind, angle, q) for q in (0.75, 0.90, 0.99)}
            half = [np.quantile(sample[kind][here][k::2], 0.9, method="higher") for k in (0, 1)]
            entry[kind]["p90_split_halves"] = [float(v) for v in half]
        record["angles"][str(angle)] = entry
    kernels.save(path)
    draft.unlink()
    record["sha256"] = sha256_file(path)
    write_json(s.layout.measure / "kernels.json", record)
    return record


def _site_chunk(job: tuple[Settings, str, str, np.ndarray]) -> pd.DataFrame:
    s, split, kernel_path, positions = job
    key = f"sites-{split}"
    if key not in _STATE:
        assets = Assets(s)
        _STATE[key] = assets.frames(split)["alpha_mrad"].to_numpy(), assets.inputs(split), assets.labels(
            split).cache, Kernels.load(Path(kernel_path))
    alphas, inputs, cache, kernels = _STATE[key]
    parts = []
    for i in positions:
        a, b = cache.array("peak_offsets")[i:i + 2]
        rc = np.rint(cache.array("peak_rc")[a:b]).astype(np.int64)
        value = kernels.at(inputs[i], int(alphas[i]), rc[:, 0], rc[:, 1])
        parts.append(pd.DataFrame(classes(kernels, np.full(len(rc), alphas[i]), value)))
    return pd.concat(parts, ignore_index=True)


def classes(kernels: Kernels, angles: np.ndarray, value: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """I, C and the frozen brightness and visibility classes at positions of the given angles.

    ``bright`` and ``brightest`` use I, ``bright_C`` the same rule with C; positions without a valid value belong to
    none and are counted by ``valid_I`` and ``valid_C``.

    .. code-block:: python

        classes(k, np.array([1]), k.at(window, 1, rows, cols))["bright"]
    """
    angles = np.asarray(angles)
    out = {k: np.asarray(value[k]) for k in ("I", "C", "valid_I", "valid_C")}
    for name, kind, q in (("bright", "I", 0.90), ("brightest", "I", 0.99), ("bright_C", "C", 0.90)):
        limit = np.array([kernels.threshold(kind, a, q) for a in kernels.disks])
        level = limit[np.searchsorted(list(kernels.disks), angles)]
        out[name] = np.nan_to_num(out[kind], nan=-np.inf) >= level
    level = np.array(list(kernels.visible.values()))[np.searchsorted(list(kernels.disks), angles)]
    out["visible"] = np.nan_to_num(out["C"], nan=-np.inf) > level
    return out


def reference_measures(s: Settings, split: str, pool: Executor | None, positions: np.ndarray | None = None
                       ) -> pd.DataFrame:
    """I, C and classes at the nearest pixel of every A8 reference of a split (in label order).

    .. code-block:: python

        reference_measures(s, "validation", pool)["visible"].mean()
    """
    path = str(s.layout.measure / "kernels.npz")
    if positions is None:
        positions = np.arange(len(Assets(s).train_frames) if split == "train" else len(Assets(s).frames(split)))
    jobs = [(s, split, path, c) for c in np.array_split(positions, max(1, len(positions) // 100))]
    return pd.concat(list((pool.map if pool else map)(_site_chunk, jobs)), ignore_index=True)


def neighbour_contamination(s: Settings, sites: pd.DataFrame, separation: np.ndarray, angles: np.ndarray,
                            edges: Sequence[float]) -> pd.DataFrame:
    """Median contrast and visible fraction of reference sites by distance to their nearest neighbor.

    A disk or rim that holds a neighbor changes C, so visibility of crowded sites is reported by separation.

    .. code-block:: python

        neighbour_contamination(s, sites, refs.separation_px, refs.alpha_mrad, [0, 3, 5, 8])
    """
    bins = np.searchsorted(np.asarray(edges, np.float64), separation, side="right") - 1
    table = sites.assign(alpha=angles, separation_from_px=np.asarray(edges, np.float64)[bins])
    return table.groupby(["alpha", "separation_from_px"], as_index=False).agg(
        sites=("C", "size"), valid=("valid_C", "sum"), median_C=("C", "median"), visible=("visible", "sum"))
