"""Stability of the A8 sites under leaving one potential map out, and the protected sites of the extra penalty.

For every detector-training triplet the fixed A8 sites are scored on the three single-angle maps, and the unchanged A8
rule runs again on each mean of two maps. Nothing here changes a label, a mask or a match: the two-map sites only widen
the region in which a detection may not receive an extra penalty.

.. code-block:: python

    build_stability(s, pool)
    accepted, unresolved = Protected.load(s).sites(position, 2.0)
"""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.a8 import settings as A8
from bragg_spotiflow.a8.cohort import read_potential
from bragg_spotiflow.a8.rule import ANGLES, PEAK, UNRESOLVED, eligible_sites, label_mean, score_at, smooth
from bragg_spotiflow.a8.scoring import associate
from bragg_spotiflow.config import write_json
from bragg_spotiflow.data import _plane_digest
from bragg_spotiflow.round4.data import triplet_positions
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.settings import Settings

PAIRS = tuple(itertools.combinations(range(3), 2))
RUNS = tuple(f"{ANGLES[a]}+{ANGLES[b]}" for a, b in PAIRS)


def two_map_mean(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Mean of two planes: float64 sum, halved, then float32 (the three-map builder of A8 is left alone).

    .. code-block:: python

        two_map_mean(pots_1mrad, pots_2mrad).dtype        # float32
    """
    return np.ascontiguousarray(((first.astype(np.float64) + second) / 2).astype(np.float32))


def read_planes(s: Settings, rows: pd.DataFrame) -> dict[int, list[np.ndarray]]:
    """The three potential planes of every slice of one specimen by depth, checked against the manifest digests."""
    root = Path(s.v2["paths"]["data_root"])
    stacks = {rel: read_potential(root / rel)["pots"] for rel in rows["rel_path"].unique()}
    out: dict[int, list[np.ndarray]] = {}
    for depth, part in rows.sort_values("alpha_mrad").groupby("depth_index"):
        if tuple(part["alpha_mrad"]) != ANGLES:
            raise ValueError(f"{part['uuid'].iloc[0]} depth {depth}: incomplete triplet")
        planes = []
        for row in part.itertuples():
            plane = np.ascontiguousarray(stacks[row.rel_path][:, :, int(depth)])
            if _plane_digest(plane) != row.pots_digest:
                raise ValueError(f"{row.frame_id}: dataPots differs from the manifest")
            planes.append(plane)
        out[int(depth)] = planes
    return out


def slice_stability(planes: Sequence[np.ndarray], sites: pd.DataFrame, rule: Any, radii: Sequence[float]
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores and two-map outcomes of the A8 sites of one slice, and the sites found on the two-map means.

    ``state_<run>_<radius>`` is 2 (accepted), 1 (unresolved) or 0 (no listed site within the radius, one-to-one).

    .. code-block:: python

        table, found = slice_stability(planes, a8_sites, rule, (2.0, 1.0))
    """
    rc = sites[["row", "col"]].to_numpy(np.float64)
    table = sites.reset_index(drop=True).copy()
    for angle, plane in zip(ANGLES, planes, strict=True):
        table[f"z_{angle}"] = score_at(plane, rc[:, 0], rc[:, 1]).astype(np.float32)
    found = []
    for (a, b), run in zip(PAIRS, RUNS, strict=True):
        new = label_mean(two_map_mean(planes[a], planes[b]), rule)
        new = new[new["label"] > 0].reset_index(drop=True)
        points, label = new[["row", "col"]].to_numpy(np.float64), new["label"].to_numpy()
        for radius in radii:
            partner, distance, ambiguous = associate(rc, points, float(radius))
            state = np.where(partner >= 0, label[partner] if len(label) else 0, 0)
            table[f"state_{run}_{radius:g}"] = state.astype(np.int8)
            if radius == radii[0]:
                table[f"moved_{run}"] = distance.astype(np.float32)
                table[f"ambiguous_{run}"] = ambiguous
        found.append(new[["row", "col", "z", "label"]].assign(run=run))
    return table, pd.concat(found, ignore_index=True)


def _specimen(job: tuple[Settings, pd.DataFrame, str]) -> str:
    s, rows, folder = job
    uuid = rows["uuid"].iloc[0]
    out = Path(folder) / f"{uuid}.npz"
    if out.is_file():
        return str(out)
    rule, radii = A8.load_settings().a8["rule"], [float(r) for r in s.r5["stability"]["radii_px"]]
    sites = pd.read_parquet(s.a8_root / "sites" / f"{uuid}.parquet",
                            columns=["depth_index", "site", "row", "col", "z", "label",
                                     *(f"eligible_{a}mrad" for a in ANGLES)])
    tables, unions = [], []
    for depth, planes in read_planes(s, rows).items():
        own = sites[(sites["depth_index"] == depth) & (sites["label"] > 0)]
        table, found = slice_stability(planes, own.drop(columns="depth_index"), rule, radii)
        tables.append(table.assign(depth_index=depth))
        both = pd.concat([own[["row", "col", "label"]], found[["row", "col", "label"]]], ignore_index=True)
        unions.append(both.drop_duplicates().assign(depth_index=depth))
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    merged, union = pd.concat(tables, ignore_index=True), pd.concat(unions, ignore_index=True)
    np.savez(tmp, **{f"t_{c}": merged[c].to_numpy() for c in merged},
             **{f"u_{c}": union[c].to_numpy() for c in union})
    tmp.replace(out)
    return str(out)


def _load(path: str | Path, prefix: str) -> pd.DataFrame:
    with np.load(path) as z:
        return pd.DataFrame({k[2:]: z[k] for k in z.files if k.startswith(prefix)})


def transition_table(sites: pd.DataFrame, radii: Sequence[float], z_edges: Sequence[float]) -> pd.DataFrame:
    """Sites of each A8 class by their outcome on the two-map means, per z band, with the denominators.

    ``all_accepted`` counts accepted sites that stay accepted on all three two-map means: an intersection over the same
    site IDs, not a difference of totals.

    .. code-block:: python

        transition_table(sites, (2.0, 1.0), [5, 7, 10]).query("label == 2")
    """
    band = np.searchsorted(np.asarray(z_edges, np.float64), sites["z"].to_numpy(), side="right")
    names = [f"<{z_edges[0]:g}", *(f"{a:g}-{b:g}" for a, b in itertools.pairwise(z_edges)), f">={z_edges[-1]:g}"]
    rows = []
    for radius in radii:
        states = sites[[f"state_{run}_{radius:g}" for run in RUNS]].to_numpy()
        base = pd.DataFrame({"label": sites["label"].to_numpy(), "z_band": np.asarray(names, object)[band], "sites": 1,
                             "all_accepted": (states == PEAK).all(axis=1), "any_absent": (states == 0).any(axis=1),
                             "any_not_accepted": (states != PEAK).any(axis=1)})
        for k, run in enumerate(RUNS):
            for code, name in ((PEAK, "accepted"), (UNRESOLVED, "unresolved"), (0, "absent")):
                base[f"{run}_{name}"] = states[:, k] == code
        rows.append(base.groupby(["label", "z_band"], as_index=False).sum().assign(radius_px=radius))
    return pd.concat(rows, ignore_index=True)


@dataclass
class Protected:
    """Union of original and two-map sites of every detector-training slice; sites of a frame follow its geometry.

    .. code-block:: python

        accepted, unresolved = Protected.load(s).sites(12, 4.0)
    """

    slice_of: np.ndarray
    offsets: np.ndarray
    rc: np.ndarray
    label: np.ndarray

    @classmethod
    def load(cls, s: Settings) -> Protected:
        folder = s.layout.stability
        return cls(*(np.load(folder / f"protected_{k}.npy", mmap_mode="r") for k in ("slice", "offsets", "rc",
                                                                                     "label")))

    def sites(self, position: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """Accepted and unresolved protected centers ``(n, 2)`` of the training frame at ``position``."""
        k = int(self.slice_of[position])
        if k < 0:
            raise ValueError(f"training frame {position} has no stability record")
        rc = np.asarray(self.rc[self.offsets[k]:self.offsets[k + 1]], np.float64)
        label = np.asarray(self.label[self.offsets[k]:self.offsets[k + 1]])
        keep = eligible_sites(rc[:, 0], rc[:, 1], alpha)
        return rc[keep & (label == PEAK)], rc[keep & (label == UNRESOLVED)]


def build_stability(s: Settings, pool: Executor | None) -> dict[str, Any]:
    """Run the audit over all detector-training specimens; finished specimens are kept on a restart.

    .. code-block:: python

        build_stability(s, pool)["triplets"]
    """
    assets, folder = Assets(s), s.layout.stability
    parts = folder / "specimens"
    parts.mkdir(parents=True, exist_ok=True)
    frames = assets.train_frames
    use = frames.iloc[assets.detector]
    jobs = [(s, part, str(parts)) for _, part in use.groupby("uuid", sort=True)]
    paths = list((pool.map if pool else map)(_specimen, jobs))
    slices, transitions, families, chunks = {}, [], [], []
    count = 0
    offsets = [0]
    lookup = use.drop_duplicates(["uuid", "depth_index"]).set_index(["uuid", "depth_index"])
    radii, edges = [float(r) for r in s.r5["stability"]["radii_px"]], s.r5["evaluation"]["z_edges"]
    fixed = []
    for path in paths:
        uuid, table, union = Path(path).stem, _load(path, "t_"), _load(path, "u_")
        for depth, part in union.groupby("depth_index", sort=True):
            slices[uuid, int(depth)] = count
            count += 1
            offsets.append(offsets[-1] + len(part))
            chunks.append(part[["row", "col", "label"]].to_numpy(np.float64))
        for angle in ANGLES:
            own = table[table[f"eligible_{angle}mrad"]]
            thickness = lookup["thickness_A"].reindex(pd.MultiIndex.from_arrays(
                [np.full(len(own), uuid), own["depth_index"]])).to_numpy()
            transitions.append(transition_table(own, radii, edges).assign(alpha=angle))
            peaks = own["label"].to_numpy() == PEAK
            stable = (own[[f"state_{r}_{radii[0]:g}" for r in RUNS]].to_numpy() == PEAK).all(axis=1)
            families.append(pd.DataFrame({"thickness_A": thickness[peaks], "accepted": 1, "stable": stable[peaks]})
                            .groupby("thickness_A", as_index=False).sum()
                            .assign(alpha=angle, family_id=lookup["family_id"].loc[uuid].iloc[0]))
            for map_angle in ANGLES:
                z = own.loc[peaks, f"z_{map_angle}"].to_numpy()
                fixed.append({"alpha": angle, "map_mrad": map_angle, "sites": len(z),
                              "z_at_least_5": int((z >= 5).sum()), "z_3_to_5": int(((z >= 3) & (z < 5)).sum()),
                              "z_below_3": int((z < 3).sum())})
    # A slice without any site still needs its empty record.
    for key in lookup.index:
        if key not in slices:
            slices[key] = count
            count += 1
            offsets.append(offsets[-1])
    rc = np.concatenate(chunks) if chunks else np.empty((0, 3))
    slice_of = np.full(len(frames), -1, np.int64)
    slice_of[assets.detector] = [slices[u, int(d)] for u, d in zip(use["uuid"], use["depth_index"], strict=True)]
    for name, value in (("slice", slice_of), ("offsets", np.asarray(offsets)), ("rc", rc[:, :2].astype(np.float32)),
                        ("label", rc[:, 2].astype(np.int8))):
        np.save(folder / f"protected_{name}.npy", value)
    keys = ["radius_px", "alpha", "label", "z_band"]
    pd.concat(transitions).groupby(keys, as_index=False).sum().to_csv(folder / "transitions.csv", index=False)
    pd.concat(families).groupby(["family_id", "alpha", "thickness_A"], as_index=False).sum().to_csv(
        folder / "families.csv", index=False)
    pd.DataFrame(fixed).groupby(["alpha", "map_mrad"], as_index=False).sum().to_csv(folder / "fixed_scores.csv",
                                                                                   index=False)
    record = {"specimens": len(paths), "triplets": len(lookup), "runs": list(RUNS), "radii_px": radii,
              "protected_sites": len(rc), "frames": len(use),
              "rule": "A8 unchanged; two-map means float64 to float32; association one-to-one, shortest first"}
    write_json(folder / "stability.json", record)
    return record


def local_scores(planes: Sequence[np.ndarray], points: np.ndarray, radius: float) -> np.ndarray:
    """Best A8 score within ``radius`` px of each point on every plane: ``(n, planes)``.

    The highest smoothed pixel of the disk is scored, so a feature without a listed candidate is still measured.

    .. code-block:: python

        local_scores([plane], np.array([[60.2, 70.9]]), 2.0)
    """
    reach = math.ceil(radius) + 1
    offsets = np.argwhere(np.ones((2 * reach + 1,) * 2, bool)) - reach
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    out = np.zeros((len(pts), len(planes)))
    if not len(pts):
        return out
    near = np.rint(pts).astype(np.int64)[:, None] + offsets
    inside = (np.hypot(*(near - pts[:, None]).transpose(2, 0, 1)) <= radius) & ((near >= 0) & (near < 256)).all(axis=2)
    near = np.clip(near, 0, 255)
    for k, plane in enumerate(planes):
        value = np.where(inside, smooth(plane)[near[..., 0], near[..., 1]], -np.inf)
        best = near[np.arange(len(pts)), value.argmax(axis=1)]
        out[:, k] = score_at(plane, best[:, 0].astype(np.float64), best[:, 1].astype(np.float64))
    return out


def panel_triplets(s: Settings, assets: Assets) -> np.ndarray:
    """The fixed audit panel: up to ``triplets_per_family`` slices per detector family over the thickness bands.

    Within a family the slices are ordered by hash and taken from the three bands in turn. Returns positions in the
    training split, ascending.

    .. code-block:: python

        len(panel_triplets(s, assets)) // 3        # at most 4 x 598 triplets
    """
    from bragg_spotiflow.model import stream_seed
    from bragg_spotiflow.round4.scoring import thickness_band

    cfg = s.r5["gate"]
    use = assets.train_frames.iloc[assets.detector]
    triplets = assets.detector[triplet_positions(use, s.r5["angles"])]
    first = assets.train_frames.iloc[triplets[:, 0]]
    table = pd.DataFrame({"family": first["family_id"].to_numpy(), "row": np.arange(len(triplets)),
                          "band": thickness_band(first["thickness_A"].to_numpy(),
                                                 s.r5["evaluation"]["thickness_bands_A"]),
                          "key": [stream_seed(cfg["text"], 0, u, d) for u, d in zip(first["uuid"], first["depth_index"],
                                                                                    strict=True)]})
    table = table.sort_values(["family", "band", "key"])
    table["turn"] = table.groupby(["family", "band"]).cumcount()
    table = table.sort_values(["family", "turn", "key"])
    chosen = table[table.groupby("family").cumcount() < int(cfg["triplets_per_family"])]["row"].to_numpy()
    return np.sort(triplets[chosen].ravel())
