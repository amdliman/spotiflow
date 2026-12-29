"""Do the noisiest training centers of the denoising arms look like the centers from which inference starts?

Only accepted centers of detector-training frames are read; nothing is written. A material difference was declared
before the first run: a cell of an 8 x 8 grid more than 10% from uniform, edge mass (8 px) more than 10%, or median
nearest-neighbor spacing more than 5% from that of the inference starts. The last block shows how often a noisy center
is still closest to its own site at the levels of two time schedules.

.. code-block:: bash

    PYTHONPATH=src python reports/sf-bragg-roundb/evidence/start_distribution.py 100      # frames per view and angle
"""

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from bragg_spotiflow.a8.training_cache import LabelCache
from bragg_spotiflow.round7.census import ANGLES
from bragg_spotiflow.round7.settings import KINDS
from bragg_spotiflow.roundb import diffusion as D
from bragg_spotiflow.roundb.settings import load_roundb

QUERIES, CELLS, EDGE = 2000, 8, 8.0


def describe(centers: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Counts per cell, share within ``EDGE`` px of the border and median nearest-neighbor spacing of one frame.

    .. code-block:: python

        describe(np.random.rand(2000, 2) * 255)[1]        # about 0.12
    """
    cells = np.histogram2d(*centers.T, bins=CELLS, range=[[0, D.LAST]] * 2)[0]
    edge = float((np.minimum(centers, D.LAST - centers).min(axis=1) < EDGE).mean())
    return cells, edge, float(np.median(cKDTree(centers).query(centers, 2)[0][:, 1]))


def group(job: tuple[str, int, list[np.ndarray], float]) -> dict[str, object]:
    """Terminal training samples against inference starts for the frames of one view and angle.

    .. code-block:: python

        group(("U", 1, frames, 64.0))["edge"]
    """
    kind, angle, frames, top = job
    torch.set_num_threads(1)
    p, g = D.Process("pixel", (1.0, top), 2.0), torch.Generator().manual_seed(angle)
    clean = D.padded_slots([torch.from_numpy(f) for f in frames], QUERIES, g)
    last = p.noisy(clean, torch.ones(len(clean)), torch.randn(clean.shape, generator=g)).numpy()
    start = D.start_centers(p, QUERIES, range(len(frames)), "start-check", angle).numpy()
    row: dict[str, object] = {"kind": kind, "angle": angle, "top": top, "real": np.mean([len(f) for f in frames])}
    for name, x in (("train", last), ("start", start)):
        cells, edge, spacing = zip(*map(describe, x), strict=True)
        density = np.sum(cells, axis=0) * CELLS**2 / x[..., 0].size
        row |= {f"{name}_cell": float(np.abs(density - 1).max()), f"{name}_edge": float(np.mean(edge)),
                f"{name}_spacing": float(np.mean(spacing))}
    return row


def main(per_group: int) -> None:
    """Print one row per view, angle and largest noise, the 1D check and the share of centers that keep their site.

    .. code-block:: python

        main(100)
    """
    b = load_roundb()
    frames = pd.read_parquet(b.a.layout.manifest / "train.parquet", columns=["kind", "alpha_mrad"])
    cache = LabelCache(b.a.layout.root / "cache" / "train")
    offsets, sites = np.asarray(cache.array("peak_offsets")), cache.array("peak_rc")
    rng, chosen = np.random.default_rng(0), {}
    for kind, angle in itertools.product(KINDS, ANGLES):
        at = np.flatnonzero((frames["kind"] == kind) & (frames["alpha_mrad"] == angle))
        chosen[kind, angle] = [np.array(sites[offsets[i]:offsets[i + 1]], np.float32)
                               for i in np.sort(rng.choice(at, per_group, replace=False))]
    jobs = [(k, a, f, top) for top in (64.0, 128.0) for (k, a), f in chosen.items()]
    with ProcessPoolExecutor(6) as pool:
        t = pd.DataFrame(pool.map(group, jobs))
    t["edge_change"] = t["train_edge"] / t["start_edge"] - 1
    t["spacing_change"] = t["train_spacing"] / t["start_spacing"] - 1
    t["material"] = (t["train_cell"] > 0.10) | (t["edge_change"].abs() > 0.10) | (t["spacing_change"].abs() > 0.05)
    print(t.round(3).to_string(index=False))
    noise = torch.randn(1_000_000, generator=torch.Generator().manual_seed(0)) * 64
    print("share below 64 px after reflected noise of 64 px:", {c: round(float((D.reflect(c + noise) < 64).float(
        ).mean()), 3) for c in (32.0, 127.5)}, "uniform:", round(64 / 255, 3))
    p = D.Process("pixel", (1.0, 64.0), 2.0)
    every = [f for v in chosen.values() for f in v[:20]]
    kept = D.identity_kept(every, p, [1.0, 2 / 3, 1 / 2, 1 / 3, 0.0])
    print("noise in px -> share of noisy sites still closest to their own site:",
          {round(float(p.level(torch.tensor(k))[1]), 1): round(v, 3) for k, v in kept.items()})


if __name__ == "__main__":
    main(int(sys.argv[1]))
