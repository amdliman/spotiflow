"""Blind review panels for the PI: numbered crops without any hint of their class, and a separate answer key.

Balanced over agreements (TP), extra detections (FP), missed references (FN), random controls and lattice-supported
sites listed by neither A7 nor the detector, and over the three angles. The sample depends only on the evidence table
and a fixed seed.

.. code-block:: python

    write_review(s, val, "E2-s0-e007", out)     # out/review/panels_*.png, out/review/response.csv, out/review_key/
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from bragg_spotiflow.config import write_json
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.model import stream_seed
from bragg_spotiflow.round2.settings import Settings
from bragg_spotiflow.train import SplitData

CLASSES = {"TP": "agreement", "FP": "extra detection", "FN": "missed reference", "control_FP": "random control",
           "lattice_only": "lattice site listed by neither"}
QUESTION = "Is there a Bragg disk centered at the cross? yes / no / cannot tell"


def sample_sites(evidence: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` sites balanced over class x angle, in random order; every row is one panel.

    .. code-block:: python

        sample_sites(evidence, 60, 0)["event"].value_counts()
    """
    rng = np.random.default_rng(seed)
    cells = [evidence[(evidence["event"] == k) & (evidence["alpha_mrad"] == a)] for k in CLASSES
             for a in sorted(evidence["alpha_mrad"].unique())]
    order = [c.iloc[rng.permutation(len(c))[:n]] for c in cells]
    # Round robin over the cells, so a short cell is filled up from the others.
    picks = [c.iloc[[i]] for i in range(n) for c in order if i < len(c)][:n]
    return pd.concat(picks).iloc[rng.permutation(len(picks))].reset_index(drop=True)


def write_review(s: Settings, val: SplitData, cid: str, out: Path) -> dict[str, int]:
    """Write numbered panel pages, an empty response sheet and, in another folder, the answer key.

    .. code-block:: python

        write_review(s, val, "E2-s0-e007", s.layout.report_dir)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size = int(s.r2["audit"]["review_crop_px"])
    columns = ["frame", "event", "row", "col", "alpha_mrad", "thickness_A", "z", "visibility", "lattice_support",
               "rejected_px", "rejected_z", "diagnosis"]
    e = pd.read_parquet(s.layout.audit / cid / "evidence.parquet", columns=columns)
    pick = sample_sites(e, int(s.r2["audit"]["review_panels"]), stream_seed("round2-review", 0, cid))
    pick.insert(0, "panel", np.arange(1, len(pick) + 1))
    sheet, key = out / "review", out / "review_key"
    for d in (sheet, key):
        d.mkdir(parents=True, exist_ok=True)
    for old in sheet.glob("panels_*.png"):
        old.unlink()
    per_page = 10
    for page, start in enumerate(range(0, len(pick), per_page), 1):
        rows = pick.iloc[start:start + per_page]
        fig, axes = plt.subplots(4, 5, figsize=(12.5, 11), constrained_layout=True)
        for ax in axes.flat:
            ax.axis("off")
        for k, r in enumerate(rows.itertuples()):
            f = val.frames.iloc[int(r.frame)]
            with h5py.File(Path(s.v2["paths"]["data_root"]) / f["rel_path"], "r") as h:
                pots = np.log1p(np.maximum(h["dataPots"][:, :, int(f["depth_index"])], 0))
            images = (np.asarray(val.inputs[int(r.frame)]), pots)
            yy, xx = np.mgrid[:256, :256]
            away = np.hypot(yy - 128, xx - 128) > disk_radius_px(int(r.alpha_mrad)) + 1
            for j, (image, name) in enumerate(zip(images, ("CBED", "potential"), strict=True)):
                ax = axes[2 * (k // 5) + j, k % 5]
                # The crop's own display window (without the direct beam); no symbol shows the site's list.
                near = away & (np.abs(yy - r.row) <= size / 2) & (np.abs(xx - r.col) <= size / 2)
                lo, hi = np.quantile(image[near], (0.01, 0.998))
                ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
                ax.set_xlim(r.col - size / 2, r.col + size / 2)
                ax.set_ylim(r.row + size / 2, r.row - size / 2)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ax.plot([r.col + 4 * dx, r.col + 8 * dx], [r.row + 4 * dy, r.row + 8 * dy], color="#f2a600", lw=1.2)
                ax.set_title(f"#{r.panel} {name}, {r.alpha_mrad} mrad, {r.thickness_A} Å", fontsize=8.5)
        fig.suptitle(QUESTION, x=0.01, ha="left", fontsize=10)
        fig.savefig(sheet / f"panels_{page:02d}.png", dpi=120, facecolor="white")
        plt.close(fig)
    pick[["panel"]].assign(answer="", comment="").to_csv(sheet / "response.csv", index=False)
    pick.assign(site_class=pick["event"].map(CLASSES), frame_id=val.frames["frame_id"].to_numpy()[
        pick["frame"].to_numpy()]).to_csv(key / "answer_key.csv", index=False)
    write_json(key / "key.json", {"model": cid, "question": QUESTION, "classes": CLASSES, "panels": len(pick)})
    return pick["event"].value_counts().to_dict()
