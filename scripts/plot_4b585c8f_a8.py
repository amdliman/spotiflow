"""Render the 200 Å KRuN dataPots and dataMeas triplets with their frozen A8 labels."""

from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from bragg_spotiflow.a7 import CENTER, EXPECTED_Q
from bragg_spotiflow.a8.rule import ANGLES, PEAK, UNRESOLVED
from bragg_spotiflow.config import load_config
from bragg_spotiflow.data import _plane_digest, disk_radius_px
from bragg_spotiflow.inputs import log_window

UUID = "4b585c8f-d570-4108-a22b-599b00115e0e"
PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "reports/sf-bragg-a8/4b585c8f_200A_dataPots_dataMeas_A8_adaptive.png"


def main() -> None:
    """Plot both native planes per angle and the eligible refined sites at this depth.

    Examples
    --------
    .. code-block:: bash

        python scripts/plot_4b585c8f_a8.py
    """
    cfg = load_config(PROJECT / "configs/experiment.yaml")
    runs = Path(cfg["paths"]["runs_root"])
    a8 = runs / "sf-bragg-a8-v1"
    manifest = runs / cfg["experiment_id"] / "manifest/frames.parquet"
    frames = pd.read_parquet(manifest, filters=[("uuid", "=", UUID), ("thickness_A", "=", 200)])
    counts = pd.read_parquet(a8 / "frames" / f"{UUID}.parquet", columns=["frame_id", "peaks", "unresolved"])
    frames = frames.merge(counts, on="frame_id", validate="one_to_one").sort_values("alpha_mrad")
    assert tuple(frames.alpha_mrad) == ANGLES and frames.depth_index.nunique() == 1
    depth = int(frames.depth_index.iloc[0])
    sites = pd.read_parquet(a8 / "sites" / f"{UUID}.parquet", filters=[("depth_index", "=", depth)])

    fig, axes = plt.subplots(3, 3, figsize=(12.6, 13.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.091, right=0.978, bottom=0.108, top=0.899, wspace=0.065, hspace=0.115)
    pots_norm = LogNorm(5, 125)
    offset, ceiling = cfg["inputs"]["log_offset"], cfg["inputs"]["log_ceiling"]
    styles = [(PEAK, "o", "#23d9fc", "A8 peak"), (UNRESOLVED, "D", "#ffa33b", "Unresolved")]
    for index, frame in enumerate(frames.itertuples()):
        raw, overlay, measured = axes[:, index]
        angle = frame.alpha_mrad
        with h5py.File(Path(cfg["paths"]["data_root"]) / frame.rel_path, "r") as h5:
            assert h5["thicknesses"][depth] == 200
            pots = h5["dataPots"][:, :, depth]
            meas = h5["dataMeas"][:, :, depth]
            assert pots.shape == meas.shape == (256, 256)
            assert _plane_digest(pots) == frame.pots_digest and _plane_digest(meas) == frame.meas_digest
            for name in ("qx", "qy"):
                np.testing.assert_allclose(h5[name][()].ravel(), EXPECTED_Q, atol=1e-9, rtol=0)

        # Draw in native pixel coordinates. The axis ticks report the calibrated reciprocal coordinates.
        for ax in (raw, overlay):
            pots_image = ax.imshow(pots, cmap="gray", origin="upper", interpolation="nearest", norm=pots_norm)
        # Use the off-beam percentile stretch from round2.figures.frame_view on the measured input.
        window = log_window(meas, offset, ceiling)
        rows, cols = np.ogrid[:meas.shape[0], :meas.shape[1]]
        outside = np.hypot(rows - CENTER[0], cols - CENTER[1]) > disk_radius_px(angle) + 1
        low, high = np.quantile(window[outside], (0.01, 0.998))
        display = np.clip((window - low) / (high - low), 0, 1)
        meas_image = measured.imshow(display, cmap="gray", origin="upper", interpolation="nearest", vmin=0, vmax=1)
        for ax in axes[:, index]:
            ax.set_xticks([28, 78, 128, 178, 228], labels=["−2", "−1", "0", "1", "2"])
            ax.set_yticks(ax.get_xticks(), labels=["−2", "−1", "0", "1", "2"])
            ax.tick_params(length=2.5, labelsize=8)
        raw.set_title(f"{angle} mrad", fontsize=13, pad=8)
        measured.set_xlabel(r"$q_y$ (Å⁻¹)", fontsize=10)

        eligible = sites.loc[sites[f"eligible_{angle}mrad"]]
        for (label, marker, color, title), count in zip(styles, (frame.peaks, frame.unresolved), strict=True):
            points = eligible.loc[eligible.label == label]
            assert len(points) == count
            for ax, opacity, width in ((overlay, 1, 0.75), (measured, 0.55, 0.55)):
                ax.plot(points.col, points.row, ls="none", marker=marker, mfc="none", mec=color,
                        ms=4.6, mew=width, alpha=opacity, label=title)

    for ax, title in zip(axes[:, 0], ("dataPots", "dataPots + A8", "dataMeas + A8"), strict=True):
        ax.set_ylabel(r"$q_x$ (Å⁻¹)", fontsize=10)
        ax.text(-0.21, 0.5, title, transform=ax.transAxes, ha="center", va="center",
                fontsize=12, rotation=90, weight="bold")
    fig.text(0.091, 0.958, "A8 labels on dataPots and dataMeas", fontsize=22, weight="bold")
    fig.text(0.091, 0.931, "KRuN   ·   200 Å thickness   ·   specimen 4b585c8f", fontsize=13)
    handles, titles = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, titles, loc="lower left", bbox_to_anchor=(0.084, 0.03),
               frameon=False, ncols=2, markerscale=1.7, handletextpad=0.3)
    bar = fig.colorbar(pots_image, cax=fig.add_axes((0.387, 0.054, 0.245, 0.009)),
                       orientation="horizontal", extend="both", ticks=[5, 10, 25, 50, 125])
    bar.set_ticklabels(["5", "10", "25", "50", "125"])
    bar.ax.minorticks_off()
    bar.set_label("dataPots (shared logarithmic scale)", fontsize=10, labelpad=1)
    # Each angle has its own intensity limits. The endpoints identify the off-beam percentiles.
    bar = fig.colorbar(meas_image, cax=fig.add_axes((0.691, 0.054, 0.253, 0.009)),
                       orientation="horizontal", ticks=[0, 1], extend="both")
    bar.set_ticklabels(["1st percentile", "99.8th percentile"])
    bar.set_label("dataMeas (off-beam log contrast, per angle)", fontsize=10, labelpad=1)
    fig.savefig(OUTPUT, dpi=230, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
