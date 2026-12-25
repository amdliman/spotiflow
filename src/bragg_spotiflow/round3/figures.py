"""Static figures (PNG) of the Round 3 report folder, drawn only from the exported tables and example folders.

E4, E5 and E6 keep one hue everywhere and FCU-Net is drawn in dark ink. The two seeds of an arm share its hue; seed 1
is the thinner line. Every figure has its numbers in ``tables/``.

.. code-block:: python

    make_figures(package, pool)       # package/figures/*.png and examples/*/overview.png
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"E4": "#257de0", "E5": "#f47230", "E6": "#00b894", "FCU-Net": INK}
STAGES = {"found": ("#257de0", "found"), "below_cutoff": ("#84b9f3", "below the threshold"),
          "suppressed_by_nms": ("#f47230", "removed by NMS"), "matched_elsewhere": ("#f2a600", "claimed by a neighbor"),
          "moved_by_refinement": ("#ee7fac", "moved out by refinement"),
          "no_raw_maximum": ("#b4b4b4", "no raw maximum")}
MARKER = {"TP": ("o", "#00b894"), "FP": ("x", "#ec4647"), "FN": ("s", "#f2a600"), "ignored": (".", "#b4b4b4")}
STYLE = {"font.size": 9, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT,
         "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
         "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 10,
         "axes.titlelocation": "left", "figure.facecolor": "white", "savefig.facecolor": "white",
         "legend.frameon": False, "lines.solid_capstyle": "round", "axes.linewidth": 0.8}


def system_of(pipeline: str) -> tuple[str, int]:
    """Entity and seed of a pipeline or fit name.

    .. code-block:: python

        system_of("E5-s1@nms2"), system_of("FCUNet-height@nms2")    # ('E5', 1), ('FCU-Net', 0)
    """
    return ("FCU-Net", 0) if pipeline.startswith("FCUNet") else (pipeline[:2], int(pipeline.split("-s")[1][0]))


def _label(pipeline: str) -> str:
    entity, seed = system_of(pipeline)
    return entity if entity == "FCU-Net" else f"{entity} seed {seed}"


def _line(ax: Any, x: Any, y: Any, pipeline: str, **extra: Any) -> None:
    entity, seed = system_of(pipeline)
    ax.plot(x, y, color=COLOR[entity], lw=2.0 if seed == 0 else 1.1, label=_label(pipeline), **extra)


def _legend(fig: Any, ax: Any, columns: int = 7) -> None:
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=columns, bbox_to_anchor=(0.5, 0.0))


def training_curves(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Validation panel metrics and losses per epoch for the six fits.

    .. code-block:: python

        training_curves(read, package / "figures" / "training_curves.png")
    """
    h = t("training_curves")
    panels = [("val_ap", "Count AP, validation panel"), ("val_weak_recall", "Weak-quarter recall at 50 FP per frame"),
              ("val_base", "Validation loss without weights"), ("val_strength", "Validation strength loss"),
              ("train_base", "Training loss without weights"), ("val_fp_per_frame", "FP per frame at that threshold")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, (column, title) in zip(axes.flat, panels, strict=True):
        for fit, g in h.groupby("fit"):
            g = g.dropna(subset=[column])
            _line(ax, g["epoch"], g[column], fit, marker="o", ms=3)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _legend(fig, axes[0, 0], 6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def gradients(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Share of the positive-logit gradient by strength quarter, and size of the weighting change per arm.

    .. code-block:: python

        gradients(read, out)
    """
    regions, batches = t("gradient_regions"), t("gradients")
    names = {"q1_strongest": "strongest", "q2": "2nd", "q3": "3rd", "q4_weakest": "weakest"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for arm, g in regions[regions["region"].isin(names)].groupby("arm"):
        change = g.groupby("region")[["logit_gradient_base", "logit_gradient_new"]].sum().loc[list(names)]
        left.plot(range(4), change["logit_gradient_new"] / change["logit_gradient_base"], color=COLOR[arm], lw=2,
                  marker="o", ms=6, label=arm)
    left.set_xticks(range(4), names.values())
    left.set_xlabel("strength quarter of the nearest peak")
    left.set_title("Logit gradient relative to the unweighted loss")
    left.legend()
    ratio = batches[batches["arm"] != "E4"]
    for k, (arm, g) in enumerate(ratio.groupby("arm")):
        right.plot(np.full(len(g), k) + np.linspace(-0.12, 0.12, len(g)), 100 * g["change_over_total"], "o",
                   color=COLOR[arm], ms=6)
        right.hlines(100 * g["change_over_total"].median(), k - 0.25, k + 0.25, color=INK, lw=1.5)
    right.set_xticks(range(ratio["arm"].nunique()), sorted(ratio["arm"].unique()))
    right.set_xlim(-0.6, ratio["arm"].nunique() - 0.4)
    right.set_ylim(0)
    right.set_ylabel("% of the total gradient")
    right.set_xlabel("dot: calibration batch, line: median")
    right.set_title("Gradient change through the weights")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def pair_resolution(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Fraction of ideal two-peak targets that keep both peaks, by separation, for both directions.

    .. code-block:: python

        pair_resolution(read, out)
    """
    s = t("diagnosis_synthetic").groupby(["direction_deg", "separation_px"], as_index=False)[
        ["two_raw_maxima", "both_nms_2", "both_nms_3"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, (direction, g) in zip(axes, s.groupby("direction_deg"), strict=True):
        for column, color, width, name in (("two_raw_maxima", INK, 3.4, "two raw maxima"),
                                           ("both_nms_2", "#257de0", 1.6, "both after 2 px NMS"),
                                           ("both_nms_3", "#f47230", 2.0, "both after 3 px NMS")):
            ax.plot(g["separation_px"], 100 * g[column], color=color, lw=width, marker="o", ms=4, label=name)
        ax.set_title(f"Ideal target, pair direction {direction:g}°")
        ax.set_xlabel("center separation (px)")
    axes[0].set_ylabel("% of subpixel phases")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def missed_by_stage(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Where the weak-quarter peaks of the test split are lost, per pipeline and angle.

    .. code-block:: python

        missed_by_stage(read, out)
    """
    s = t("test_missed_by_stage")
    s = s[s["subset"] == "weak"]
    names, angles = list(dict.fromkeys(s["pipeline"])), sorted(s["alpha_mrad"].unique())
    fig, axes = plt.subplots(1, len(angles), figsize=(12, 0.42 * len(names) + 1.7), sharey=True)
    for ax, a in zip(np.atleast_1d(axes), angles, strict=True):
        g = s[s["alpha_mrad"] == a].set_index("pipeline").loc[names]
        left = np.zeros(len(names))
        for column, (color, label) in STAGES.items():
            width = 100 * g[column].to_numpy() / g["references"].to_numpy()
            ax.barh(range(len(names)), width, left=left, color=color, height=0.55, edgecolor="white", lw=1.2,
                    label=label)
            left += width
        ax.set_title(f"{a:g} mrad")
        ax.set_xlabel("% of weak-quarter A8 peaks")
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(range(len(names)), names)
    np.atleast_1d(axes)[0].invert_yaxis()
    _legend(fig, np.atleast_1d(axes)[0], 6)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def validation_settings(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Weak recall at the primary mark and count AP of every validated setting; chosen settings carry a ring.

    .. code-block:: python

        validation_settings(read, out)
    """
    s = t("validation_settings")
    s = s[s["fp_mark"] == 50].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.27 * len(s) + 1.2), sharey=True)
    for ax, (column, title) in zip(axes, (("weak_recall", "Weak-quarter recall at ≤ 50 FP per frame"),
                                          ("ap", "Count AP")), strict=True):
        for i, r in s.iterrows():
            ax.plot(r[column], i, "o", color=COLOR[system_of(r["pipeline"])[0]], ms=8)
            if r["selected"]:
                ax.plot(r[column], i, "o", mfc="none", mec=INK, ms=13, mew=1.4)
        ax.set_title(title)
    axes[0].set_yticks(range(len(s)), s["pipeline"])
    axes[0].invert_yaxis()
    fig.text(0.99, 0.01, "ring: chosen on validation", ha="right", color=SOFT)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def test_curves(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Precision against recall, and recall against FP per frame with the frozen operating points, on test.

    .. code-block:: python

        test_curves(read, out)
    """
    curves, points = t("test_curves"), t("test_operating_points")
    points = points[points["fp_mark"] == 50].set_index("pipeline")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
    for name, g in curves.groupby("pipeline", sort=False):
        shown = g[g["fp_per_frame"] <= 150]
        _line(axes[0], g["recall"], g["precision"], name)
        for ax, column in ((axes[1], "weak_recall"), (axes[2], "recall")):
            _line(ax, shown["fp_per_frame"], shown[column], name)
            ax.plot(points.loc[name, "fp_per_frame"], points.loc[name, column], "o", ms=8, mec="white", mew=1.5,
                    color=COLOR[system_of(name)[0]])
    axes[0].set(title="Precision and recall, all A8 peaks", xlabel="recall", ylabel="precision", xlim=(0, None),
                ylim=(0, 1.02))
    axes[1].set(title="Weak-quarter recall", xlabel="counted FP per frame", ylim=(0, None))
    axes[2].set(title="Recall of all A8 peaks", xlabel="counted FP per frame", ylim=(0, None))
    fig.text(0.99, 0.09, "dot: threshold frozen on validation (≤ 50 FP per frame)", ha="right", color=SOFT)
    _legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def contrast_intervals(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Paired differences with 95% family-bootstrap intervals; small dots are the single seeds.

    .. code-block:: python

        contrast_intervals(read, out)
    """
    c = t("contrasts")
    c = c[c["matching_px"] == 2.0]
    metrics = [("weak_recall", 100, "Weak-quarter recall (points)"), ("ap", 100, "Count AP (points)"),
               ("pair_recall", 100, "Close pairs, both found (points)"), ("fp_per_frame", 1, "Counted FP per frame")]
    names = list(dict.fromkeys(c["contrast"]))
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.5 * len(names) + 1.5), sharey=True)
    for ax, (metric, scale, title) in zip(axes, metrics, strict=True):
        g = c[c["metric"] == metric].set_index("contrast").loc[names]
        ax.axvline(0, color=SOFT, lw=1)
        for i, (_, r) in enumerate(g.iterrows()):
            ax.plot([scale * r["low"], scale * r["high"]], [i, i], color=INK, lw=2)
            ax.plot(scale * r["difference"], i, "o", color=INK, ms=8, mec="white", mew=1.5)
            ax.plot([scale * r[k] for k in g.columns if k.startswith("difference_seed")], [i + 0.22] * sum(
                k.startswith("difference_seed") for k in g.columns), "o", color="#6aabf1", ms=4)
        ax.set_title(title)
    axes[0].set_yticks(range(len(names)), [n.replace("primary", "Spotiflow - FCU-Net").replace("-E", " - E")
                                           for n in names])
    axes[0].set_ylim(len(names) - 0.4, -0.6)
    fig.text(0.99, 0.01, "black: seed mean and paired 95% interval over families; blue: single seeds", ha="right",
             color=SOFT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def strata_panels(t: Callable[[str], pd.DataFrame], out: Path, groups: dict[str, str], alpha: int,
                  metric: str = "recall", label: str = "recall (%)") -> None:
    """Recall of both sides (top) and paired difference with interval (bottom) of the primary contrast per group.

    .. code-block:: python

        strata_panels(read, out, {"radius_px": "Distance from the beam (px)"}, alpha=0)
    """
    s = t("strata")
    s = s[(s["contrast"] == "primary") & (s["alpha"] == alpha)]
    arm = str(t("selection_spotiflow")["arm"].iloc[0])
    fig, axes = plt.subplots(2, len(groups), figsize=(3.3 * len(groups), 5.4), sharey="row", squeeze=False,
                             height_ratios=[1.25, 1])
    for (top, low), (group, title) in zip(axes.T, groups.items(), strict=True):
        g = s[s["group"] == group]
        # Levels keep their numeric order where they have one.
        key = pd.to_numeric(g["level"].astype(str).str.extract(r"^(?:>=)?([\d.]+)")[0])
        g = g.assign(key=key).sort_values(["key", "level"])
        x = np.arange(len(g))
        for side, name, shift in (("a", arm, -0.12), ("b", "FCU-Net", 0.12)):
            top.plot(x + shift, 100 * g[f"{metric}_{side}"], "o", color=COLOR[name], ms=8, mec="white", mew=1.2,
                     label=name)
        low.axhline(0, color=SOFT, lw=1)
        low.vlines(x, 100 * g[f"{metric}_low"], 100 * g[f"{metric}_high"], color=INK, lw=2)
        low.plot(x, 100 * g[f"{metric}_difference"], "o", color=INK, ms=6, mec="white", mew=1)
        for ax in (top, low):
            ax.set_xticks(x, g["level"].astype(str), rotation=0 if len(g) < 6 else 60, fontsize=8)
            ax.set_xlim(-0.6, len(g) - 0.4)
            ax.grid(axis="x", visible=False)
        top.set_title(title)
    axes[0, 0].set_ylabel(label)
    axes[1, 0].set_ylabel(f"{arm} - FCU-Net (points)")
    _legend(fig, axes[0, 0])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def timing(t: Callable[[str], pd.DataFrame], out: Path) -> None:
    """Seconds per frame of both systems on the same GPU, split into network and decoding.

    .. code-block:: python

        timing(read, out)
    """
    s = t("timing")
    s = s.assign(name=[f"{_label(n)}, batch {b}" for n, b in zip(s["system"], s["batch"], strict=True)])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(s) + 1.3))
    left = np.zeros(len(s))
    for column, color, name in (("network_seconds_per_frame", "#257de0", "preprocessing, network and transfer"),
                                ("decode_seconds_per_frame", "#b6d5f8", "peak extraction (one CPU core)")):
        ax.barh(range(len(s)), 1000 * s[column], left=left, color=color, height=0.5, edgecolor="white", lw=1.2,
                label=name)
        left += 1000 * s[column].to_numpy()
    for i, v in enumerate(left):
        ax.text(v, i, f" {v:,.0f} ms", va="center")
    ax.set_yticks(range(len(s)), s["name"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15 * left.max())
    ax.set_xlabel("milliseconds per frame, warm")
    ax.grid(axis="y", visible=False)
    _legend(fig, ax)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def input_check(panel: Mapping[str, np.ndarray], released: Mapping[str, np.ndarray], frames: pd.DataFrame,
                references: pd.DataFrame, out: Path, peaks: int = 60) -> None:
    """FCU-Net input check on validation frames: the panel frame with the most A8 peaks of each angle.

    Circles are the ``peaks`` strongest A8 peaks. With a correct probe, origin and axis order they enclose maxima of the
    released model's map; the last column shows the same frame with the probe of another angle.

    .. code-block:: python

        input_check(panel, reference, labels.frames, labels.references, root / "input_check.png")
    """
    plt.rcParams.update(STYLE)
    n = np.bincount(references["frame"], minlength=len(frames))
    chosen = [max(rows, key=lambda i: n[i]) for _, rows in sorted(frames.groupby("alpha_mrad").indices.items())]
    fig, axes = plt.subplots(len(chosen), 5, figsize=(15, 3.15 * len(chosen)), squeeze=False)
    for row, i in zip(axes, chosen, strict=True):
        frame, top = frames.iloc[i], references[references["frame"] == i].nlargest(peaks, "I_G")
        images = ((np.log1p(panel["meas"][i] / 7.55e-5), "measured, log scale"),
                  (np.log1p(panel["probe"][i] / 7.55e-5), "matching vacuum probe, log scale"),
                  (np.log1p(panel["pots"][i] / np.median(panel["pots"][i])), "potential of this angle, log scale"),
                  (released["mean"][i][0], "released model, matching probe"),
                  (released["wrong_mean"][i], "released model, probe of another angle"))
        for k, (ax, (image, title)) in enumerate(zip(row, images, strict=True)):
            low, high = (0, image.max()) if k < 2 else np.percentile(image, [1, 99.7])
            ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            if k >= 2:
                ax.plot(top["col"], top["row"], "o", mfc="none", mec="#f47230", ms=6, mew=0.8)
            ax.set(xticks=[], yticks=[], xlim=(-0.5, 255.5), ylim=(255.5, -0.5))
            ax.set_title(f"{frame['alpha_mrad']:g} mrad, {frame['thickness_A']:g} Å: {title}" if k == 0 else title,
                         fontsize=9)
            ax.grid(visible=False)
    fig.text(0.99, 0.005, f"circles: the {peaks} strongest A8 peaks of the frame", ha="right", color=SOFT)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.025, wspace=0.03, hspace=0.1)
    fig.savefig(out, dpi=80)
    plt.close(fig)


def overview(folder: Path) -> str:
    """One aligned overview of an example frame: images without marks above, the same images with marks below.

    .. code-block:: python

        overview(package / "examples" / "D07-1mrad")
    """
    plt.rcParams.update(STYLE)
    meta = json.loads((folder / "frame.json").read_text())
    sites, spots = pd.read_csv(folder / "a8_sites.csv"), pd.read_csv(folder / "spots.csv")
    image = {n: plt.imread(folder / f"{n}.png") for n in ("measured", "potential_mean", "fcunet_map")}
    selected = [*meta["selected"]["spotiflow"], meta["selected"]["fcunet"]]
    first = selected[0].split("@")[0]
    image["heatmap"] = plt.imread(folder / f"heatmaps_{first}.png")[:, -256:]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8.3))
    for ax, (name, title) in zip(axes[0], (("measured", "Measured (network log window)"),
                                           ("potential_mean", "Mean potential (A8 input)"),
                                           ("fcunet_map", "FCU-Net, mean of five passes"),
                                           ("heatmap", f"{first} heatmap, final epoch")), strict=True):
        ax.imshow(image[name], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
    peaks, open_ = (sites[sites["kind"] == k] for k in ("peak", "unresolved"))
    axes[1, 0].imshow(image["potential_mean"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1, 0].plot(peaks["col"], peaks["row"], "o", mfc="none", mec="#338ced", ms=4, mew=0.7)
    axes[1, 0].plot(open_["col"], open_["row"], ".", color="#b4b4b4", ms=1.5)
    axes[1, 0].set_title(f"A8: {len(peaks):,} peaks, {len(open_):,} unresolved")
    counts = {c["pipeline"]: c for c in meta["counts_at_primary_threshold"]}
    for ax, name in zip(axes[1, 1:], selected, strict=False):
        d = spots[(spots["pipeline"] == name) & spots["at_primary_threshold"]]
        found = d.loc[d["outcome"] == "TP", "a8_site"]
        rows = {k: d.loc[d["outcome"] == k, ["row", "col"]] for k in ("ignored", "TP", "FP")}
        rows["FN"] = peaks.loc[~peaks["site_id"].isin(found), ["row", "col"]]
        ax.imshow(image["measured"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for k, t in rows.items():
            marker, color = MARKER[k]
            ax.plot(t["col"], t["row"], marker, mfc="none", mec=color, ms=2 if k == "ignored" else 4, mew=0.8)
        c = counts[name]
        ax.set_title(f"{_label(name)}: {c['TP']:,} TP, {c['FP']:,} FP, {c['FN']:,} FN, {c['ignored']:,} ignored")
    for ax in axes.flat:
        ax.set(xlim=(-0.5, 255.5), ylim=(255.5, -0.5), xticks=[], yticks=[])
        ax.grid(visible=False)
    fig.legend([Line2D([], [], ls="", marker=m, mfc="none", mec=c, ms=6) for m, c in MARKER.values()], MARKER,
               loc="lower right", ncol=4)
    fig.suptitle(f"{meta['example_id']}   {meta['formula']} ({meta['crystal_system']}), {meta['alpha_mrad']} mrad, "
                 f"{meta['thickness_A']:g} Å, {meta['split']}   {meta['frame_id']}", x=0.01, ha="left", fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.04, wspace=0.03, hspace=0.08)
    fig.savefig(folder / "overview.png", dpi=90)
    plt.close(fig)
    return folder.name


def make_figures(package: Path, pool: Executor | None = None) -> list[str]:
    """Draw every figure from the tables in ``package`` and the overview of every example.

    .. code-block:: python

        make_figures(Path("reports/sf-bragg-round3"))
    """
    plt.rcParams.update(STYLE)
    out = package / "figures"
    out.mkdir(parents=True, exist_ok=True)

    def read(name: str) -> pd.DataFrame:
        parts = sorted((package / "tables").glob(f"{name}.csv")) or sorted((package / "tables").glob(f"{name}__*.csv"))
        return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)

    for name, draw in (("training_curves", training_curves), ("gradient_diagnostics", gradients),
                       ("pair_resolution_ideal", pair_resolution), ("missed_weak_peaks_by_stage", missed_by_stage),
                       ("validation_settings", validation_settings), ("test_curves", test_curves),
                       ("contrasts", contrast_intervals), ("timing", timing)):
        draw(read, out / f"{name}.png")
    main = {"radius_px": "Distance from the beam (px)", "strength_quarter": "A8 strength in the frame",
            "z": "A8 z", "separation_px": "Nearest A8 peak (px)"}
    strata_panels(read, out / "recall_by_peak_property.png", main, 0)
    strata_panels(read, out / "recall_by_peak_property_4mrad.png", main, 4)
    strata_panels(read, out / "close_pairs_both_found.png", {"pair_separation_px": "Pair separation (px)"}, 0,
                  label="both members found (%)")
    strata_panels(read, out / "weak_recall_by_condition.png", {
        "alpha_mrad": "Convergence angle (mrad)", "thickness_A": "Thickness (Å)", "system": "Crystal system",
        "n_elements": "Elements in the crystal"}, 0, "weak_recall", "weak-quarter recall (%)")
    folders = sorted(p.parent for p in (package / "examples").glob("*/frame.json"))
    list(pool.map(overview, folders) if pool else map(overview, folders))
    return sorted(p.name for p in out.glob("*.png"))


def read_plane(path: Path) -> np.ndarray:
    """One exact plane of an example folder.

    .. code-block:: python

        read_plane(folder / "measured.f32.gz").shape   # (256, 256)
    """
    return np.frombuffer(gzip.decompress(path.read_bytes()), "<f4").reshape(256, 256)
