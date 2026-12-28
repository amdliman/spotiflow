"""Standalone PNG figures of the package. Each one is drawn from tables or arrays that are exported beside it.

MS4 is always blue and MS16 orange, with another marker, so no figure relies on color alone. MS4 has four trained
outputs; no other map of it is ever drawn.

.. code-block:: python

    draw_all(package, seeds=[0, 1, 2])["file"]
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"MS4": "#257de0", "MS16": "#f47230"}
MARK = {"MS4": "o", "MS16": "s"}
SYSTEMS = ("MS4", "MS16")
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
STAGES = {"stage_recovered": ("recovered", "#257de0"), "stage_no_raw_maximum": ("no two raw maxima", "#f47230"),
          "stage_suppressed": ("suppressed", "#00b894"), "stage_refined_away": ("moved away by the flow", "#f2a600"),
          "stage_not_associated": ("lost in matching", "#ee7fac"),
          "stage_ranked_too_low": ("ranked too low", "#008a17")}
LEVEL_NAMES = {"pair_0_2": "<2", "pair_2_2.5": "[2,2.5)", "pair_2.5_3": "[2.5,3)", "pair_3_4": "[3,4)",
               "pair_4_5": "[4,5]"}
STYLE = {"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
         "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
         "axes.spines.right": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "legend.frameon": False,
         "figure.dpi": 100, "savefig.dpi": 160, "axes.titlelocation": "left", "figure.constrained_layout.use": True}


def save(fig: plt.Figure, path: Path) -> None:
    """Write a figure on a white background and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def dots(ax: plt.Axes, x: Sequence[float], y: Sequence[float], system: str, **kwargs: Any) -> None:
    """Markers of one system with the white ring that keeps overlapping ones apart."""
    options = {"s": 46, "linewidths": 1.2, "edgecolors": "white", "zorder": 3} | kwargs
    ax.scatter(x, y, color=COLOR[system], marker=MARK[system], **options)


def image(ax: plt.Axes, plane: np.ndarray, title: str = "", low: float = 0.0, high: float = 1.0,
          cmap: Any = BLUES) -> Any:
    """A map with its native pixels, row 0 on top."""
    shown = ax.imshow(plane, cmap=cmap, vmin=low, vmax=high, interpolation="nearest", origin="upper")
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=8)
    return shown


def probability(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, np.float64)))


# ---------------------------------------------------------------------------------------------------------------------
# Design and targets
# ---------------------------------------------------------------------------------------------------------------------


def architecture(path: Path, routing: pd.DataFrame) -> None:
    """The shared network, where each supervised output comes from, and which part is deployed.

    ``routing`` has one row per output: ``side, source, kind, MS4, MS16`` (loss coefficients).

    .. code-block:: python

        architecture(out / "architecture.png", tables["routing"])
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 6.4))
        ax.set(xlim=(0, 110), ylim=(0, 64))
        ax.axis("off")

        def box(x: float, y: float, w: float, h: float, text: str, edge: str = MUTED, fill: str = "white") -> None:
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", linewidth=1.2,
                                        edgecolor=edge, facecolor=fill))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, linespacing=1.35)

        def arrow(a: tuple[float, float], b: tuple[float, float], color: str = MUTED) -> None:
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=color,
                                         shrinkA=0, shrinkB=0))

        box(1, 26, 13, 12, "log CBED\n256 x 256\n+ angle (FiLM)")
        box(19, 22, 14, 20, "shared U-Net\nencoder and\ndecoder\n\nsame weights\nin MS4 and MS16")
        arrow((14.6, 32), (18.4, 32))
        native = routing[routing["kind"] == "native"].sort_values("side", ascending=False)
        for k, row in enumerate(native.itertuples()):
            y = 50 - 14 * k
            box(39, y, 15, 8, f"decoder features\n{row.side} x {row.side}")
            arrow((33.6, 32 + (y - 28) * 0.35), (38.4, y + 4))
            box(60, y + 3.4, 27, 4.8, f"head -> {row.side}: weight {row.MS4:g} | {row.MS16:g}", INK, "#eef5fe")
            arrow((54.6, y + 5), (59.4, y + 5.8))
            extra = routing[(routing["kind"] == "extra") & (routing["source"] == row.side)].sort_values(
                "side", ascending=False)
            if len(extra):
                sides = ", ".join(str(v) for v in extra["side"])
                box(60, y - 3.2, 27, 4.8, f"resize, same head -> {sides}", COLOR["MS16"], "#fef1ea")
                arrow((54.6, y + 2), (59.4, y - 0.8), COLOR["MS16"])
                ax.text(88.4, y - 0.8, f"MS16 only,\nweight {extra['MS16'].iloc[0]:g} each", va="center", fontsize=8)
        box(92, 52.4, 16, 7.6, "deployed:\nheatmap 256\n+ flow", INK, "#eef5fe")
        arrow((87.6, 55.8), (91.4, 56.2), INK)
        ax.text(60, 61.6, "output side: loss weight MS4 | MS16", fontsize=8.5, color=INK)
        ax.text(1, 3.4, "Loss = weighted cross-entropy on the 256 grid + auxiliary heatmap losses + flow loss. The "
                f"auxiliary weights sum to {native['MS4'].iloc[1:].sum():g} in both systems.\nMS16 adds no parameters: "
                "a resized feature map passes through the head of its source level. Decoding uses only the 256 "
                "heatmap and the flow.", fontsize=8.5, color=MUTED, va="center")
        ax.set_title("One network, four or sixteen supervised heatmap grids", fontsize=12)
        save(fig, path)


def target_preview(source: Path, table: pd.DataFrame, path: Path) -> None:
    """The sixteen targets of one crowded training frame with the share of pairs that each grid keeps apart.

    .. code-block:: python

        target_preview(out / "target_preview.npz", tables["targets"], out / "target_preview.png")
    """
    with np.load(source) as z, plt.rc_context(STYLE):
        maps = {}
        for name in z.files:
            rule, _, side = name.partition("_")
            if side.isdigit() and rule not in ("valid",):
                # The native targets are the same under both smoothing rules.
                maps[int(side)] = z[name].astype(np.float64) if int(side) not in maps or rule == "octave" else maps[
                    int(side)]
        kept = table[table["rule"].isin(["octave", "native"])].drop_duplicates("side").set_index("side")
        if "octave" in set(table["rule"]):
            kept = table[table["rule"] == "octave"].set_index("side").combine_first(kept)
        fig, axes = plt.subplots(4, 4, figsize=(10, 11))
        for ax, side in zip(axes.flat, sorted(maps, reverse=True), strict=True):
            shown = image(ax, maps[side])
            pairs = f"{100 * kept.loc[side, 'pair_retention']:.0f} %" if side in kept.index else "-"
            ax.set_title(f"{side}: {pairs} of close pairs kept", fontsize=8.5)
        fig.colorbar(shown, ax=axes, shrink=0.4, label="target value", aspect=30)
        fig.suptitle(f"Heatmap targets of one training frame at {float(z['alpha']):g} mrad ({len(z['points'])} "
                     "accepted sites)\nClose pairs: 2.5 to 4 native pixels apart, share measured on the fixed audit "
                     "frames",
                     fontsize=11, x=0.02, ha="left")
        save(fig, path)


def frame_targets_figure(path: Path, targets: Mapping[int, np.ndarray], title: str) -> None:
    """The sixteen targets of an example frame.

    .. code-block:: python

        frame_targets_figure(out / "example_targets.png", {256: y}, "test-...")
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 4, figsize=(10, 10.6))
        for ax, side in zip(axes.flat, sorted(targets, reverse=True), strict=True):
            shown = image(ax, targets[side].astype(np.float64), f"{side} x {side}")
        fig.colorbar(shown, ax=axes, shrink=0.4, label="target value", aspect=30)
        fig.suptitle(f"The sixteen heatmap targets of one frame\n{title}", fontsize=11, x=0.02, ha="left")
        save(fig, path)


def projected_spacing(path: Path, table: pd.DataFrame) -> None:
    """Distance of a pair in output pixels on every grid.

    .. code-block:: python

        projected_spacing(out / "projected_spacing.png", tables["projected_spacing"])
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ramp = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
        for color, (d, part) in zip(ramp, table.groupby("separation_px"), strict=True):
            part = part.sort_values("side")
            ax.plot(part["side"], part["projected_px"], color=color, marker="o", markersize=4)
            ax.annotate(f"{d:g} px", (part["side"].iloc[-1], part["projected_px"].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.hlines(2.0, 32, 256, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
        ax.annotate("2 output px", (32, 2.0), xytext=(0, 5), textcoords="offset points", fontsize=8.5, color=MUTED)
        ax.set(xscale="log", yscale="log", xlabel="side of the output grid (pixels)",
               ylabel="projected separation (output pixels)", xlim=(30, 300),
               title="Separation of a pair after projection to each grid\nBelow 2 output pixels no pixel lies "
               "between the two peaks")
        ticks = [32, 42, 56, 74, 97, 128, 169, 223]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 5, 10], ["0.125", "0.25", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        save(fig, path)


def grid_retention(path: Path, targets: pd.DataFrame, maps: pd.DataFrame) -> None:
    """Saturation of targets and predictions, and the sites and close pairs that each grid keeps.

    .. code-block:: python

        grid_retention(out / "saturation.png", targets, heatmaps)
    """
    pooled = maps[maps["scope"].astype(str) == "all"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True)
        for ax, (own, target, title) in zip(axes.flat, (
                ("fraction_at_least_half", "fraction_at_least_half", "Valid pixels with a value of at least 0.5"),
                ("fraction_saturated", "fraction_saturated", "Valid pixels with a value of at least 0.99"),
                (None, "site_retention", "Accepted sites with a maximum of their own"),
                ("pair_retention", "pair_retention", "Close pairs (2.5 to 4 px) with two maxima")), strict=True):
            t = targets.sort_values("side")
            ax.plot(t["side"], t[target], color=MUTED, linewidth=1.5, label="target", zorder=1)
            for system in SYSTEMS if own or target == "site_retention" else ():
                part = pooled[pooled["system"] == system].assign(site_retention=lambda d: 1 - d["missed_fraction"])
                for k, (_, one) in enumerate(part.groupby("seed")):
                    # Side by side, since MS4 and MS16 share the four native grids.
                    dots(ax, one["side"] * (0.98 if system == "MS4" else 1.02), one[own or "site_retention"], system,
                         label=f"{system} prediction, each seed" if k == 0 else None)
            ax.set(title=title, xscale="log", ylim=(-0.03, 1.03))
            ticks = [32, 42, 56, 74, 97, 128, 169, 223]
            ax.set_xticks(ticks, [str(v) for v in ticks])
            ax.minorticks_off()
        for ax in axes[1]:
            ax.set_xlabel("side of the output grid (pixels)")
        for ax in axes[:, 0]:
            ax.set_ylabel("fraction")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=3)
        save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Predictions of single frames
# ---------------------------------------------------------------------------------------------------------------------


def predicted_grids(path: Path, maps: Mapping[str, Mapping[int, np.ndarray]], title: str) -> None:
    """All trained outputs of both systems for one frame as probabilities: four of MS4, sixteen of MS16.

    .. code-block:: python

        predicted_grids(out / "predictions.png", {"MS4": {256: z}, "MS16": {...}}, "validation frame ...")
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(5, 4, figsize=(9.5, 12.5))
        shown = None
        for ax, side in zip(axes[0], sorted(maps["MS4"], reverse=True), strict=True):
            shown = image(ax, probability(maps["MS4"][side]), f"MS4: {side} x {side}")
        for ax, side in zip(axes[1:].flat, sorted(maps["MS16"], reverse=True), strict=True):
            image(ax, probability(maps["MS16"][side]), f"MS16: {side} x {side}")
        fig.colorbar(shown, ax=axes, shrink=0.35, label="predicted probability", aspect=30)
        fig.suptitle(f"Every trained output of both systems\n{title}", fontsize=11, x=0.02, ha="left")
        save(fig, path)


def pair_crops(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Crops around close pairs: measured pattern, target and the finest prediction of both systems.

    Each row: ``label``, ``planes`` (four 2-D crops), ``origin`` (row, column of the first pixel), ``sites`` and
    ``detections`` per system in native coordinates.

    .. code-block:: python

        pair_crops(out / "close_pairs.png", rows)
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), 4, figsize=(9.6, 2.45 * len(rows) + 0.9), squeeze=False)
        for line, row in zip(axes, rows, strict=True):
            r0, c0 = row["origin"]
            for ax, plane, name in zip(line, row["planes"], ("measured, log", "target 256", "MS4", "MS16"),
                                       strict=True):
                image(ax, plane, name, cmap="gray" if name.startswith("measured") else BLUES)
                sites = np.asarray(row["sites"], float).reshape(-1, 2) - (r0, c0)
                ax.scatter(sites[:, 1], sites[:, 0], s=70, facecolors="none", edgecolors="#00b894", linewidths=1.4)
                if name in row["detections"]:
                    found = np.asarray(row["detections"][name], float).reshape(-1, 2) - (r0, c0)
                    ax.scatter(found[:, 1], found[:, 0], s=34, marker="x", color="#dc3c3d", linewidths=1.5)
                ax.set(xlim=(-0.5, plane.shape[1] - 0.5), ylim=(plane.shape[0] - 0.5, -0.5))
            line[0].set_ylabel(row["label"], fontsize=8)
        fig.suptitle("Close pairs. Circles: accepted A8 centers. Crosses: detections counted at 50 FP per frame",
                     fontsize=10.5, x=0.02, ha="left")
        save(fig, path)


def training_progress(path: Path, stacks: Mapping[tuple[str, int], np.ndarray], frame: str) -> None:
    """Finest prediction of one fixed development frame at the saved epochs of both systems.

    .. code-block:: python

        training_progress(out / "progress.png", {("MS4", 1): z}, "D07 ...")
    """
    epochs = sorted({e for _, e in stacks})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(epochs), figsize=(3.4 * len(epochs) + 0.8, 7.2), squeeze=False)
        shown = None
        for line, system in zip(axes, SYSTEMS, strict=True):
            for ax, epoch in zip(line, epochs, strict=True):
                if (system, epoch) in stacks:
                    shown = image(ax, probability(stacks[system, epoch]), f"{system}, epoch {epoch}")
                else:
                    ax.axis("off")
                    ax.text(0.5, 0.5, f"{system}, epoch {epoch}:\nnot saved", ha="center", transform=ax.transAxes)
        fig.colorbar(shown, ax=axes, shrink=0.5, label="predicted probability")
        fig.suptitle(f"Finest heatmap during training\n{frame}", fontsize=11, x=0.02, ha="left")
        save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------------------------------------


def fp_curves(path: Path, curves: pd.DataFrame, budget: float) -> None:
    """Recall, close-pair recovery and weak recall against counted false positives per frame.

    .. code-block:: python

        fp_curves(out / "fp_curves.png", curves, 50)
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        for ax, (key, title) in zip(axes, (("y_all", "All accepted sites"), ("y_weak", "Weakest quarter of each frame"),
                                           ("pair_primary", "Close pairs (2.5 to 4 px), both centers")), strict=True):
            top = 0.0
            for system in SYSTEMS:
                for k, (_, part) in enumerate(curves[curves["system"] == system].groupby("seed")):
                    part = part[part["x"] <= 210]
                    ax.plot(part["x"], part[key], color=COLOR[system], linewidth=1.6,
                            linestyle="-" if system == "MS4" else (0, (6, 1.5)), label=system if k == 0 else None)
                    top = max(top, float(part[key].max()))
            ax.axvline(budget, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
            ax.annotate(f"{budget:g} FP", (budget, 0), xytext=(4, 4), textcoords="offset points", fontsize=8.5,
                        color=MUTED)
            ax.set(title=title, xlabel="counted false positives per frame", ylabel="recovered fraction", xlim=(0, 210),
                   ylim=(0, 1.08 * top if top > 0 else 1))
        axes[0].legend(loc="lower right", title="one line per seed")
        save(fig, path)


def precision_recall(path: Path, curves: pd.DataFrame) -> None:
    """Precision against recall over the whole ranked list.

    .. code-block:: python

        precision_recall(out / "precision_recall.png", curves)
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 4.8))
        for system in SYSTEMS:
            for k, (_, part) in enumerate(curves[curves["system"] == system].groupby("seed")):
                ax.plot(part["y_all"], part["precision"], color=COLOR[system], linewidth=1.6,
                        linestyle="-" if system == "MS4" else (0, (6, 1.5)), label=system if k == 0 else None)
        ax.set(title="Precision and recall on test", xlabel="recall of accepted sites", ylabel="precision", xlim=(0, 1),
               ylim=(0, 1.02))
        ax.legend(loc="lower left", title="one line per seed")
        save(fig, path)


def localization(path: Path, histogram: pd.DataFrame) -> None:
    """Cumulative distance of matched detections on the sites found by both systems, before and after the flow.

    .. code-block:: python

        localization(out / "localization.png", tables["localization_histogram"])
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
        for ax, (when, title) in zip(axes, (("before", "Heatmap maximum, before the flow"),
                                            ("after", "After the flow refinement")), strict=True):
            for system in SYSTEMS:
                part = histogram[(histogram["system"] == system) & (histogram["position"] == when)]
                for k, (_, one) in enumerate(part.groupby("seed")):
                    ax.plot(one["distance_px"], one["cumulative_fraction"], color=COLOR[system], linewidth=1.6,
                            linestyle="-" if system == "MS4" else (0, (6, 1.5)), label=system if k == 0 else None)
            ax.set(title=title, xlabel="distance to the A8 center (native pixels)", xlim=(0, 2), ylim=(0, 1.02))
        axes[0].set_ylabel("fraction of common sites within distance")
        axes[0].legend(loc="lower right", title="one line per seed")
        save(fig, path)


def by_group(path: Path, table: pd.DataFrame, panels: Sequence[tuple[str, str, str]], title: str, unit: str) -> None:
    """Seed values and their mean per group for both systems, one panel per ``(prefix, title, x label)``.

    ``table`` holds the rows of ``groups.csv`` at the fixed FP cost of every fit. Groups without support are named as
    such, never drawn as zero.

    .. code-block:: python

        by_group(out / "pairs.png", groups, [("pair_", "By separation", "px")], "Close pairs", "pairs")
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.3), squeeze=False)
        for ax, (prefix, name, label) in zip(axes[0], panels, strict=True):
            part = table[table["group"].str.startswith(prefix)]
            levels = sorted(dict.fromkeys(part["group"]), key=level_order)
            for shift, system in ((-0.13, "MS4"), (0.13, "MS16")):
                own = part[part["system"] == system]
                for k, (_, one) in enumerate(own.groupby("seed")):
                    y = one.set_index("group")["value"].reindex(levels).to_numpy(np.float64)
                    dots(ax, np.arange(len(levels)) + shift, y, system,
                         label=f"{system}, each seed" if k == 0 else None)
                mean = own.groupby("group")["value"].mean().reindex(levels).to_numpy(np.float64)
                ax.hlines(mean, np.arange(len(levels)) + shift - 0.11, np.arange(len(levels)) + shift + 0.11,
                          color=COLOR[system], linewidth=2)
            count = part[part["system"] == part["system"].iloc[0]].drop_duplicates("group").set_index("group")[
                "denominator"].reindex(levels) if len(part) else pd.Series(dtype=float)
            names = [LEVEL_NAMES.get(v, v.removeprefix(prefix)) for v in levels]
            ax.set_xticks(range(len(levels)), [f"{n}\nn={compact(c)}" for n, c in zip(names, count, strict=True)],
                          fontsize=8)
            ax.set(title=name, xlabel=label, xlim=(-0.5, len(levels) - 0.5) if levels else (0, 1))
            ax.set_ylim(0, None)
            ax.grid(axis="x", visible=False)
            for k, c in enumerate(count):
                if c == 0:
                    ax.annotate("none", (k, 0), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8,
                                color=MUTED)
        axes[0][0].set_ylabel(f"recovered fraction of {unit}")
        axes[0][0].legend(loc="best", fontsize=8)
        fig.suptitle(title, fontsize=11, x=0.02, ha="left")
        save(fig, path)


def level_order(group: str) -> float:
    """Sorting key of a group: density classes by name, thickness bands by their first number, the rest as given.

    .. code-block:: python

        sorted(["density=high", "density=low"], key=level_order)       # ['density=low', 'density=high']
    """
    level = group.rpartition("=")[2]
    if "thickness=" in group:
        return float(level.partition("-")[0])
    return float({"low": 0, "middle": 1, "high": 2}.get(level, 0))


def compact(n: float) -> str:
    """A count in at most four characters.

    .. code-block:: python

        compact(12900), compact(2.5e6)       # ('12.9K', '2.5M')
    """
    for size, unit in ((1e6, "M"), (1e3, "K")):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return f"{n:.0f}"


def loss_stages(path: Path, stages: pd.DataFrame) -> None:
    """Where close pairs are lost, as shares of all eligible pairs, averaged over seeds.

    .. code-block:: python

        loss_stages(out / "loss_stages.png", tables["pair_stages"])
    """
    part = stages[stages["separation_bin_px"] == "primary"]
    with plt.rc_context(STYLE):
        rows = [(angle, system) for angle in sorted(part["alpha"].unique()) for system in SYSTEMS]
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.9))
        for y, (angle, system) in enumerate(rows):
            own = part[(part["alpha"] == angle) & (part["system"] == system)]
            share = own[list(STAGES)].sum() / max(own["pairs"].sum(), 1)
            left = 0.0
            for key, (_, color) in STAGES.items():
                ax.barh(y, share[key], left=left, height=0.62, color=color, edgecolor="white", linewidth=1.6)
                if share[key] >= 0.06:
                    ax.text(left + share[key] / 2, y, f"{100 * share[key]:.0f} %", ha="center", va="center", fontsize=8,
                            color="white" if key in ("stage_recovered", "stage_ranked_too_low") else INK)
                left += share[key]
        ax.set_yticks(range(len(rows)), [f"{a} mrad, {n}" for a, n in rows])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xlabel="share of eligible close pairs (2.5 to 4 px)")
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in STAGES.values()], ncol=3,
                  loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=8)
        fig.suptitle("First step at which a close pair is lost, at 50 counted FP per frame", fontsize=11, x=0.02,
                     ha="left")
        save(fig, path)


def effects(path: Path, table: pd.DataFrame, rows: Sequence[tuple[str, str]], gain: float, safeguard: float) -> None:
    """Differences MS16 minus MS4 in percentage points with their family intervals and seed values.

    .. code-block:: python

        effects(out / "effects.png", effects_table, [("pair_primary@50", "Close pairs")], 0.02, 0.01)
    """
    own = table[(table["kind"] == "difference") & (table["split"] == "test")].set_index("quantity")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(rows) + 1.7))
        seeds = [c for c in own if c.startswith("seed")]
        for y, (key, _) in enumerate(rows):
            e = own.loc[key]
            ax.hlines(y, 100 * e["low"], 100 * e["high"], color=INK, linewidth=2)
            ax.scatter(100 * e[seeds].astype(float), [y] * len(seeds), s=22, color="#9c9c9c", zorder=3,
                       label="each seed" if y == 0 else None)
            ax.scatter(100 * e["estimate"], y, s=60, color=INK, marker="D", edgecolors="white", zorder=4,
                       label="mean, 95 % family interval" if y == 0 else None)
        ax.axvline(0, color=MUTED, linewidth=1)
        for x, name in ((100 * gain, "required pair gain"), (-100 * safeguard, "safeguard")):
            ax.axvline(x, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)))
            ax.annotate(f"{name} {x:+g}", (x, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8, color=MUTED, annotation_clip=False)
        ax.set_yticks(range(len(rows)), [n for _, n in rows])
        ax.set_ylim(len(rows) - 0.4, -0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("MS16 minus MS4 (percentage points)")
        ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
        save(fig, path)


def learning_curves(path: Path, table: pd.DataFrame) -> None:
    """Common four-grid reference loss, finest heatmap loss, flow loss and panel AP per epoch.

    .. code-block:: python

        learning_curves(out / "learning_curves.png", tables["learning_curves"])
    """
    panels = [("reference", "Four-grid reference loss (same for both)"), ("raw_256", "Heatmap loss, 256 grid"),
              ("flow", "Flow loss"), ("auxiliary", "Weighted auxiliary heatmap loss (differs by design)")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharex=True)
        for line, (part, name) in zip(axes, (("train", "training"), ("val", "validation panel")), strict=True):
            rows = table[table["part"] == part]
            for ax, (key, title) in zip(line, panels, strict=True):
                for system in SYSTEMS:
                    for k, (_, one) in enumerate(rows[rows["system"] == system].groupby("seed")):
                        ax.plot(one["epoch"], one[key], color=COLOR[system], marker=MARK[system],
                                markersize=5, linewidth=1.6, label=system if k == 0 else None)
                ax.set_title(f"{title}\n{name}", fontsize=8.5)
                ax.set_ylim(0, 1.06 * rows[key].max() if rows[key].notna().any() else 1.0)
        for ax in axes[1]:
            ax.set_xlabel("epoch")
            ax.set_xticks(sorted(table["epoch"].unique()))
        axes[0, 0].legend(title="one line per seed")
        save(fig, path)


def compute(path: Path, costs: pd.DataFrame, latency: pd.DataFrame) -> None:
    """Training time, memory and latency of both systems, each on its own scale.

    ``costs`` has one row per system: ``training_minutes_per_fit, update_ms, peak_gpu_gb``.

    .. code-block:: python

        compute(out / "compute.png", costs, latency)
    """
    deployed = latency[latency["part"] == "deployed network"].set_index("system")["median_ms_per_frame"]
    panels = [("training_minutes_per_fit", "Training of one fit (GPU minutes)"), ("update_ms", "One update (ms)"),
              ("peak_gpu_gb", "Peak GPU memory in training (GB)")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(12.5, 2.5))
        rows = costs.set_index("system")
        for ax, (key, title) in zip(axes, [*panels, (None, "Deployed network (ms per frame)")], strict=True):
            values = deployed if key is None else rows[key]
            for y, system in enumerate(SYSTEMS):
                v = float(values.get(system, np.nan))
                if np.isfinite(v):
                    ax.barh(y, v, height=0.5, color=COLOR[system])
                text = "not measured" if np.isnan(v) else f"{v:,.0f}" if v >= 100 else f"{v:.3g}"
                ax.annotate(text, (np.nan_to_num(v), y), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=9)
            ax.set_yticks(range(2), SYSTEMS)
            ax.set_ylim(1.6, -0.6)
            top = np.nanmax([float(values.get(n, np.nan)) for n in SYSTEMS] + [0.0])
            ax.set_xlim(0, 1.3 * top if top > 0 else 1)
            ax.set_title(title, fontsize=9)
            ax.grid(axis="y", visible=False)
        save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# All figures of the package
# ---------------------------------------------------------------------------------------------------------------------


def draw_all(folder: Path, budget: float, rules: Mapping[str, float]) -> pd.DataFrame:
    """Draw every table-based figure from the exported tables; returns the figure index.

    .. code-block:: python

        draw_all(s.package, 50, s.r6["rules"])
    """
    tables, out = folder / "tables", folder / "figures"

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(tables / name)

    curves, groups, effect = read("curves.csv.gz"), read("groups.csv.gz"), read("effects.csv")
    curves = curves[curves["split"] == "test"]
    at = groups[(groups["split"] == "test") & (groups["threshold_type"] == "equal_fp_per_frame")
                & (groups["mark"] == budget)]
    # Bins of the brief below 5 px; pooled separations would repeat them.
    narrow = at[~at["group"].isin(["pair_all", "pair_primary"])]
    targets = read("targets.csv")
    targets = pd.concat([targets[targets["rule"] == "octave"], targets[targets["rule"] == "native"]]).drop_duplicates(
        "side")
    shown = [("pair_primary@50", "Close pairs, 2.5 to 4 px"), ("ap", "Count AP"), ("weak@50", "Weak recall"),
             ("weak@50_4", "Weak recall, 4 mrad"), ("all@50", "Recall of all sites"),
             ("strong_quarter@50", "Strongest quarter"), ("bright_ref@recall", "Bright-site recall at common recall")]
    jobs: list[tuple[str, str, list[str], Callable[[Path], None]]] = [
        ("architecture.png", "Shared network, supervised grids, loss weights and the deployed path", ["routing.csv"],
         lambda p: architecture(p, read("routing.csv"))),
        ("projected_spacing.png", "Pair separation after projection to each grid", ["projected_spacing.csv"],
         lambda p: projected_spacing(p, read("projected_spacing.csv"))),
        ("saturation.png", "Saturation and retention of targets and predictions by grid",
         ["targets.csv", "heatmaps.csv"], lambda p: grid_retention(p, targets, read("heatmaps.csv"))),
        ("effects.png", "Paired differences with 95 % family intervals and seed values", ["effects.csv"],
         lambda p: effects(p, effect, shown, rules["pair_gain"], rules["safeguard"])),
        ("fp_curves.png", "Recovery against counted false positives per frame", ["curves.csv.gz"],
         lambda p: fp_curves(p, curves, budget)),
        ("precision_recall.png", "Precision against recall", ["curves.csv.gz"], lambda p: precision_recall(p, curves)),
        ("localization.png", "Localization on common sites before and after the flow",
         ["localization_histogram.csv"], lambda p: localization(p, read("localization_histogram.csv"))),
        ("pairs_by_distance_and_overlap.png", "Pair recovery by separation and by nominal overlap", ["groups.csv.gz"],
         lambda p: by_group(p, narrow, [
             ("pair_", "By separation", "separation (native pixels)"),
             ("close_overlap=", "All pairs up to 5 px by overlap", "separation / nominal disk diameter"),
             ("nearest_overlap=", "All nearest-neighbor pairs by overlap", "separation / nominal disk diameter")],
             "Pairs with both centers recovered at 50 counted FP per frame. Below 1 the nominal disks overlap",
             "pairs")),
        ("angle_and_thickness.png", "Close pairs and weak sites by angle and thickness", ["groups.csv.gz"],
         lambda p: by_group(p, at, [
             ("primary_angle=", "Close pairs by angle", "semiangle (mrad)"),
             ("primary_thickness=", "Close pairs by thickness", "thickness"),
             ("weak_angle=", "Weak sites by angle", "semiangle (mrad)"),
             ("weak_thickness=", "Weak sites by thickness", "thickness")],
             "Recovery at 50 counted FP per frame over all test frames", "pairs or sites")),
        ("strength_density_neighbors.png", "Site recall by strength, density and nearest neighbor", ["groups.csv.gz"],
         lambda p: by_group(p, at, [
             ("strength=", "By strength quarter (Q4 weakest)", "within-frame quarter"),
             ("density=", "By accepted sites per frame", "density class"),
             ("neighbor=", "By nearest accepted neighbor", "distance (native pixels)")],
             "Site recall at 50 counted FP per frame over all test frames", "sites")),
        ("loss_stages.png", "First step at which close pairs are lost", ["pair_stages.csv"],
         lambda p: loss_stages(p, read("pair_stages.csv").query("split == 'test'"))),
        ("learning_curves.png", "Losses per epoch", ["learning_curves.csv"],
         lambda p: learning_curves(p, read("learning_curves.csv"))),
        ("compute.png", "Training time, memory and latency", ["efficiency.csv", "latency.csv"],
         lambda p: compute(p, read("efficiency.csv"), read("latency.csv")))]
    rows = []
    for name, title, sources, draw in jobs:
        draw(out / name)
        rows.append({"file": f"figures/{name}", "title": title, "sources": "; ".join(f"tables/{t}" for t in sources)})
    return pd.DataFrame(rows)


__all__ = ["architecture", "by_group", "draw_all", "frame_targets_figure", "pair_crops", "predicted_grids",
           "target_preview", "training_progress"]
