"""The PNG figures of the report. Every curve is drawn from a table that is saved beside it.

The U-Net is blue, HRFormer-Small orange and HRVMamba-Small aqua, each with its own line and marker. The three colors
pass the checks for color-blind readers on white in every pair. Views and angles are panels, never colors. Outcomes of
detections differ in shape as well as in color.

.. code-block:: python

    recall_curves(folder / "recall_curves.png", tables["curves"], tables["counts"], 50.0, names)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from bragg_spotiflow.hr_small.settings import SYSTEMS
from bragg_spotiflow.rotated import figures as G
from bragg_spotiflow.rotated.figures import VIEW, by_angle, differences, flow_effects, shape
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round7.figures import BLUES, INK, MUTED, STYLE, legend_below, limit_line, save, top_of

# The shared figure functions look the systems up by name.
G.COLOR.update(hrformer_s="#f47230", hrvmamba_s="#00b894")
G.LINE.update(hrformer_s=(0, (6, 1.5)), hrvmamba_s=(0, (3, 1.2)))
G.MARK.update(hrformer_s="s", hrvmamba_s="^")
COLOR, LINE, MARK = G.COLOR, G.LINE, G.MARK
OUTCOMES = (("found", "#008a17", "o"), ("false positive", "#6a4ce2", "x"), ("ignored", "#666666", "D"),
            ("missed site", "#ec4647", "s"))
LEVEL = ("full grid", "1/2", "1/4", "1/8")
PICTURE = STYLE | {"axes.grid": False, "savefig.dpi": 110}         # measured patterns; a finer grid only adds bytes


def recall_curves(path: Path, curves: pd.DataFrame, counts: pd.DataFrame, budget: float, names: Mapping[str, str]
                  ) -> None:
    """Recall of all, weak and visible sites against counted false positives; markers are the real lists.

    .. code-block:: python

        recall_curves(path, tables["curves"], tables["counts"], 50.0, names)
    """
    groups = (("all", "all sites"), ("weak", "weakest quarter"), ("visible", "visible sites"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 2, figsize=(12.4, 10.4), sharex=True, sharey="row")
        for line, (key, title) in zip(axes, groups, strict=True):
            for ax, (kind, text) in zip(line, VIEW.items(), strict=True):
                for system in SYSTEMS:
                    own = curves[(curves["scope"] == kind) & (curves["system"] == system)]
                    ax.plot(own["fp_per_frame"], 100 * own[key], color=COLOR[system], linestyle=LINE[system],
                            linewidth=1.8, label=names[system])
                    real = counts[(counts["system"] == system) & (counts["scope"] == kind)]
                    found, sites = (real["tp"], real["sites"]) if key == "all" else (real[f"{key}_found"],
                                                                                     real[f"{key}_eligible"])
                    ax.scatter(real["fp_per_frame"], 100 * found / sites.where(sites > 0), color=COLOR[system],
                               marker=MARK[system], s=52, edgecolors="white", linewidths=1.2, zorder=3)
                limit_line(ax, budget, f"{budget:g} FP")
                ax.set_title(f"{text}, {title}", pad=16)
            line[0].set_ylabel("recovered sites (%)")
            line[0].set_ylim(0, top_of(100 * curves[key]))
        for ax in axes[-1]:
            ax.set_xlabel("counted false positives per frame")
        legend_below(fig, axes[0, 0], "marker: real cutoff")
        save(fig, path)


def learning_curves(path: Path, table: pd.DataFrame, names: Mapping[str, str]) -> None:
    """Every part of the training loss per pass, and recall on the fixed validation panel, for the three fits.

    .. code-block:: python

        learning_curves(path, tables["learning"], names)
    """
    panels = [(f"train_raw_{256 >> k}", f"heatmap loss, {LEVEL[k]}") for k in range(4)]
    panels += [("train_flow", "flow loss"), ("train_loss", "total loss"),
               ("val_all50", "panel recall, all sites (%)"), ("val_weak50", "panel recall, weak sites (%)")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.6), sharex=True)
        for ax, (key, title) in zip(axes.flat, panels, strict=True):
            scale = 100 if key.startswith("val") else 1
            for system in SYSTEMS:
                own = table[table["system"] == system]
                ax.plot(own["pass"], scale * own[key], color=COLOR[system], linestyle=LINE[system], linewidth=1.8,
                        marker=MARK[system], markersize=4.5, label=names[system])
            ax.set_title(title)
            ax.set_ylim(0, top_of(scale * table[key], 1e-6))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for ax in axes[-1]:
            ax.set_xlabel("completed passes")
        legend_below(fig, axes[0, 0], "recall at 50 false positives per frame, refined positions, with the "
                     "batch statistics of the training (not the final results)")
        save(fig, path)


def unmatched_trend(path: Path, summary: pd.DataFrame, names: Mapping[str, str]) -> None:
    """Bright false positives against the thickness: how many per eligible frame, and three shares of them.

    The control is the same share of bright found sites of the same frames, dotted and only where it means something.

    .. code-block:: python

        unmatched_trend(path, tables["unmatched_summary"], names)
    """
    own = summary[summary["by"] == "thickness_A"]
    own = own.assign(thickness=own["value"].astype(float)).sort_values("thickness")
    panels = (("per_frame", "class_absent", "per eligible frame", 1), ("share", "class_absent",
              "without an A8 candidate within 2 px (%)", 100), ("share", "any_angle",
              "also at another angle (%)", 100), ("share", "every_model", "also in both other systems (%)", 100))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.9))
        for ax, (column, feature, title, scale) in zip(axes, panels, strict=True):
            for system in SYSTEMS:
                for population, line, width in (("bright_fp", LINE[system], 1.8), ("bright_found", ":", 1.1)):
                    if population == "bright_found" and feature == "class_absent":
                        continue
                    t = own[(own["system"] == system) & (own["feature"] == feature) & (own["population"] == population)]
                    ax.plot(t["thickness"], scale * t[column], color=COLOR[system], linestyle=line, linewidth=width,
                            marker=MARK[system] if population == "bright_fp" else None, markersize=4,
                            label=names[system] if population == "bright_fp" else None)
            shown = own[(own["feature"] == feature) & (own["population"] == "bright_fp")][column]
            ax.set_ylim(0, 103 if scale == 100 else top_of(shown))
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("thickness (Å)")
        axes[0].set_ylabel("bright false positives")
        legend_below(fig, axes[0], "dotted: bright found sites of the same frames")
        save(fig, path)


def unmatched_examples(path: Path, items: Sequence[Mapping[str, Any]], names: Mapping[str, str], size: int = 44
                       ) -> None:
    """The surroundings of some bright false positives, linear and logarithmic, with all systems and A8 candidates.

    Every item holds ``title``, ``plane``, ``row``, ``col``, ``lists`` (positions by system), ``sites``, ``unresolved``
    and ``weak`` (candidates below 3).

    .. code-block:: python

        unmatched_examples(path, items, names)
    """
    if not items:
        return
    marks = {"sites": ("#ec4647", "x", 8, "accepted A8 site"), "unresolved": ("#ec4647", "D", 7, "unresolved"),
             "weak": ("#ee7fac", ".", 5, "candidate below 3")}
    with plt.rc_context(PICTURE):
        fig, axes = plt.subplots(2, len(items), figsize=(3.5 * len(items), 7.6), squeeze=False)
        for column, item in zip(axes.T, items, strict=True):
            top, left = (int(np.clip(round(item[k]) - size // 2, 0, 256 - size)) for k in ("row", "col"))
            window = item["plane"][top:top + size, left:left + size]
            for ax, (image, low, high, _) in zip(column, _pictures(window), strict=True):
                ax.imshow(image, cmap="gray", vmin=low, vmax=max(high, low + 1e-12), interpolation="nearest",
                          extent=(left - 0.5, left + size - 0.5, top + size - 0.5, top - 0.5))
                for key, (color, mark, width, _) in marks.items():
                    ax.plot(item[key]["col"], item[key]["row"], linestyle="none", **shape(color, mark),
                            markersize=width)
                for i, system in enumerate(SYSTEMS):
                    own = item["lists"][system]
                    ax.plot(own["col"], own["row"], linestyle="none", **shape(COLOR[system], MARK[system]),
                            markersize=4.5 + 1.5 * i)
                ax.plot(item["col"], item["row"], marker="o", markersize=22, markerfacecolor="none",
                        markeredgecolor="#f2a600", markeredgewidth=1.6)
                ax.set(xlim=(left - 0.5, left + size - 0.5), ylim=(top + size - 0.5, top - 0.5), xticks=[], yticks=[])
            column[0].set_title(item["title"], fontsize=8)
        for ax, scale in zip(axes[:, 0], ("linear", "logarithmic"), strict=True):
            ax.set_ylabel(scale)
        handles = [Line2D([], [], linestyle="none", **shape(COLOR[k], MARK[k]), label=names[k]) for k in SYSTEMS]
        handles += [Line2D([], [], linestyle="none", **shape(c, m), label=t) for c, m, _, t in marks.values()]
        handles += [Line2D([], [], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
                           markeredgecolor="#f2a600", label="the bright false positive")]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
        save(fig, path)


def _pictures(plane: np.ndarray) -> tuple[tuple[np.ndarray, float, float, str], ...]:
    """A measured pattern on a linear and a logarithmic gray scale, with its display range."""
    log = np.log10(np.maximum(plane, 1e-12))
    return ((plane, 0.0, float(np.quantile(plane, 0.995)), "linear"),
            (log, *(float(v) for v in np.quantile(log, (0.02, 1.0))), "logarithmic"))


def outcomes(path: Path, plane: np.ndarray, title: str, lists: Sequence[tuple[str, pd.DataFrame, pd.DataFrame]]
             ) -> None:
    """One measured pattern, linear and logarithmic, with every detection and missed site at the real cutoffs.

    ``lists`` holds a name, the detections (``row``, ``col``, ``status``) and the missed sites (``row``, ``col``).

    .. code-block:: python

        outcomes(path, plane, "zone view, 4 mrad, 260 A", [("Spotiflow U-Net", detections, missed)])
    """
    with plt.rc_context(PICTURE):
        fig, axes = plt.subplots(2, len(lists), figsize=(4.6 * len(lists), 9.9), squeeze=False)
        for line, (image, low, high, scale) in zip(axes, _pictures(plane), strict=True):
            for ax, (name, own, missed) in zip(line, lists, strict=True):
                ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
                status = own["status"]
                for part, (_, color, mark) in zip((own[status == TP], own[status == FP], own[status == IGNORED],
                                                   missed), OUTCOMES, strict=True):
                    ax.plot(part["col"], part["row"], linestyle="none", **shape(color, mark), markersize=4.5)
                ax.set(xticks=[], yticks=[], xlim=(-0.5, plane.shape[1] - 0.5), ylim=(plane.shape[0] - 0.5, -0.5))
                if scale == "linear":
                    n = [int((status == k).sum()) for k in (TP, FP, IGNORED)]
                    ax.set_title(f"{name}\n{n[0]} found, {len(missed)} missed, {n[1]} false, {n[2]} ignored",
                                 fontsize=9)
            line[0].set_ylabel(scale)
        marks = [Line2D([], [], linestyle="none", **shape(c, m), label=n) for n, c, m in OUTCOMES]
        fig.legend(handles=marks, loc="outside lower center", ncol=4)
        fig.suptitle(title, fontsize=10)
        save(fig, path)


def heatmaps(path: Path, title: str, maps: Mapping[str, Sequence[np.ndarray]], names: Mapping[str, str]) -> None:
    """All four predicted heatmaps of one frame for every system. A column has one color scale for all systems.

    ``maps`` holds the logits; the figure shows their sigmoid.

    .. code-block:: python

        heatmaps(path, "zone view, 4 mrad", {"spotiflow": [level_0, level_1, level_2, level_3]}, names)
    """
    seen = {k: [1.0 / (1.0 + np.exp(-np.asarray(z, np.float64))) for z in v] for k, v in maps.items()}
    with plt.rc_context(PICTURE):
        fig, axes = plt.subplots(len(seen), 4, figsize=(13.2, 3.3 * len(seen)), squeeze=False)
        for column in range(4):
            top = max(float(np.quantile(v[column], 0.999)) for v in seen.values())
            for line, (system, v) in zip(axes, seen.items(), strict=True):
                shown = line[column].imshow(v[column], cmap=BLUES, vmin=0, vmax=max(top, 1e-6),
                                            interpolation="nearest")
                line[column].set(xticks=[], yticks=[])
                line[0].set_ylabel(names[system])
            axes[0, column].set_title(f"{LEVEL[column]}, {v[column].shape[0]} x {v[column].shape[1]}")
            fig.colorbar(shown, ax=axes[:, column].tolist(), location="bottom", shrink=0.8, aspect=30)
        fig.suptitle(f"{title}: predicted heatmaps, one scale per column", fontsize=10)
        save(fig, path)


def busiest(sites: pd.DataFrame, size: int = 40) -> tuple[int, int]:
    """Upper left corner of the window of ``size`` pixels, on a grid of half its size, that holds the most sites.

    .. code-block:: python

        busiest(sites_of_the_frame)        # the first of equal windows
    """
    corners = [(r, c) for r in range(0, 257 - size, size // 2) for c in range(0, 257 - size, size // 2)]
    row, col = (sites[k].to_numpy(np.float64) for k in ("row", "col"))
    held = [int(((row >= r) & (row < r + size) & (col >= c) & (col < c + size)).sum()) for r, c in corners]
    return corners[int(np.argmax(held))]


def displacements(path: Path, plane: np.ndarray, title: str, lists: Sequence[tuple[str, pd.DataFrame]],
                  sites: pd.DataFrame, size: int = 40) -> None:
    """The busiest window of a pattern, magnified, with every listed candidate before and after the flow.

    .. code-block:: python

        displacements(path, plane, "zone view, 4 mrad", [("Spotiflow U-Net", candidates)], sites)
    """
    top, left = busiest(sites, size)
    image, low, high, _ = _pictures(plane)[1]
    with plt.rc_context(PICTURE):
        fig, axes = plt.subplots(1, len(lists), figsize=(4.9 * len(lists), 5.6), squeeze=False)
        for ax, (name, own) in zip(axes[0], lists, strict=True):
            ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            ax.plot(sites["col"], sites["row"], linestyle="none", **shape("#ec4647", "s"), markersize=9)
            start, end = own[["raw_col", "raw_row"]].to_numpy(), own[["col", "row"]].to_numpy()
            ax.plot(np.stack([start[:, 0], end[:, 0]]), np.stack([start[:, 1], end[:, 1]]), color="#f2a600",
                    linewidth=1.4)
            ax.plot(start[:, 0], start[:, 1], linestyle="none", **shape("#f2a600", "o"), markersize=5)
            ax.plot(end[:, 0], end[:, 1], linestyle="none", marker=".", color="#f2a600", markersize=6)
            ax.set(xlim=(left - 0.5, left + size - 0.5), ylim=(top + size - 0.5, top - 0.5), title=name)
            ax.tick_params(length=0)
        axes[0, 0].set_ylabel("row (px)")
        marks = [Line2D([], [], linestyle="none", **shape("#ec4647", "s"), label="A8 site"),
                 Line2D([], [], linestyle="none", **shape("#f2a600", "o"), label="raw position"),
                 Line2D([], [], color="#f2a600", marker=".", label="after the flow")]
        fig.legend(handles=marks, loc="outside lower center", ncol=3)
        fig.suptitle(f"{title}: {size} x {size} px window with the most sites, logarithmic", fontsize=10)
        save(fig, path)


def sampling(path: Path, plane: np.ndarray, title: str, pixel: Sequence[int], points: np.ndarray,
             weights: np.ndarray, size: int = 25) -> None:
    """Where one DCNv4 layer reads its nine samples for one pixel, for every channel group. A diagnostic of sampling.

    ``points`` is ``(groups, 9, 2)`` in rows and columns, ``weights`` ``(groups, 9)``. Filled markers have positive
    weights, open ones negative ones; the area follows the size of the weight.

    .. code-block:: python

        sampling(path, plane, "zone view", (120, 88), points, weights)
    """
    image, low, high, _ = _pictures(plane)[1]
    half = max(size // 2, int(np.ceil(np.abs(points - np.asarray(pixel)).max())) + 2)
    with plt.rc_context(PICTURE):
        fig, axes = plt.subplots(1, len(points), figsize=(4.6 * len(points), 5.2), squeeze=False)
        area = 160 * np.abs(weights) / max(float(np.abs(weights).max()), 1e-9) + 14
        for g, (ax, own) in enumerate(zip(axes[0], points, strict=True)):
            ax.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            for positive in (True, False):
                k = (weights[g] >= 0) == positive
                ax.scatter(own[k, 1], own[k, 0], s=area[g, k], facecolors="#338ced" if positive else "none",
                           edgecolors="white" if positive else "#338ced", linewidths=1.2)
            ax.plot(pixel[1], pixel[0], marker="+", color="#ec4647", markersize=12, markeredgewidth=1.8)
            ax.set(xlim=(pixel[1] - half - 0.5, pixel[1] + half + 0.5), title=f"channel group {g}",
                   ylim=(pixel[0] + half + 0.5, pixel[0] - half - 0.5))
            ax.tick_params(length=0)
        axes[0, 0].set_ylabel("row (px)")
        marks = [Line2D([], [], linestyle="none", marker="+", color="#ec4647", markersize=10, label="output pixel"),
                 Line2D([], [], linestyle="none", marker="o", color="#338ced", label="sample, positive weight"),
                 Line2D([], [], linestyle="none", **shape("#338ced", "o"), label="sample, negative weight")]
        fig.legend(handles=marks, loc="outside lower center", ncol=3)
        fig.suptitle(f"Sampling diagnostic of HRVMamba-Small\n{title}", fontsize=10)
        save(fig, path)


__all__ = ["COLOR", "INK", "MUTED", "busiest", "by_angle", "differences", "displacements", "flow_effects", "heatmaps",
           "learning_curves", "outcomes", "recall_curves", "sampling", "unmatched_examples", "unmatched_trend"]
