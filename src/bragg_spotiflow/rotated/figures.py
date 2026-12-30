"""The PNG figures of the report. Every figure but the overlays is drawn from a table that is saved beside it.

A system keeps its color, line and marker everywhere; the released FCU-Net is gray. Views and angles are panels.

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

from bragg_spotiflow.round4.froc import FP, TP
from bragg_spotiflow.round7.figures import INK, MUTED, STYLE, legend_below, limit_line, save, top_of

COLOR = {"spotiflow": "#257de0", "ordinary": "#f47230", "diffusion": "#00b894", "advanced": "#f2a600",
         "fcunet": "#666666"}
LINE = {"spotiflow": "-", "ordinary": (0, (6, 1.5)), "diffusion": (0, (3, 1.2)), "advanced": (0, (6, 1.5, 1.2, 1.5)),
        "fcunet": "-"}
MARK = {"spotiflow": "o", "ordinary": "s", "diffusion": "^", "advanced": "D", "fcunet": "X"}
VIEW = {"Z": "zone views", "F": "free views"}
OUTCOMES = (("found", "#008a17", "o"), ("false positive", "#6a4ce2", "x"), ("missed site", "#ec4647", "s"))


def recall_curves(path: Path, curves: pd.DataFrame, counts: pd.DataFrame, budget: float, names: Mapping[str, str]
                  ) -> None:
    """Recall of all and of weak sites against counted false positives; markers are the real lists.

    .. code-block:: python

        recall_curves(path, tables["curves"], tables["counts"], 50.0, names)
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.4), sharex=True, sharey="row")
        for line, (key, title) in zip(axes, (("all", "all sites"), ("weak", "weakest quarter")), strict=True):
            for ax, (view, text) in zip(line, VIEW.items(), strict=True):
                for system, own in curves[curves["scope"] == view].groupby("system", sort=False):
                    ax.plot(own["fp_per_frame"], 100 * own[key], color=COLOR[system], linestyle=LINE[system],
                            linewidth=1.6, label=names[system])
                    real = counts[(counts["system"] == system) & (counts["scope"] == view)]
                    found, sites = (real["tp"], real["sites"]) if key == "all" else (real["weak_found"],
                                                                                     real["weak_eligible"])
                    ax.scatter(real["fp_per_frame"], 100 * found / sites, color=COLOR[system], marker=MARK[system],
                               s=52, edgecolors="white", linewidths=1.2, zorder=3)
                limit_line(ax, budget, f"{budget:g} FP")
                ax.set_title(f"{text}, {title}", pad=16)
            line[0].set_ylabel("recovered sites (%)")
            line[0].set_ylim(0, top_of(100 * curves[key]))
        for ax in axes[1]:
            ax.set_xlabel("counted false positives per frame")
        legend_below(fig, axes[0, 0], "marker: real cutoff")
        save(fig, path)


def differences(path: Path, comparisons: Mapping[str, Mapping[str, Any]], rules: Mapping[str, float],
                names: Mapping[str, str]) -> None:
    """The primary difference of every comparison with its 95% interval.

    .. code-block:: python

        differences(path, decisions["comparisons"], s.cfg["rules"], names)
    """
    rows = [(k, v) for k, v in comparisons.items() if v["primary"] is not None][::-1]
    if not rows:
        return
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9.6, 1.4 + 0.46 * len(rows)))
        for y, (_, v) in enumerate(rows):
            e = v["primary"]
            ax.plot([100 * e["low"], 100 * e["high"]], [y, y], color=COLOR["spotiflow"], linewidth=2, zorder=2)
            ax.scatter(100 * e["delta"], y, color=COLOR["spotiflow"], s=58, edgecolors="white", linewidths=1.2,
                       zorder=4, label="mean of both views with 95% interval" if y == 0 else None)
            ax.annotate(v["verdict"], (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=8.5,
                        color=INK, annotation_clip=False)
        ax.set_yticks(range(len(rows)), [" minus ".join(names[x] for x in k.split(" - ")) for k, _ in rows])
        ax.tick_params(axis="y", length=0)
        ax.grid(visible=False, axis="y")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        limit_line(ax, 100 * float(rules["gain"]), f"useful gain, {100 * float(rules['gain']):g} points")
        ax.set_xlabel("difference in all-site recall at 50 false positives per frame (points)")
        legend_below(fig, ax)
        save(fig, path)


def flow_effects(path: Path, card: pd.DataFrame, names: Mapping[str, str]) -> None:
    """Recall of each learned system before (open) and after (filled) the flow at three matching radii.

    .. code-block:: python

        flow_effects(path, tables["flow_scorecard"], names)
    """
    shown = (("recall_0.5px", "0.5 px"), ("recall_1px", "1 px"), ("recall", "2 px"))
    systems = [k for k in COLOR if k in set(card["system"])]
    value = card.set_index(["system", "quantity"])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11.0, 4.2))
        for i, system in enumerate(systems):
            for x, (key, _) in enumerate(shown):
                at, r = x + (i - (len(systems) - 1) / 2) * 0.17, value.loc[(system, key)]
                raw, refined = 100 * r["raw"], 100 * r["refined"]
                ax.plot([at, at], [raw, refined], color=COLOR[system], linewidth=2.0, zorder=2)
                ax.scatter(at, raw, marker=MARK[system], s=46, facecolors="white", edgecolors=COLOR[system],
                           linewidths=1.4, zorder=3)
                ax.scatter(at, refined, marker=MARK[system], s=50, color=COLOR[system], zorder=4,
                           label=names[system] if x == 0 else None)
        ax.set_xticks(range(len(shown)), [f"within {text}" for _, text in shown])
        ax.set_ylabel("recall at 50 FP per frame (%)")
        ax.set_ylim(0, top_of(100 * card[card["quantity"].isin([k for k, _ in shown])][["raw", "refined"]]))
        legend_below(fig, ax, "open: raw position; filled: after the flow")
        save(fig, path)


def learning_curves(path: Path, table: pd.DataFrame, names: Mapping[str, str]) -> None:
    """Recall on the small fixed validation panel after every pass, and the mean train loss of the pass. The third panel
    adds the raw positions (dotted) and, for the center decoders, their first evaluation (thin). The losses of the
    systems are different quantities, so each one is shown relative to its own first further pass.

    .. code-block:: python

        learning_curves(path, tables["learning"], names)
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.4), sharex=True)
        curves = dict(list(table[table["system"] != "shared"].groupby("system", sort=False)))
        for ax, (key, title) in zip(axes.flat, (("val_all50_Z", VIEW["Z"]), ("val_all50_F", VIEW["F"]),
                                                ("val_all50", "both views, with raw and first evaluation"),
                                                ("train_loss", "train loss")), strict=True):
            for system, own in curves.items():
                scale = own[key].dropna().iloc[0] if key == "train_loss" else 1.0
                ax.plot(own["pass"], 100 * own[key] / scale, color=COLOR[system], linestyle=LINE[system], linewidth=1.6,
                        marker=MARK[system], markersize=4.5, label=names[system])
                for extra, style in (("val_all50_raw", ":"), ("val_all50_step1", "-")):
                    if key == "val_all50" and extra in own and own[extra].notna().any():
                        ax.plot(own["pass"], 100 * own[extra], color=COLOR[system], linewidth=0.8, linestyle=style)
            ax.set_title(title)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if key != "train_loss":
                ax.set_ylim(0, top_of(100 * table[["val_all50_Z", "val_all50_F", "val_all50"]]))
                ax.set_ylabel("panel recall at 50 FP per frame (%)")
        axes[1, 1].set_ylabel("% of the first further pass")
        for ax in axes[1]:
            ax.set_xlabel("passes over the training frames, shared ones included")
        legend_below(fig, axes[0, 0], "dotted: before the flow; thin: first evaluation")
        save(fig, path)


def by_angle(path: Path, points: pd.DataFrame, budget: float, names: Mapping[str, str]) -> None:
    """Recall of all, weak and visible sites at the main budget in every view and angle.

    .. code-block:: python

        by_angle(path, tables["points"], 50.0, names)
    """
    use = points[(points["point"] == f"{budget:g}") & points["scope"].str.contains("_")]
    groups = {"all": "all sites", "weak": "weakest quarter", "visible": "visible sites"}
    systems = [k for k in COLOR if k in set(use["system"])]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), sharey=True)
        for ax, (group, title) in zip(axes, groups.items(), strict=True):
            own = use[use["group"] == group]
            for i, system in enumerate(systems):
                one = own[own["system"] == system]
                x = one["scope"].map({k: n for n, k in enumerate(("Z_1", "Z_2", "Z_4", "F_1", "F_2", "F_4"))})
                ax.scatter(x + (i - (len(systems) - 1) / 2) * 0.15, 100 * one["value"], color=COLOR[system],
                           marker=MARK[system], s=46, edgecolors="white", linewidths=1.0, zorder=3,
                           label=names[system])
            ax.set_xticks(range(6), ["Z 1", "Z 2", "Z 4", "F 1", "F 2", "F 4"])
            ax.axvline(2.5, color=MUTED, linewidth=0.8)
            ax.set_title(title)
            ax.set_xlabel("view and semiangle (mrad)")
        axes[0].set_ylabel(f"recall at {budget:g} FP per frame (%)")
        axes[0].set_ylim(0, top_of(100 * use[use["group"].isin(groups)]["value"]))
        legend_below(fig, axes[0])
        save(fig, path)


def shape(color: str, mark: str) -> dict[str, Any]:
    """An open marker: the outcome is told by its shape as well as by its color.

    .. code-block:: python

        ax.plot(x, y, linestyle="none", **shape("#008a17", "o"))
    """
    return {"marker": mark, "markerfacecolor": "none", "markeredgecolor": color, "markeredgewidth": 0.9}


def overlay(path: Path, plane: np.ndarray, title: str, lists: Sequence[tuple[str, pd.DataFrame, pd.DataFrame]]
            ) -> None:
    """One measured pattern, linear and logarithmic, with the outcome of every system at its real cutoff.

    ``lists`` holds a name, the detections (``row``, ``col``, ``status``) and the missed sites (``row``, ``col``).

    .. code-block:: python

        overlay(path, plane, "zone view, 4 mrad, 260 A", [("Spotiflow", detections, missed)])
    """
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig, axes = plt.subplots(2, len(lists), figsize=(3.1 * len(lists), 6.9), squeeze=False)
        images = (plane, "gray", (0, np.quantile(plane, 0.995)), "linear"), (
            np.log10(np.maximum(plane, 1e-12)), "gray", np.quantile(np.log10(np.maximum(plane, 1e-12)), (0.02, 1.0)),
            "logarithmic")
        for line, (image, cmap, limits, scale) in zip(axes, images, strict=True):
            for ax, (name, own, missed) in zip(line, lists, strict=True):
                ax.imshow(image, cmap=cmap, vmin=limits[0], vmax=limits[1], interpolation="nearest")
                for table, (_, color, mark) in zip((own[own["status"] == TP], own[own["status"] == FP], missed),
                                                   OUTCOMES, strict=True):
                    ax.plot(table["col"], table["row"], linestyle="none", **shape(color, mark), markersize=4.5)
                ax.set(xticks=[], yticks=[], xlim=(-0.5, plane.shape[1] - 0.5), ylim=(plane.shape[0] - 0.5, -0.5))
                if scale == "linear":
                    counts = [int((own["status"] == k).sum()) for k in (TP, FP)]
                    ax.set_title(f"{name}\n{counts[0]} found, {len(missed)} missed, {counts[1]} false", fontsize=8.5)
            line[0].set_ylabel(scale)
        marks = [Line2D([], [], linestyle="none", **shape(c, m), label=n) for n, c, m in OUTCOMES]
        fig.legend(handles=marks, loc="outside lower center", ncol=3)
        fig.suptitle(title, fontsize=10)
        save(fig, path)


__all__ = ["COLOR", "by_angle", "differences", "flow_effects", "learning_curves", "overlay", "recall_curves"]
