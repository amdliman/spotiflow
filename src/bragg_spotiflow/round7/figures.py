"""Standalone PNG figures of the package; each one is drawn only from tables that are exported beside it.

Original is always blue with circles and solid lines, Mixed orange with squares and dashed lines. The kind of view is
a panel, never a color. Values at 50 false positives per frame are interpolated between two real lists; error counts
use a real list at or below that cost. Every caption says which one it shows.

.. code-block:: python

    draw_all(package, budget=50.0, rules=s.r7["rules"])["file"]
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
from matplotlib.ticker import MaxNLocator

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"Original": "#257de0", "Mixed": "#f47230"}
MARK = {"Original": "o", "Mixed": "s"}
LINE = {"Original": "-", "Mixed": (0, (6, 1.5))}
ARMS = ("Original", "Mixed")
VIEW = {"U": "U: original views", "Z": "Z: stored zone views", "F": "F: stored free views"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
# Outcomes of a site in the order in which they are tested; hues of the two arms are left out.
OUTCOMES = {"found": ("found", "#00b894"), "matched_elsewhere": ("its candidate went to another site", "#f2a600"),
            "below_cutoff": ("candidate below the cutoff", "#ee7fac"),
            "suppressed_by_nms": ("candidate suppressed", "#008a17"),
            "moved_by_refinement": ("moved away by the flow", "#6a4ce2"),
            "no_raw_maximum": ("no candidate within 2 px", "#ec4647")}
GROUP = {"weak": "Weakest quarter", "visible": "Visible sites", "bright_ref": "Bright true sites", "all": "All sites",
         "pair_primary": "Close pairs, both centers"}
LOSS = {"catalog_only": "folder in the archive", "incomplete": "all three angles stored",
        "identity_conflict": "identity confirmed", "distorted_parent": "source cell not distorted",
        "technical": "technical checks passed",
        "registration": "planes aligned", "duplicate": "no exact copy", "conflict": "no conflicting copy",
        "label_failure": "labels complete", "unmatched_parent": "parent has U, Z and F",
        "extra_training_view": "selected by hash"}
STYLE = {"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
         "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
         "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
         "axes.spines.right": False, "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "legend.frameon": False,
         "figure.dpi": 100, "savefig.dpi": 160, "axes.titlelocation": "left", "figure.constrained_layout.use": True}


def save(fig: plt.Figure, path: Path) -> None:
    """Write a figure on a white background and close it.

    .. code-block:: python

        save(fig, folder / "figures" / "effects.png")
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def dots(ax: plt.Axes, x: Any, y: Any, arm: str, **kwargs: Any) -> None:
    """Markers of one arm with a white ring that keeps overlapping ones apart."""
    options = {"s": 46, "linewidths": 1.2, "edgecolors": "white", "zorder": 3} | kwargs
    ax.scatter(x, y, color=COLOR[arm], marker=MARK[arm], **options)


def arm_lines(ax: plt.Axes, table: pd.DataFrame, x: str, y: str, scale: float = 1.0, text: str = "",
              marks: bool = False, **kwargs: Any) -> None:
    """One line per seed for both arms; only the first seed enters the legend, as the arm followed by ``text``."""
    for arm in ARMS:
        for k, (_, one) in enumerate(table[table["arm"] == arm].groupby("seed")):
            ax.plot(one[x], scale * one[y], color=COLOR[arm], linestyle=LINE[arm], marker=MARK[arm] if marks else None,
                    markersize=5, label=f"{arm}{text}" if k == 0 else None, **kwargs)


def limit_line(ax: plt.Axes, value: float, text: str, vertical: bool = True, align: str = "center") -> None:
    """A dashed reference line with its name at the edge of the panel; ``align`` places the name of a vertical one."""
    (ax.axvline if vertical else ax.axhline)(value, color=MUTED, linewidth=1.4, linestyle=(0, (4, 2.7)), zorder=1)
    ax.annotate(text, (value, 1.0) if vertical else (1.0, value),
                xycoords=("data", "axes fraction") if vertical else ("axes fraction", "data"),
                xytext=(0, 3) if vertical else (-2, 3), textcoords="offset points",
                ha=align if vertical else "right", fontsize=8, color=MUTED, annotation_clip=False)


def legend_below(fig: plt.Figure, ax: plt.Axes, note: str = "") -> None:
    """The legend of a panel below the whole figure, where it hides no data; ``note`` follows the entries."""
    handles, labels = ax.get_legend_handles_labels()
    if note:
        handles, labels = [*handles, plt.Line2D([], [], linestyle="none")], [*labels, note]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8.5)


def top_of(values: Any, least: float = 0.01) -> float:
    """Upper axis limit a little above the largest finite value."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return 1.08 * max(float(v.max()), least) if len(v) else least


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------


def eligibility(path: Path, table: pd.DataFrame) -> None:
    """Views left after every check, in the order of the checks, for the two open roles and the three kinds of view.

    .. code-block:: python

        eligibility(out, tables["eligibility"])
    """
    t = table[(table["system"] == "all") & table["kind"].isin(list(VIEW))]
    present = [k for k in LOSS if (t["outcome"] == k).any()]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 1.6 + 0.62 * (len(present) + 1)), sharey=True)
        for line, (role, name) in zip(axes, (("detector", "detector training"), ("validation", "validation")),
                                      strict=True):
            for ax, (kind, view) in zip(line, VIEW.items(), strict=True):
                n = t[(t["role"] == role) & (t["kind"] == kind)].set_index("outcome")["views"]
                left = float(n.get("before", 0))
                steps = [("listed in the catalogs", left)]
                for k in present:
                    left -= float(n.get(k, 0))
                    steps.append((LOSS[k], left))
                values = [v for _, v in steps]
                ax.barh(range(len(steps)), values, height=0.62, color=COLOR["Original"])
                for y, v in enumerate(values):
                    ax.annotate(f"{v:,.0f}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
                ax.set_yticks(range(len(steps)), [s for s, _ in steps])
                ax.set(title=f"{view}, {name}", xlim=(0, 1.16 * max(max(values), 1)))
                ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
                ax.grid(axis="y", visible=False)
        axes[0, 0].invert_yaxis()
        for ax in axes[1]:
            ax.set_xlabel("views left (each view has 3 angles and 25 depths)")
        save(fig, path)


def crystal_systems(path: Path, table: pd.DataFrame) -> None:
    """Original specimens per crystal system before and after the exclusions, for the two open roles.

    .. code-block:: python

        crystal_systems(out, tables["crystal_systems"])
    """
    systems = list(table.groupby("system")["parents_before"].sum().sort_values(ascending=False).index)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(systems) + 1.5), sharey=True)
        for ax, (role, name) in zip(axes, (("detector", "Detector training"), ("validation", "Validation")),
                                    strict=True):
            t = table[table["role"] == role].set_index("system").reindex(systems).fillna(0)
            y = np.arange(len(systems))
            ax.barh(y, t["parents_before"], height=0.62, color="#d6d6d6", label="in the archive")
            ax.barh(y, t["parents_used"], height=0.62, color=COLOR["Original"], label="in the paired comparison")
            for k, (n, used) in enumerate(zip(t["parents_before"], t["parents_used"], strict=True)):
                ax.annotate(f"{used:.0f} of {n:.0f}", (n, k), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=8)
            ax.set_yticks(y, systems)
            ax.set(title=name, xlabel="original specimens", xlim=(0, 1.2 * max(float(t["parents_before"].max()), 1)))
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        legend_below(fig, axes[0])
        save(fig, path)


def coverage_by_role(path: Path, table: pd.DataFrame) -> None:
    """Families, views and frames that every part of the study contains.

    .. code-block:: python

        coverage_by_role(out, tables["coverage_by_role"])
    """
    names = {"train": "training", "primary": "primary validation", "additional": "additional validation",
             "additional-unmatched": "unmatched validation"}
    t = table[table["part"].isin(list(names))]
    label = [f"{names[p]}, {k}" for p, k in zip(t["part"], t["kind"], strict=True)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 0.34 * len(t) + 1.3), sharey=True)
        for ax, (key, title) in zip(axes, (("families", "Material families"), ("views", "Views"), ("frames", "Frames")),
                                    strict=True):
            ax.barh(range(len(t)), t[key], height=0.62, color=COLOR["Original"])
            for y, v in enumerate(t[key]):
                ax.annotate(f"{v:,.0f}", (v, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
            ax.set_yticks(range(len(t)), label)
            ax.set(title=title, xlim=(0, 1.22 * max(float(t[key].max()), 1)))
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Primary comparison
# ---------------------------------------------------------------------------------------------------------------------


def results_by_view(path: Path, points: pd.DataFrame, budget: float) -> None:
    """Recall of every group of sites at the budget, per kind of view, arm and seed.

    .. code-block:: python

        results_by_view(out, tables["operating_points"], 50)
    """
    t = points[(points["part"] == "primary") & (points["angle"].astype(str) == "all") & (points["radius_px"] == 2)
               & (points["fp_per_frame"] == budget)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, sharex=True)
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            for (y, group), arm in ((x, a) for x in enumerate(GROUP) for a in ARMS):
                own = 100 * t[(t["kind"] == kind) & (t["group"] == group) & (t["arm"] == arm)]["value"]
                level = y + (-0.14 if arm == "Original" else 0.14)
                ax.plot([own.min(), own.max()], [level] * 2, color=COLOR[arm], linewidth=2, zorder=2)
                dots(ax, own, [level] * len(own), arm, s=40, label=arm if y == 0 else None)
                if len(own) and np.isfinite(own).all():
                    ax.annotate(f"{own.mean():.1f}", (own.max(), level), xytext=(7, 0), textcoords="offset points",
                                va="center", fontsize=7.5)
            ax.set_yticks(range(len(GROUP)), list(GROUP.values()))
            ax.set(title=view, xlabel=f"recovered at {budget:g} FP per frame (%)")
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, top_of([a.get_xlim()[1] for a in axes]))
        legend_below(fig, axes[0], "one marker per seed, number: mean")
        save(fig, path)


def differences(path: Path, effects: pd.DataFrame, rules: Mapping[str, float]) -> None:
    """Mixed minus Original with family intervals: recall in points, and the change of bright false positives.

    .. code-block:: python

        differences(out, tables["effects"], rules)
    """
    names = {"U": "U", "Z": "Z", "F": "F", "ZF": "mean of Z and F"}
    rows = [("weak@50", k, f"Weakest quarter, {names[k]}") for k in ("ZF", "Z", "F", "U")]
    rows += [(f"{g}@50", "ZF", f"{n}, {names['ZF']}") for g, n in GROUP.items() if g != "weak"]
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.4 * len(rows) + 1.6), width_ratios=[1.5, 1])
        panels = ((left, rows, "difference", 100.0, "Mixed minus Original (percentage points)"),
                  (right, [("bright_fp@recall", k, names[k]) for k in ("ZF", "Z", "F", "U")], "reduction", 100.0,
                   "fewer bright false positives at equal recall (%)"))
        for ax, own, measure, scale, label in panels:
            t = effects[effects["measure"] == measure].set_index(["quantity", "scope"])
            seeds = [c for c in t if c.startswith("effect_seed")]
            for y, (quantity, scope, _) in enumerate(own):
                if (quantity, scope) not in t.index:
                    continue
                e = t.loc[(quantity, scope)]
                ax.hlines(y, scale * e["low"], scale * e["high"], color=INK, linewidth=2)
                ax.scatter(scale * e[seeds].astype(float), [y] * len(seeds), s=22, color="#9c9c9c", zorder=3,
                           label="each seed" if y == 0 else None)
                ax.scatter(scale * e["delta"], y, s=60, color=INK, marker="D", edgecolors="white", zorder=4,
                           label="mean of the seeds, 95 % family interval" if y == 0 else None)
            ax.axvline(0, color=MUTED, linewidth=1)
            ax.set_yticks(range(len(own)), [n for *_, n in own])
            ax.set_ylim(len(own) - 0.5, -0.7)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(label)
        # The two names point away from each other, so they stay apart at any scale.
        limit_line(left, 100 * float(rules["weak_gain"]), f"useful gain +{100 * float(rules['weak_gain']):g}",
                   align="left")
        limit_line(left, -100 * float(rules["safeguard"]), f"safeguard -{100 * float(rules['safeguard']):g}",
                   align="right")
        limit_line(right, 100 * float(rules["bright_reduction"]),
                   f"useful reduction {100 * float(rules['bright_reduction']):g}")
        legend_below(fig, left)
        save(fig, path)


def training_curves(path: Path, table: pd.DataFrame) -> None:
    """Training loss, held-out loss and held-out weak recall after every pass, one line per fit.

    .. code-block:: python

        training_curves(out, tables["learning_curves"])
    """
    panels = [("train_loss", "Training loss (own exposures of each arm)", 1.0),
              ("val_loss_ZF", "Held-out loss, mean of Z and F", 1.0),
              ("val_weak50_ZF", "Held-out weak recall at 50 FP (%), mean of Z and F", 100.0),
              ("val_weak50_U", "Held-out weak recall at 50 FP (%), U", 100.0)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
        for ax, (key, title, scale) in zip(axes, panels, strict=True):
            arm_lines(ax, table, "pass", key, scale, marks=True)
            ax.set(xlabel="completed passes", xticks=sorted(table["pass"].unique()),
                   ylim=(0, top_of(scale * table[key])))
            ax.set_title(title, fontsize=9)
        legend_below(fig, axes[0], "one line per seed")
        save(fig, path)


def recall_curves(path: Path, curves: pd.DataFrame, cutoffs: pd.DataFrame, budget: float) -> None:
    """Recall against false positives per frame; the large markers are the real lists at the frozen cutoffs.

    .. code-block:: python

        recall_curves(out, tables["curves"], tables["frozen_cutoffs"], 50)
    """
    t = curves[(curves["part"] == "primary") & (curves["angle"].astype(str) == "all")]
    real = cutoffs[(cutoffs["part"] == "primary") & (cutoffs["cutoff_from"] == "pooled")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), sharex=True, sharey="row")
        for line, (key, found, sites, title) in zip(axes, (
                ("weak", "weak_found", "weak_sites", "weakest quarter"), ("all", "tp", "sites", "all sites")),
                strict=True):
            for ax, (kind, view) in zip(line, VIEW.items(), strict=True):
                arm_lines(ax, t[t["kind"] == kind], "fp_per_frame", key, 100.0, linewidth=1.5)
                for arm in ARMS:
                    r = real[(real["scope"] == kind) & (real["arm"] == arm)]
                    dots(ax, r["fp_per_frame"], 100 * r[found] / r[sites], arm, s=60)
                limit_line(ax, budget, f"{budget:g} FP")
                ax.set_title(f"{view}, {title}", fontsize=9, pad=16)
            line[0].set_ylabel("recovered sites (%)")
            line[0].set_ylim(0, top_of(100 * t[t["kind"].isin(list(VIEW))][key]))
        for ax in axes[1]:
            ax.set_xlabel("counted false positives per frame")
        legend_below(fig, axes[0, 0], "one line per seed, marker: frozen cutoff")
        save(fig, path)


def family_differences(path: Path, table: pd.DataFrame) -> None:
    """Change of weak recall in every validation family, sorted; the light dots are the two seeds.

    Families whose recall is undefined at the budget are not drawn; their number is in the title.

    .. code-block:: python

        family_differences(out, tables["family_changes"])
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharey=True)
        for ax, (scope, title) in zip(axes, {"ZF": "Mean of Z and F", "Z": VIEW["Z"], "F": VIEW["F"]}.items(),
                                      strict=True):
            own = table[table["scope"] == scope]
            t = own[own["delta"].notna()].sort_values("delta", ignore_index=True)
            x, seeds = np.arange(len(t)), [c for c in t if c.startswith("seed")]
            ax.axhline(0, color=MUTED, linewidth=1)
            for c in seeds:
                ax.scatter(x, 100 * t[c], s=14, color="#b5b5b5", zorder=2, label="each seed" if c == seeds[0] else None)
            better = t["delta"] > 0
            for sign, arm, text in ((better, "Mixed", "mean of the seeds, Mixed recovers more"),
                                    (~better, "Original", "mean of the seeds, Original recovers as many or more")):
                dots(ax, x[sign], 100 * t["delta"][sign], arm, s=36, label=text)
            undefined = f", {len(own) - len(t)} undefined" if len(t) < len(own) else ""
            ax.set_title(f"{title}, Mixed recovers more weak sites in {int(better.sum())} of {len(t)} families"
                         f"{undefined}")
            ax.set(xticks=[], ylabel="points")
        axes[-1].set_xlabel("validation families, sorted in each panel")
        legend_below(fig, axes[0])
        save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------------------------------------------------------


def site_outcomes(path: Path, table: pd.DataFrame) -> None:
    """First reason why weak sites are missed in the longest real list within the budget, mean of the seeds.

    .. code-block:: python

        site_outcomes(out, tables["outcomes"])
    """
    t = table[table["point"] == "prefix"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
        for ax, (group, title) in zip(axes, (("weak", "Weakest quarter"), ("visible_weak", "Visible weak sites")),
                                      strict=True):
            rows = [(k, a) for k in VIEW for a in ARMS]
            for y, (kind, arm) in enumerate(rows):
                own = t[(t["group"] == group) & (t["kind"] == kind) & (t["arm"] == arm)]
                total, left = max(float(own["sites"].sum()), 1.0), 0.0
                for key, (_, color) in OUTCOMES.items():
                    share = 100 * float(own[key].sum()) / total
                    ax.barh(y, share, left=left, height=0.66, color=color, edgecolor="white", linewidth=1.6)
                    if share >= 7:
                        ax.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center", fontsize=8, color="white"
                                if key in ("suppressed_by_nms", "moved_by_refinement", "no_raw_maximum") else INK)
                    left += share
            ax.set_yticks(range(len(rows)), [f"{k}, {a}" for k, a in rows])
            ax.set(title=title, xlim=(0, 100), xlabel="share of the sites (%)")
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in OUTCOMES.values()], ncol=6,
                   loc="outside lower center", fontsize=8)
        save(fig, path)


def close_pairs(path: Path, table: pd.DataFrame) -> None:
    """Share of the 2.5 to 4 px pairs that still have two usable peaks after every step.

    .. code-block:: python

        close_pairs(out, tables["pair_summary"])
    """
    steps = {"ideal_both_accurate": "ideal\ntarget", "raw": "raw\npeaks", "survive": "after\nsuppression",
             "refined": "after\nflow", "associated": "two\nmatches", "recovered_prefix": "within\nbudget"}
    t = table[table["division"] == "all"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), sharey=True)
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            for arm in ARMS:
                own = t[(t["kind"] == kind) & (t["arm"] == arm)]
                for k, (_, r) in enumerate(own.iterrows()):
                    share = [100 * float(r[c]) / max(float(r["pairs"]), 1) for c in steps]
                    ax.plot(range(len(steps)), share, color=COLOR[arm], linestyle=LINE[arm], marker=MARK[arm],
                            markersize=5, label=arm if k == 0 else None)
            pairs = own["pairs"].max() if len(own) else 0
            ax.set_xticks(range(len(steps)), list(steps.values()), fontsize=8)
            ax.set(title=f"{view}, {pairs:,.0f} pairs", ylim=(0, 104))
        axes[0].set_ylabel("pairs with two separate peaks (%)")
        legend_below(fig, axes[0], "one line per seed")
        save(fig, path)


def pair_transitions(path: Path, table: pd.DataFrame) -> None:
    """Outcome of the same close pair under Original (rows) and Mixed (columns), counts over both seeds.

    .. code-block:: python

        pair_transitions(out, tables["pair_transitions"])
    """
    order = ["recovered", "below the cutoff", "peaks compete or lie off center", "one merged peak", "no peak"]
    short = ["recovered", "below\ncutoff", "compete or\noff center", "merged", "no peak"]
    t = table[table["group"] == "primary"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            m = t[t["kind"] == kind].pivot_table(index="before", columns="after", values="size", aggfunc="sum")
            m = m.reindex(index=order, columns=order).fillna(0).to_numpy()
            share = m / max(m.sum(), 1)
            ax.imshow(share, cmap=BLUES, vmin=0, vmax=max(share.max(), 1e-9), aspect="auto")
            for (i, j), v in np.ndenumerate(m):
                ax.text(j, i, f"{v:,.0f}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 * share.max() else INK)
            ax.set_xticks(range(len(order)), short, fontsize=7.5)
            ax.set_yticks(range(len(order)), short, fontsize=7.5)
            ax.set(title=view, xlabel="with Mixed")
            ax.grid(False)
            ax.spines[:].set_visible(False)
        axes[0].set_ylabel("with Original")
        save(fig, path)


def bright_errors(path: Path, curves: pd.DataFrame, targets: Mapping[str, float]) -> None:
    """Bright false positives against the recall of all sites; the dashed line is the frozen common recall.

    .. code-block:: python

        bright_errors(out, tables["curves"], {"U": 0.6, "Z": 0.5, "F": 0.5})
    """
    t = curves[(curves["part"] == "primary") & (curves["angle"].astype(str) == "all")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            own = t[t["kind"] == kind].assign(recall=lambda d: 100 * d["all"])
            arm_lines(ax, own, "recall", "bright_fp", linewidth=1.5)
            limit_line(ax, 100 * targets[kind], f"common recall {100 * targets[kind]:.1f} %")
            ax.set_title(view, pad=16)
            ax.set(xlabel="recovered sites, all strengths (%)", ylim=(0, top_of(own["bright_fp"])))
        axes[0].set_ylabel("bright false positives per frame")
        legend_below(fig, axes[0], "one line per seed")
        save(fig, path)


def center_errors(path: Path, table: pd.DataFrame) -> None:
    """Cumulative distance between matched detections and their sites, before and after the flow correction.

    .. code-block:: python

        center_errors(out, tables["center_errors"])
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), sharey=True)
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            for arm in ARMS:
                for position, width, text in (("anchor", 0.9, "integer peak"), ("refined", 2.2, "after the flow")):
                    own = table[(table["kind"] == kind) & (table["arm"] == arm) & (table["position"] == position)]
                    n = own.groupby("error_from_px")["matches"].sum()
                    edge = np.r_[0.0, n.index.to_numpy(float) + (n.index[1] - n.index[0])]
                    ax.plot(edge, 100 * np.r_[0, np.cumsum(n)] / max(n.sum(), 1), color=COLOR[arm],
                            linestyle=LINE[arm], linewidth=width, label=f"{arm}, {text}")
            ax.set(title=view, xlabel="distance to the matched A8 center (px)", xlim=(0, 2), ylim=(0, 103))
        axes[0].set_ylabel("matched detections (%)")
        legend_below(fig, axes[0])
        save(fig, path)


def chance_coverage(path: Path, table: pd.DataFrame) -> None:
    """Weak sites near a candidate against the same number of random points in the same frames (fixed panel).

    .. code-block:: python

        chance_coverage(out, tables["chance"])
    """
    rows = [(n, c, r) for n in ("raw anchors", "refined", "refined, above cutoff")
            for c in ("any_weak", "distinct_weak_only") for r in (2.0, 1.0)]
    text = {"any_weak": "any candidate", "distinct_weak_only": "own candidate"}
    t = table[table["alpha_mrad"].astype(str) == "all"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.36 * len(rows) + 1.5), sharey=True, sharex=True)
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            for (y, (stage, coverage, radius)), arm in ((x, a) for x in enumerate(rows) for a in ARMS):
                own = t[(t["kind"] == kind) & (t["stage"] == stage) & (t["coverage"] == coverage)
                        & (t["radius_px"] == radius) & (t["arm"] == arm)]
                level = y + (-0.17 if arm == "Original" else 0.17)
                dots(ax, 100 * own["observed"], [level] * len(own), arm, s=30, label=arm if y == 0 else None)
                ax.scatter(100 * own["null_mean"], [level] * len(own), s=42, color=INK, marker="|", zorder=4,
                           label="random points" if y == 0 and arm == "Mixed" else None)
            ax.set_yticks(range(len(rows)), [f"{n}, {text[c]}, {r:g} px" for n, c, r in rows], fontsize=8)
            ax.set(title=view, xlabel="weak sites covered (%)", xlim=(0, 103))
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        legend_below(fig, axes[0])
        save(fig, path)


def contrast_bands(path: Path, table: pd.DataFrame) -> None:
    """Weak recall against measured contrast in bands frozen on U training sites, zone and free views pooled.

    .. code-block:: python

        contrast_bands(out, tables["contrast"])
    """
    t = table[table["kind"].isin(["Z", "F"]) & (table["band"] >= 0)]
    t = t.assign(hits=t["recall"] * t["sites"], near=t["candidate_share"] * t["sites"])
    t = t.groupby(["alpha_mrad", "band", "arm", "seed"], as_index=False)[["hits", "near", "sites"]].sum()
    t = t.assign(recall=t["hits"] / t["sites"], candidate=t["near"] / t["sites"])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), sharey=True)
        for ax, angle in zip(axes, (1, 2, 4), strict=True):
            own = t[t["alpha_mrad"] == angle].assign(band=lambda d: d["band"] + 1)
            arm_lines(ax, own, "band", "recall", 100.0, ", found", marks=True)
            arm_lines(ax, own, "band", "candidate", 100.0, ", candidate within 2 px", linewidth=0.8, alpha=0.7)
            ax.set(title=f"{angle} mrad", xlabel="contrast band (1 faintest, 10 strongest)", xticks=range(1, 11),
                   ylim=(0, 103))
        axes[0].set_ylabel("weak sites (%)")
        legend_below(fig, axes[0], "one line per seed")
        save(fig, path)


def background_controls(path: Path, table: pd.DataFrame) -> None:
    """Detections near weak sites and near matched background places of the same frame.

    .. code-block:: python

        background_controls(out, tables["proximity"])
    """
    t = table[(table["control"] == "same radius and crowding") & (table["group"] == "weak")
              & (table["radius_px"] == 2.0) & table["stage"].isin(["raw anchors", "refined", "refined, above cutoff"])]
    rows = [(s, a) for s in ("raw anchors", "refined", "refined, above cutoff") for a in (1, 2, 4)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13, 0.4 * len(rows) + 1.5), sharey=True, sharex=True)
        for ax, (kind, view) in zip(axes, VIEW.items(), strict=True):
            for (y, (stage, angle)), arm in ((x, a) for x in enumerate(rows) for a in ARMS):
                own = t[(t["kind"] == kind) & (t["stage"] == stage) & (t["alpha_mrad"] == angle) & (t["arm"] == arm)]
                site, control = (100 * own[c].mean() for c in ("site_rate", "control_rate"))
                level = y + (-0.17 if arm == "Original" else 0.17)
                ax.plot([control, site], [level] * 2, color=COLOR[arm], linewidth=1.6, zorder=2)
                dots(ax, [site], [level], arm, s=40, label=f"{arm}, weak site" if y == 0 else None)
                ax.scatter([control], [level], s=34, facecolors="white", edgecolors=COLOR[arm], marker=MARK[arm],
                           linewidths=1.4, zorder=3, label=f"{arm}, background" if y == 0 else None)
            ax.set_yticks(range(len(rows)), [f"{s}, {a} mrad" for s, a in rows], fontsize=8)
            ax.set(title=view, xlabel="places with a detection within 2 px (%)", xlim=(0, 103))
            ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        legend_below(fig, axes[0])
        save(fig, path)


def query_ceilings(path: Path, table: pd.DataFrame) -> None:
    """Best possible recall and overflowing frames for a fixed number of queries, on detector-training frames.

    .. code-block:: python

        query_ceilings(out, tables["capacity"])
    """
    t = table[table["division"] == "all"]
    colors = {"accepted": "#257de0", "accepted and unresolved": "#6a4ce2"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        for ax, (key, title) in zip(axes, (("ceiling", "Highest possible recall (%)"),
                                           ("overflow", "Frames with more sites than queries (%)")), strict=True):
            for target, color in colors.items():
                own = t[t["target"] == target].sort_values("queries")
                ax.plot(own["queries"], 100 * own[key], color=color, marker="o", markersize=5, label=target,
                        linestyle="-" if target == "accepted" else (0, (6, 1.5)))
            ax.set(title=title, xlabel="queries per frame", ylim=(0, 104), xticks=sorted(t["queries"].unique()))
            ax.tick_params(axis="x", labelsize=7.5)
        legend_below(fig, axes[0], "sites that need a query")
        save(fig, path)


def draw_all(folder: Path, budget: float, rules: Mapping[str, float], targets: Mapping[str, float]) -> pd.DataFrame:
    """Draw every figure from the tables of the package; returns file, title, caption and sources.

    .. code-block:: python

        draw_all(s.package, 50.0, s.r7["rules"], seal["recall_targets"])
    """
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(folder / "tables" / f"{name}.csv.gz", keep_default_na=True, low_memory=False)

    interpolated = f"Values at {budget:g} FP per frame are interpolated between two real lists."
    real = f"Counts are those of the longest real list with at most {budget:g} FP per frame in each kind of view."
    jobs: list[tuple[str, str, str, tuple[str, ...], Callable[..., None], tuple[Any, ...]]] = [
        ("eligibility", "Views left after every eligibility check",
         "Checks are applied in the order shown; a view counts at the first check that it fails.", ("eligibility",),
         eligibility, ()),
        ("crystal_systems", "Original specimens per crystal system before and after the exclusions",
         "Systems with few surviving specimens support no conclusion.", ("crystal_systems",), crystal_systems, ()),
        ("coverage_by_role", "Families, views and frames in every part",
         "Training uses a fixed subset of children; every view has three angles and 25 depths.",
         ("coverage_by_role",), coverage_by_role, ()),
        ("results_by_view", f"Recall at {budget:g} FP per frame by kind of view", interpolated, ("operating_points",),
         results_by_view, (budget,)),
        ("differences", "Mixed minus Original with 95 % family intervals",
         (f"{interpolated} The useful gain applies to the first row, the safeguard to visible and bright true sites. "
          "Bright false positives are compared at the recall that both Original seeds reach."),
         ("effects",), differences, (rules,)),
        ("training_curves", "Learning curves on the fixed progress panel",
         "The panel is a subset of primary validation and was not used to choose a model.", ("learning_curves",),
         training_curves, ()),
        ("recall_curves", "Recall against counted false positives per frame",
         "Lines join real lists. Large markers are the real lists at the cutoff frozen over U, Z and F together.",
         ("curves", "frozen_cutoffs"), recall_curves, (budget,)),
        ("family_differences", "Change of weak recall per validation family", interpolated, ("family_changes",),
         family_differences, ()),
        ("site_outcomes", "First reason why weak sites are missed", real, ("outcomes",), site_outcomes, ()),
        ("close_pairs", "Close pairs that stay separate after every step", real, ("pair_summary",), close_pairs, ()),
        ("pair_transitions", "Outcome of the same close pair with both methods", f"{real} Both seeds are added.",
         ("pair_transitions",), pair_transitions, ()),
        ("bright_errors", "Bright false positives against recall",
         "Bright means at least the 90th percentile of measured training intensity at the same angle.", ("curves",),
         bright_errors, (targets,)),
        ("center_errors", "Distance to the matched center before and after the flow correction", real,
         ("center_errors",), center_errors, ()),
        ("chance_coverage", "Weak sites near a candidate, compared with random points",
         "Fixed diagnostic panel only. Black ticks are the mean of repeated random placements with equal counts.",
         ("chance",), chance_coverage, ()),
        ("contrast_bands", "Weak recall against measured contrast", f"{real} Zone and free views are pooled.",
         ("contrast",), contrast_bands, ()),
        ("background_controls", "Detections near weak sites and near matched background",
         "Proximity counts, not recall: one detection can serve several places.", ("proximity",),
         background_controls, ()),
        ("query_ceilings", "What a fixed number of queries could reach at best",
         "Detector-training frames, actual counts per frame.", ("capacity",), query_ceilings, ())]
    rows = []
    for name, title, caption, sources, draw, more in jobs:
        draw(folder / "figures" / f"{name}.png", *(read(x) for x in sources), *more)
        rows.append({"file": f"figures/{name}.png", "title": title, "caption": caption,
                     "sources": "; ".join(f"tables/{x}.csv.gz" for x in sources)})
    return pd.DataFrame(rows)


__all__: Sequence[str] = ["ARMS", "COLOR", "LINE", "MARK", "STYLE", "VIEW", "draw_all", "save"]
