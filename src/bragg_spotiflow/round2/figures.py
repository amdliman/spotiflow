"""Round 2 figures from saved tables only (no GPU, no model). Every figure has a CSV or Parquet table behind it.

Colors follow the model everywhere: E1 blue, E2 orange, v2 C2 aqua. Overlay symbols: TP green circle, FP red cross,
FN blue square; a yellow outline marks a rejected A7 candidate just below the limit
(4 <= z < 7) and changes no classification.

.. code-block:: python

    ctx = Context.load(s)
    training_history(ctx, out / "training_history.png")
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from bragg_spotiflow import a7 as A7
from bragg_spotiflow.config import read_json
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.matching import ranked_match
from bragg_spotiflow.round2.evaluate import by_label, checkpoints, prediction_path, scored_dir, v2_fits
from bragg_spotiflow.round2.lineage import decode_lineage
from bragg_spotiflow.round2.settings import Settings
from bragg_spotiflow.round2.training import decode_options, strength_scale

COLOR = {"E1": "#257de0", "E2": "#f47230", "C2": "#00b894"}
NAME = {"E1": "E1: C2 trained longer", "E2": "E2: strength + weak weighting + hard negatives",
        "C2": "v2 C2 (4,973 updates)"}
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
TP_C, FP_C, FN_C, REJ_C = "#0aac23", "#dc3c3d", "#257de0", "#f2a600"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("bwr", ["#257de0", "#efefef", "#ec4647"])
POLICY = {"weak_cap": "≤ 50 FP/frame, max weak recall", "strength_cap": "≤ 50 FP/frame, max strength recall",
          "f1": "max F1"}
SYMBOLS = ("green circle: found (TP)   red cross: extra (FP)   blue square: missed (FN)   "
           "yellow: rejected A7 candidate, z 4 to 7")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.titlesize": 9, "axes.titlecolor": TEXT, "axes.titlelocation": "left",
                     "legend.frameon": False, "savefig.dpi": 140, "figure.dpi": 100, "lines.linewidth": 2,
                     "lines.solid_capstyle": "round", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True})


@dataclass
class Context:
    """Lazy access to the saved outputs of a run.

    .. code-block:: python

        ctx = Context.load(s)
        ctx.primary["E2"]        # {0: 'E2-s0-e007'}
    """

    s: Settings

    @classmethod
    def load(cls, s: Settings) -> Context:
        return cls(s)

    @cached_property
    def lock(self) -> dict[str, Any]:
        return read_json(self.s.layout.lock_path)

    @cached_property
    def training(self) -> dict[str, Any]:
        return read_json(self.s.layout.root / "training.json")

    @cached_property
    def ckpts(self) -> pd.DataFrame:
        return checkpoints(self.s)

    @cached_property
    def primary(self) -> dict[str, dict[int, str]]:
        out = {a: by_label(self.ckpts, a, "common") for a in ("E1", "E2")}
        return out | {"C2": {int(n.rsplit("s", 1)[1]): n for n in v2_fits(self.s)}}

    def models(self, split: str) -> list[tuple[str, int, str]]:
        """(arm, seed, id) of the common checkpoints and v2 fits that were scored on a split."""
        return [(a, x, c) for a, m in self.primary.items() for x, c in sorted(m.items())
                if (scored_dir(self.s, c, split) / "done.json").is_file()]

    def table(self, name: str) -> pd.DataFrame:
        """A CSV of ``tables/``."""
        return pd.read_csv(self.s.layout.tables / f"{name}.csv")

    def scored(self, cid: str, split: str, name: str) -> pd.DataFrame:
        """A saved table of one scored model."""
        p = scored_dir(self.s, cid, split) / name
        return pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)

    def history(self) -> dict[str, pd.DataFrame]:
        """Training history of every fit."""
        return {p.parent.name: pd.read_csv(p) for p in sorted(self.s.layout.fits.glob("E*-s*/history.csv"))}


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _legend(fig: plt.Figure, arms: Sequence[str], extra: Sequence[Any] = (), y: float = 1.0) -> None:
    handles = [plt.Line2D([], [], color=COLOR[a], lw=2, marker="o", ms=5, label=NAME[a]) for a in arms]
    fig.legend(handles=[*handles, *extra], loc="lower left", bbox_to_anchor=(0.01, y), ncols=2, fontsize=8.5)


def _blank(ax: plt.Axes, text: str) -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", color=TEXT2, transform=ax.transAxes)


# ---------------------------------------------------------------------------------------------------------------------
# Training and detection history
# ---------------------------------------------------------------------------------------------------------------------


def training_history(ctx: Context, path: Path) -> Path:
    """Loss components (train line, panel dots), learning rate and epoch time of every fit.

    .. code-block:: python

        training_history(ctx, out / "training_history.png")
    """
    panels = [("base", "base loss (heatmap + flow)"), ("heatmap_lv0", "heatmap BCE, finest level"),
              ("flow", "flow loss"), ("dice", "soft Dice loss"), ("strength", "strength loss (smooth L1 of u)"),
              ("mined", "extra hard-negative BCE (E2 only)"), ("lr", "learning rate"), ("irap", "panel IR-AP")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2), constrained_layout=True)
    fits = ctx.history()
    per_epoch = int(max((h["update"] / h["epoch"]).iloc[-1] for h in fits.values()))
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        ax.set_title(title)
        if ax in axes[0]:  # the same axis in optimizer updates
            top = ax.secondary_xaxis("top", functions=(lambda e: e * per_epoch, lambda u: u / per_epoch))
            top.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            top.set_xlabel("update")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for fit, h in fits.items():
            color, h = COLOR[fit[:2]], h[h["kind"] != "historical"]
            if key in ("lr", "irap"):
                col = "lr" if key == "lr" else "val_irap"
                ax.plot(h["epoch"], h[col], color=color, marker="o", ms=4)
                continue
            if f"train_{key}" in h:
                ax.plot(h["epoch"], h[f"train_{key}"], color=color)
            if f"val_{key}" in h:
                ax.plot(h["epoch"], h[f"val_{key}"], color=color, ls="none", marker="o", ms=5, mec="white")
        if key == "irap":
            notes = []
            for fit, h in fits.items():
                rec = ctx.s.layout.fits / fit / "done.json"
                rec = read_json(rec if rec.is_file() else rec.with_name("status.json"))
                best = rec["early_stop"]["best_epoch"]
                y = h.loc[(h["kind"] == "epoch") & (h["epoch"].round() == best), "val_irap"]
                if len(y):
                    ax.plot([best], [y.iloc[0]], marker="*", ms=14, color=COLOR[fit[:2]], mec="white", zorder=5)
                notes.append(f"{fit}: best epoch {best}, stop: {rec['reason'].replace('_', ' ')}")
            ax.set_xlabel("epoch\n" + "\n".join(notes))
        if key in ("base", "heatmap_lv0", "flow", "strength", "mined"):
            values = np.concatenate([ln.get_ydata() for ln in ax.lines]) if ax.lines else np.empty(0)
            if len(values) and np.nanmin(values) > 0:
                ax.set_yscale("log")
    line, dot = plt.Line2D([], [], color=TEXT2, label="training mean of the epoch"), plt.Line2D(
        [], [], color=TEXT2, ls="none", marker="o", ms=5, label="validation panel, eval mode")
    _legend(fig, ["E1", "E2"], [line, dot])
    return _save(fig, path)


def detection_history(ctx: Context, path: Path, policy: str = "weak_cap") -> Path:
    """Panel metrics per epoch at the fixed final cutoffs of each arm.

    .. code-block:: python

        detection_history(ctx, out / "detection_history.png")
    """
    t = ctx.table("progression")
    t = t[t["policy"] == policy]
    panels = [("irap", "IR-AP (no cutoff)"), ("ap", "AP (no cutoff)"), ("f1", "F1"), ("precision", "precision"),
              ("recall", "recall"), ("weak_recall", "weak recall (weakest 25%)"), ("tp_per_frame", "found per frame"),
              ("fp_per_frame", "extra per frame"), ("fn_per_frame", "missed per frame"), ("S", "count agreement S"),
              ("S_int", "strength agreement S_int"), ("munshi_accuracy", "FCU-Net-style accuracy (adapted)")]
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.6), constrained_layout=True, sharex=True)
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        ax.set_title(title)
        for (arm, _), g in t.groupby(["arm", "seed"]):
            g = g.sort_values("update")
            ax.plot(g["epoch"], g[key], color=COLOR[arm], marker="o", ms=4)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _legend(fig, ["E1", "E2"])
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Tradeoffs
# ---------------------------------------------------------------------------------------------------------------------


def tradeoffs(ctx: Context, path: Path, split: str) -> Path:
    """Precision-recall, strength recall and weak recall against FP/frame; weak recall per angle.

    .. code-block:: python

        tradeoffs(ctx, out / "tradeoffs_test.png", "test")
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    marks = ctx.s.r2["evaluation"]["fp_marks"]
    panels = [("all", "recall", "precision", "precision against recall"),
              ("all", "fp_per_frame", "strength_recall", "strength recall"),
              ("all", "fp_per_frame", "weak_recall", "weak recall, all angles")] + [
        (f"alpha={a}", "fp_per_frame", "weak_recall", f"weak recall, {a} mrad") for a in (1, 2, 4)]
    models = ctx.models(split)
    for ax, (subset, x, y, title) in zip(axes.flat, panels, strict=True):
        ax.set_title(title)
        ax.set_xlabel("extra detections (FP) per frame" if x == "fp_per_frame" else x)
        ax.set_ylabel(y.replace("_", " "))
        if x == "fp_per_frame":
            for m in marks:
                ax.axvline(m, color=REF, lw=0.8)
            ax.set_xlim(0, 200)
            ax.set_xticks([0, *marks, 150, 200])
        for arm, _, cid in models:
            c = ctx.scored(cid, split, "curves.parquet")
            c = c[c["subset"] == subset]
            ax.plot(c[x], c[y], color=COLOR[arm], lw=1.6 if arm == "C2" else 2)
            iv = ctx.table(f"intervals_{split}")
            iv = iv[(iv["id"] == cid) & (iv["subset"] == subset) & (iv["policy"] != "ranked")]
            for policy, marker in (("weak_cap", "o"), ("f1", "s")):
                p = iv[iv["policy"] == policy].set_index("metric")["point"]
                if x in p and y in p:
                    ax.plot(p[x], p[y], marker=marker, ms=8, color=COLOR[arm], mec="white", mew=1.5, zorder=5)
        ax.set_ylim(bottom=0)
    extra = [plt.Line2D([], [], color=TEXT2, marker=m, ls="none", ms=7, label=f"locked cutoff: {POLICY[p]}")
             for m, p in (("o", "weak_cap"), ("s", "f1"))]
    _legend(fig, sorted({a for a, *_ in models}, key="E1 E2 C2".split().index), extra)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Physical conditions
# ---------------------------------------------------------------------------------------------------------------------


def _strata(ctx: Context, split: str, policy: str, stratum: str, metric: str) -> dict[str, pd.Series]:
    """Mean over seeds of a strata metric, per arm, indexed by stratum value."""
    out: dict[str, list[pd.Series]] = {}
    for arm, _, cid in ctx.models(split):
        t = ctx.scored(cid, split, "strata.csv")
        t = t[(t["policy"] == policy) & (t["stratum"] == stratum)]
        # The saved v2 tables have no raw maxima, so a stage column can be absent there.
        out.setdefault(arm, []).append(t.set_index(t["value"].astype(str)).reindex(columns=[metric])[metric])
    return {a: pd.concat(v, axis=1).mean(axis=1) for a, v in out.items()}


def physical_conditions(ctx: Context, path: Path, split: str, policy: str = "weak_cap") -> Path:
    """Recall and localization error by angle, thickness, overlap and strength.

    .. code-block:: python

        physical_conditions(ctx, out / "conditions_test.png", "test")
    """
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7), constrained_layout=True)
    labels = {"alpha_mrad": "convergence angle (mrad)", "thickness_A": "thickness (Å)",
              "strength_absolute": "absolute strength bin (0 = faintest)", "overlap": "disk overlap proxy"}
    for row, (metric, name) in zip(axes, (("recall", "recall"), ("mae_px", "mean error of found spots (px)")),
                                   strict=True):
        for ax, (stratum, label) in zip(row, labels.items(), strict=True):
            for arm, v in _strata(ctx, split, policy, stratum, metric).items():
                numeric = stratum != "overlap"
                v = v.iloc[np.argsort(v.index.astype(float))] if numeric else v.sort_index()
                x = v.index.astype(float) if stratum == "thickness_A" else np.arange(len(v))
                ax.plot(x, v, color=COLOR[arm], marker="o", ms=5, ls="-" if numeric else "none")
                if stratum != "thickness_A":
                    ax.set_xticks(x, v.index)
            if stratum == "overlap":
                ax.margins(x=0.4)
            ax.set_xlabel(label)
            ax.set_ylim(bottom=0)
        row[0].set_ylabel(name)
    _legend(fig, [a for a in ("E1", "E2", "C2") if any(a == m[0] for m in ctx.models(split))])
    return _save(fig, path)


def angle_thickness(ctx: Context, path: Path, split: str, policy: str = "weak_cap") -> Path:
    """Weak recall by angle and thickness for both arms, and the difference E2 - E1.

    .. code-block:: python

        angle_thickness(ctx, out / "angle_thickness_test.png", "test")
    """
    values = _strata(ctx, split, policy, "alpha_thickness", "weak_recall")
    grids = {}
    for arm in ("E1", "E2"):
        v = values[arm]
        idx = pd.MultiIndex.from_tuples([tuple(map(int, k.split("|"))) for k in v.index])
        grids[arm] = pd.Series(v.to_numpy(), index=idx).unstack().sort_index().sort_index(axis=1)
    top = max(1e-9, max(float(np.nanmax(g)) for g in grids.values()))
    diff = grids["E2"] - grids["E1"]
    lim = max(1e-9, float(np.nanmax(np.abs(diff))))
    fig, axes = plt.subplots(3, 1, figsize=(11, 5.4), constrained_layout=True, sharex=True)
    for ax, (title, g, cmap, lo, hi) in zip(axes, (
            ("E1 weak recall", grids["E1"], BLUES, 0, top), ("E2 weak recall", grids["E2"], BLUES, 0, top),
            ("E2 - E1", diff, DIVERGING, -lim, lim)), strict=True):
        im = ax.imshow(g, cmap=cmap, vmin=lo, vmax=hi, aspect="auto", interpolation="nearest")
        ax.set_title(title)
        ax.grid(False)
        ax.set_yticks(range(len(g)), g.index)
        ax.set_ylabel("mrad")
        fig.colorbar(im, ax=ax, pad=0.01)
    axes[-1].set_xticks(range(0, diff.shape[1], max(1, diff.shape[1] // 12)), diff.columns[
        ::max(1, diff.shape[1] // 12)])
    axes[-1].set_xlabel("thickness (Å)")
    return _save(fig, path)


def weak_loss_breakdown(ctx: Context, path: Path, split: str, policy: str = "weak_cap") -> Path:
    """Share of weak references still covered after each processing step, per angle and arm.

    .. code-block:: python

        weak_loss_breakdown(ctx, out / "weak_loss_test.png", "test")
    """
    steps = [("weak_coverage_raw_maximum", "raw\nmaximum"), ("weak_coverage_after_nms", "3 px\nspacing"),
             ("weak_coverage_after_refinement", "refinement"), ("weak_coverage_above_threshold", "cutoff"),
             ("weak_recall", "matched")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), constrained_layout=True, sharey=True)
    for ax, (stratum, value, title) in zip(axes, (("all", "all", "all angles"), ("alpha_mrad", "1", "1 mrad"),
                                                  ("alpha_mrad", "2", "2 mrad"), ("alpha_mrad", "4", "4 mrad")),
                                          strict=True):
        ax.set_title(title)
        found = {}
        for arm in ("E1", "E2"):
            y = [_strata(ctx, split, policy, stratum, c)[arm].get(value, np.nan) for c, _ in steps]
            ax.plot(range(len(steps)), y, color=COLOR[arm], marker="o", ms=6)
            found[arm] = f"{arm} {y[-1]:.0%}" if np.isfinite(y[-1]) else f"{arm} –"
        ax.set_xticks(range(len(steps)), [n for _, n in steps], fontsize=8)
        ax.set_ylim(0, 1)
        ax.text(0.98, 0.96, "matched: " + ", ".join(found.values()), transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=TEXT)
    axes[0].set_ylabel("share of weak references\nwith a site within 2 px")
    _legend(fig, ["E1", "E2"])
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Reference audit
# ---------------------------------------------------------------------------------------------------------------------


def reference_audit(ctx: Context, path: Path, cid: str) -> Path:
    """Evidence at found, missed, extra and random sites of one model on validation.

    .. code-block:: python

        reference_audit(ctx, out / "reference_audit_E2.png", "E2-s0-e007")
    """
    d = ctx.s.layout.audit / cid
    cols = ["event", "z", "I_G_site", "visibility", "alpha_mrad", "weak"]
    e = pd.read_parquet(d / "evidence.parquet", columns=cols)
    # Dash patterns repeat the identity for readers who cannot separate red from green.
    groups = {"matched_ref": ("found references", TP_C, "-"), "FN": ("missed references", FN_C, (0, (5, 2))),
              "FP": ("extra detections", FP_C, (0, (5, 1.5, 1, 1.5))), "control_FP": ("random controls", REF, "-")}
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), constrained_layout=True)

    def ecdf(ax: plt.Axes, column: str, frame: pd.DataFrame, lo: float) -> None:
        for k, (_, color, ls) in groups.items():
            v = np.sort(np.clip(frame.loc[frame["event"] == k, column].replace(np.inf, 1e6).to_numpy(np.float64), lo,
                                None))
            if len(v):
                q = np.linspace(0, 1, min(400, len(v)))
                ax.plot(np.quantile(v, q), q, color=color, ls=ls)

    ax = axes[0, 0]
    ecdf(ax, "z", e, 0.1)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 1e4)
    ax.axvline(7, color=TEXT2, lw=1.5, ls=(0, (4, 3)))
    ax.text(9000, 0.02, "dashed: A7 limit z = 7", color=TEXT2, fontsize=8, ha="right")
    ax.set(title="A7 significance at the site", xlabel="z", ylabel="cumulative share of sites")
    ax = axes[0, 1]
    scale = strength_scale(ctx.s)["scale"]
    ecdf(ax, "I_G_site", e, scale * 1e-4)
    ax.set_xscale("log")
    ax.set(title="Background-subtracted potential strength at the site", xlabel="I_G", ylabel="cumulative share")
    ax = axes[0, 2]
    x = e[np.isfinite(e["visibility"])]
    power = pd.read_csv(d / "visibility.csv")
    k = np.arange(len(power))
    for off, col, color, label in ((-0.2, "matched_visible", TP_C, "found"), (0.2, "missed_visible", FN_C, "missed")):
        ax.bar(k + off, power[col], width=0.34, color=color, label=label)
    ax.axhline(0.05, color=TEXT2, lw=1.5, ls=(0, (4, 3)))
    ax.text(0.98, 0.97, "dashed: random sites, 5%", color=TEXT2, fontsize=8, ha="right", va="top",
            transform=ax.transAxes)
    ax.set_xticks(k, power["alpha_mrad"])
    ax.set(title="References whose disk stands out in dataMeas", xlabel="convergence angle (mrad)",
           ylabel=f"share visible (n = {x['event'].isin(['matched_ref', 'FN']).sum():,})")
    ax = axes[1, 0]
    t = pd.read_csv(d / "enrichment.csv")
    names = {"on_ignored_pixel": "on a pixel ignored in training", "rejected_within_1px": "rejected candidate ≤ 1 px",
             "rejected_within_2px": "rejected candidate ≤ 2 px", "rejected_within_2px_z_near7": "… with z in 6-7",
             "local_maximum": "on a potential maximum", "lattice_support": "supported by the lattice"}
    t = t[(t["event"] == "FP") & t["feature"].isin(names)].set_index("feature").loc[list(names)]
    y = np.arange(len(t))[::-1]
    ax.hlines(y, t["control"], t["covered_events"], color=GRID, lw=3)
    ax.plot(t["control"], y, ls="none", marker="o", ms=8, color=REF, mec="white")
    ax.plot(t["covered_events"], y, ls="none", marker="o", ms=8, color=FP_C, mec="white")
    ax.set_yticks(y, list(names.values()))
    ax.set(title="Extra detections (red) against matched random sites (gray)", xlabel="share of sites")
    ax.set_xlim(left=0)
    ax = axes[1, 1]
    z = pd.read_csv(d / "z_sweep.csv")
    z = z[z["policy"] == ctx.s.r2["audit"]["policy"]]
    for col, color, ls, label in (("precision", TEXT, "-", "precision"), ("recall", TEXT, (0, (5, 2)), "recall"),
                                  ("original_weak_recall", "#6a4ce2", "-", "weak recall, original weak set"),
                                  ("reranked_weak_recall", "#6a4ce2", (0, (5, 2)), "weak recall, re-ranked set")):
        ax.plot(z["z_min"], z[col], color=color, ls=ls, marker="o", ms=5, label=label)
    ax.axvline(7, color=TEXT2, lw=1.5, ls=(0, (4, 3)))
    ax.legend(fontsize=8)
    ax.set(title="Same predictions, other A7 limits (z = 7 is official)", xlabel="minimum z", ylabel="score")
    ax.set_ylim(0, 1)
    ax = axes[1, 2]
    p = pd.read_csv(d / "persistence.csv")
    y = np.arange(len(p))[::-1]
    ax.hlines(y, p["control_persist"], p["persist"], color=GRID, lw=3)
    ax.plot(p["control_persist"], y, ls="none", marker="o", ms=8, color=REF, mec="white")
    ax.plot(p["persist"], y, ls="none", marker="o", ms=8, color=FP_C, mec="white")
    ax.set_yticks(y, [f"{a} → {b} mrad" for a, b in zip(p["alpha_a"], p["alpha_b"], strict=True)])
    ax.set(title="Extra detections that recur at another angle", xlabel="share within 2 px (gray: random sites)")
    ax.set_xlim(left=0)
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=2, ls=ls, label=n) for n, c, ls in groups.values()], ncols=4,
               loc="lower left", bbox_to_anchor=(0.01, 1.0), fontsize=8.5)
    return _save(fig, path)


def strength_figure(ctx: Context, path: Path, split: str, policy: str = "f1") -> Path:
    """Predicted against reference strength: density with identity line, and binned calibration per arm.

    .. code-block:: python

        strength_figure(ctx, out / "strength_test.png", "test")
    """
    o = strength_scale(ctx.s)
    models = [m for m in ctx.models(split) if m[0] != "C2"]
    from bragg_spotiflow.round2.training import scored_references
    from bragg_spotiflow.train import load_split

    refs = scored_references(ctx.s, load_split(ctx.s.v2, ctx.s.layout, split, workers=8))
    g = (refs["I_G"].to_numpy() / o["scale"]) ** o["power"]
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(4.6 * (len(models) + 1), 4.2), constrained_layout=True,
                             squeeze=False)
    top = float(np.quantile(g, 0.999)) if len(g) else 1.0
    for ax, (arm, seed, cid) in zip(axes[0], models, strict=False):
        r = ctx.scored(cid, split, "references.parquet")
        u = r.loc[r["policy"] == policy, "u_hat"].to_numpy()
        ok = np.isfinite(u)
        if ok.any():
            ax.hexbin(u[ok], g[ok], gridsize=60, extent=(0, top, 0, top), bins="log", mincnt=1, cmap=BLUES, lw=0)
        ax.plot([0, top], [0, top], color=TEXT2, lw=1.5, ls=(0, (4, 3)))
        ax.set(title=f"{arm} seed {seed}: {ok.sum():,} matched references", xlabel="predicted u = (I_G/s)^¼",
               ylabel="reference u", xlim=(0, top), ylim=(0, top))
        ax.grid(False)
    ax = axes[0, -1]
    for arm, _, cid in models:
        c = ctx.scored(cid, split, "strength_calibration.csv")
        for where, ls in ((f"matched_{policy}", "-"), ("at_references", (0, (1, 1.5)))):
            k = c[c["where"] == where]
            ax.plot(k["predicted"], k["reference_median"], color=COLOR[arm], ls=ls, marker="o", ms=4)
    ax.plot([0, top], [0, top], color=TEXT2, lw=1.5, ls=(0, (4, 3)))
    ax.set(title="Binned calibration", xlabel="mean predicted u of the bin", ylabel="median reference u")
    styles = [plt.Line2D([], [], color=TEXT2, ls=ls, label=n) for ls, n in (
        ("-", "at matched predictions"), ((0, (1, 1.5)), "at the reference positions"),
        ((0, (4, 3)), "identity"))]
    _legend(fig, ["E1", "E2"], styles)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Practical interpretation
# ---------------------------------------------------------------------------------------------------------------------


def counts_per_pattern(ctx: Context, path: Path, split: str) -> Path:
    """Found, missed and extra spots per pattern on one scale, for two locked policies.

    .. code-block:: python

        counts_per_pattern(ctx, out / "counts_test.png", "test")
    """
    iv = ctx.table(f"intervals_{split}")
    iv = iv[iv["subset"] == "all"]
    models = ctx.models(split)
    kinds = [("tp_per_frame", "found", TP_C), ("fn_per_frame", "missed", FN_C), ("fp_per_frame", "extra", FP_C)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.75 * len(models) + 1.6), constrained_layout=True, sharex=True,
                             sharey=True)
    for ax, policy in zip(axes, ("weak_cap", "f1"), strict=True):
        ax.set_title(POLICY[policy])
        for i, (_, _, cid) in enumerate(models[::-1]):
            m = iv[(iv["id"] == cid) & (iv["policy"] == policy)].set_index("metric")["point"]
            for j, (key, _, color) in enumerate(kinds):
                ax.barh(i + 0.27 * (1 - j), m[key], height=0.23, color=color)
                ax.text(m[key], i + 0.27 * (1 - j), f" {m[key]:.0f}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(models)), [f"{a} seed {x}" for a, x, _ in models[::-1]])
        ax.set_xlabel("spots per diffraction pattern")
        ax.grid(axis="y", visible=False)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for _, n, c in kinds], ncols=3, fontsize=8.5,
               loc="lower left", bbox_to_anchor=(0.01, 1.0))
    return _save(fig, path)


def effects_figure(ctx: Context, path: Path, split: str, contrast: str = "E2 - E1, common epoch") -> Path:
    """Paired differences with 95% family intervals; probabilities and counts on separate axes.

    .. code-block:: python

        effects_figure(ctx, out / "effects_test.png", "test")
    """
    e = ctx.table(f"effects_{split}")
    e = e[e["contrast"] == contrast]
    rows = [("weak_cap", "all", "weak_recall", "weak recall"), ("weak_cap", "alpha=1", "weak_recall", "… 1 mrad"),
            ("weak_cap", "alpha=2", "weak_recall", "… 2 mrad"), ("weak_cap", "alpha=4", "weak_recall", "… 4 mrad"),
            ("weak_cap", "all", "strong_recall", "strongest-10% recall"), ("weak_cap", "all", "recall", "recall"),
            ("ranked", "all", "irap", "IR-AP"), ("ranked", "all", "ap", "AP"), ("f1", "all", "f1", "F1 (F1 cutoff)"),
            ("f1", "all", "S", "count agreement S (F1 cutoff)"), ("f1", "all", "S_int", "strength agreement S_int"),
            ("f1", "all", "munshi_accuracy", "FCU-Net-style accuracy")]
    counts = [("weak_cap", "all", "fp_per_frame", "extra per frame (≤50 policy)"),
              ("weak_cap", "all", "fn_per_frame", "missed per frame (≤50 policy)"),
              ("f1", "all", "fp_per_frame", "extra per frame (F1 cutoff)"),
              ("f1", "all", "fn_per_frame", "missed per frame (F1 cutoff)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [3, 2]})
    for ax, items, label in ((axes[0], rows, "difference E2 - E1 (score units)"),
                             (axes[1], counts, "difference E2 - E1 (spots per frame)")):
        for i, (policy, subset, metric, _) in enumerate(items[::-1]):
            r = e[(e["policy"] == policy) & (e["subset"] == subset) & (e["metric"] == metric)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.plot([r["low"], r["high"]], [i, i], color=COLOR["E2"], lw=2)
            ax.plot(r["point"], i, marker="o", ms=8, color=COLOR["E2"], mec="white")
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_yticks(range(len(items)), [n for *_, n in items[::-1]])
        ax.set_xlabel(label)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------------------------------------
# Overlays of fixed frames
# ---------------------------------------------------------------------------------------------------------------------


def classify(cand: Mapping[str, np.ndarray], refs: np.ndarray, cutoff: float) -> dict[str, np.ndarray]:
    """TP, FP and FN positions of one frame at a cutoff (ranked 2 px matching, as in the scores).

    .. code-block:: python

        {k: len(v) for k, v in classify(cand, ref_rc, 0.07).items()}
    """
    keep = np.asarray(cand["logit"], np.float64) >= cutoff
    rc = np.column_stack([cand["refined_row"], cand["refined_col"]]).astype(np.float64)[keep]
    ref, _ = ranked_match(rc, refs, 2.0)
    hit = np.zeros(len(refs), bool)
    hit[ref[ref >= 0]] = True
    return {"TP": rc[ref >= 0], "FP": rc[ref < 0], "FN": refs[~hit]}


def crop_box(refs: np.ndarray, weak: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left corner of the crop holding the most weak references (ties: first row, then column); labels only.

    .. code-block:: python

        crop_box(ref_rc, weak_flags, 72)
    """
    best, corner = -1, (92, 92)
    for r in range(4, 256 - size - 3, 8):
        for c in range(4, 256 - size - 3, 8):
            if np.hypot(r + size / 2 - 128, c + size / 2 - 128) < 30:
                continue
            p = refs[weak]
            n = int(((p >= (r, c)) & (p < (r + size, c + size))).all(axis=1).sum())
            if n > best:
                best, corner = n, (r, c)
    return corner


def draw_sites(ax: plt.Axes, sites: Mapping[str, np.ndarray], rejected: np.ndarray | None, size: float) -> None:
    """TP, FP, FN symbols and yellow outlines of rejected candidates on an image axis.

    .. code-block:: python

        draw_sites(ax, classify(cand, refs, cutoff), rejected_rc, 40)
    """
    if rejected is not None and len(rejected):
        ax.scatter(rejected[:, 1], rejected[:, 0], s=size * 0.55, marker="o", facecolors="none", edgecolors=REJ_C,
                   lw=0.7)
    ax.scatter(sites["FN"][:, 1], sites["FN"][:, 0], s=size, marker="s", facecolors="none", edgecolors=FN_C, lw=1.0)
    ax.scatter(sites["TP"][:, 1], sites["TP"][:, 0], s=size, marker="o", facecolors="none", edgecolors=TP_C, lw=1.0)
    ax.scatter(sites["FP"][:, 1], sites["FP"][:, 0], s=size * 0.8, marker="x", c=FP_C, lw=1.0)


def _show(ax: plt.Axes, image: np.ndarray, limits: tuple[float, float], box: tuple[int, int, int] | None = None
          ) -> None:
    ax.imshow(image, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(True)
    if box:
        r, c, n = box
        ax.set_xlim(c - 0.5, c + n - 0.5)
        ax.set_ylim(r + n - 0.5, r - 0.5)


@dataclass
class FrameView:
    """Images, references, crop and fixed display windows of one frame.

    .. code-block:: python

        v = frame_view(s, row, window, refs)
    """

    frame_id: str
    alpha: int
    thickness: int
    meas: np.ndarray
    pots: np.ndarray
    refs: np.ndarray
    weak: np.ndarray
    rejected: np.ndarray
    box: tuple[int, int, int]
    meas_limits: tuple[float, float]
    pots_limits: tuple[float, float]

    @property
    def title(self) -> str:
        return f"{self.alpha} mrad, {self.thickness} Å, {len(self.refs)} references"


def frame_view(s: Settings, row: Any, window: np.ndarray, refs: pd.DataFrame) -> FrameView:
    """Collect the display data of one frame; windows and crop depend on the data and labels only.

    .. code-block:: python

        frame_view(s, val.frames.iloc[0], val.inputs[0], refs[refs["frame"] == 0])
    """
    with h5py.File(Path(s.v2["paths"]["data_root"]) / row.rel_path, "r") as f:
        pots = f["dataPots"][:, :, int(row.depth_index)]
    # The candidates that a slightly lower A7 limit would accept; most others are background ripples.
    near = A7.candidates(np.ascontiguousarray(pots))
    rejected = near.loc[near["z"].between(4, A7.Z_MIN, inclusive="left"), ["row", "col"]].to_numpy(np.float64)
    pots = np.log1p(np.maximum(pots.astype(np.float64), 0))
    rc, weak = refs[["row", "col"]].to_numpy(np.float64), refs["weak"].to_numpy(bool)
    size = int(s.r2["figures"]["crop_px"])
    outside = np.hypot(*(np.mgrid[:256, :256] - 128)) > disk_radius_px(row.alpha_mrad) + 1
    window = np.asarray(window)
    return FrameView(row.frame_id, int(row.alpha_mrad), int(row.thickness_A), window, pots, rc, weak, rejected,
                     (*crop_box(rc, weak, size), size), tuple(np.quantile(window[outside], (0.01, 0.998))),
                     tuple(np.quantile(pots[outside], (0.01, 0.998))))


def saved_epochs(ctx: Context, arm: str, seed: int) -> list[str]:
    """Epoch tags of the configured display epochs that exist, plus the best (within the common window) and the last.

    .. code-block:: python

        saved_epochs(ctx, "E2", 0)   # ['e001', 'e005', 'e007', 'e010', 'e012']
    """
    have = sorted(p.stem for p in (ctx.s.layout.fits / f"{arm}-s{seed}" / "viz").glob("e*.npz") if p.stem != "e000")
    want = {f"e{int(e):03d}" for e in ctx.s.r2["figures"]["epochs"]}
    want |= {ctx.training["seeds"][str(seed)]["checkpoints"][arm]["best"]["tag"], *have[-1:]}
    return [t for t in have if t in want]


def epoch_overlays(ctx: Context, view: FrameView, frame: int, seed: int, out: Path, policy: str = "f1"
                   ) -> list[dict[str, Any]]:
    """Contact sheet and GIF of one validation frame over epochs, both arms, at the fixed final cutoffs.

    Returns the printed TP/FP/FN counts, one row per arm and epoch.

    .. code-block:: python

        epoch_overlays(ctx, view, 17, 0, out / "epochs_4mrad")
    """
    from PIL import Image

    opts, geometry = decode_options(ctx.s), geometric_mask(float(view.alpha))
    tags = {a: saved_epochs(ctx, a, seed) for a in ("E1", "E2")}
    columns = sorted(set(tags["E1"]) | set(tags["E2"]))
    rows: list[dict[str, Any]] = []
    sites: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for arm, ts in tags.items():
        cutoff = float(ctx.lock["cutoffs"][ctx.primary[arm][seed]][policy]["cutoff"])
        for t in ts:
            with np.load(ctx.s.layout.fits / f"{arm}-s{seed}" / "viz" / f"{t}.npz") as z:
                m = z[str(frame)].astype(np.float32)
            cand, _ = decode_lineage(m[0], m[1:4], m[4], geometry, opts, lineage=False)
            sites[arm, t] = classify(cand, view.refs, cutoff)
            rows.append({"frame_id": view.frame_id, "arm": arm, "seed": seed, "tag": t, "policy": policy, "cutoff":
                         cutoff, **{k: len(v) for k, v in sites[arm, t].items()}})
    best = {a: ctx.training["seeds"][str(seed)]["checkpoints"][a]["best"]["tag"] for a in tags}

    def panel(ax: plt.Axes, arm: str, tag: str, box: tuple[int, int, int] | None, size: float) -> None:
        if (arm, tag) not in sites:
            _blank(ax, "not trained")
            return
        _show(ax, view.meas, view.meas_limits, box)
        draw_sites(ax, sites[arm, tag], None, size)
        n = {k: len(v) for k, v in sites[arm, tag].items()}
        star = " (best)" if tag == best[arm] else ""
        ax.set_title(f"{arm} epoch {int(tag[1:])}{star}\nTP {n['TP']}  FP {n['FP']}  FN {n['FN']}", fontsize=8.5)

    k = len(columns)
    fig, axes = plt.subplots(3, max(k, 4), figsize=(2.9 * max(k, 4), 9.6), constrained_layout=True, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for j, (image, limits, title) in enumerate(((view.meas, view.meas_limits, "dataMeas (network input)"),
                                                (view.pots, view.pots_limits, "log dataPots with A7 references"))):
        for z, box in enumerate((None, view.box)):
            ax = axes[0, 2 * j + z]
            ax.axis("on")
            _show(ax, image, limits, box)
            ax.set_title(title if z == 0 else "same, crop used below", fontsize=8.5)
            if j == 1:
                draw_sites(ax, {"TP": view.refs, "FP": np.empty((0, 2)), "FN": np.empty((0, 2))}, view.rejected if z
                           else None, 14 if z == 0 else 60)
    for i, arm in enumerate(tags):
        for j, t in enumerate(columns):
            axes[i + 1, j].axis("on")
            panel(axes[i + 1, j], arm, t, view.box, 60)
    fig.suptitle(f"{view.title}; validation; fixed cutoff of the common checkpoint ({POLICY[policy]})\n{SYMBOLS}",
                 fontsize=9, x=0.01, ha="left")
    _save(fig, out.with_name(out.name + "_sheet.png"))
    images = []
    for t in columns:
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 9), constrained_layout=True)
        for i, arm in enumerate(tags):
            panel(axes[0, i], arm, t, None, 12)
            panel(axes[1, i], arm, t, view.box, 90)
        fig.suptitle(f"{view.title}; epoch {int(t[1:])}; {POLICY[policy]}\n{SYMBOLS}", fontsize=8, x=0.01, ha="left")
        fig.savefig(out.with_name(f"{out.name}_{t}.tmp.png"), dpi=90, facecolor="white")
        plt.close(fig)
        with Image.open(out.with_name(f"{out.name}_{t}.tmp.png")) as im:
            images.append(im.convert("P", palette=Image.Palette.ADAPTIVE))
        out.with_name(f"{out.name}_{t}.tmp.png").unlink()
    if images:
        images[0].save(out.with_suffix(".gif"), save_all=True, append_images=images[1:], duration=1200, loop=0)
    return rows


def comparison_overlay(ctx: Context, views: Sequence[FrameView], frames: Sequence[int], split: str, seed: int,
                       path: Path, policy: str = "f1") -> list[dict[str, Any]]:
    """E1 and E2 (common checkpoints) on the same frames, windows and crops, from the saved candidate tables.

    .. code-block:: python

        comparison_overlay(ctx, views, [3, 40, 77], "test", 0, out / "overlays_test.png")
    """
    fig, axes = plt.subplots(len(views), 4, figsize=(13.2, 3.5 * len(views)), constrained_layout=True, squeeze=False)
    rows = []
    cand = {a: pd.read_parquet(prediction_path(ctx.s, ctx.primary[a][seed], split), columns=[
        "frame", "logit", "refined_row", "refined_col"], filters=[("frame", "in", [int(f) for f in frames])])
        for a in ("E1", "E2")}
    for row, v, f in zip(axes, views, frames, strict=True):
        _show(row[0], v.meas, v.meas_limits)
        r, c, n = v.box
        row[0].add_patch(plt.Rectangle((c, r), n, n, fill=False, ec="white", lw=1.2))
        row[0].set_title(f"dataMeas: {v.title}", fontsize=8.5)
        _show(row[1], v.pots, v.pots_limits, v.box)
        draw_sites(row[1], {"TP": v.refs, "FP": np.empty((0, 2)), "FN": np.empty((0, 2))}, v.rejected, 60)
        row[1].set_title("log dataPots, A7 references (green)", fontsize=8.5)
        for ax, arm in zip(row[2:], ("E1", "E2"), strict=True):
            cutoff = float(ctx.lock["cutoffs"][ctx.primary[arm][seed]][policy]["cutoff"])
            q = cand[arm][cand[arm]["frame"] == f]
            sites = classify({k: q[k].to_numpy() for k in ("logit", "refined_row", "refined_col")}, v.refs, cutoff)
            _show(ax, v.meas, v.meas_limits, v.box)
            draw_sites(ax, sites, v.rejected, 60)
            n_ = {k: len(x) for k, x in sites.items()}
            ax.set_title(f"{arm}, whole frame: TP {n_['TP']}  FP {n_['FP']}  FN {n_['FN']}", fontsize=8.5)
            rows.append({"frame_id": v.frame_id, "split": split, "arm": arm, "seed": seed, "policy": policy, "cutoff":
                         cutoff, **n_})
    fig.suptitle(f"{split}; common checkpoints; {POLICY[policy]}\n{SYMBOLS}", fontsize=9, x=0.01, ha="left")
    _save(fig, path)
    return rows

