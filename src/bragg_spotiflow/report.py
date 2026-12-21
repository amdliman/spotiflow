"""REPORT.md and figures of one run, generated from saved outputs only (never from models or the input cache).

If the run is incomplete (fits missing, no lock, or no scored evaluation), the report states exactly what exists and
shows no results. Encoding used in every figure: hue = initialization (general, synth_complex, random: the first
three validated categorical slots), line style / marker fill = loss (solid & filled: Spotiflow; dashed & hollow:
Spotiflow + 0.5 Soft Dice). Overlays: green circles TP, red crosses FP, blue squares FN.

.. code-block:: python

    path = build_report(cfg, layout)          # <runs>/<experiment>/report/REPORT.md (+ copy under reports/)
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import CONFIG_IDS, Layout, fit_ids, read_json, write_json

INIT_COLOR = {"general": "#257de0", "synth_complex": "#f47230", "random": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
TP_C, FP_C, FN_C = "#00c21a", "#ec4647", "#338ced"
METRIC_LABEL = {"irap": "IR-AP (primary)", "ap": "AP", "weak_recall": "weak recall @F1", "S": "set agreement S",
                "fp_per_frame": "FP / frame @F1", "mae_px": "MAE px @F1", "f1": "F1 @F1",
                "precision": "precision @F1", "recall": "recall @F1", "strength_recall": "strength recall @F1",
                "rmse_px": "RMSE px @F1", "cap_strength_recall": "strength recall @cap",
                "cap_fp_per_frame": "FP / frame @cap"}
LOWER_IS_BETTER = {"fp_per_frame", "mae_px", "rmse_px", "cap_fp_per_frame"}


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.titlesize": 9, "axes.titlecolor": TEXT, "legend.frameon": False,
                         "savefig.dpi": 140, "figure.dpi": 100})
    return plt


def _axes(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def style(cfg: Mapping[str, Any], config_id: str) -> dict[str, Any]:
    """Matplotlib keywords of one configuration (hue by init, dash/fill by loss).

    .. code-block:: python

        ax.plot(x, y, **style(cfg, "B2"))
    """
    c = cfg["configurations"][config_id]
    color = INIT_COLOR[c["init"]]
    dice = float(c["dice"]) > 0
    return {"color": color, "ls": "--" if dice else "-", "marker": "s" if dice else "o", "mfc": "white" if dice
            else color, "mec": color, "lw": 1.6, "ms": 6, "label": f"{config_id} {c['init']}{' +Dice' if dice else ''}"}


def _fmt(x: Any, nd: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def fig_learning(cfg: Mapping[str, Any], layout: Layout, out: Path) -> Path:
    """Training loss and validation-subset IR-AP against updates for all fits (update 0 = the initialization)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for c, s in fit_ids(cfg):
        path = layout.fit_dir(c, s) / "history.csv"
        if not path.is_file():
            continue
        h = pd.read_csv(path)
        st = style(cfg, c) | {"alpha": 1.0 if s == 0 else 0.55, "label": style(cfg, c)["label"] if s == 0 else None}
        tl = h.dropna(subset=["train_loss"]) if "train_loss" in h else h.iloc[0:0]
        ax[0].plot(tl["update"], tl["train_loss"], **st)
        ax[1].plot(h["update"], h["val_irap"], **st)
    ax[0].set(xlabel="update", ylabel="training loss (masked)", yscale="log",
              title="Training loss (mean since the previous point)")
    ax[1].set(xlabel="update", ylabel="validation-subset IR-AP",
              title="Validation-subset IR-AP (update 0 = initialization)")
    for a in ax:
        _axes(a)
    # One legend below both panels so no data point is covered.
    handles, labels = ax[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7, frameon=False,
               title="seed 0 full opacity; seed 1 faded", title_fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path = out / "learning_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_pr(cfg: Mapping[str, Any], pr: pd.DataFrame, lock: Mapping[str, Any], out: Path) -> Path:
    """Test precision versus count recall and versus strength recall (seed 0; seed 1 faded)."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for name, info in lock["fits"].items():
        g = pr[(pr["fit"] == name) & (pr["split"] == "test")]
        st = style(cfg, info["config"])
        kw = {"color": st["color"], "ls": st["ls"], "lw": 1.4, "alpha": 1.0 if info["seed"] == 0 else 0.45,
              "label": st["label"] if info["seed"] == 0 else None}
        ax[0].plot(g["recall"], g["precision"], **kw)
        ax[1].plot(g["strength_recall"], g["precision"], **kw)
    ax[0].set(xlabel="count recall", ylabel="precision", title="Test: precision vs recall (AP)")
    ax[1].set(xlabel="frame-balanced strength recall", title="Test: precision vs strength recall (IR-AP)")
    for a in ax:
        _axes(a)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1.02)
    ax[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    path = out / "pr_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_configs(cfg: Mapping[str, Any], summary: Mapping[str, Any], out: Path) -> Path:
    """Six configurations: seed-mean point, 95% family-bootstrap interval and both seed values, per metric."""
    plt = _plt()
    metrics = ["irap", "ap", "weak_recall", "S", "fp_per_frame", "mae_px"]
    means = summary["config_means"]
    configs = [c for c in CONFIG_IDS if c in means]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for ax, m in zip(axes.ravel(), metrics, strict=True):
        for i, c in enumerate(configs):
            v = means[c][m]
            st = style(cfg, c)
            ax.plot([v["low"], v["high"]], [i, i], color=st["color"], lw=1.6)
            ax.plot(v["point"], i, marker=st["marker"], mfc=st["mfc"], mec=st["mec"], ms=7, ls="none")
            for sv in v["seeds"].values():
                ax.plot(sv, i, marker="|", color=TEXT2, ms=8, ls="none")
        ax.set_yticks(range(len(configs)), [style(cfg, c)["label"] for c in configs], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(METRIC_LABEL[m] + (" (lower is better)" if m in LOWER_IS_BETTER else ""))
        _axes(ax)
    fig.suptitle("Test, seed mean with 95% whole-family bootstrap interval; ticks = individual seeds", fontsize=9,
                 color=TEXT)
    fig.tight_layout()
    path = out / "config_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_effects(effects: pd.DataFrame, out: Path) -> Path:
    """Forest plot of the pre-specified paired effects for IR-AP, AP, weak recall and FP/frame."""
    plt = _plt()
    metrics = ["irap", "ap", "weak_recall", "fp_per_frame"]
    contrasts = list(dict.fromkeys(effects["contrast"]))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, m in zip(axes, metrics, strict=True):
        e = effects[effects["metric"] == m].set_index("contrast").loc[contrasts]
        y = np.arange(len(contrasts))
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.hlines(y, e["low"], e["high"], color=TEXT, lw=1.6)
        ax.plot(e["point"], y, "o", color=TEXT, ms=5)
        ax.plot(e["seed0"], y, "|", color=TEXT2, ms=9)
        ax.plot(e["seed1"], y, "|", color=TEXT2, ms=9)
        ax.set_title(METRIC_LABEL[m])
        _axes(ax)
    axes[0].set_yticks(np.arange(len(contrasts)), contrasts)
    axes[0].invert_yaxis()
    fig.suptitle("Paired test effects X - Y (seed mean, 95% family-bootstrap interval; ticks = seeds)", fontsize=9)
    fig.tight_layout()
    path = out / "effects_forest.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_strata(cfg: Mapping[str, Any], strata: pd.DataFrame, lock: Mapping[str, Any], out: Path) -> Path:
    """Recall at the F1 operating point by angle, thickness, strength quartile and angle x overlap (seed means)."""
    plt = _plt()
    s = strata[(strata["split"] == "test") & (strata["op"] == "f1")].copy()
    s["config"] = s["fit"].map({n: i["config"] for n, i in lock["fits"].items()})
    panels = [("alpha_mrad", "recall", "angle (mrad)"), ("thickness_A", "recall", "thickness (Å)"),
              ("strength_quartile", "recall", "strength quartile (0 = strongest)"),
              ("alpha_overlap", "recall", "angle | overlap proxy"), ("alpha_mrad", "fp_per_frame", "angle (mrad)"),
              ("alpha_mrad", "mae_px", "angle (mrad)")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    configs = [c for c in CONFIG_IDS if c in set(s["config"])]
    for ax, (stratum, metric, xlabel) in zip(axes.ravel(), panels, strict=True):
        g = s[s["stratum"] == stratum].groupby(["config", "value"], sort=False)[metric].mean().reset_index()
        values = sorted(g["value"].unique(), key=lambda v: (str(v).split("|")[0].zfill(4), str(v)))
        x = np.arange(len(values))
        # Ordered strata are joined by lines; unordered categories (angle | overlap) get dodged markers only.
        ordered = stratum != "alpha_overlap"
        for k, c in enumerate(configs):
            gc = g[g["config"] == c].set_index("value").reindex(values)
            st = style(cfg, c)
            if ordered:
                ax.plot(x, gc[metric], **st)
            else:
                ax.plot(x + (k - (len(configs) - 1) / 2) * 0.1, gc[metric], ls="none", marker=st["marker"],
                        mfc=st["mfc"], mec=st["mec"], ms=6, label=st["label"])
        ax.set_xticks(x, [str(v) for v in values], rotation=0 if stratum == "alpha_mrad" else 45, fontsize=7)
        ax.set(xlabel=xlabel, ylabel=METRIC_LABEL.get(metric, metric).replace(" @F1", ""))
        _axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7)
    fig.suptitle("Test strata at the validation F1 threshold (mean of two seeds)", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out / "strata.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_localization(cfg: Mapping[str, Any], layout: Layout, lock: Mapping[str, Any], out: Path) -> Path:
    """ECDF of matched distances at the F1 threshold: flow-refined (left) and integer anchor (right), seed 0."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for name, info in lock["fits"].items():
        if info["seed"] != 0:
            continue
        ev = pd.read_parquet(layout.evaluation / "candidates" / f"{name}_test_events.parquet",
                             columns=["logit", "tp", "dist", "tp_anchor", "dist_anchor"])
        sel = ev["logit"].to_numpy(np.float64) >= info["thresholds"]["f1_threshold"]
        st = style(cfg, info["config"])
        for a, col in zip(ax, ("", "_anchor"), strict=True):
            d = np.sort(ev.loc[sel & ev[f"tp{col}"], f"dist{col}"].to_numpy())
            a.plot(d, np.arange(1, len(d) + 1) / max(1, len(d)), color=st["color"], ls=st["ls"], lw=1.4,
                   label=st["label"])
    ax[0].set(xlabel="refined distance to A7 center (px)", ylabel="fraction of TP", title="Flow-refined")
    ax[1].set(xlabel="anchor distance to A7 center (px)", title="Integer anchor (no flow)")
    for a in ax:
        a.set_xlim(0, cfg["evaluation"]["match_radius_px"])
        _axes(a)
    ax[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path = out / "localization_ecdf.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_overlays(cfg: Mapping[str, Any], layout: Layout, lock: Mapping[str, Any], fit: str, out: Path) -> Path:
    """Test overlays of one fit at its F1 threshold: TP green circles, FP red crosses, FN blue squares."""
    plt = _plt()
    from matplotlib.lines import Line2D

    ov = np.load(layout.evaluation / "overlay_inputs.npz")
    info = lock["fits"][fit]
    thr = info["thresholds"]["f1_threshold"]
    cand = pd.read_parquet(layout.evaluation / "candidates" / f"{fit}_test.parquet")
    ev = pd.read_parquet(layout.evaluation / "candidates" / f"{fit}_test_events.parquet", columns=["frame", "rank",
                                                                                                   "tp"])
    cand = cand.merge(ev, on=["frame", "rank"], how="left", validate="one_to_one")
    diag = pd.read_parquet(layout.evaluation / "test_reference_diagnostics.parquet",
                           columns=["fit", "frame", "row", "col", "matched"])
    diag = diag[diag["fit"] == fit]
    n = len(ov["frame"])
    cols = 2
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(9, 4.4 * ((n + cols - 1) // cols)))
    dq = float(cfg["data"]["dq_inv_A"])
    for ax, k in zip(np.atleast_1d(axes).ravel(), range(n), strict=False):
        f = int(ov["frame"][k])
        ax.imshow(ov["image"][k], cmap="gray", vmin=0, vmax=1, origin="upper")
        c = cand[(cand["frame"] == f) & (cand["logit"].astype(np.float64) >= thr)]
        tp, fp = c[c["tp"]], c[~c["tp"]]
        fn = diag[(diag["frame"] == f) & ~diag["matched"]]
        ax.scatter(tp["refined_col"], tp["refined_row"], s=26, facecolors="none", edgecolors=TP_C, linewidths=0.9)
        ax.scatter(fp["refined_col"], fp["refined_row"], s=22, marker="x", color=FP_C, linewidths=0.9)
        ax.scatter(fn["col"], fn["row"], s=26, marker="s", facecolors="none", edgecolors=FN_C, linewidths=0.9)
        # Scale bar: 0.5 1/Å.
        bar = 0.5 / dq
        ax.plot([8, 8 + bar], [246, 246], color="white", lw=2.5)
        ax.text(8 + bar / 2, 240, "0.5 Å⁻¹", color="white", ha="center", fontsize=7)
        ax.set_title(f"{ov['alpha_mrad'][k]} mrad, {ov['thickness_A'][k]} Å — TP {len(tp)}  FP {len(fp)}  FN {len(fn)}",
                     fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", mfc="none", mec=TP_C, ls="none", label="TP (refined)"),
               Line2D([], [], marker="x", color=FP_C, ls="none", label="FP (refined)"),
               Line2D([], [], marker="s", mfc="none", mec=FN_C, ls="none", label="FN (A7 center)")]
    fig.suptitle(f"{fit}: log-window input, validation F1 threshold (logit {thr:.3f})", y=0.995, fontsize=9)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / f"overlays_{fit}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------------------------------


def verdict(row: Mapping[str, Any], metric: str) -> str:
    """Direction of a paired effect from its 95% interval (``better``/``worse`` respect the metric's sense).

    .. code-block:: python

        verdict({"low": 0.01, "high": 0.03}, "irap")   # 'better (interval excludes 0)'
    """
    lo, hi = row["low"], row["high"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "undefined"
    good = (lambda v: v < 0) if metric in LOWER_IS_BETTER else (lambda v: v > 0)
    if lo > 0 or hi < 0:
        return ("better" if good(row["point"]) else "worse") + " (interval excludes 0)"
    return "not resolved (interval includes 0)"


def _effect(effects: pd.DataFrame, contrast: str, metric: str) -> pd.Series:
    return effects[(effects["contrast"] == contrast) & (effects["metric"] == metric)].iloc[0]


def _cell(e: pd.Series) -> str:
    return f"{e['point']:+.4f} [{e['low']:+.4f}, {e['high']:+.4f}] (s0 {e['seed0']:+.4f}, s1 {e['seed1']:+.4f})"


def answers(cfg: Mapping[str, Any], summary: Mapping[str, Any], effects: pd.DataFrame, strata: pd.DataFrame,
            lock: Mapping[str, Any]) -> str:
    """The first table: the three questions, the evidence and a rule-based answer.

    .. code-block:: python

        md = answers(cfg, summary, effects, strata, lock)
    """
    rows = []
    # Q1: pretrained versus random at equal budget, both losses.
    q1 = []
    for c in ("A1-C1", "B1-C1", "A2-C2", "B2-C2"):
        e = _effect(effects, c, "irap")
        q1.append((c, e, verdict(e, "irap")))
    better = [c for c, _, v in q1 if v.startswith("better")]
    worse = [c for c, _, v in q1 if v.startswith("worse")]
    a1 = (f"Pretrained beats random on test IR-AP for {', '.join(better)}" if better else
          "No pretrained-vs-random IR-AP difference is resolved") + (
        f"; random is better for {', '.join(worse)}" if worse else "") + "."
    rows.append(("1. Do general / synth_complex weights beat random initialization at equal budget?",
                 "<br>".join(f"{c} IR-AP {_cell(e)}" for c, e, _ in q1), a1))
    # Q2: Dice: ranking (threshold-free) versus operating point.
    q2, a2 = [], []
    for c in ("A2-A1", "B2-B1", "C2-C1"):
        ranked = {m: _effect(effects, c, m) for m in ("irap", "ap")}
        op = {m: _effect(effects, c, m) for m in ("precision", "recall", "fp_per_frame")}
        q2.append(f"{c} IR-AP {_cell(ranked['irap'])}; AP {ranked['ap']['point']:+.4f} "
                  f"[{ranked['ap']['low']:+.4f}, {ranked['ap']['high']:+.4f}]; @F1 precision "
                  f"{op['precision']['point']:+.3f}, recall {op['recall']['point']:+.3f}, FP/frame "
                  f"{op['fp_per_frame']['point']:+.2f}")
        rv = verdict(ranked["irap"], "irap")
        ov = [m for m, e in op.items() if not verdict(e, m).startswith("not")]
        if rv.startswith("better"):
            a2.append(f"{c}: improves ranked detection")
        elif rv.startswith("worse"):
            a2.append(f"{c}: worse ranked detection")
        elif ov:
            a2.append(f"{c}: no resolved ranking change; moves the operating point ({', '.join(ov)} resolved)")
        else:
            a2.append(f"{c}: no resolved effect")
    rows.append(("2. Does Soft Dice improve detection or only move the precision-recall tradeoff?",
                 "<br>".join(q2), "; ".join(a2) + "."))
    # Q3: weak / overlapping at 4 mrad (descriptive, seed means at the F1 operating point).
    s = strata[(strata["split"] == "test") & (strata["op"] == "f1")].copy()
    s["config"] = s["fit"].map({n: i["config"] for n, i in lock["fits"].items()})
    a4 = s[(s["stratum"] == "alpha_mrad") & (s["value"].astype(str) == "4")].groupby("config")[
        ["weak_recall", "fp_per_frame", "mae_px"]].mean()
    ovl = s[(s["stratum"] == "alpha_overlap") & (s["value"] == "4|overlap")].groupby("config")["recall"].mean()
    t = a4.join(ovl.rename("overlap_recall"), how="left")
    best = t["weak_recall"].idxmax()
    fp_rank = int(t["fp_per_frame"].rank(method="min").loc[best])
    mae_rank = int(t["mae_px"].rank(method="min").loc[best])
    ev = "<br>".join(f"{c}: weak recall {r.weak_recall:.3f}, overlap recall {_fmt(r.overlap_recall)}, FP/frame "
                     f"{r.fp_per_frame:.2f}, MAE {r.mae_px:.3f} px" for c, r in t.iterrows())
    a3 = (f"{best} recovers the most weak 4-mrad references (descriptive, no interval); its 4-mrad FP/frame ranks "
          f"{fp_rank}/6 and MAE {mae_rank}/6 (1 = lowest). Overall weak-recall effects with intervals are in the "
          "effects table.")
    q3 = ("3. Which configuration best recovers weak / overlapping reflections, especially at 4 mrad, without excess "
          "FPs or worse localization?")
    rows.append((q3, ev, a3))
    md = ["| Question | Evidence (test; seed-mean paired effect [95% family-bootstrap interval]) | Answer |",
          "|---|---|---|"]
    md += [f"| {q} | {e} | {a} |" for q, e, a in rows]
    return "\n".join(md)


LIMITS = """\
- **Simulated, noise-free input.** `dataMeas` comes from pyprismatic multislice (300 kV, defocus 0, one frozen-phonon
  configuration, 2 Å slices), unrotated orientations, no shot noise, detector MTF, inelastic background, descan,
  distortion or beam tilt. Experimental CBED will differ in all of these; nothing here measures that transfer.
- **Reference is a proxy.** Accepted centers come from the A7 detector on the companion `dataPots` plane, not from
  measured intensities; A7's z >= 7 cut defines which reflections count and what "weak" means (lowest within-frame
  strength quartile). Misses of reflections A7 rejects are invisible here.
- **Fixed intensity window.** The log window (offset 7.55e-5, ceiling 2.02) is in simulation units; real counts need
  a re-derived window, which changes the input distribution the fine-tuned models saw.
- **Three angles, one detector grid.** alpha in {1, 2, 4} mrad, thickness 20-500 Å, 256 x 256 at 0.02 Å⁻¹ per pixel.
- **Test split previously inspected.** The test families were the 17_DINOexplora test split, already evaluated in that
  project; all results here are exploratory with respect to that prior inspection.
- **Fixed small budget.** All 12 fits share 3 GPU-hours, so each sees roughly one to two passes over the training
  frames. The comparisons hold at this budget; ranking at convergence may differ, most likely in favour of random
  initialization catching up. The Budget section shows whether the learning curves were still rising.
- **Uncertainty.** Intervals resample whole families (2,000 draws) and are conditional on the two training seeds;
  seed-to-seed variation is shown, not modelled.
- **Overlap proxy is geometric** (another reference within twice the disk radius), not a measured overlap.
- **Soft Dice on soft targets** has a positive floor even at p = y (sigma-1 Gaussian targets), so it pushes
  probabilities toward 1 inside target support; Dice effects mix detection and calibration changes.
"""


def budget_md(cfg: Mapping[str, Any], layout: Layout, summary: Mapping[str, Any]) -> str:
    """The budget actually used and, per configuration, zero-shot versus final validation-subset IR-AP.

    .. code-block:: python

        md = budget_md(cfg, layout, summary)
    """
    b, g = summary.get("budget", {}), summary.get("gpu_runs", {})
    cal = b.get("calibration", {})
    n = int(cfg["train"]["validations"])
    last = {1: "whole run", 2: "last half", 3: "last third", 4: "last quarter"}.get(n, f"last 1/{n}")
    lines = [(f"- Updates per fit: **{b.get('updates_per_fit', '–')}** (batch {cfg['train']['effective_batch']}, "
              f"≈ {_fmt(b.get('epochs_equivalent'), 2)} passes over {b.get('train_frames', '–')} training frames), "
              f"identical for all {b.get('fits', 12)} fits and fixed before the first fit ({b.get('mode', '–')})."),
             (f"- GPU time used by training: {_fmt(g.get('seconds', np.nan) / 3600, 2)} h over "
              f"{g.get('runs_ended', 0)} job(s) (cap {cfg['budget']['gpu_hours']} h); calibration "
              f"{_fmt(cal.get('seconds_per_update'), 3)} s/update on {cal.get('gpu') or cal.get('device', '–')}, "
              f"loader wait {_fmt(cal.get('loader_wait_fraction'), 2)} of update time."), "",
             (f"| config | val-subset IR-AP at update 0 | at the end | change over the {last} "
              "(seed mean; seed 0 / seed 1) |"), "|---|---|---|---|"]
    for c in CONFIG_IDS:
        rows = []
        for s in cfg["seeds"]:
            path = layout.fit_dir(c, s) / "history.csv"
            if path.is_file():
                h = pd.read_csv(path)
                rows.append((h["val_irap"].iloc[0], h["val_irap"].iloc[-1],
                             h["val_irap"].iloc[-1] - h["val_irap"].iloc[-2] if len(h) > 1 else np.nan))
        if rows:
            r = np.array(rows, dtype=float)
            lines.append(f"| {c} | {np.mean(r[:, 0]):.4f} | {np.mean(r[:, 1]):.4f} | {np.mean(r[:, 2]):+.4f} "
                         f"({' / '.join(f'{v:+.4f}' for v in r[:, 2])}) |")
    lines += ["", (f"A clearly positive change over the {last} means training was still improving when the budget "
                   "ran out: the comparison then describes this budget, not converged models. Update 0 of the "
                   "pretrained configurations is the off-the-shelf model on Bragg frames (zero-shot).")]
    return "\n".join(lines)


def _status_md(cfg: Mapping[str, Any], layout: Layout) -> str:
    from bragg_spotiflow.evaluate import fit_status

    st = fit_status(cfg, layout)
    lines = ["| fit | state | updates done | latest validation-subset IR-AP |", "|---|---|---|---|"]
    for _, r in st.iterrows():
        lines.append(f"| {r['fit']} | {r['state']} | {r.get('updates_done', '–')} | {_fmt(r.get('last_val_irap'))} |")
    return "\n".join(lines)


def build_report(cfg: Mapping[str, Any], layout: Layout, execute_notebook: bool = False, publish: bool = True
                 ) -> Path:
    """Write REPORT.md and figures under the run, and (``publish``) a compact copy under the project ``reports/``.

    .. code-block:: python

        build_report(cfg, layout)
    """
    out = layout.report_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    summary_path = layout.evaluation / "summary.json"
    head = [f"# Spotiflow Bragg detection — {cfg['experiment_id']}", ""]
    split = read_json(layout.split_record) if layout.split_record.is_file() else {}
    ident = [f"- Split SHA-256: `{split.get('split_sha256', 'not built')}`",
             f"- Manifest SHA-256: `{split.get('manifest_sha256', 'not built')}`"]
    complete = summary_path.is_file() and read_json(summary_path).get("complete", False)
    if not complete:
        md = [*head, "**Status: incomplete — no results are reported.**", "", *ident, "",
                     f"- Evaluation lock: {'present' if layout.lock_path.is_file() else 'absent'}",
                     f"- Scored evaluation: {'present' if summary_path.is_file() else 'absent'}", "",
                     _status_md(cfg, layout), ""]
        if any((layout.fit_dir(c, s) / "history.csv").is_file() for c, s in fit_ids(cfg)):
            fig_learning(cfg, layout, figs)
            md += ["![learning curves](figures/learning_curves.png)", ""]
        (out / "REPORT.md").write_text("\n".join(md))
        return _publish(cfg, layout, out) if publish else out / "REPORT.md"
    summary = read_json(summary_path)
    lock = read_json(layout.lock_path)
    ev_dir = layout.evaluation
    effects = pd.read_csv(ev_dir / "effects.csv")
    metrics = pd.read_csv(ev_dir / "fit_metrics.csv")
    strata = pd.read_csv(ev_dir / "strata.csv")
    pr = pd.read_parquet(ev_dir / "pr_curves.parquet")
    per_angle = pd.read_csv(ev_dir / "per_angle_ranked.csv")
    fig_learning(cfg, layout, figs)
    fig_pr(cfg, pr, lock, figs)
    fig_configs(cfg, summary, figs)
    fig_effects(effects, figs)
    fig_strata(cfg, strata, lock, figs)
    fig_localization(cfg, layout, lock, figs)
    overlay_fits = list(dict.fromkeys([f"{lock['chosen_configuration']}-s0", "C1-s0"]))
    for fit in overlay_fits:
        fig_overlays(cfg, layout, lock, fit, figs)
    test = metrics[metrics["split"] == "test"]
    cm = summary["config_means"]
    table = [("| config | init | Dice | IR-AP | AP | precision@F1 | recall@F1 | FP/frame@F1 | weak recall@F1 | S | "
              "MAE px refined | MAE px anchor | strength recall@cap | FP/frame@cap |"), "|" + "---|" * 14]
    for c in CONFIG_IDS:
        if c not in cm:
            continue
        t = test[test["config"] == c].mean(numeric_only=True)
        ci = cm[c]
        table.append(f"| {c} | {cfg['configurations'][c]['init']} | {cfg['configurations'][c]['dice']} | "
                     f"{ci['irap']['point']:.4f} [{ci['irap']['low']:.4f}, {ci['irap']['high']:.4f}] | "
                     f"{ci['ap']['point']:.4f} | {ci['precision']['point']:.3f} | {ci['recall']['point']:.3f} | "
                     f"{ci['fp_per_frame']['point']:.2f} | {ci['weak_recall']['point']:.3f} | {ci['S']['point']:.3f} | "
                     f"{_fmt(t.get('f1_mae_px_refined'))} | {_fmt(t.get('f1_mae_px_anchor'))} | "
                     f"{ci['cap_strength_recall']['point']:.3f} | {ci['cap_fp_per_frame']['point']:.2f} |")
    eff = ["| family | contrast | metric | effect [95% interval] | seed 0 | seed 1 | reading |", "|" + "---|" * 7]
    shown = effects[effects["metric"].isin(["irap", "ap", "weak_recall", "fp_per_frame", "S", "mae_px"])]
    for _, e in shown.iterrows():
        eff.append(f"| {e['family']} | {e['contrast']} | {e['metric']} | {e['point']:+.4f} [{e['low']:+.4f}, "
                   f"{e['high']:+.4f}] | {e['seed0']:+.4f} | {e['seed1']:+.4f} | {verdict(e, e['metric'])} |")
    pa = per_angle[per_angle["split"] == "test"].copy()
    pa["config"] = pa["fit"].map({n: i["config"] for n, i in lock["fits"].items()})
    pa = pa.groupby(["config", "alpha_mrad"])[["irap", "ap"]].mean().unstack("alpha_mrad")
    angle = ["| config | IR-AP 1 mrad | IR-AP 2 mrad | IR-AP 4 mrad | AP 1 | AP 2 | AP 4 |", "|" + "---|" * 7]
    for c, r in pa.iterrows():
        angle.append(f"| {c} | " + " | ".join(f"{r[(m, a)]:.4f}" for m in ("irap", "ap") for a in (1, 2, 4)) + " |")
    sens = [("| config | IR-AP r=1 | IR-AP r=2 | IR-AP r=4 | IR-AP anchor r=2 | weak misses: no candidate / below "
             "threshold / competition |"), "|" + "---|" * 6]
    for c in CONFIG_IDS:
        t = test[test["config"] == c].mean(numeric_only=True)
        if t.empty:
            continue
        sens.append(f"| {c} | {_fmt(t.get('irap_r1'), 4)} | {t['irap']:.4f} | {_fmt(t.get('irap_r4'), 4)} | "
                    f"{_fmt(t.get('irap_anchor'), 4)} | {t['f1_weak_miss_no_candidate']:.0f} / "
                    f"{t['f1_weak_miss_below_threshold']:.0f} / {t['f1_weak_miss_competition']:.0f} |")
    code = summary["code"]
    md = [
        *head,
        ("**Status: complete.** Test results are **exploratory**: the test families were evaluated in an earlier "
         "project (17_DINOexplora)."), "",
        answers(cfg, summary, effects, strata, lock), "",
        "## Budget", "", budget_md(cfg, layout, summary), "",
        "## Run identity", "", *ident,
        (f"- Lock SHA-256: `{summary['lock_sha256']}`; chosen configuration (validation, before test): "
         f"**{summary['chosen_configuration']}**"),
        (f"- Code: commit `{code['commit'] or 'none'}`, uncommitted changes: {'yes' if code['status'] else 'no'} "
         f"(diff SHA-256 `{code['diff_sha256'][:16]}`)"),
        (f"- Test: {summary['families']['test']} families, {summary['frames']['test']} frames; validation "
         f"{summary['families']['validation']} families, {summary['frames']['validation']} frames"),
        (f"- Bootstrap: {summary['bootstrap']['draws']} whole-family draws, seed {summary['bootstrap']['seed']}, "
         "conditional on training seeds 0 and 1"), "",
        "## Six configurations (test, seed mean)", "", *table, "",
        "## Paired effects (test)", "", *eff, "", "Full table: `evaluation/effects.csv`.", "",
        "## By angle (test, seed mean)", "", *angle, "",
        "## Matching-radius sensitivity, anchor vs refined, weak-miss reasons (test, seed mean)", "", *sens, "",
        "## Figures", "",
        "![learning curves](figures/learning_curves.png)", "", "![PR](figures/pr_curves.png)", "",
        "![configurations](figures/config_comparison.png)", "", "![effects](figures/effects_forest.png)", "",
        "![strata](figures/strata.png)", "", "![localization](figures/localization_ecdf.png)", "",
        *[f"![overlays {f}](figures/overlays_{f}.png)\n" for f in overlay_fits],
        "## Limits for experimental CBED", "", LIMITS]
    (out / "REPORT.md").write_text("\n".join(md))
    if execute_notebook:
        execute_results_notebook(layout)
    return _publish(cfg, layout, out) if publish else out / "REPORT.md"


def _publish(cfg: Mapping[str, Any], layout: Layout, out: Path) -> Path:
    """Copy the compact report (markdown, figures, small tables) into ``reports/<experiment_id>/``."""
    dest = layout.project_reports / cfg["experiment_id"]
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "REPORT.md", dest / "REPORT.md")
    for f in (out / "figures").glob("*.png"):
        shutil.copy2(f, dest / "figures" / f.name)
    for name in ("summary.json", "effects.csv", "fit_metrics.csv"):
        src = layout.evaluation / name
        if src.is_file():
            shutil.copy2(src, dest / name)
    write_json(dest / "report_source.json", {"run_root_name": layout.root.name})
    return out / "REPORT.md"


def execute_results_notebook(layout: Layout) -> Path:
    """Execute the results notebook against saved outputs (kernel ``spotiflow``); writes an executed copy in the run.

    .. code-block:: python

        execute_results_notebook(layout)
    """
    import nbformat
    from nbclient import NotebookClient

    src = layout.project / "notebooks" / "Spotiflow_Bragg_Detection.ipynb"
    nb = nbformat.read(src, as_version=4)
    NotebookClient(nb, kernel_name="spotiflow", timeout=1800, resources={"metadata": {"path": str(
        layout.project / "notebooks")}}).execute()
    dest = layout.report_dir / "Spotiflow_Bragg_Detection.executed.ipynb"
    nbformat.write(nb, dest)
    return dest
