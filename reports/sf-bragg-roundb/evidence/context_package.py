"""Copy the light results of the `context` stage into the repository and draw its figure; nothing is computed again.

.. code-block:: bash

    python reports/sf-bragg-roundb/evidence/context_package.py
"""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RUN = HERE.parents[2] / "20_spotiflow_runs" / "sf-bragg-roundb-mixed"
OUT = HERE / "context"
ROWS = (("attention", "conv", "Attention against\nconvolution (declared)"),
        ("attention", "reference", "Attention against\nunchanged Mixed"),
        ("conv", "reference", "Convolution against\nunchanged Mixed"))
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"


def tables() -> pd.DataFrame:
    """Write the tables and the decision; returns the effects."""
    for name in ("tables", "figures", "metadata"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    effects = pd.read_parquet(RUN / "decisions" / "context_effects.parquet")
    effects.to_csv(OUT / "tables" / "effects.csv.gz", index=False)
    pd.read_parquet(RUN / "decisions" / "context_views.parquet").to_csv(OUT / "tables" / "views.csv.gz", index=False)
    history = [pd.read_csv(RUN / "fits" / a / f"seed-{s}" / "history.csv").assign(arm=a, seed=s)
               for a in ("conv", "attention") for s in (0, 1)]
    pd.concat(history).to_csv(OUT / "tables" / "history.csv", index=False)
    shutil.copy(RUN / "report.md", OUT / "report.md")
    for name in ("decisions/context.json", "plan.json", "timing.json", "accounting/forecast.json",
                 "receipts/evaluated-context.json"):
        shutil.copy(RUN / name, OUT / "metadata" / Path(name).name)
    return effects


def figure(effects: pd.DataFrame) -> None:
    """Differences in weak recall with their family intervals, for the views that decide and for the original views."""
    e = effects[(effects["quantity"] == "weak@50") & (effects["measure"] == "difference")]
    e = e.set_index(["new", "reference", "scope"])
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
    for ax, scope, title in zip(axes, ("ZF", "U"), ("Zone and free views (these decide)",
                                                    "Original views (description only)"), strict=True):
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        if scope == "ZF":
            ax.axvline(3, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
            ax.annotate("useful gain: +3", (3, -0.45), xytext=(-5, 0), textcoords="offset points", ha="right",
                        va="center", color=MUTED)
        for y, (new, old, _) in enumerate(ROWS):
            r = 100 * e.loc[(new, old, scope), ["delta", "low", "high", "effect_seed0", "effect_seed1"]].astype(float)
            ax.plot([r["low"], r["high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r["delta"], y, "o", ms=7, color=BLUE, mec="white", mew=1, zorder=4)
            ax.plot([r["effect_seed0"], r["effect_seed1"]], [y + 0.2] * 2, "|", ms=8, mew=1.5, color=MUTED, zorder=3)
            ax.annotate(f"{r['delta']:+.2f}  [{r['low']:+.2f}, {r['high']:+.2f}]", (r["delta"], y), xytext=(0, 9),
                        textcoords="offset points", ha="center", zorder=5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set(xlim=(-3.3, 4.4), ylim=(2.6, -0.75), xlabel="Difference in weak-site recall (percentage points)")
        ax.set_yticks(range(3), [name for *_, name in ROWS])
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.savefig(OUT / "figures" / "weak_recall_effects.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    figure(tables())
