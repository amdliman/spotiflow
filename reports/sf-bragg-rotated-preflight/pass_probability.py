"""How likely is the released FCU-Net to pass the probe checks of ``configs/rotated.yaml`` on the declared panel?

Exact calculation (no simulation) from ``probe.csv`` and ``probe4.csv``. The panel has 12 frames per angle: for each of
six cells (kind and thickness) one frame of the most crowded quarter and one of the rest. The checks pass if more than
half of the 12 frames of every angle fit better with their own probe, and at least 27 of all 36 (fraction 0.75). With
more than half of the gains above zero the median gain is above zero as well, so that condition adds nothing.

.. code-block:: bash

    python reports/sf-bragg-rotated-preflight/pass_probability.py     # some seconds, needs numpy and pandas only
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PANEL = [("Z", 20), ("Z", 140), ("Z", 380), ("F", 60), ("F", 260), ("F", 500)]
DEPTHS = [20, 60, 140, 260, 380, 500]
EVERY_DEPTH = [(k, d) for k in "ZF" for d in DEPTHS]


def count_distribution(shares: Sequence[float]) -> np.ndarray:
    """Probabilities of 0, 1, ... successes in independent trials with different success probabilities.

    .. code-block:: python

        count_distribution([0.5, 0.5])        # [0.25, 0.5, 0.25]
    """
    out = np.ones(1)
    for p in shares:
        out = np.convolve(out, [1 - p, p])
    return out


def passes(four: Sequence[float], one: float, two: float) -> tuple[float, float]:
    """Probability that 4 mrad passes its own condition, and that all probe checks pass.

    .. code-block:: python

        passes([0.5] * 12, 0.91, 0.93)
    """
    n = len(four)
    kept = [np.where(np.arange(n + 1) > n / 2, count_distribution(p), 0.0) for p in (four, [one] * n, [two] * n)]
    total = np.convolve(np.convolve(kept[0], kept[1]), kept[2])
    return float(kept[0].sum()), float(total[np.arange(3 * n + 1) >= 0.75 * 3 * n].sum())


def strata(f: pd.DataFrame, cells: Sequence[tuple[str, int]], crowded: str, copies: int = 1) -> list[float]:
    """Measured shares of the frames of a panel at 4 mrad: each cell gives an ordinary and a crowded frame.

    .. code-block:: python

        strata(table, PANEL, "crowded_in_kind")       # 12 shares
    """
    shares = f.groupby(["kind", "thickness_A", crowded])["better"].mean()
    return [float(shares[k, d, c]) for k, d in cells for c in (False, True) for _ in range(copies)]


def main() -> None:
    """Print the measured shares, the pass probability and how far it depends on the assumptions."""
    a, f = pd.read_csv(HERE / "probe.csv"), pd.read_csv(HERE / "probe4.csv")
    a["better"] = a["probe_gain"] > 0
    f["crowded_in_kind"] = f["count"] >= f.groupby(["kind", "thickness_A"])["count"].transform("quantile", 0.75)
    print("Share of frames that fit better with their own probe\n")
    print(a.groupby("alpha_mrad").agg(frames=("better", "size"), views=("child", "nunique"), better=("better", "mean"),
                                      median_gain=("probe_gain", "median")).round(4).to_string())
    print("\n4 mrad, probe4.csv:", len(f), "frames of", f["child"].nunique(), "views, better",
          round(f["better"].mean(), 3), "median gain", round(f["gain"].median(), 4))
    print(f.pivot_table(index="thickness_A", columns=["kind", "crowded_in_kind"], values="better").round(3).to_string())
    same = f[f[["kind", "thickness_A"]].apply(tuple, axis=1).isin([("Z", 140), ("Z", 380), ("F", 60), ("F", 260)])]
    both = [round(x["better"].mean(), 3) for x in (a[a["alpha_mrad"] == 4], same)]
    print("4 mrad in the four cells that both tables hold: probe.csv %.3f, probe4.csv %.3f" % tuple(both))

    one, two = (float(a.loc[a["alpha_mrad"] == k, "better"].mean()) for k in (1, 2))
    base = strata(f, PANEL, "crowded_in_kind")
    print("\nDeclared panel, shares of its twelve 4 mrad frames:", np.round(base, 2).tolist())
    print("their mean: %.3f" % np.mean(base))
    rows = [("declared panel, crowded quarter within kind (as the code draws it)", base, one, two),
            ("the same, crowded quarter over Z and F together (first estimate)", strata(f, PANEL, "crowded"), one, two),
            ("the same, 1 and 2 mrad always pass", base, 1.0, 1.0),
            ("all six thicknesses, 24 frames per angle", strata(f, EVERY_DEPTH, "crowded_in_kind"), one, two),
            ("all six thicknesses, 96 frames per angle", strata(f, EVERY_DEPTH, "crowded_in_kind", 4), one, two)]
    for name, shares, p, q in rows:
        print("%-68s 4 mrad alone %.3f, all probe checks %.3f" % (name, *passes(shares, p, q)))

    # Whole views are drawn again within their kind, because the six thicknesses of a view are not independent.
    rng, draws = np.random.default_rng(0), []
    views = {k: [v for _, v in g.groupby("child")] for k, g in f.groupby("kind")}
    ones = [[v["better"].to_numpy() for _, v in a[a["alpha_mrad"] == k].groupby("child")] for k in (1, 2)]
    for _ in range(1000):
        new = pd.concat([v[i] for v in views.values() for i in rng.integers(0, len(v), len(v))])
        limit = new.groupby(["kind", "thickness_A"])["count"].transform("quantile", 0.75)
        new["crowded_in_kind"] = new["count"] >= limit
        p, q = (np.concatenate([v[i] for i in rng.integers(0, len(v), len(v))]).mean() for v in ones)
        draws.append(passes(strata(new, PANEL, "crowded_in_kind"), p, q)[1])
    print("Views drawn again 1,000 times: all probe checks, median %.3f, central 95%% %.3f to %.3f"
          % (np.median(draws), *np.percentile(draws, [2.5, 97.5])))


if __name__ == "__main__":
    main()
