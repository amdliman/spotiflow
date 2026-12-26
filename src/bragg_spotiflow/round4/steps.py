"""CPU scoring of one fit's saved maxima, run beside the training of the next one (and by the CPU job for test).

.. code-block:: python

    score_validation(s, "M3", 0, workers=8, split="screen")
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, write_json
from bragg_spotiflow.round2.training import atomic_parquet
from bragg_spotiflow.round3.scoring import matched_references
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.runs import maxima_path, score_path
from bragg_spotiflow.round4.settings import Settings, unit_name, write_receipt
from bragg_spotiflow.train import decode_pool


def curve_points(ranking: Any, marks: list[float], points: int = 400) -> pd.DataFrame:
    """Display points of a ranking's FROC and PR curve, dense around the FP marks (scoring itself uses every block).

    .. code-block:: python

        curve_points(ranking, [10, 25, 50, 100])
    """
    c = ranking.curve()
    x = c["x"]
    top = min(float(x.max()), 2.0 * max(marks))
    grid = np.linspace(0, 1, points) ** 2 * top
    wanted = [grid] + [np.linspace(0.9 * m, 1.1 * m, 21) for m in marks]
    index = np.clip(np.searchsorted(x, np.concatenate(wanted)), 0, len(x) - 1)
    index = np.unique(np.r_[index, np.clip(index - 1, 0, None), 0])
    keep = index[x[index] <= top * 1.001]
    frame = pd.DataFrame({k: c[k][keep] for k in ("x", "y_weak", "y_all", "precision", "threshold")})
    return frame[np.isfinite(frame["precision"])].reset_index(drop=True)


def score_validation(s: Settings, name: str, seed: int, workers: int, split: str = "validation"
                     ) -> dict[str, Any]:
    """Ranked metrics, FROC cutoffs, 1 px sensitivity and the operating point at the frozen budget on validation.

    ``split`` names the outputs: ``screen`` (checkpoints of the screen epoch) or ``validation`` (of the confirmation
    epoch). Both are scored on the validation frames.

    .. code-block:: python

        score_validation(s, "M1", 0, 8)["froc"]["50"]["y"]
    """
    ctx = SC.build_context(s, "validation")
    maxima = pd.read_parquet(maxima_path(s, name, seed, split))
    scale = read_json(s.layout.stages / f"{unit_name('validate', name, seed, split)}.json")["record"]["scale"]
    out_dir = score_path(s, name, seed, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    with decode_pool(workers) as pool:
        ev = SC.match_events(s, ctx, maxima, pool=pool)
        ranked = SC.ranked_metrics(s, ctx, ev)
        budget = f"{s.r4['evaluation']['budget']:g}"
        cutoff = ranked["cutoffs"][budget]["threshold"]
        op = SC.operating_metrics(s, ctx, ev, maxima, cutoff, scale, pool)
        strict = SC.match_events(s, ctx, maxima, float(s.r4["evaluation"]["sensitivity_match_px"]), pool)
        r1 = SC.ranking(ctx, strict)
        ranked["sensitivity_1px"] = {"weak50": r1.point(float(budget))["y"],
                                     "ap": float(r1.ap(np.ones((1, ctx.n_families)))[0])}
    curve = curve_points(SC.ranking(ctx, ev), s.r4["evaluation"]["fp_marks"])
    atomic_parquet(op["frames"], out_dir / "frames.parquet")
    for key in ("strata", "stages", "pairs"):
        op[key].to_csv(out_dir / f"{key}.csv", index=False)
    curve.to_csv(out_dir / "curve.csv", index=False)
    record = ranked | {"arm": name, "seed": seed, "split": split, "scale": scale,
                       "operating": {"cutoff": cutoff, "summary": op["summary"], "angles": op["angles"],
                                     "munshi": op.get("munshi")},
                       "found_fraction": float(np.isfinite(matched_references(ev, len(ctx.refs), cutoff)).mean())}
    write_json(out_dir / "summary.json", record)
    outputs = [out_dir / n for n in ("summary.json", "frames.parquet", "strata.csv", "stages.csv", "pairs.csv",
                                     "curve.csv")]
    write_receipt(s, unit_name("score", name, seed, split), "evaluation", outputs, {"arm": name, "seed": seed})
    return record


def validation_values(s: Settings, name: str, split: str = "validation", seeds: list[int] | None = None
                      ) -> dict[str, list[float]]:
    """Seed lists of the two selection endpoints from the saved scores of a split.

    .. code-block:: python

        validation_values(s, "M2", "screen", [0])["weak50"]
    """
    budget = f"{s.r4['evaluation']['budget']:g}"
    out: dict[str, list[float]] = {"weak50": [], "ap": []}
    for seed in s.r4["seeds"] if seeds is None else seeds:
        record = read_json(score_path(s, name, seed, split) / "summary.json")
        point = record["froc"][budget]
        out["weak50"].append(point["y"] if point["supported"] else float("nan"))
        out["ap"].append(record["ap"])
    return out
