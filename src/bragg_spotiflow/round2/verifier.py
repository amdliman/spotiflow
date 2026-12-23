"""Secondary E2 analysis: a logistic filter on confidence logit and predicted transformed strength.

Validation families are divided once, by a hash of the family ID, into a fitting and a cutoff half. The model learns
v2's confidence-ranked 2 px TP/FP label of each candidate on the fitting half. Its score then re-ranks and re-matches
all candidates; cutoffs come from the other half, for the filter and for confidence alone, under the same policies.

.. code-block:: python

    part = family_half(val.frames, salt="round2-verifier-v1", fraction=0.5)      # 'fit' / 'cutoff' per frame
    model = fit_verifier(events, part, C=1.0)
    scored = candidates.assign(verifier=verifier_score(model, candidates))
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

FEATURES = ("logit", "u_hat")


def family_half(frames: pd.DataFrame, salt: str, fraction: float) -> np.ndarray:
    """``fit`` or ``cutoff`` for every frame; a family is assigned by the hash of ``salt`` and its ID.

    .. code-block:: python

        family_half(val.frames, "round2-verifier-v1", 0.5)
    """
    def in_fit(family: str) -> bool:
        digest = hashlib.sha256(f"{salt}:{family}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64 < fraction

    names = {f: "fit" if in_fit(f) else "cutoff" for f in frames["family_id"].unique()}
    return frames["family_id"].map(names).to_numpy()


def fit_verifier(events: pd.DataFrame, frame_part: np.ndarray, C: float) -> dict[str, Any]:
    """Standardized L2-regularized logistic regression on the fitting half; returned as plain numbers.

    .. code-block:: python

        fit_verifier(ev, part, 1.0)["coef"]
    """
    from sklearn.linear_model import LogisticRegression

    use = frame_part[events["frame"].to_numpy()] == "fit"
    x = events.loc[use, list(FEATURES)].to_numpy(np.float64)
    y = events.loc[use, "tp"].to_numpy(bool)
    if len(np.unique(y)) < 2:
        raise ValueError("the fitting half needs both true and false positives")
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-12)
    model = LogisticRegression(C=C, max_iter=1000).fit((x - mean) / std, y)
    return {"features": list(FEATURES), "mean": mean.tolist(), "std": std.tolist(), "coef": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "C": C, "candidates": len(y), "positives": int(y.sum())}


def verifier_score(model: Mapping[str, Any], candidates: pd.DataFrame) -> np.ndarray:
    """Log-odds of a true positive (the filter's ranking score).

    .. code-block:: python

        verifier_score(model, candidates)
    """
    x = candidates[list(model["features"])].to_numpy(np.float64)
    return (x - np.asarray(model["mean"])) / np.asarray(model["std"]) @ np.asarray(model["coef"]) + model["intercept"]
