"""Known-answer tests for cross-ring and cutoff accounting in the six-frame audit."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_entry = Path(__file__).resolve().parents[1] / "scripts/export_e1_six_frame_review.py"
_spec = importlib.util.spec_from_file_location("six_frame_export", _entry)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


def test_cutoff_ties_and_crossing_a_ring() -> None:
    """Keep a pair exactly 2 px apart across a ring, with tied logits resolved by saved rank.

    .. code-block:: bash

        pytest -k crossing_a_ring
    """
    candidates = pd.DataFrame({"rank": [1, 0, 2], "logit": [.5, .5, .25], "refined_row": [128.] * 3,
                               "refined_col": [161, 160, 190], "anchor_row": [128] * 3, "anchor_col": [161, 160, 190]})
    raw = candidates.rename(columns={"anchor_row": "row", "anchor_col": "col"})
    refs = pd.DataFrame({"ordinal": [0, 1], "row": [128., 128.], "col": [158., 190.], "I_G": [3., 1.],
                         "z": [8., 7.], "weak": [False, True]})
    spots = export.decisions(candidates, raw, refs, .5)
    assert spots.classification.tolist() == ["TP", "FP", "FN"]
    assert spots.iloc[0].distance_px == 2
    assert spots.iloc[0].prediction_id == 0
    assert spots.iloc[2].miss_reason == "below_threshold"
    bands = export.radial_metrics(export.radial_sums(spots, np.ones((256, 256)), 1))
    assert bands.TP.tolist() == [1, 0, 0, 0, 0]
    assert bands.FP.tolist() == [0, 1, 0, 0, 0]
    assert bands.FN.tolist() == [0, 1, 0, 0, 0]
    assert bands.missed_fraction_of_total_I_G.iloc[1] == .25
    assert np.isnan(bands.precision.iloc[-1])


def test_integer_boundaries_and_detector_corners() -> None:
    """Check lower-bound inclusion, corner intensity and the beam-excluded denominator.

    .. code-block:: bash

        pytest -k detector_corners
    """
    radii = [32., 64., 96., 128., np.hypot(128, 128)]
    spots = pd.DataFrame({"classification": ["FP"] * 5, "ref_radius_px": [np.nan] * 5,
                          "pred_radius_px": radii, "I_G": [np.nan] * 5})
    image = np.zeros((256, 256))
    image[128, 128], image[0, 0], image[128, 160] = 1234, 3, 1
    bands = export.radial_metrics(export.radial_sums(spots, image, 2))
    assert bands.FP.tolist() == [0, 1, 1, 1, 2]
    assert bands.share_measured_intensity_ex_beam.tolist() == [0, .25, 0, 0, .75]
    assert bands.share_I_G.isna().all()
