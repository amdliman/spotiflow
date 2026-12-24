"""Stand-ins for the A8 tests: a small configuration and a surrogate of the archived six-frame review.

The surrogate uses training and validation frames and made-up detections, so the whole chain can run without opening
a test plane.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from bragg_spotiflow import a7
from bragg_spotiflow.a8.settings import DEFAULT_A8
from bragg_spotiflow.config import Layout, load_config, write_json
from bragg_spotiflow.labels import _label_path
from bragg_spotiflow.matching import ranked_match

RULE: dict[str, Any] = yaml.safe_load(DEFAULT_A8.read_text())["rule"]
# (case, position in the specimen list, depth, angle); the first and fifth share a specimen, as in the real review.
FRAMES = [("01", 0, 2, 1), ("02", 1, 3, 2), ("03", 2, 18, 4), ("04", 3, 15, 1), ("05", 0, 20, 2), ("06", 4, 2, 4)]


def spots(*items: tuple[float, float, float], noise: float = 0.01, seed: int = 0) -> np.ndarray:
    """A float32 plane with noise and one Gaussian (σ = 1 px) per ``(row, col, height)``.

    .. code-block:: python

        plane = spots((60, 60, 5), (60, 64.4, 3))
    """
    rows, cols = np.indices(a7.SHAPE)
    plane = np.random.default_rng(seed).normal(1.0, noise, a7.SHAPE)
    for r, c, h in items:
        plane += h * np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / 2)
    return plane.astype(np.float32)


def surrogate_review(folder: Path, uuids: list[str], seed: int = 0) -> dict[str, Any]:
    """Write ``crystals.csv``, ``spots.csv`` and ``checks.json`` in the archive's format; returns the anchor values.

    .. code-block:: python

        anchor = surrogate_review(tmp_path / "review", uuids)
    """
    cfg = load_config()
    source = Layout(Path(cfg["paths"]["runs_root"]) / "sf-bragg-v2", Path())
    manifest = pd.read_parquet(source.manifest_path)
    assert manifest.loc[manifest["uuid"].isin(uuids), "split"].isin(["train", "validation"]).all()
    rng = np.random.default_rng(seed)
    crystals, spots, checks, anchor = [], [], {}, {}
    for case, position, depth, alpha in FRAMES:
        frame = manifest[(manifest["uuid"] == uuids[position]) & (manifest["depth_index"] == depth)
                         & (manifest["alpha_mrad"] == alpha)].iloc[0]
        crystals.append({"case": case, "frame_id": frame["frame_id"], "uuid": frame["uuid"], "depth_index": depth,
                         "semiangle_mrad": alpha, "thickness_A": frame["thickness_A"], "material_id": frame["mat_id"]})
        table = pq.read_table(_label_path(source, "a7-v1", frame["rel_path"])).to_pandas()
        refs = table[(table["depth_index"] == depth) & (table["kind"] == "peak")].reset_index(drop=True)
        hits = refs[["row", "col"]].to_numpy()[rng.random(len(refs)) < 0.7]
        wrong = rng.uniform(20, 235, (150, 2))
        points = np.vstack([hits + rng.normal(0, 0.4, hits.shape), wrong]).astype(np.float32).astype(np.float64)
        points = points[rng.permutation(len(points))]
        logit = np.sort(rng.normal(1, 1, len(points)).astype(np.float32))[::-1].astype(np.float64)
        index, distance = ranked_match(points, refs[["row", "col"]].to_numpy(), 2.0)
        found = index >= 0
        partner = refs.reindex(index).reset_index(drop=True)
        spots.append(pd.DataFrame({
            "case": case, "frame_id": frame["frame_id"], "prediction_id": np.arange(len(points)),
            "pred_row": points[:, 0], "pred_col": points[:, 1], "logit": logit,
            "reference_id": np.where(found, index, np.nan), "classification": np.where(found, "TP", "FP"),
            "distance_px": distance, "confidence_sigmoid": 1 / (1 + np.exp(-logit)), "miss_reason": None,
            "ref_row": partner["row"], "ref_col": partner["col"], "z": partner["z"], "I_G": partner["I_G"]}))
        missed = refs[~np.isin(np.arange(len(refs)), index)]
        spots.append(pd.DataFrame({
            "case": case, "frame_id": frame["frame_id"], "reference_id": missed.index.astype(float),
            "classification": "FN", "miss_reason": "no_raw_maximum", "ref_row": missed["row"],
            "ref_col": missed["col"], "z": missed["z"], "I_G": missed["I_G"]}))
        counts = {"TP": int(found.sum()), "FP": int((~found).sum()), "FN": len(missed)}
        checks[case] = {"counts": counts}
        if case == "04":
            anchor = {"case": case, "material_id": frame["mat_id"], "alpha_mrad": alpha, "depth_index": depth,
                      "thickness_A": int(frame["thickness_A"]), "a7": len(refs), **counts}
    folder.mkdir(parents=True)
    pd.DataFrame(crystals).to_csv(folder / "crystals.csv", index=False)
    pd.concat(spots, ignore_index=True).to_csv(folder / "spots.csv", index=False)
    write_json(folder / "checks.json", {"cases": checks})
    return anchor


def small_config(folder: Path, uuids: list[str] | None = None, followup: Sequence[dict[str, Any]] = ()) -> Path:
    """An A8 configuration that labels a few specimens and writes everything, including the package, to ``folder``.

    .. code-block:: python

        s = load_settings(small_config(tmp_path))
    """
    config = yaml.safe_load(DEFAULT_A8.read_text())
    config["development"]["followup"] += followup
    uuids = uuids or list(dict.fromkeys(f["uuid"] for f in config["development"]["followup"]))
    config |= {"experiment_id": str(folder / "run"), "package": str(folder / "published" / "visual_review_data"),
               "only_uuids": uuids}
    config["review"] = {"directory": str(folder / "review"), "same_crystal": ["01", "05"],
                        "anchor": surrogate_review(folder / "review", uuids)}
    path = folder / "a8.yaml"
    path.write_text(yaml.safe_dump(config))
    return path
