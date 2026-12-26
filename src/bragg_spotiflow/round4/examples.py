"""Example evidence: fixed development cases, the post-lock test cases, their numeric planes, marks and PNG previews.

Test cases are chosen by rule only: per angle, among frames with enough weak references, the frames nearest the 2nd,
50th and 98th percentile of the challenger's seed-mean change in frozen-cutoff weak recall (ties by frame identifier).
Planes keep their native orientation; marks use refined positions (true positions for misses).

.. code-block:: python

    index, previews = build_examples(s, verify_lock(s), out / "examples")
    previews[0]["label"], previews[0]["marks"][:2]
"""

from __future__ import annotations

import base64
import io
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.frames import load_labels, read_raw
from bragg_spotiflow.round4 import scoring as SC
from bragg_spotiflow.round4.coverage import coverage_classes, footprint
from bragg_spotiflow.round4.data import case_frames, split_tables
from bragg_spotiflow.round4.runs import maxima_path, score_path
from bragg_spotiflow.round4.settings import Settings, epoch_of, fit_name

OUTCOME = {SC.FP: "FP", SC.TP: "TP", SC.IGNORED: "ignored"}
BRANCHES = ("3x3", "7x7", "dilated")


def png(plane: np.ndarray) -> str:
    """Base64 8-bit grayscale PNG of a plane in ``[0, 1]`` (no resampling, row 0 on top).

    .. code-block:: python

        png(np.zeros((256, 256))).startswith("iVBORw0KGgo")     # True
    """
    pixels = np.floor(np.clip(np.asarray(plane, np.float64), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def select_test_cases(s: Settings, challenger: str) -> pd.DataFrame:
    """The rule-selected test frames with their value, eligibility count and position in the test split.

    .. code-block:: python

        select_test_cases(s, "M3")[["angle", "quantile", "frame_id", "value"]]
    """
    e = s.r4["examples"]
    budget_frames = [[pd.read_parquet(score_path(s, arm, seed, "test") / "frames.parquet",
                                      columns=["found_weak_fraction", "weak_n"]) for seed in s.r4["seeds"]]
                     for arm in (challenger, "M0")]
    values = [np.mean([t["found_weak_fraction"].to_numpy(np.float64) for t in tables], axis=0)
              for tables in budget_frames]
    change = values[0] - values[1]
    weak_n = budget_frames[1][0]["weak_n"].to_numpy()
    frames = split_tables(s, "test")
    rows = []
    for angle in s.r4["angles"]:
        eligible = np.flatnonzero((frames["alpha_mrad"].to_numpy() == angle) & (weak_n >= int(e["min_weak"])))
        eligible = eligible[np.isfinite(change[eligible])]
        ids = frames["frame_id"].to_numpy().astype(str)
        for q in e["quantiles"]:
            if not len(eligible):
                continue
            target = float(np.quantile(change[eligible], q))
            order = np.lexsort((ids[eligible], np.abs(change[eligible] - target)))
            position = int(eligible[order[0]])
            rows.append({"case_id": f"T{angle}-q{round(100 * q):02d}", "split": "test", "angle": int(angle),
                         "quantile": float(q), "target_value": target, "value": float(change[position]),
                         "weak_n": int(weak_n[position]), "eligible_frames": len(eligible),
                         "frame_id": ids[position], "position": position})
    return pd.DataFrame(rows)


class Cases:
    """Raw planes and references of example frames, read once per split.

    .. code-block:: python

        cases = Cases(s)
        cases.planes("validation", 12)["a8_mean"].shape     # (256, 256)
    """

    def __init__(self, s: Settings) -> None:
        self.s = s
        self.frames: dict[str, pd.DataFrame] = {}
        self.labels: dict[str, Any] = {}

    def table(self, split: str) -> pd.DataFrame:
        if split not in self.frames:
            self.frames[split] = split_tables(self.s, split)
            self.labels[split] = load_labels(self.s, split, self.frames[split])
        return self.frames[split]

    def context(self, split: str, position: int) -> SC.Context:
        self.table(split)
        return SC.build_context(self.s, split, [position], self.labels[split])

    def planes(self, split: str, position: int) -> dict[str, np.ndarray]:
        """Measured frame, probe, mean of the three potential maps, masks and references of one frame."""
        frames = self.table(split)
        row = frames.iloc[position]
        triplet = frames[(frames["uuid"] == row["uuid"]) & (frames["depth_index"] == row["depth_index"])]
        raw = read_raw(self.s, triplet, ("dataMeas", "dataPots"))
        own = int(np.flatnonzero(triplet["frame_id"].to_numpy() == row["frame_id"])[0])
        ctx = self.context(split, position)
        refs, unresolved = ctx.refs, ctx.labels.unresolved
        out = {"dataMeas": raw["dataMeas"][own], "dataProbe": raw["dataProbe"][own],
               "a8_mean": raw["dataPots"].mean(axis=0, dtype=np.float32),
               "valid_mask": geometric_mask(float(row["alpha_mrad"])),
               "sites_rc": refs[["row", "col"]].to_numpy(np.float32), "site_strength": refs["I_G"].to_numpy(np.float32),
               "site_z": refs["z"].to_numpy(np.float32), "site_weak": refs["weak"].to_numpy(bool),
               "unresolved_rc": unresolved[["row", "col"]].to_numpy(np.float32)}
        fp = footprint(out["dataProbe"], float(self.s.r4["coverage"]["footprint_fraction"]))
        out["coverage_target"] = coverage_classes(out["sites_rc"].astype(np.float64),
                                                  out["unresolved_rc"].astype(np.float64), fp, out["valid_mask"])
        return out


def detections(s: Settings, ctx: SC.Context, maxima: pd.DataFrame, position: int, cutoff: float) -> pd.DataFrame:
    """Matched detections of one frame at a cutoff (same matching as the scoring of the whole split)."""
    part = maxima[maxima["frame"] == position].assign(frame=0)
    ev = SC.match_events(s, ctx, part)
    return ev[ev["logit"] >= cutoff].reset_index(drop=True)


def marks_of(kept: pd.DataFrame, refs: pd.DataFrame) -> list[list[Any]]:
    """``[row, col, outcome]``: detections at their refined position, missed references at their true position.

    .. code-block:: python

        marks_of(kept, ctx.refs)[:1]       # [[12.3, 40.1, 'TP']]
    """
    marks = [[float(r), float(c), OUTCOME[int(t)]] for r, c, t in zip(
        kept["row"], kept["col"], kept["status"], strict=True)]
    found = set(kept.loc[kept["status"] == SC.TP, "ref"].tolist())
    marks += [[float(r), float(c), "FN"] for i, (r, c) in enumerate(zip(refs["row"], refs["col"], strict=True))
              if i not in found]
    return marks


def _check_counts(marks: list[list[Any]], frame_row: pd.Series, label: str) -> None:
    counts = {k: sum(m[2] == k for m in marks) for k in ("TP", "FP", "FN", "ignored")}
    wanted = {"TP": int(frame_row["tp"]), "FP": int(frame_row["fp"]), "FN": int(frame_row["n_ref"] - frame_row["tp"]),
              "ignored": int(frame_row["ignored"])}
    if counts != wanted:
        raise AssertionError(f"{label}: marks {counts} differ from the frame table {wanted}")


def build_examples(s: Settings, lock: Mapping[str, Any], folder: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Write planes, captures and the case index; return the index and the preview list of the summary.

    .. code-block:: python

        index, previews = build_examples(s, lock, out / "examples")
    """
    challenger = lock["content"]["selected"]["challenger"]
    seed = int(s.r4["examples"]["report_seed"])
    budget = f"{s.r4['evaluation']['budget']:g}"
    inp = s.v2["inputs"]
    (folder / "planes").mkdir(parents=True, exist_ok=True)
    (folder / "captures").mkdir(parents=True, exist_ok=True)
    for name in lock["content"]["arms"]:
        for k in s.r4["seeds"]:
            for epoch in s.r4["schedule"]["capture_epochs"]:
                source = s.layout.fits / fit_name(name, k) / "captures" / f"e{epoch:03d}.npz"
                if source.is_file():
                    shutil.copyfile(source, folder / "captures" / f"{fit_name(name, k)}_e{epoch:03d}.npz")
    cases = Cases(s)
    names = {"train": s.r4["examples"]["train"], "validation": s.r4["examples"]["validation"]}
    development = case_frames(s, names, {split: cases.table(split) for split in names})
    test = select_test_cases(s, challenger)
    selected = pd.concat([development.assign(selection="fixed development case"),
                          test.assign(selection="percentile of the seed-mean change in frozen weak recall")],
                         ignore_index=True)
    final = epoch_of(s, "test")
    captures = {}
    for arm in ("M0", challenger):
        with np.load(folder / "captures" / f"{fit_name(arm, seed)}_e{final:03d}.npz") as z:
            captures[arm] = {k: z[k] for k in z.files}
    test_maps = {arm: {p.name.split(".")[1]: np.load(p, mmap_mode="r")
                       for p in (s.layout.cache / "test_maps").glob(f"{arm}.*.npy")} for arm in ("M0", challenger)}
    maxima = {(arm, split): pd.read_parquet(maxima_path(s, arm, seed, split))
              for arm in ("M0", challenger) for split in ("validation", "test")}
    frame_tables = {(arm, split): pd.read_parquet(score_path(s, arm, seed, split) / "frames.parquet")
                    for arm in ("M0", challenger) for split in ("validation", "test")}
    previews: list[dict[str, Any]] = []
    index = []
    for row in selected.to_dict("records"):
        split, position, angle, case = row["split"], int(row["position"]), int(row["angle"]), row["case_id"]
        planes = cases.planes(split, position)
        meta = cases.table(split).iloc[position]
        ctx = cases.context(split, position)
        for arm in ("M0", challenger):
            key = fit_name(arm, seed)
            if split == "test":
                maps = test_maps[arm]
                logits = np.array(maps["logits"][position], np.float32)
                extra = {k: np.array(maps[k][position]) for k in ("gates", "coverage") if k in maps}
            else:
                at = list(captures[arm]["names"]).index(f"{case}-{angle}mrad")
                logits = captures[arm]["logits"][at].astype(np.float32)
                extra = {k: captures[arm][k][at] for k in ("gates", "coverage") if k in captures[arm]}
            planes |= {f"logits_{key}": logits.astype(np.float16)} | {f"{k}_{key}": v for k, v in extra.items()}
            if split == "train":
                continue
            cutoff = float(lock["content"]["cutoffs"][key][budget])
            kept = detections(s, ctx, maxima[(arm, split)], position, cutoff)
            marks = marks_of(kept, ctx.refs)
            _check_counts(marks, frame_tables[(arm, split)].iloc[position], f"{case} {angle} mrad {key}")
            planes |= {f"cutoff_{key}": np.float64(cutoff),
                       f"detections_{key}": kept[["row", "col", "logit", "status", "ref"]].to_numpy(np.float64)}
            # D15 of the development cases and every selected test case go into the summary.
            if split == "test" or case == s.r4["examples"]["report_case"]:
                previews.append({"label": f"{split} | {case} | {arm} | seed {seed} | {angle} mrad | measurement",
                                 "image": png(log_window(planes["dataMeas"], inp["log_offset"], inp["log_ceiling"])),
                                 "marks": marks})
        file = f"planes/{split}_{case}_{angle}mrad.npz"
        np.savez_compressed(folder / file, **planes)
        index.append(row | {"uuid": meta["uuid"], "depth_index": int(meta["depth_index"]),
                            "thickness_A": float(meta["thickness_A"]), "frame_id": meta["frame_id"],
                            "references": len(ctx.refs), "weak_references": int(ctx.refs["weak"].sum()),
                            "seed": seed, "file": file})
    previews += diagnostic_planes(s, challenger, seed, folder, development)
    table = pd.DataFrame(index)
    table.to_csv(folder / "index.csv", index=False)
    return table, previews


def diagnostic_planes(s: Settings, challenger: str, seed: int, folder: Path, development: pd.DataFrame
                      ) -> list[dict[str, Any]]:
    """Unmarked planes of one representative development view: heatmaps, the coverage target and the challenger's
    gates and coverage classes where it has them."""
    case, angle = s.r4["examples"]["report_case"], 2
    split = development[development["case_id"] == case]["split"].iloc[0]
    name = f"{case}-{angle}mrad"
    final = epoch_of(s, "test")
    out: list[dict[str, Any]] = []

    def view(arm: str) -> tuple[dict[str, np.ndarray], int]:
        with np.load(folder / "captures" / f"{fit_name(arm, seed)}_e{final:03d}.npz") as z:
            data = {k: z[k] for k in z.files}
        return data, list(data["names"]).index(name)

    def add(arm: str, plane: str, image: np.ndarray) -> None:
        out.append({"label": f"{split} | {case} | {arm} | seed {seed} | {angle} mrad | {plane}", "image": png(image),
                    "marks": []})

    for arm in ("M0", challenger):
        data, at = view(arm)
        add(arm, "heatmap (sigmoid of the finest logits, 0 to 1)",
            1.0 / (1.0 + np.exp(-data["logits"][at].astype(np.float64))))
    data, at = view(challenger)
    if "gates" in data:
        for k, branch in enumerate(BRANCHES):
            weights = data["gates"][at][k].astype(np.float64)
            add(challenger, f"gate weight of the {branch} expert (0 to 1, 128 px shown at 2x)",
                np.repeat(np.repeat(weights, 2, axis=0), 2, axis=1))
    if "coverage" in data:
        add(challenger, "predicted coverage class (0, 1, 2, 3 or more as 0, 1/4, 1/2, 3/4)", data["coverage"][at] / 4.0)
    with np.load(folder / "planes" / f"{split}_{case}_{angle}mrad.npz") as z:
        target = z["coverage_target"].astype(np.float64)
    add("label", "coverage target (class / 4; ignored pixels white)", np.where(target > 3, 1.0, target / 4.0))
    return out
