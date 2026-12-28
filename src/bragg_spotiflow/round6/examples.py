"""Aligned examples: input, potential, labels, targets, predictions, flow and overlay tables of a few frames.

Development frames, the historical case and four test frames per angle do not depend on any result. The other test
frames show named outcomes of the first seed; each is the frame with the most of its kind, and a kind without any is
listed as missing. Arrays keep native rows and columns. The overlay counts must equal those of the scored tables.

.. code-block:: python

    build_examples(s, verify_lock(s), out / "examples")["missing"]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json
from bragg_spotiflow.inputs import log_window
from bragg_spotiflow.labels import geometric_mask
from bragg_spotiflow.round3.frames import load_labels, read_raw
from bragg_spotiflow.round4.data import case_frames, split_tables
from bragg_spotiflow.round4.froc import FP, IGNORED, TP
from bragg_spotiflow.round5.audit import fixed_order
from bragg_spotiflow.round5.data import Assets
from bragg_spotiflow.round5.examples import score_independent, write_png
from bragg_spotiflow.round6 import figures as F
from bragg_spotiflow.round6 import scoring as S
from bragg_spotiflow.round6.diagnostics import frame_targets
from bragg_spotiflow.round6.grids import Grids, coefficients
from bragg_spotiflow.round6.predict import checkpoint, dense_maps, load_model
from bragg_spotiflow.round6.settings import Settings, fit_name

SYSTEMS = ("MS4", "MS16")
STATUS = np.array(["FP", "TP", "ignored"], object)
RANKS = 400                      # detections listed per system although they lie below every cutoff
HISTORICAL = {"mat_id": "mp-1209240", "thickness_A": 320.0, "alpha_mrad": 1}

# ---------------------------------------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------------------------------------


def outcome_frames(s: Settings, t: Any, seed: int) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """One test frame for every named outcome of a seed at 50 counted FP per frame, and the outcomes without any.

    The frame with the largest count is taken; ties follow the fixed hash order.

    .. code-block:: python

        rows, missing = outcome_frames(s, t, 0)
    """
    n = len(t.ctx.frames)
    folders = {k: S.result_folder(s, k, seed, "test") for k in SYSTEMS}
    cut = {k: read_json(f / "summary.json")["equal_fp_cutoff"]["threshold"] for k, f in folders.items()}
    pairs = {k: pd.read_parquet(f / "pairs.parquet") for k, f in folders.items()}
    low, high = s.r5["evaluation"]["pair_primary_px"]
    d = pairs["MS4"]["separation_px"].to_numpy()
    use, frame = (d >= low) & (d < high), pairs["MS4"]["frame"].to_numpy()
    won = {k: (p["stage"] == "recovered").to_numpy() for k, p in pairs.items()}
    merged = (pairs["MS16"]["stage"] == "no_raw_maximum").to_numpy()
    weak = t.ctx.refs["weak"].to_numpy(bool)

    def of_pairs(mask: np.ndarray) -> np.ndarray:
        return np.bincount(frame[use & mask], minlength=n)

    counts = {"pairs recovered by MS16 only": of_pairs(won["MS16"] & ~won["MS4"]),
              "pairs lost by MS16": of_pairs(won["MS4"] & ~won["MS16"]),
              "pairs merged into one maximum by MS16": of_pairs(merged)}
    found = {}
    for k, f in folders.items():
        ev = pd.read_parquet(f / "events.parquet", columns=["frame", "logit", "status", "ref", "bright"])
        ev = ev[ev["logit"] >= cut[k]]
        hit = ev[ev["status"] == TP]
        found[k] = np.bincount(hit["frame"][weak[hit["ref"]]], minlength=n)
        if k == "MS16":
            counts["bright false positives of MS16"] = np.bincount(
                ev["frame"][(ev["status"] == FP) & ev["bright"]], minlength=n)
            counts["MS16 detections of unresolved sites"] = np.bincount(ev["frame"][ev["status"] == IGNORED],
                                                                         minlength=n)
    counts["weak sites gained by MS16"] = found["MS16"] - found["MS4"]
    counts["weak sites lost by MS16"] = found["MS4"] - found["MS16"]
    order = fixed_order(t.ctx.frames["frame_id"].tolist(), s.r6["examples"]["text"])
    rows, missing = [], []
    for role, value in counts.items():
        best = int(order[np.argmax(value[order])])
        if value[best] > 0:
            rows.append({"role": role, "position": best, "value": int(value[best]), "split": "test",
                         "rule": f"most of this kind in one test frame, seed {seed}, 50 counted FP per frame"})
        else:
            missing.append({"role": role, "reason": f"no test frame shows it for seed {seed}"})
    return pd.DataFrame(rows, columns=["role", "position", "value", "split", "rule"]), missing


def select(s: Settings, t: Any, seed: int) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Every example with its role, rule and identity, one row per frame and role.

    Raises
    ------
    RuntimeError
        If the historical case is not the frame of the Round 3 index with the named material, thickness and angle.

    .. code-block:: python

        select(s, t, 0)[0]["role"].value_counts()
    """
    cfg = s.r6["examples"]
    frames = {k: split_tables(s, k) for k in ("train", "validation", "test")}
    development = case_frames(s, cfg["development"], frames).assign(
        role="development", rule="fixed development case", outcome_selected=False)
    independent = score_independent(s, frames["test"]).assign(
        role="score-independent", split="test", outcome_selected=False,
        rule="hash order; a new family first, then the least used thickness band")
    historical = case_frames(s, {"test": [cfg["historical_case"]]}, frames).assign(
        role="historical", rule="named case of the earlier reports", outcome_selected=False)
    if not s.r6.get("smoke"):
        known = pd.read_csv(s.layout.project / "reports/sf-bragg-round3/examples/index.csv", dtype={"case_id": str})
        known = known[(known["case_id"] == cfg["historical_case"]) & (known["alpha_mrad"] == HISTORICAL["alpha_mrad"])]
        historical = historical[historical["angle"] == HISTORICAL["alpha_mrad"]]
        meta = frames["test"].iloc[historical["position"].iloc[0]]
        if known["frame_id"].tolist() != [meta["frame_id"]] or any(meta[k] != v for k, v in HISTORICAL.items()):
            raise RuntimeError(f"the historical case is {meta['frame_id']}, the Round 3 index has {known['frame_id']}")
    chosen, missing = outcome_frames(s, t, seed)
    out = pd.concat([development, independent, historical, chosen.assign(outcome_selected=True)], ignore_index=True)
    for i, r in out.iterrows():
        meta = frames[r["split"]].iloc[int(r["position"])]
        out.loc[i, "key"] = f"{r['split']}-{meta['uuid'][:8]}-d{int(meta['depth_index']):02d}-{meta['alpha_mrad']}mrad"
        for name in ("frame_id", "uuid", "depth_index", "thickness_A", "alpha_mrad", "family_id", "mat_id",
                     "pretty_formula", "system"):
            out.loc[i, name] = meta[name]
    return out.drop(columns=["angle"]), missing


# ---------------------------------------------------------------------------------------------------------------------
# Arrays
# ---------------------------------------------------------------------------------------------------------------------


def frame_arrays(s: Settings, assets: Assets, split: str, keys: Mapping[int, str], seed: int, epochs: int, folder: Path
                 ) -> list[dict[str, Any]]:
    """Arrays and previews of the examples of one split: ``arrays/<key>.npz`` and ``arrays/<key>_<system>.npz``.

    The recomputed maps must reproduce the saved candidate scores.

    .. code-block:: python

        frame_arrays(s, assets, "test", {12: "test-..."}, 0, 4, out / "examples")[0]["png"]
    """
    frames, positions, inp = split_tables(s, split), list(keys), s.v2["inputs"]
    windows = np.array(assets.inputs(split)[positions], np.float32)
    alphas = frames["alpha_mrad"].to_numpy(np.float64)[positions]
    grids = Grids.build(s.r6["grids"], "cpu")
    maps = {}
    for system in SYSTEMS:
        # Only trained outputs: MS4 has four, MS16 sixteen.
        sides = [k for k in coefficients(s.r6, system) if k not in s.r6["grids"]["native"]]
        model = load_model(checkpoint(s, system, seed, epochs), s, seed, "cpu")
        maps[system] = dense_maps(model, windows, alphas, grids, sides, "cpu")
        if split != "train":
            table = pd.read_parquet(S.proposals_path(s, system, seed, split), filters=[("frame", "in", positions)],
                                    columns=["frame", "anchor_row", "anchor_col", "score"])
            at = np.searchsorted(positions, table["frame"])
            again = maps[system]["map_256"][at, table["anchor_row"], table["anchor_col"]]
            if np.abs(again - table["score"].to_numpy()).max(initial=0.0) > 0.05:
                raise AssertionError(f"{split} {system}: recomputed maps differ from the saved candidate scores")
    labels, rows = load_labels(s, split, frames), []
    (folder / "arrays").mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(positions):
        row, key = frames.iloc[p], keys[p]
        triplet = frames[(frames["uuid"] == row["uuid"]) & (frames["depth_index"] == row["depth_index"])]
        raw = read_raw(s, triplet, ("dataMeas", "dataPots"))
        own = int(np.flatnonzero(triplet["frame_id"].to_numpy() == row["frame_id"])[0])
        points, _, pixels = labels.cache.frame(p)
        ignored = np.zeros((256, 256), np.uint8)
        ignored[pixels[:, 0], pixels[:, 1]] = 1
        targets = frame_targets(points, float(row["alpha_mrad"]), pixels, {s.r6["grids"]["smoothing"]: grids})
        measured = raw["dataMeas"][own]
        planes = {"measured": measured, "measured_log": log_window(measured, inp["log_offset"], inp["log_ceiling"]),
                  "potential_mean": raw["dataPots"].mean(axis=0, dtype=np.float32),
                  "geometric_mask": geometric_mask(float(row["alpha_mrad"])).astype(np.uint8), "ignored_mask": ignored}
        for (_, side), (y, valid) in targets.items():
            planes |= {f"target_{side}": y.astype(np.float16), f"valid_{side}": valid.astype(np.uint8)}
        np.savez_compressed(folder / "arrays" / f"{key}.npz", **planes)
        top = float(np.percentile(planes["potential_mean"], 99.5))
        previews = {"measured_log": ("", planes["measured_log"], 1.0), "potential_mean": ("", planes[
            "potential_mean"], top), "target_256": ("", planes["target_256"], 1.0)}
        for system in SYSTEMS:
            np.savez_compressed(folder / "arrays" / f"{key}_{system}.npz", **{
                k.replace("map_", "logits_"): v[i] for k, v in maps[system].items()})
            previews[f"prediction_{system}"] = f"_{system}", F.probability(maps[system]["map_256"][i]), 1.0
        for name, (suffix, plane, high) in previews.items():
            png = f"previews/{key}_{name}.png"
            write_png(folder / png, plane, 0.0, high)
            rows.append({"key": key, "plane": name, "png": png, "display_low": 0.0, "display_high": high,
                         "display": "sigmoid of the 256 logits" if suffix else "linear",
                         "arrays": f"arrays/{key}{suffix}.npz"})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Overlay tables
# ---------------------------------------------------------------------------------------------------------------------


def overlays(s: Settings, t: Any, keys: Mapping[int, str], seed: int) -> dict[str, pd.DataFrame]:
    """Sites, detections, site outcomes and pairs of the example frames of a scored split.

    ``above_equal_fp`` and ``above_transferred`` mark what counts at each cutoff. The TP, FP, FN and ignored counts at
    the transferred cutoff must equal the scored frame table.

    .. code-block:: python

        overlays(s, t, {12: "test-..."}, 0)["pairs"]["stage_MS16"]
    """
    positions, main = sorted(keys), f"{s.r5['evaluation']['budget']:g}"
    refs = t.ctx.refs
    first = np.searchsorted(refs["frame"].to_numpy(), np.arange(len(t.ctx.frames)))
    here = refs[refs["frame"].isin(keys)]
    columns = {"row": "row", "col": "col", "I_G": "strength", "percentile": "strength_percentile", "weak": "weak",
               "strong_quarter": "strong_quarter", "measured_I": "measured_I", "measured_C": "measured_C",
               "bright": "bright", "visible": "visible", "separation_px": "nearest_site_px"}
    site_id = here.index.to_numpy() - first[here["frame"].to_numpy()]
    sites = here[list(columns)].rename(columns=columns)
    sites.insert(0, "status", "accepted")
    sites.insert(0, "site_id", site_id)
    sites.insert(0, "key", here["frame"].map(keys))
    other = t.ctx.labels.unresolved
    other = other[other["frame"].isin(keys)]
    sites = pd.concat([sites, pd.DataFrame({"key": other["frame"].map(keys), "site_id": -1, "status": "unresolved",
                                            "row": other["row"], "col": other["col"]})], ignore_index=True)
    detections, outcomes, pairs = [], [], None
    for system in SYSTEMS:
        folder = S.result_folder(s, system, seed, t.ctx.split)
        summary = read_json(folder / "summary.json")
        cuts = {"above_equal_fp": summary["equal_fp_cutoff"]["threshold"],
                "above_transferred": summary["frozen"][main]["cutoff"]}
        ev = pd.read_parquet(folder / "events.parquet", filters=[("frame", "in", positions)])
        score, status = ev["logit"].to_numpy(np.float64), ev["status"].to_numpy()
        above = {k: score >= c for k, c in cuts.items()}
        whole = pd.read_csv(folder / "frames.csv")
        for p in positions:
            mine = (ev["frame"] == p).to_numpy() & above["above_transferred"]
            counts = [int((mine & (status == k)).sum()) for k in (TP, FP, IGNORED)]
            counts.append(int((here["frame"] == p).sum()) - counts[0])
            if counts != [int(whole[c].iloc[p]) for c in ("tp", "fp", "ignored", "fn")]:
                raise AssertionError(f"{keys[p]} {system}: overlay counts {counts} differ from the scored frame table")
        ref = ev["ref"].to_numpy()
        local = np.where(ref >= 0, ref - first[ev["frame"].to_numpy()], -1)
        table = pd.DataFrame({
            "key": ev["frame"].map(keys), "system": system, "seed": seed, "detection_id": ev["site"],
            "rank": ev["rank"], "score": score, "status": STATUS[status], "site_id": local, "distance_px": ev["dist"],
            "row": ev["row"], "col": ev["col"], "anchor_row": ev["anchor_row"], "anchor_col": ev["anchor_col"],
            "flow_row": ev["row"] - ev["anchor_row"], "flow_col": ev["col"] - ev["anchor_col"], "bright": ev["bright"],
            "supported": ev["valid_I"], "duplicate": ev["duplicate"], **above})
        detections.append(table[(table["rank"] < RANKS) | above["above_equal_fp"] | above["above_transferred"]])
        part = pd.DataFrame({"key": here["frame"].map(keys), "system": system, "seed": seed, "site_id": site_id})
        for k, mask in above.items():
            part[k.replace("above", "status")] = np.where(here.index.isin(ref[(status == TP) & mask]), "TP", "FN")
        outcomes.append(part)
        p = pd.read_parquet(folder / "pairs.parquet")
        p = p[p["frame"].isin(keys)]
        if pairs is None:
            start = first[p["frame"].to_numpy()]
            low, high = s.r5["evaluation"]["pair_primary_px"]
            diameter = S.disk_diameter_px(t.alphas[p["frame"].to_numpy()])
            pairs = pd.DataFrame({
                "key": p["frame"].map(keys), "pair_id": p.groupby("frame").cumcount(), "site_a": p["a"] - start,
                "site_b": p["b"] - start, "separation_px": p["separation_px"],
                "separation_over_diameter": p["separation_px"] / diameter,
                "primary": (p["separation_px"] >= low) & (p["separation_px"] < high)})
        pairs[f"stage_{system}"] = p["stage"].to_numpy()
    return {"sites": sites, "detections": pd.concat(detections, ignore_index=True),
            "site_outcomes": pd.concat(outcomes, ignore_index=True), "pairs": pairs.assign(seed=seed)}


# ---------------------------------------------------------------------------------------------------------------------
# Composite figures of single frames
# ---------------------------------------------------------------------------------------------------------------------


def crop_rows(s: Settings, chosen: pd.DataFrame, tables: Mapping[str, pd.DataFrame], folder: Path
              ) -> list[dict[str, Any]]:
    """Up to two crops for every pair outcome, each around the first pair of its kind in the example frame.

    .. code-block:: python

        crop_rows(s, chosen, tables, out / "examples")[0]["label"]
    """
    pairs, sites, found = tables["pairs"], tables["sites"], tables["detections"]
    accepted = sites[sites["status"] == "accepted"].set_index(["key", "site_id"])[["row", "col"]]
    won = {k: pairs[f"stage_{k}"] == "recovered" for k in SYSTEMS}
    kinds = {"recovered by MS16 only": won["MS16"] & ~won["MS4"], "recovered by both": won["MS16"] & won["MS4"],
             "lost by MS16": won["MS4"] & ~won["MS16"], "merged by MS16": pairs["stage_MS16"] == "no_raw_maximum"}
    half, rows = int(s.r6["examples"]["crop_px"]) // 2, []
    for name, mask in kinds.items():
        some = pairs[mask & pairs["primary"]]
        # One pair per frame, frames in the order of the example list.
        some = some.drop_duplicates("key").set_index("key").reindex(chosen["key"].unique()).dropna(subset=["pair_id"])
        for key, pair in some.head(2).iterrows():
            ends = accepted.loc[[(key, int(pair["site_a"])), (key, int(pair["site_b"]))]].to_numpy(np.float64)
            r0, c0 = np.clip(np.rint(ends.mean(axis=0)).astype(int) - half, 0, 256 - 2 * half)
            window = np.s_[r0:r0 + 2 * half, c0:c0 + 2 * half]
            planes = []
            with np.load(folder / "arrays" / f"{key}.npz") as z:
                planes += [z["measured_log"][window], z["target_256"][window].astype(np.float64)]
            for system in SYSTEMS:
                with np.load(folder / "arrays" / f"{key}_{system}.npz") as z:
                    planes.append(F.probability(z["logits_256"][window]))
            own = found[(found["key"] == key) & found["above_equal_fp"]]
            rows.append({"label": f"{name}\nd = {pair['separation_px']:.2f} px", "planes": planes, "origin": (r0, c0),
                         "sites": accepted.loc[key].to_numpy(), "key": key, "kind": name,
                         "pair_id": int(pair["pair_id"]),
                         "detections": {k: own.loc[own["system"] == k, ["row", "col"]].to_numpy() for k in SYSTEMS}})
    return rows


def progress(s: Settings, seed: int, epochs: int, folder: Path) -> tuple[pd.DataFrame, Path]:
    """Finest logits and flow of the validation development frames at the saved epochs, previews and one figure.

    .. code-block:: python

        progress(s, 0, 4, out / "examples")[0][["system", "epoch", "name"]]
    """
    wanted = tuple(s.r6["examples"]["development"]["validation"])
    rows, stacks, shown = [], {}, None
    (folder / "progress").mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        for epoch in sorted({*s.r6["capture_epochs"], epochs}):
            path = s.layout.fits / fit_name(system, seed) / "captures" / f"e{epoch:03d}.npz"
            if not path.is_file():
                rows.append({"system": system, "seed": seed, "epoch": epoch, "available": False})
                continue
            with np.load(path) as z:
                names = z["names"].tolist()
                keep = [k for k, n in enumerate(names) if n.startswith(wanted)]
                logits, flow = z["logits"][keep], z["flow"][keep]
            names = [names[k] for k in keep]
            arrays = f"progress/{system}_e{epoch:03d}.npz"
            np.savez_compressed(folder / arrays, names=np.array(names), logits_256=logits, flow=flow)
            shown = shown or names[len(names) // 2]
            stacks[system, epoch] = logits[names.index(shown)]
            for name, z256 in zip(names, logits, strict=True):
                png = f"progress/{system}_e{epoch:03d}_{name}.png"
                write_png(folder / png, F.probability(z256))
                rows.append({"system": system, "seed": seed, "epoch": epoch, "available": True, "name": name,
                             "png": png, "arrays": arrays})
    path = folder.parent / "figures" / "training_progress.png"
    F.training_progress(path, stacks, f"validation development frame {shown}, seed {seed}")
    return pd.DataFrame(rows), path


def build_examples(s: Settings, lock: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """Write the whole example set and its composite figures; returns counts and the kinds without an example.

    Files: ``index.csv`` (frames and roles), ``missing.csv``, ``planes.csv`` with ``arrays/`` and ``previews/``,
    ``sites``, ``detections``, ``site_outcomes`` and ``pairs`` (``.csv.gz``), ``crops.csv``, ``progress.csv``.

    .. code-block:: python

        build_examples(s, lock, out / "examples")["roles"]
    """
    folder.mkdir(parents=True, exist_ok=True)
    seed, epochs = int(lock["content"]["seeds"][0]), int(lock["content"]["epochs"])
    assets = Assets(s)
    contexts = {k: S.context(s, k) for k in ("validation", "test")}
    chosen, missing = select(s, contexts["test"], seed)
    planes: list[dict[str, Any]] = []
    parts: dict[str, list[pd.DataFrame]] = {}
    for split in ("train", "validation", "test"):
        part = chosen[chosen["split"] == split]
        keys = dict(sorted({int(p): k for p, k in zip(part["position"], part["key"], strict=True)}.items()))
        planes += frame_arrays(s, assets, split, keys, seed, epochs, folder)
        if split != "train":
            for name, table in overlays(s, contexts[split], keys, seed).items():
                parts.setdefault(name, []).append(table)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv.gz", index=False, float_format="%.6g",
                     compression={"method": "gzip", "mtime": 0})
    rows = crop_rows(s, chosen, tables, folder)
    kinds = {r["kind"] for r in rows}
    missing += [{"role": f"crop: {k}", "reason": "no such close pair in the example frames"} for k in (
        "recovered by MS16 only", "recovered by both", "lost by MS16", "merged by MS16") if k not in kinds]
    figures = [("training_progress.png", "Finest heatmap of a development frame during training", "progress.csv")]
    if rows:
        F.pair_crops(folder.parent / "figures" / "close_pair_crops.png", rows)
        figures.append(("close_pair_crops.png", "Close pairs: pattern, target and both predictions",
                        "crops.csv; examples/detections.csv.gz"))
    pd.DataFrame([{"key": r["key"], "kind": r["kind"], "pair_id": r["pair_id"], "first_row": r["origin"][0],
                   "first_col": r["origin"][1], "size_px": len(r["planes"][0])} for r in rows],
                 columns=["key", "kind", "pair_id", "first_row", "first_col", "size_px"]).to_csv(
        folder / "crops.csv", index=False)
    # A fixed frame, not a chosen one: the first validation development case at 2 mrad.
    shown = chosen[(chosen["split"] == "validation") & (chosen["alpha_mrad"] == 2)].iloc[0]["key"]
    maps: dict[str, dict[int, np.ndarray]] = {}
    for system in SYSTEMS:
        with np.load(folder / "arrays" / f"{shown}_{system}.npz") as z:
            maps[system] = {int(k.removeprefix("logits_")): z[k] for k in z.files if k.startswith("logits_")}
    F.predicted_grids(folder.parent / "figures" / "predicted_grids.png", maps, f"{shown}, seed {seed}")
    with np.load(folder / "arrays" / f"{shown}.npz") as z:
        F.frame_targets_figure(folder.parent / "figures" / "example_targets.png",
                               {int(k.removeprefix("target_")): z[k] for k in z.files if k.startswith("target_")},
                               shown)
    figures += [("predicted_grids.png", "Every trained output of both systems for one frame", "planes.csv"),
                ("example_targets.png", "The sixteen targets of the same frame", "planes.csv")]
    table, _ = progress(s, seed, epochs, folder)
    table.to_csv(folder / "progress.csv", index=False)
    chosen.to_csv(folder / "index.csv", index=False)
    pd.DataFrame(missing, columns=["role", "reason"]).to_csv(folder / "missing.csv", index=False)
    pd.DataFrame(planes).to_csv(folder / "planes.csv", index=False)
    return {"frames": int(chosen["key"].nunique()), "seed": seed, "missing": missing,
            "roles": {k: int(v) for k, v in chosen["role"].value_counts().items()},
            "figures": [{"file": f"figures/{f}", "title": title, "sources": f"examples/{source}"}
                        for f, title, source in figures]}


__all__: Sequence[str] = ["build_examples", "outcome_frames", "overlays", "select"]
