"""Validation prediction, lock, frozen test evaluation, diagnostics and paired family bootstrap (CPU).

Order of operations (enforced; :func:`evaluate_all` runs all four):

1. :func:`predict_all` on validation decodes the final checkpoint (``final.pt``) of every complete fit on the whole
   validation split.
2. :func:`write_lock` needs all 12 fits complete and their validation predictions. From validation only it fixes both
   thresholds of each fit (max count F1; max strength recall at <= 50 FP/frame incl. the empty option), the
   configuration ranking (mean validation IR-AP over seeds) and the chosen configuration. Hashes go to ``lock.json``.
3. :func:`predict_all` on test opens the test split (inputs and A7 labels exist only after the lock) and decodes the
   locked checkpoints.
4. :func:`score_all` scores saved candidates only: ranked metrics, operating points, set agreement, strata, weak-miss
   diagnostics, anchor versus refined localization, and the 2,000-draw paired family bootstrap.

Validation and test are predicted on the same device, so thresholds transfer without a numeric shift.

.. code-block:: python

    summary = evaluate_all(cfg, layout, "cpu", workers=48)
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import (
    Layout,
    code_revision,
    fit_ids,
    json_sha256,
    read_json,
    scientific_config,
    sha256_file,
    write_json,
)
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.inputs import build_input_cache
from bragg_spotiflow.labels import split_labels
from bragg_spotiflow.model import build_model
from bragg_spotiflow.train import FitSpec, SplitData, decode_pool, load_split, predict_split, shared_signature

SPLITS = ("validation", "test")

COMPARISONS = {
    "init": [("A1", "C1"), ("B1", "C1"), ("A2", "C2"), ("B2", "C2")],
    "dice": [("A2", "A1"), ("B2", "B1"), ("C2", "C1")],
    "general_vs_synth": [("A1", "B1"), ("A2", "B2")],
}
EFFECT_METRICS = ("irap", "ap", "weak_recall", "S", "fp_per_frame", "mae_px", "rmse_px", "strength_recall", "f1",
                  "precision", "recall", "cap_strength_recall", "cap_fp_per_frame")


def disk_radii() -> dict[int, float]:
    """Geometric disk radius per nominal angle in pixels.

    .. code-block:: python

        disk_radii()[4]   # 10.16
    """
    return {a: disk_radius_px(a) for a in (1, 2, 4)}


def _refs(cfg: Mapping[str, Any], data: SplitData) -> pd.DataFrame:
    e = cfg["evaluation"]
    return MT.reference_table(data.references, data.frames, e["weak_percentile"], e["strong_percentile"],
                              disk_radii())


def fit_status(cfg: Mapping[str, Any], layout: Layout) -> pd.DataFrame:
    """State of every fit: complete, partial (resume file) or not started, with its latest learning-curve point.

    .. code-block:: python

        fit_status(cfg, layout)
    """
    rows = []
    for c, s in fit_ids(cfg):
        d = layout.fit_dir(c, s)
        state = "complete" if (d / "done.json").is_file() else "partial" if (d / "resume.pt").is_file() else "missing"
        row = {"fit": f"{c}-s{s}", "state": state}
        if (d / "history.csv").is_file():
            h = pd.read_csv(d / "history.csv")
            row |= {"updates_done": int(h["update"].max()), "last_val_irap": float(h["val_irap"].iloc[-1])}
        rows.append(row)
    return pd.DataFrame(rows)


def gpu_runs(layout: Layout) -> dict[str, Any]:
    """GPU wall time of the training job(s) from ``gpu_runs.jsonl`` (a start without an end counts as unknown).

    .. code-block:: python

        gpu_runs(layout)["seconds"]
    """
    path = layout.root / "gpu_runs.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    ends = [e for e in events if e["event"] == "end"]
    return {"runs_started": sum(e["event"] == "start" for e in events), "runs_ended": len(ends),
            "seconds": float(sum(e["seconds"] for e in ends)), "jobs": [e.get("slurm_job_id") for e in ends]}


# ---------------------------------------------------------------------------------------------------------------------
# Lock
# ---------------------------------------------------------------------------------------------------------------------


def write_lock(cfg: Mapping[str, Any], layout: Layout) -> dict[str, Any]:
    """Freeze thresholds and the configuration ranking from validation predictions; refuses incomplete runs.

    .. code-block:: python

        lock = write_lock(cfg, layout)
        lock["chosen_configuration"]
    """
    if layout.lock_path.is_file():
        return read_json(layout.lock_path)
    status = fit_status(cfg, layout)
    missing = status[status["state"] != "complete"]["fit"].tolist()
    if missing:
        raise RuntimeError(f"cannot lock: incomplete fits {missing}")
    # Every fit must have run on the same data, configuration (except init/loss) and training code.
    shared = {f"{c}-s{s}": read_json(layout.fit_dir(c, s) / "fit.json")["shared"] for c, s in fit_ids(cfg)}
    if len({json_sha256(v) for v in shared.values()}) != 1:
        raise RuntimeError("cannot lock: fits differ in data, configuration or training code")
    frozen = layout.root / "frozen.json"
    if frozen.is_file() and read_json(frozen)["shared"] != next(iter(shared.values())):
        raise RuntimeError("cannot lock: fits do not match the frozen budget record")
    val = load_split(cfg, layout, "validation", workers=8)
    refs = _refs(cfg, val)
    fits, rows = {}, []
    for c, s in fit_ids(cfg):
        name, d = f"{c}-s{s}", layout.fit_dir(c, s)
        done = read_json(d / "done.json")
        final_sha = sha256_file(d / "final.pt")
        cand_path = layout.evaluation / "candidates" / f"{name}_validation.parquet"
        if not cand_path.is_file():
            raise RuntimeError(f"cannot lock: no validation predictions for {name} (evaluate predicts them first)")
        if read_json(cand_path.with_suffix(".json"))["checkpoint_sha256"] != final_sha:
            raise RuntimeError(f"cannot lock: {name} validation predictions come from a different checkpoint")
        ev = pd.read_parquet(cand_path)
        ri, dist = MT.match_split(ev, refs, float(cfg["evaluation"]["match_radius_px"]))
        ev["ref"], ev["dist"], ev["tp"] = ri, dist, ri >= 0
        point = MT.ranked_point(ev, refs, len(val.families))
        table = MT.threshold_table(ev, refs, len(val.frames), len(val.families))
        thr = MT.select_thresholds(table, float(cfg["evaluation"]["fp_per_frame_cap"]))
        fits[name] = {"config": c, "seed": s, "updates": done["updates"], "val_irap": point["irap"],
                      "val_ap": point["ap"], "thresholds": thr, "final_pt_sha256": final_sha,
                      "final_state_sha256": done["final_state_sha256"], "signature": done["signature"]}
        rows.append({"config": c, "seed": s, "val_irap": point["irap"]})
    rank = pd.DataFrame(rows).groupby("config")["val_irap"].mean().sort_values(ascending=False, kind="stable")
    lock = {"created_utc": datetime.datetime.now(datetime.UTC).isoformat(), "fits": fits,
            "ranking_val_irap_mean": rank.to_dict(), "chosen_configuration": str(rank.index[0]),
            "split_sha256": read_json(layout.split_record)["split_sha256"],
            "shared_signature": shared_signature(cfg, layout),
            "scientific_config_sha256": json_sha256(scientific_config(cfg)),
            "code": code_revision(layout.project),
            "rule": ("checkpoint: final (same update count for every fit, fixed before training); thresholds: max "
                     "validation count F1 (ties higher) and max validation strength recall at FP/frame <= cap incl. "
                     "empty; ranking: mean validation IR-AP over seeds. Nothing here used test data.")}
    write_json(layout.lock_path, lock)
    return lock


# ---------------------------------------------------------------------------------------------------------------------
# Prediction on the locked checkpoints
# ---------------------------------------------------------------------------------------------------------------------


def overlay_frames(cfg: Mapping[str, Any], frames: pd.DataFrame) -> list[int]:
    """Deterministic representative frames per angle: middle-thickness frames of the first families by ID hash.

    .. code-block:: python

        overlay_frames(cfg, test.frames)
    """
    k = int(cfg["evaluation"]["overlay_frames_per_angle"])
    out = []
    for alpha in sorted(frames["alpha_mrad"].unique()):
        sub = frames[(frames["alpha_mrad"] == alpha) & (frames["depth_index"].isin([4, 12, 20]))].copy()
        sub["key"] = [json_sha256(["overlay", cfg["experiment_id"], f]) for f in sub["frame_id"]]
        out.extend(sub.sort_values("key")["frame"].head(k).astype(int).tolist())
    return out


def predict_all(cfg: Mapping[str, Any], layout: Layout, device: str, workers: int = 16,
                splits: tuple[str, ...] = SPLITS) -> None:
    """Candidates of every fit's final checkpoint on the given splits (skips outputs of the same checkpoint).

    Test needs the lock and the locked checkpoints. Each table gets a ``.json`` sidecar naming its checkpoint.

    .. code-block:: python

        predict_all(cfg, layout, "cpu", workers=48, splits=("validation",))
    """
    lock = read_json(layout.lock_path) if layout.lock_path.is_file() else None
    if "test" in splits and lock is None:
        raise PermissionError("test predictions need the evaluation lock")
    manifest = pd.read_parquet(layout.manifest_path)
    if "test" in splits:
        if not (layout.inputs / "test.json").is_file():
            build_input_cache(cfg, layout, manifest, "test", workers=workers)
        split_labels(cfg, layout, manifest, "test", workers=workers)
    data = {s: load_split(cfg, layout, s, workers=workers) for s in splits}
    keep = {s: set(overlay_frames(cfg, d.frames)) for s, d in data.items()}
    out = layout.evaluation / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    with decode_pool(workers) as pool:
        for c, seed in fit_ids(cfg):
            name, d = f"{c}-s{seed}", layout.fit_dir(c, seed)
            sha = sha256_file(d / "final.pt")
            if lock is not None and sha != lock["fits"][name]["final_pt_sha256"]:
                raise RuntimeError(f"{name}: final.pt changed after the lock")
            spec = FitSpec.from_config(cfg, c, seed)
            model = None
            for split, sd in data.items():
                path = out / f"{name}_{split}.parquet"
                meta = path.with_suffix(".json")
                if path.is_file() and meta.is_file() and read_json(meta)["checkpoint_sha256"] == sha:
                    continue
                if model is None:
                    model, _ = build_model(cfg, spec.init, spec.seed)
                    model.load_state_dict(torch.load(d / "final.pt", map_location="cpu",
                                                     weights_only=False)["state_dict"])
                    model.to(device)
                cand, maps = predict_split(cfg, model, sd, device, pool, keep_maps=keep[split].__contains__)
                cand.to_parquet(path, compression="zstd")
                np.savez_compressed(out / f"{name}_{split}_maps.npz", **{str(k): v for k, v in maps.items()})
                write_json(meta, {"checkpoint_sha256": sha, "device": device, "frames": len(sd.frames),
                                  "torch_threads": torch.get_num_threads(),
                                  "utc": datetime.datetime.now(datetime.UTC).isoformat()})


def evaluate_all(cfg: Mapping[str, Any], layout: Layout, device: str = "cpu", workers: int = 16) -> dict[str, Any]:
    """Validation predictions, lock, test predictions and scoring, in that order.

    .. code-block:: python

        evaluate_all(cfg, layout, "cpu", workers=48)["chosen_configuration"]
    """
    predict_all(cfg, layout, device, workers, splits=("validation",))
    write_lock(cfg, layout)
    predict_all(cfg, layout, device, workers, splits=("test",))
    return score_all(cfg, layout, device)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------


def miss_diagnostics(cand: pd.DataFrame, ev: pd.DataFrame, refs: pd.DataFrame, threshold: float,
                     radius: float) -> pd.DataFrame:
    """Per reference: any candidate within the radius before thresholding, matched (and distance), miss reason.

    Reasons for an unmatched reference: ``no_candidate`` (none within the radius at any score),
    ``below_threshold`` (candidates within the radius, all below the threshold), ``competition`` (a candidate at or
    above the threshold within the radius was assigned to another reference).

    .. code-block:: python

        diag = miss_diagnostics(cand, ev, refs, thr, 2.0)
    """
    from scipy.spatial import cKDTree

    near_any = np.zeros(len(refs), bool)
    near_above = np.zeros(len(refs), bool)
    cg = cand.groupby("frame").indices
    logit = cand["logit"].to_numpy(np.float64)
    pc = cand[["refined_row", "refined_col"]].to_numpy(np.float64)
    rc = refs[["row", "col"]].to_numpy(np.float64)
    for frame, ridx in refs.groupby("frame").indices.items():
        cidx = cg.get(frame)
        if cidx is None:
            continue
        hits = cKDTree(pc[cidx]).query_ball_point(rc[ridx], radius)
        for k, h in enumerate(hits):
            if h:
                near_any[ridx[k]] = True
                near_above[ridx[k]] = bool((logit[cidx[h]] >= threshold).any())
    sel = (ev["logit"].to_numpy(np.float64) >= threshold) & ev["tp"].to_numpy(bool)
    matched = np.zeros(len(refs), bool)
    matched[ev["ref"].to_numpy()[sel]] = True
    dist = np.full(len(refs), np.nan)
    dist[ev["ref"].to_numpy()[sel]] = ev["dist"].to_numpy()[sel]
    reason = np.where(matched, "matched", np.where(~near_any, "no_candidate",
                                                   np.where(near_above, "competition", "below_threshold")))
    return pd.DataFrame({"near_any": near_any, "matched": matched, "dist": dist, "reason": reason})


def _strata_rows(fit: str, split: str, op: str, ev: pd.DataFrame, refs: pd.DataFrame, frames: pd.DataFrame,
                 diag: pd.DataFrame, threshold: float) -> list[dict[str, Any]]:
    rows = []
    sel = ev["logit"].to_numpy(np.float64) >= threshold
    fr_alpha = frames.set_index("frame")["alpha_mrad"]
    fr_t = frames.set_index("frame")["thickness_A"]
    ev_alpha = ev["frame"].map(fr_alpha).to_numpy()
    ev_t = ev["frame"].map(fr_t).to_numpy()
    r = refs.assign(matched=diag["matched"].to_numpy(), near_any=diag["near_any"].to_numpy(),
                    reason=diag["reason"].to_numpy(), dist=diag["dist"].to_numpy(),
                    strength_bin=np.minimum((refs["percentile"].to_numpy() * 4).astype(int), 3))
    # Angle x overlap and angle x strength quartile isolate the crowded 4 mrad case.
    alpha_overlap = r["alpha_mrad"].astype(str) + "|" + r["overlap"].map({True: "overlap", False: "isolated"})
    alpha_strength = r["alpha_mrad"].astype(str) + "|q" + r["strength_bin"].astype(str)
    specs = [("alpha_mrad", r["alpha_mrad"], ev_alpha), ("thickness_A", r["thickness_A"], ev_t),
             ("strength_quartile", r["strength_bin"], None), ("overlap", r["overlap"], None),
             ("alpha_overlap", alpha_overlap, None), ("alpha_strength", alpha_strength, None)]
    for name, key, ev_key in specs:
        for value in sorted(pd.unique(key)):
            m = (key == value).to_numpy()
            sub = r[m]
            row = {"fit": fit, "split": split, "op": op, "stratum": name, "value": value, "n_ref": int(m.sum()),
                   "recall": float(sub["matched"].mean()) if m.any() else np.nan,
                   "weak_n": int(sub["weak"].sum()),
                   "weak_recall": float(sub.loc[sub["weak"], "matched"].mean()) if sub["weak"].any() else np.nan,
                   "candidate_coverage": float(sub["near_any"].mean()) if m.any() else np.nan,
                   "mae_px": float(sub["dist"].mean()) if sub["matched"].any() else np.nan,
                   **{f"miss_{k}": int((sub["reason"] == k).sum()) for k in ("no_candidate", "below_threshold",
                                                                              "competition")}}
            if ev_key is not None:
                e = sel & (ev_key == value)
                tp = int((e & ev["tp"].to_numpy(bool)).sum())
                fp = int(e.sum()) - tp
                n_frames = int((frames[name] == value).sum())
                row |= {"tp": tp, "fp": fp, "n_frames": n_frames,
                        "precision": tp / (tp + fp) if tp + fp else np.nan,
                        "fp_per_frame": fp / n_frames if n_frames else np.nan}
            rows.append(row)
    return rows


def subset_ranked(cfg: Mapping[str, Any], cand: pd.DataFrame, data: SplitData, mask: pd.Series) -> dict[str, float]:
    """AP and IR-AP on a frame subset (e.g. one angle), with frame-balanced weights recomputed inside the subset.

    .. code-block:: python

        subset_ranked(cfg, cand, test, test.frames["alpha_mrad"] == 4)
    """
    e = cfg["evaluation"]
    frames = data.frames[mask.to_numpy()].copy()
    remap = pd.Series(np.arange(len(frames)), index=frames["frame"].to_numpy())
    frames["frame"] = np.arange(len(frames))
    sub = cand[cand["frame"].isin(remap.index)].copy()
    sub["frame"] = sub["frame"].map(remap).to_numpy()
    refs = MT.reference_table(data.references[data.references["frame_id"].isin(frames["frame_id"])], frames,
                              e["weak_percentile"], e["strong_percentile"], disk_radii())
    ev = MT.score_split(sub, refs, (float(e["match_radius_px"]),))
    return MT.ranked_point(ev, refs, len(data.families))


def score_fit(cfg: Mapping[str, Any], name: str, split: str, cand: pd.DataFrame, data: SplitData,
              refs: pd.DataFrame, thresholds: Mapping[str, float]) -> dict[str, Any]:
    """All saved-prediction metrics of one fit on one split.

    .. code-block:: python

        res = score_fit(cfg, "A1-s0", "test", cand, test, refs, lock["fits"]["A1-s0"]["thresholds"])
    """
    e = cfg["evaluation"]
    radius = float(e["match_radius_px"])
    radii = (radius, *map(float, e["sensitivity_radii_px"]))
    ev = MT.score_split(cand, refs, radii)
    F = len(data.families)
    ranked = {f"{k}": v for k, v in MT.ranked_point(ev, refs, F).items()}
    for r in e["sensitivity_radii_px"]:
        ranked |= {f"{k}_r{r:g}": v for k, v in MT.ranked_point(ev, refs, F, f"tp_r{r:g}", f"ref_r{r:g}").items()}
    ranked |= {f"{k}_anchor": v for k, v in MT.ranked_point(ev, refs, F, "tp_anchor", "ref_anchor").items()}
    per_angle = {int(a): subset_ranked(cfg, cand, data, data.frames["alpha_mrad"] == a)
                 for a in sorted(data.frames["alpha_mrad"].unique())}
    ops, sums, strata, agree, diags = {}, {}, [], {}, {}
    for op, key in (("f1", "f1_threshold"), ("cap", "cap_threshold")):
        t = float(thresholds[key])
        s = MT.frame_family_sums(ev, refs, data.frames, t)
        sums[op] = s
        ops[op] = {k: float(v[0]) for k, v in MT.operating_metrics(s).items()}
        ops[op]["threshold_logit"] = t
        diag = miss_diagnostics(cand, ev, refs, t, radius)
        diags[op] = diag
        strata += _strata_rows(name, split, op, ev, refs, data.frames, diag, t)
        weak = refs["weak"].to_numpy()
        ops[op] |= {"weak_candidate_coverage": float(diag.loc[weak, "near_any"].mean()),
                    **{f"weak_miss_{k}": int((diag.loc[weak, "reason"] == k).sum())
                       for k in ("no_candidate", "below_threshold", "competition")}}
        sel = (ev["logit"].to_numpy(np.float64) >= t)
        for coords in ("", "_anchor"):
            tp = sel & ev[f"tp{coords}"].to_numpy(bool)
            d = ev[f"dist{coords}"].to_numpy()[tp]
            ops[op] |= {f"mae_px{coords or '_refined'}": float(d.mean()) if len(d) else np.nan,
                        f"rmse_px{coords or '_refined'}": float(np.sqrt((d**2).mean())) if len(d) else np.nan}
    agree_frames = MT.agreement_per_frame(cand, refs, data.frames, float(thresholds["f1_threshold"]),
                                          float(e["set_agreement_scale_px"]))
    fam_s, defined = MT.agreement_family(agree_frames, F)
    agree = {"S": float(MT.agreement_draws(fam_s, defined, np.ones((1, F)))[0]),
             "both_empty_frames": int(agree_frames["S"].isna().sum()), "families_defined": int(defined.sum())}
    matched_dist = ev.loc[(ev["logit"].to_numpy(np.float64) >= thresholds["f1_threshold"]) & ev["tp"],
                          ["ref", "dist"]]
    curves = MT.pr_curves(ev, refs, F)
    return {"ranked": ranked, "per_angle": per_angle, "ops": ops, "sums": sums, "strata": strata, "pr": curves,
            "agreement": agree, "agreement_frames": agree_frames, "fam_s": fam_s, "fam_s_defined": defined,
            "events": ev, "diag_f1": diags["f1"], "matched_f1": matched_dist}


def score_all(cfg: Mapping[str, Any], layout: Layout, device: str = "cpu") -> dict[str, Any]:
    """Score every fit on validation and test from saved candidates; bootstrap paired effects on test.

    Writes ``evaluation/`` tables (CSV/Parquet), ``bootstrap.npz`` and ``summary.json``.

    .. code-block:: python

        summary = score_all(cfg, layout, device="cuda")
    """
    lock = read_json(layout.lock_path)
    out = layout.evaluation
    data = {s: load_split(cfg, layout, s, workers=8) for s in ("validation", "test")}
    refs = {s: _refs(cfg, d) for s, d in data.items()}
    e = cfg["evaluation"]
    rows, strata_rows, per_angle_rows, miss_rows, pr_rows = [], [], [], [], []
    # Overlay inputs (a few test frames) so the report and notebook never reopen the input cache.
    test = data["test"]
    ov = np.array(overlay_frames(cfg, test.frames), dtype=np.int64)
    np.savez_compressed(out / "overlay_inputs.npz", frame=ov, image=np.asarray(test.inputs[ov], np.float32),
                        frame_id=test.frames["frame_id"].to_numpy()[ov].astype(str),
                        alpha_mrad=test.frames["alpha_mrad"].to_numpy()[ov],
                        thickness_A=test.frames["thickness_A"].to_numpy()[ov])
    results: dict[str, dict[str, Any]] = {}
    for name, info in lock["fits"].items():
        for split, d in data.items():
            cand = pd.read_parquet(out / "candidates" / f"{name}_{split}.parquet")
            res = score_fit(cfg, name, split, cand, d, refs[split], info["thresholds"])
            row = {"fit": name, "config": info["config"], "seed": info["seed"], "split": split,
                   "updates": info["updates"], **res["ranked"], **res["agreement"]}
            for op, vals in res["ops"].items():
                row |= {f"{op}_{k}": v for k, v in vals.items()}
            rows.append(row)
            strata_rows += res["strata"]
            pr_rows.append(res["pr"].assign(fit=name, split=split))
            per_angle_rows += [{"fit": name, "split": split, "alpha_mrad": a, **v}
                               for a, v in res["per_angle"].items()]
            (out / "agreement").mkdir(parents=True, exist_ok=True)
            res["agreement_frames"].assign(fit=name, split=split).to_parquet(
                out / "agreement" / f"{name}_{split}.parquet")
            if split == "test":
                results[name] = res
                diag = pd.concat([refs[split].drop(columns=["frame_id"]), res["diag_f1"]], axis=1)
                miss_rows.append(diag.assign(fit=name))
            res["events"].drop(columns=["refined_row", "refined_col", "anchor_row", "anchor_col"]).to_parquet(
                out / "candidates" / f"{name}_{split}_events.parquet", compression="zstd")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "fit_metrics.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(out / "strata.csv", index=False)
    pd.DataFrame(per_angle_rows).to_csv(out / "per_angle_ranked.csv", index=False)
    pd.concat(pr_rows, ignore_index=True).to_parquet(out / "pr_curves.parquet")
    pd.concat(miss_rows, ignore_index=True).to_parquet(out / "test_reference_diagnostics.parquet", compression="zstd")
    boot = bootstrap_effects(cfg, layout, lock, data["test"], refs["test"], results, device)
    shared_loc = shared_localization(cfg, lock, results, refs["test"])
    shared_loc.to_csv(out / "shared_localization.csv", index=False)
    frozen = read_json(layout.root / "frozen.json") if (layout.root / "frozen.json").is_file() else {}
    summary = {"lock_sha256": sha256_file(layout.lock_path), "split_sha256": lock["split_sha256"],
               "budget": frozen.get("budget", {}), "gpu_runs": gpu_runs(layout),
               "chosen_configuration": lock["chosen_configuration"], "ranking_val_irap_mean":
               lock["ranking_val_irap_mean"], "families": {s: len(d.families) for s, d in data.items()},
               "frames": {s: len(d.frames) for s, d in data.items()}, "effects": boot["effects"],
               "config_means": boot["config_means"], "complete": True, "code": code_revision(layout.project),
               "bootstrap": {"draws": int(e["bootstrap"]["draws"]), "seed": int(e["bootstrap"]["seed"]),
                             "unit": "whole family", "conditional_on_seeds": [0, 1]}}
    write_json(out / "summary.json", summary)
    return summary


def bootstrap_effects(cfg: Mapping[str, Any], layout: Layout, lock: Mapping[str, Any], test: SplitData,
                      refs: pd.DataFrame, results: Mapping[str, Mapping[str, Any]], device: str) -> dict[str, Any]:
    """Per-draw test metrics of every fit under common family multiplicities, configuration means and effects.

    Effects are seed-averaged paired differences ``mean_s(X_s - Y_s)`` computed inside each draw.

    .. code-block:: python

        boot = bootstrap_effects(cfg, layout, lock, test, refs, results, "cuda")
    """
    b = cfg["evaluation"]["bootstrap"]
    F = len(test.families)
    m = MT.bootstrap_multiplicity(F, int(b["draws"]), int(b["seed"]))
    mult = np.vstack([np.ones((1, F)), m])     # row 0 = point estimate
    per_fit: dict[str, dict[str, np.ndarray]] = {}
    for name, res in results.items():
        rc, totals = MT.ranked_inputs(res["events"], refs, F)
        ranked = rc.evaluate(mult, totals, device=device if torch.cuda.is_available() else "cpu")
        op = MT.operating_metrics(res["sums"]["f1"], mult)
        cap = MT.operating_metrics(res["sums"]["cap"], mult)
        per_fit[name] = {"irap": ranked["irap"], "ap": ranked["ap"], "S": MT.agreement_draws(
            res["fam_s"], res["fam_s_defined"], mult), **{k: op[k] for k in ("weak_recall", "fp_per_frame",
                                                                             "mae_px", "rmse_px", "strength_recall",
                                                                             "f1", "precision", "recall")},
            **{f"cap_{k}": cap[k] for k in ("strength_recall", "fp_per_frame", "weak_recall")}}
    np.savez_compressed(layout.evaluation / "bootstrap.npz", multiplicity=m,
                        **{f"{n}__{k}": v for n, d in per_fit.items() for k, v in d.items()})
    seeds = sorted({int(i["seed"]) for i in lock["fits"].values()})
    config_means, effects = {}, []
    for c in sorted({i["config"] for i in lock["fits"].values()}):
        config_means[c] = {}
        for k in per_fit[f"{c}-s{seeds[0]}"]:
            draws = np.mean([per_fit[f"{c}-s{s}"][k] for s in seeds], axis=0)
            config_means[c][k] = {"point": float(draws[0]), **MT.summary_interval(draws[1:]),
                                  "seeds": {str(s): float(per_fit[f"{c}-s{s}"][k][0]) for s in seeds}}
    for family, pairs in COMPARISONS.items():
        for x, y in pairs:
            for k in EFFECT_METRICS:
                diff = [per_fit[f"{x}-s{s}"][k] - per_fit[f"{y}-s{s}"][k] for s in seeds]
                draws = np.mean(diff, axis=0)
                effects.append({"family": family, "contrast": f"{x}-{y}", "metric": k, "point": float(draws[0]),
                                **MT.summary_interval(draws[1:]),
                                **{f"seed{s}": float(d[0]) for s, d in zip(seeds, diff, strict=True)},
                                "test_families": F, "exploratory": family != "init" or k != "irap"})
    pd.DataFrame(effects).to_csv(layout.evaluation / "effects.csv", index=False)
    return {"effects": effects, "config_means": config_means}


def shared_localization(cfg: Mapping[str, Any], lock: Mapping[str, Any], results: Mapping[str, Mapping[str, Any]],
                        refs: pd.DataFrame) -> pd.DataFrame:
    """MAE/RMSE of both fits on references recovered by both (same seed) at their F1 thresholds.

    .. code-block:: python

        shared_localization(cfg, lock, results, refs)
    """
    rows = []
    seeds = sorted({int(i["seed"]) for i in lock["fits"].values()})
    for family, pairs in COMPARISONS.items():
        for x, y in pairs:
            for s in seeds:
                a = results[f"{x}-s{s}"]["matched_f1"].set_index("ref")["dist"]
                b = results[f"{y}-s{s}"]["matched_f1"].set_index("ref")["dist"]
                common = a.index.intersection(b.index)
                da, db = a.loc[common].to_numpy(), b.loc[common].to_numpy()
                rows.append({"family": family, "contrast": f"{x}-{y}", "seed": s, "n_common": len(common),
                             f"mae_{x}": float(da.mean()) if len(da) else np.nan,
                             f"mae_{y}": float(db.mean()) if len(db) else np.nan,
                             "mae_diff": float((da - db).mean()) if len(da) else np.nan,
                             "rmse_diff": float(np.sqrt((da**2).mean()) - np.sqrt((db**2).mean()))
                             if len(da) else np.nan})
    return pd.DataFrame(rows)
