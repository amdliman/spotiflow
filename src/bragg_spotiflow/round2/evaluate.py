"""Round 2 pipeline on CPU: audit before training; predictions, lock, test, scoring and progression after it.

Order (each stage is skipped when its output exists for the same inputs, so an interrupted job resumes):

1. :func:`audit_stage` (before training): v2 caches against the original files, legacy A7 fixtures, the training-only
   strength scale, and the reference audit on saved v2 C2 validation predictions.
2. :func:`predict_split_all` on validation for every reported checkpoint.
3. :func:`select` from validation only: three cutoffs per checkpoint and the learned filter of E2.
4. :func:`write_lock`: hashes of configuration, code, checkpoints, predictions, cutoffs, filter, seeds, matching rules,
   test frame IDs and the predeclared test figures.
5. :func:`predict_split_all` on test (caches are verified against the original files first).
6. :func:`score_all`: per-frame tables, strata, intervals and paired effects; :func:`progression` and
   :func:`audit_models` use validation only.

.. code-block:: python

    s = load_settings()
    audit_stage(s, workers=64)
    evaluate_stage(s, device="cpu", workers=64)
"""

from __future__ import annotations

import datetime
import gc
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.config import code_revision, json_sha256, read_json, sha256_file, write_json
from bragg_spotiflow.data import read_catalog
from bragg_spotiflow.evaluate import disk_radii, subset_ranked
from bragg_spotiflow.model import build_model
from bragg_spotiflow.prepare import a7_fixture_check
from bragg_spotiflow.round2 import evidence as EV
from bragg_spotiflow.round2 import scoring as SC
from bragg_spotiflow.round2 import strata as ST
from bragg_spotiflow.round2 import verifier as VF
from bragg_spotiflow.round2.network import strength_from_u, strength_head
from bragg_spotiflow.round2.settings import Settings, round2_sha256
from bragg_spotiflow.round2.sources import verify_sources
from bragg_spotiflow.round2.training import (
    atomic_parquet,
    fit_strength_scale,
    predict,
    scored_references,
    strength_scale,
)
from bragg_spotiflow.train import SplitData, decode_pool, load_split, select_frames, validation_subset

TEST_LABELS = ("common", "best", "extended")
REPORTED = ("weak_recall", "strong_recall", "recall", "precision", "f1", "strength_recall", "tp_per_frame",
            "fp_per_frame", "fn_per_frame", "mae_px", "rmse_px", "S", "S_int", "munshi_accuracy",
            "munshi_accuracy_missing_zero", "munshi_accuracy_2px", "munshi_tp_int", "munshi_fp_int", "munshi_fn_int",
            "munshi_accuracy_frame_mean")


def utc() -> str:
    """Current UTC time (ISO).

    .. code-block:: python

        utc()
    """
    return datetime.datetime.now(datetime.UTC).isoformat()


# ---------------------------------------------------------------------------------------------------------------------
# Checkpoints and predictions
# ---------------------------------------------------------------------------------------------------------------------


def checkpoints(s: Settings) -> pd.DataFrame:
    """Reported checkpoints (one row per distinct file): ``id``, arm, seed, tag, labels, digest, path.

    .. code-block:: python

        checkpoints(s)[["id", "labels"]]
    """
    training = read_json(s.layout.root / "training.json")
    rows: dict[str, dict[str, Any]] = {}
    for seed, rec in training["seeds"].items():
        for arm, labels in rec["checkpoints"].items():
            for label, c in labels.items():
                cid = f"{arm}-s{seed}-{c['tag']}"
                row = rows.setdefault(cid, {"id": cid, "arm": arm, "seed": int(seed), "tag": c["tag"], "labels": [],
                                            "sha256": c["sha256"], "path": str(
                                                s.layout.fits / f"{arm}-s{seed}" / "epochs" / f"{c['tag']}.pt")})
                row["labels"].append(label)
    return pd.DataFrame(rows.values())


def by_label(ckpts: pd.DataFrame, arm: str, label: str) -> dict[int, str]:
    """Checkpoint ID per seed for an arm and label (seeds without that label are absent).

    .. code-block:: python

        by_label(ckpts, "E2", "common")   # {0: 'E2-s0-e007'}
    """
    hit = ckpts[(ckpts["arm"] == arm) & ckpts["labels"].map(lambda x: label in x)]
    return dict(zip(hit["seed"].tolist(), hit["id"].tolist(), strict=True))


def load_model(s: Settings, row: Mapping[str, Any], device: str) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Detector and strength head of a checkpoint after checking the file digest.

    .. code-block:: python

        model, head = load_model(s, checkpoints(s).iloc[0], "cpu")
    """
    if sha256_file(row["path"]) != row["sha256"]:
        raise RuntimeError(f"{row['id']}: checkpoint file differs from its recorded digest")
    ck = torch.load(row["path"], map_location="cpu", weights_only=False)
    model, _ = build_model(s.v2, "random", int(row["seed"]))
    model.load_state_dict(ck["model"])
    head = strength_head(int(model._backbone.out_channels_list[0]), int(s.r2["strength"]["hidden"]), 0)
    head.load_state_dict(ck["head"])
    return model.to(device).eval(), head.to(device).eval()


def prediction_path(s: Settings, cid: str, split: str) -> Path:
    """Candidate table of a checkpoint (or of a saved v2 fit such as ``C2-s0``) on a split.

    .. code-block:: python

        prediction_path(s, "E1-s0-e007", "validation")
    """
    if cid in v2_fits(s):
        return s.layout.source / "evaluation" / "candidates" / f"{cid}_{split}.parquet"
    return s.layout.evaluation / "predictions" / f"{cid}_{split}.parquet"


def v2_fits(s: Settings) -> list[str]:
    """Names of the v2 baseline fits whose saved predictions exist.

    .. code-block:: python

        v2_fits(s)   # ['C2-s0', 'C2-s1']
    """
    base = s.layout.source / "evaluation" / "candidates"
    names = [f"{s.r2['source']['baseline']}-s{k}" for k in s.v2["seeds"]]
    return [n for n in names if (base / f"{n}_validation.parquet").is_file()]


def predict_split_all(s: Settings, ckpts: pd.DataFrame, split: str, data: SplitData, device: str, workers: int
                      ) -> None:
    """Save candidates, raw maxima and strengths at references of every listed checkpoint; existing ones are kept.

    The network sees the cached input window only; the geometric mask of decoding needs the angle.

    .. code-block:: python

        predict_split_all(s, ckpts, "validation", val, "cpu", workers=64)
    """
    if split == "test" and not s.layout.lock_path.is_file():
        raise PermissionError("test predictions need the Round 2 lock")
    with decode_pool(workers) as pool:
        for row in ckpts.to_dict("records"):
            path = prediction_path(s, row["id"], split)
            meta = path.with_suffix(".json")
            if meta.is_file() and read_json(meta)["checkpoint_sha256"] == row["sha256"]:
                continue
            model, head = load_model(s, row, device)
            t0 = datetime.datetime.now()
            res = predict(s, model, head, data, device, pool, lineage=True, at_references=True)
            o = score_options(s)
            res["candidates"]["I_G_hat"] = strength_from_u(
                res["candidates"]["u_hat"].to_numpy(np.float64), o["scale"], o["power"]).astype(np.float32)
            atomic_parquet(res["candidates"], path)
            atomic_parquet(res["raw"], path.with_name(f"{path.stem}_raw.parquet"))
            atomic_parquet(pd.DataFrame({"u_hat": res["u_at_references"]}), path.with_name(f"{path.stem}_uref.parquet"))
            # The sidecar is written last: without it a partial prediction is repeated.
            write_json(meta, {"checkpoint_sha256": row["sha256"], "sha256": sha256_file(path), "device": device,
                              "frames": len(data.frames), "frame_ids_sha256": json_sha256(
                                  data.frames["frame_id"].tolist()), "utc": utc(),
                              "seconds": (datetime.datetime.now() - t0).total_seconds()})
            del res
            gc.collect()


def load_events(s: Settings, cid: str, split: str, refs: pd.DataFrame, score: str = "logit",
                verifier: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Saved candidates of a model, ranked by ``score`` and matched at the primary radius.

    .. code-block:: python

        ev = load_events(s, "E2-s0-e007", "validation", refs)
    """
    path = prediction_path(s, cid, split)
    if cid not in v2_fits(s) and read_json(path.with_suffix(".json"))["sha256"] != sha256_file(path):
        raise RuntimeError(f"{path.name}: prediction table differs from its sidecar")
    cand = pd.read_parquet(path)
    if verifier is not None:
        cand["verifier"] = VF.verifier_score(verifier, cand)
    return SC.match_events(cand, refs, float(s.v2["evaluation"]["match_radius_px"]), score)


# ---------------------------------------------------------------------------------------------------------------------
# Selection on validation and lock
# ---------------------------------------------------------------------------------------------------------------------


def select(s: Settings, ckpts: pd.DataFrame, val: SplitData) -> dict[str, Any]:
    """Cutoffs of every reported checkpoint and v2 fit, and the learned filter of each E2 common checkpoint.

    The filter is fitted on one family half of validation; its cutoffs and those of confidence alone, used only in the
    filter comparison, come from the other half.

    .. code-block:: python

        select(s, ckpts, val)["cutoffs"]["E2-s0-e007"]["weak_cap"]["cutoff"]
    """
    refs = scored_references(s, val)
    cap = float(s.v2["evaluation"]["fp_per_frame_cap"])
    n, F = len(val.frames), len(val.families)
    out: dict[str, Any] = {"cutoffs": {}, "ranked": {}, "filter": {}}
    v = s.r2["verifier"]
    part = VF.family_half(val.frames, v["split_salt"], float(v["fit_fraction"]))
    half = np.flatnonzero(part == "cutoff")
    filters = by_label(ckpts, "E2", "common")
    for cid in [*ckpts["id"], *v2_fits(s)]:
        ev = load_events(s, cid, "validation", refs)
        out["cutoffs"][cid] = SC.operating_cutoffs(ev, refs, n, F, cap)
        out["ranked"][cid] = MT.ranked_point(ev, refs, F)
        if cid in filters.values():
            try:
                model = VF.fit_verifier(ev, part, float(v["C"]))
            except ValueError as exc:
                out["filter"][cid] = {"unavailable": str(exc)}
                continue
            half_refs, half_frame = _subset_refs(refs, val, half)
            cuts = {}
            for name, score in (("confidence", "logit"), ("filter", "verifier")):
                e = ev if score == "logit" else load_events(s, cid, "validation", refs, score, model)
                e = e[np.isin(e["frame"].to_numpy(), half)].copy()
                e["frame"] = half_frame[e["frame"].to_numpy()]
                e["ref"], e["dist"] = MT.match_split(e, half_refs, float(s.v2["evaluation"]["match_radius_px"]))
                e["tp"] = e["ref"] >= 0
                cuts[name] = SC.operating_cutoffs(e.reset_index(drop=True), half_refs, len(half), F, cap)
            out["filter"][cid] = {"model": model, "cutoffs": cuts, "families_sha256": json_sha256(sorted(
                val.frames.loc[part == "fit", "family_id"].unique().tolist())), "frames": {
                    k: int((part == k).sum()) for k in ("fit", "cutoff")}}
    return out


def _subset_refs(refs: pd.DataFrame, data: SplitData, positions: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """References of a frame subset (frames renumbered, family numbers kept, weights recomputed) and the renumbering."""
    renumber = np.full(len(data.frames), -1, np.int64)
    renumber[positions] = np.arange(len(positions))
    sub = refs[np.isin(refs["frame"].to_numpy(), positions)].reset_index(drop=True)
    total = sub.groupby("frame")["I_G"].transform("sum").to_numpy()
    positive = sub.loc[total > 0].drop_duplicates("frame").groupby("family").size()
    sub["weight"] = np.where(total > 0, sub["I_G"] / np.maximum(total, 1e-300) / sub["family"].map(positive).fillna(1),
                             0.0)
    sub["frame"] = renumber[sub["frame"].to_numpy()]
    return sub, renumber


def predeclared_test_frames(s: Settings, manifest: pd.DataFrame) -> list[str]:
    """Test frames for figures, fixed from the manifest alone: per angle, by ID hash, alternating thin and thick.

    .. code-block:: python

        predeclared_test_frames(s, manifest)
    """
    test = manifest[manifest["split"] == "test"]
    key = test["frame_id"].map(lambda f: json_sha256(["round2-test-figure", f]))
    test = test.assign(key=key).sort_values("key")
    out = []
    for _, g in test.groupby("alpha_mrad"):
        thick = g["thickness_A"] > g["thickness_A"].median()
        cells = [g.loc[~thick, "frame_id"].tolist(), g.loc[thick, "frame_id"].tolist()]
        out += [f for pair in zip(*cells, strict=False) for f in pair][: int(s.r2["figures"]["test_frames_per_angle"])]
    return sorted(out)


def write_lock(s: Settings, ckpts: pd.DataFrame, selection: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze everything the test evaluation depends on; an existing lock must agree with the present state.

    .. code-block:: python

        write_lock(s, ckpts, select(s, ckpts, val))
    """
    manifest = pd.read_parquet(s.layout.manifest_path)
    test_ids = manifest.loc[manifest["split"] == "test", "frame_id"].tolist()
    e, d = s.v2["evaluation"], s.v2["decode"]
    body = {
        "round2_sha256": round2_sha256(s), "training_sha256": sha256_file(s.layout.root / "training.json"),
        "plan_sha256": sha256_file(s.layout.plan_path), "seeds": read_json(s.layout.plan_path)["seeds"],
        "strength_scale": strength_scale(s), "split_sha256": read_json(s.layout.split_record)["split_sha256"],
        "checkpoints": {r["id"]: {"sha256": r["sha256"], "labels": r["labels"]} for r in ckpts.to_dict("records")},
        "validation_predictions": {c: sha256_file(prediction_path(s, c, "validation")) for c in selection["cutoffs"]},
        "cutoffs": selection["cutoffs"], "validation_ranked": selection["ranked"], "filter": selection["filter"],
        "matching": {"ranked_radius_px": e["match_radius_px"], "sensitivity_px": e["sensitivity_radii_px"],
                     "agreement_scale_px": e["set_agreement_scale_px"], "decode": d,
                     "munshi_inv_A": s.r2["evaluation"]["munshi_radius_inv_A"], "order":
                     "confidence, then row, then column; references by distance, then index"},
        "test_frames": len(test_ids), "test_frame_ids_sha256": json_sha256(test_ids),
        "test_figure_frames": predeclared_test_frames(s, manifest),
        "test_checkpoints": ckpts.loc[ckpts["labels"].map(lambda x: bool(set(x) & set(TEST_LABELS))), "id"].tolist(),
        "rule": "cutoffs and filter use validation only; the primary comparison is E2 - E1 weak recall at the common "
                "epoch under the weak_cap policy (max weak recall at <= 50 validation FP/frame)"}
    path = s.layout.lock_path
    if path.is_file():
        lock = read_json(path)
        # JSON round trip first, so tuples and numpy scalars compare equal to what was stored.
        probe = path.with_name("probe.json")
        write_json(probe, body)
        new = read_json(probe)
        probe.unlink()
        changed = [k for k in new if json_sha256(lock.get(k)) != json_sha256(new[k])]
        if changed:
            raise RuntimeError(f"the lock disagrees with the present {changed}")
        return lock
    write_json(path, body | {"created_utc": utc(), "code": code_revision(s.layout.project)})
    return read_json(path)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring one model on one split
# ---------------------------------------------------------------------------------------------------------------------


def score_options(s: Settings) -> dict[str, float]:
    """Constants of the per-frame scores (the paper's 0.05 1/Å becomes 2.5 px here).

    .. code-block:: python

        score_options(s)["munshi_px"]   # 2.5
    """
    e = s.r2["evaluation"]
    return {"scale": float(strength_scale(s)["scale"]), "power": float(s.r2["strength"]["power"]),
            "scale_px": float(s.v2["evaluation"]["set_agreement_scale_px"]),
            "munshi_px": round(float(e["munshi_radius_inv_A"]) / 0.02, 9),
            "munshi_2px": float(e["munshi_sensitivity_px"])}


def scored_dir(s: Settings, cid: str, split: str) -> Path:
    """Directory of the scored tables of one model and split.

    .. code-block:: python

        scored_dir(s, "E2-s0-e007", "test") / "frames.parquet"
    """
    return s.layout.evaluation / "scored" / f"{cid}_{split}"


def score_model(s: Settings, cid: str, split: str, data: SplitData, refs: pd.DataFrame,
                cutoffs: Mapping[str, Mapping[str, float]], pool: Any, multiplicity: np.ndarray,
                filter_model: Mapping[str, Any] | None = None, source: str | None = None) -> None:
    """All saved-prediction results of one model on one split, written to :func:`scored_dir`.

    ``filter_model`` re-ranks the candidates of checkpoint ``source`` with the learned filter; ``source`` alone scores
    them under other cutoffs.

    .. code-block:: python

        score_model(s, "E2-s0-e007", "test", test, refs, lock["cutoffs"]["E2-s0-e007"], pool, draws)
    """
    origin = source or cid
    out = scored_dir(s, cid, split)
    path = prediction_path(s, origin, split)
    key = json_sha256([sha256_file(path), cutoffs, filter_model, score_options(s), round2_sha256(s)])
    if (out / "done.json").is_file() and read_json(out / "done.json")["key"] == key:
        return
    out.mkdir(parents=True, exist_ok=True)
    F, n, e = len(data.families), len(data.frames), s.v2["evaluation"]
    edges = strength_scale(s)["bin_edges"]
    ev = load_events(s, origin, split, refs, "logit" if filter_model is None else "verifier", filter_model)
    cuts = {k: float(v["cutoff"]) for k, v in cutoffs.items()}
    frames = SC.frame_scores(ev, refs, data.frames, cuts, score_options(s), pool)
    atomic_parquet(frames, out / "frames.parquet")

    # Ranked metrics with their bootstrap, plus the 1 and 4 px sensitivities and per-angle values.
    rc, totals = MT.ranked_inputs(ev, refs, F)
    draws = rc.evaluate(np.vstack([np.ones(F), multiplicity]), totals)
    ranked = [{"radius_px": float(e["match_radius_px"]), "subset": "all", **{k: float(v[0]) for k, v in draws.items()},
               **{f"{k}_{b}": MT.summary_interval(v[1:])[b] for k, v in draws.items() for b in ("low", "high")}}]
    for r in e["sensitivity_radii_px"]:
        ref, _ = MT.match_split(ev, refs, float(r))
        ranked.append({"radius_px": float(r), "subset": "all",
                       **MT.ranked_point(ev.assign(ref=ref, tp=ref >= 0), refs, F)})
    if filter_model is None:
        for a in sorted(data.frames["alpha_mrad"].unique()):
            ranked.append({"radius_px": float(e["match_radius_px"]), "subset": f"alpha={a}",
                           **subset_ranked(s.v2, ev, data, data.frames["alpha_mrad"] == a)})
    pd.DataFrame(ranked).to_csv(out / "ranked.csv", index=False)
    np.savez_compressed(out / "ranked_draws.npz", **draws)

    curves = [SC.tradeoff_curve(ev, refs, n, F).assign(subset="all")]
    fr_angle, ref_angle, ev_angle = (x.to_numpy() for x in (
        data.frames["alpha_mrad"], refs["alpha_mrad"], data.frames["alpha_mrad"].iloc[ev["frame"]]))
    for a in sorted(np.unique(fr_angle)):
        # Matching is per frame, so an angle's curve only needs its own rows (reference numbers shifted accordingly).
        rows = np.flatnonzero(ref_angle == a)
        shift = np.full(len(refs) + 1, -1)
        shift[rows] = np.arange(len(rows))
        sub = ev[ev_angle == a]
        curves.append(SC.tradeoff_curve(sub.assign(ref=shift[sub["ref"].to_numpy()]), refs.iloc[rows].reset_index(
            drop=True), int((fr_angle == a).sum()), F).assign(subset=f"alpha={a}"))
    atomic_parquet(pd.concat(curves, ignore_index=True), out / "curves.parquet")

    raw_path = path.with_name(f"{path.stem}_raw.parquet")
    raw = pd.read_parquet(raw_path, columns=["frame", "row", "col"]) if raw_path.is_file() else None
    strata, strength, calibration, outcomes = [], [], [], {}
    for policy, cutoff in cuts.items():
        o = ST.reference_outcomes(ev, refs, n, cutoff, float(e["match_radius_px"]), raw)
        found = frames.loc[frames["policy"] == policy, "tp"].sum()
        if int(o["matched"].sum()) != int(found) or (o["reason"] == "matched").sum() != int(found):
            raise RuntimeError(f"{cid} {split} {policy}: miss accounting does not add up")
        outcomes[policy] = o
        strata.append(ST.strata_table(refs, o, data.frames, frames[frames["policy"] == policy], edges).assign(
            policy=policy))
        if "u_hat" in ev and np.isfinite(ev["u_hat"]).all():
            sel = (ev["logit"].to_numpy() >= cutoff) & ev["tp"].to_numpy(bool)
            u = np.full(len(refs), np.nan)
            u[ev["ref"].to_numpy()[sel]] = ev["u_hat"].to_numpy(np.float64)[sel]
            o["u_hat"] = u.astype(np.float32)
            strength.append((f"matched_{policy}", u))
    pd.concat(strata, ignore_index=True).to_csv(out / "strata.csv", index=False)
    atomic_parquet(pd.concat([o.assign(policy=p) for p, o in outcomes.items()], ignore_index=True),
                   out / "references.parquet")
    uref = path.with_name(f"{path.stem}_uref.parquet")
    if uref.is_file() and filter_model is None:
        strength.append(("at_references", pd.read_parquet(uref)["u_hat"].to_numpy(np.float64)))
    if strength:
        o = score_options(s)
        for where, u in strength:
            calibration.append(ST.strength_calibration_bins(refs, u, o["scale"], o["power"]).assign(where=where))
        pd.concat([ST.strength_accuracy(refs, u, o["scale"], o["power"], edges).assign(where=w)
                   for w, u in strength], ignore_index=True).to_csv(out / "strength.csv", index=False)
        pd.concat(calibration, ignore_index=True).to_csv(out / "strength_calibration.csv", index=False)
    write_json(out / "done.json", {"key": key, "id": cid, "split": split, "cutoffs": cutoffs, "frames": n,
                                   "references": len(refs), "families": F, "undefined_frames": {
                                       p: SC.undefined_frames(g) for p, g in frames.groupby("policy")}, "utc": utc()})
    del ev, raw, outcomes
    gc.collect()


# ---------------------------------------------------------------------------------------------------------------------
# Intervals and effects from the saved tables
# ---------------------------------------------------------------------------------------------------------------------


def model_draws(s: Settings, cid: str, split: str, refs: pd.DataFrame, n_families: int, multiplicity: np.ndarray
                ) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Point (entry 0) and bootstrap values per (policy, subset); ranked metrics sit under policy ``ranked``.

    .. code-block:: python

        model_draws(s, cid, "test", refs, F, draws)["weak_cap", "alpha=4"]["weak_recall"]
    """
    out_dir = scored_dir(s, cid, split)
    frames = pd.read_parquet(out_dir / "frames.parquet")
    m = np.vstack([np.ones(n_families), multiplicity])
    eligible = MT.family_eligible(refs, n_families)
    with np.load(out_dir / "ranked_draws.npz") as z:
        out = {("ranked", "all"): {k: z[k] for k in z.files}}
    for policy, t in frames.groupby("policy"):
        out[policy, "all"] = SC.metrics_for_multiplicity(t, n_families, m, eligible)
        for a, g in t.groupby("alpha_mrad"):
            out[policy, f"alpha={a}"] = SC.metrics_for_multiplicity(g, n_families, m)
    return out


def contrasts(ckpts: pd.DataFrame, split: str, v2: Sequence[str]) -> list[dict[str, Any]]:
    """Comparisons ``a - b`` with the checkpoint of each seed; only the first is the primary one.

    .. code-block:: python

        [c["name"] for c in contrasts(ckpts, "test", ["C2-s0"])]
    """
    e = {(a, k): by_label(ckpts, a, k) for a in ("E1", "E2") for k in ("common", "best", "early", "extended")}
    base = {int(n.rsplit("s", 1)[1]): n for n in v2}
    listed = [("E2 - E1, common epoch", e["E2", "common"], e["E1", "common"], "primary"),
              ("E2 - E1, best epoch in window", e["E2", "best"], e["E1", "best"], "secondary"),
              ("E2 extended - E2 common", e["E2", "extended"], e["E2", "common"], "extended training of E2 only"),
              ("E1 common - v2 C2", e["E1", "common"], base, "descriptive: v2 used another schedule"),
              ("E2 common - v2 C2", e["E2", "common"], base, "descriptive: v2 used another schedule")]
    if split == "validation":
        listed.insert(2, ("E1 common - E1 at v2 update count", e["E1", "common"], e["E1", "early"],
                          "longer training within E1's own schedule"))
    out = []
    for name, a, b, kind in listed:
        seeds = [x for x in sorted(a) if x in b and a[x] != b[x]]
        if seeds:
            out.append({"name": name, "kind": kind, "a": {x: a[x] for x in seeds}, "b": {x: b[x] for x in seeds}})
    return out


def interval_rows(draws: Mapping[tuple[str, str], Mapping[str, np.ndarray]], **ids: Any) -> list[dict[str, Any]]:
    """Point and 95% interval of every reported metric of one model.

    .. code-block:: python

        interval_rows(draws, id="E1-s0-e007", split="test")
    """
    rows = []
    for (policy, subset), d in draws.items():
        for k in (("irap", "ap") if policy == "ranked" else REPORTED):
            if k in d:
                rows.append(ids | {"policy": policy, "subset": subset, "metric": k, "point": float(d[k][0]),
                                   **MT.summary_interval(d[k][1:])})
    return rows


def score_all(s: Settings, split: str, data: SplitData, ckpts: pd.DataFrame, lock: Mapping[str, Any], workers: int
              ) -> None:
    """Score every reported model on a split; write ``intervals``, ``effects`` and shared-match tables.

    .. code-block:: python

        score_all(s, "test", test, ckpts, lock, workers=64)
    """
    refs = scored_references(s, data)
    F, b = len(data.families), s.r2["evaluation"]["bootstrap"]
    draws_m = MT.bootstrap_multiplicity(F, int(b["draws"]), int(b["seed"]))
    v2 = [n for n in v2_fits(s) if prediction_path(s, n, split).is_file()]
    use = ckpts if split == "validation" else ckpts[ckpts["id"].isin(lock["test_checkpoints"])]
    models = [{"cid": c, "cutoffs": lock["cutoffs"][c]} for c in [*use["id"], *v2]]
    # Filter comparison: both rankings with cutoffs from the same half of validation, so only on the test split.
    if split == "test":
        for cid, f in lock["filter"].items():
            if "model" in f:
                models += [{"cid": f"{cid}-confidence", "source": cid, "cutoffs": f["cutoffs"]["confidence"]},
                           {"cid": f"{cid}-filter", "source": cid, "cutoffs": f["cutoffs"]["filter"],
                            "filter_model": f["model"]}]
    with decode_pool(workers) as pool:
        for m in models:
            score_model(s, m["cid"], split, data, refs, m["cutoffs"], pool, draws_m, m.get("filter_model"),
                        m.get("source"))
    draws = {m["cid"]: model_draws(s, m["cid"], split, refs, F, draws_m) for m in models}
    rows = [r for cid, d in draws.items() for r in interval_rows(d, id=cid, split=split)]
    s.layout.tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(s.layout.tables / f"intervals_{split}.csv", index=False)

    listed = contrasts(use, split, v2)
    pairs = by_label(use, "E2", "common")
    pairs = {x: c for x, c in pairs.items() if f"{c}-filter" in draws}
    if pairs:
        listed.append({"name": "learned filter - confidence (E2 common)", "kind": "secondary",
                       "a": {x: f"{c}-filter" for x, c in pairs.items()},
                       "b": {x: f"{c}-confidence" for x, c in pairs.items()}})
    effects, shared = [], []
    for c in listed:
        keys = set.intersection(*(set(draws[x]) for x in [*c["a"].values(), *c["b"].values()]))
        for policy, subset in sorted(keys):
            names = ("irap", "ap") if policy == "ranked" else REPORTED
            a, bb = ({k: draws[x][policy, subset] for k, x in c[side].items()} for side in ("a", "b"))
            effects += [{"contrast": c["name"], "kind": c["kind"], "split": split, "policy": policy, "subset": subset,
                         "seeds": len(c["a"]), **r} for r in SC.paired_effects(a, bb, names)]
        for x in c["a"]:
            oa, ob = (pd.read_parquet(scored_dir(s, c[k][x], split) / "references.parquet") for k in ("a", "b"))
            for policy in sorted(set(oa["policy"]) & set(ob["policy"])):
                pa, pb = oa[oa["policy"] == policy], ob[ob["policy"] == policy]
                row = {"contrast": c["name"], "split": split, "seed": x, "policy": policy,
                       **ST.shared_localization(refs, pa, pb, F, draws_m)}
                if "u_hat" in pa and "u_hat" in pb:
                    both = (pa["matched"].to_numpy() & pb["matched"].to_numpy())
                    o = score_options(s)
                    for side, q in (("a", pa), ("b", pb)):
                        u = np.where(both, q["u_hat"].to_numpy(np.float64), np.nan)
                        acc = ST.strength_accuracy(refs, u, o["scale"], o["power"], strength_scale(s)["bin_edges"])
                        top = acc.iloc[0] if both.any() else {}
                        row |= {f"{side}_{k}": top.get(k, np.nan) for k in ("bias_u", "mae_u", "spearman")}
                shared.append(row)
    pd.DataFrame(effects).to_csv(s.layout.tables / f"effects_{split}.csv", index=False)
    pd.DataFrame(shared).to_csv(s.layout.tables / f"shared_matches_{split}.csv", index=False)
    rates = []
    for cid in draws:
        curve = pd.read_parquet(scored_dir(s, cid, split) / "curves.parquet")
        for subset, g in curve.groupby("subset"):
            rates.append(SC.at_achieved_rate(g, s.r2["evaluation"]["fp_marks"]).assign(id=cid, subset=subset))
    pd.concat(rates, ignore_index=True).to_csv(s.layout.tables / f"achieved_rates_{split}.csv", index=False)


# ---------------------------------------------------------------------------------------------------------------------
# Progression over epochs (validation panel only)
# ---------------------------------------------------------------------------------------------------------------------


def progression(s: Settings, val: SplitData, ckpts: pd.DataFrame, lock: Mapping[str, Any], workers: int
                ) -> pd.DataFrame:
    """Panel metrics of every saved epoch at the fixed cutoffs of that arm's common checkpoint.

    .. code-block:: python

        progression(s, val, ckpts, lock, 32)[["fit", "epoch", "policy", "weak_recall"]]
    """
    panel = select_frames(val, validation_subset(s.v2, val.frames))
    refs = scored_references(s, panel)
    F = len(panel.families)
    rows = []
    with decode_pool(workers) as pool:
        for arm in ("E1", "E2"):
            for seed, cid in by_label(ckpts, arm, "common").items():
                fit = s.layout.fits / f"{arm}-s{seed}"
                history = pd.read_csv(fit / "history.csv").set_index("tag")
                cuts = {k: float(v["cutoff"]) for k, v in lock["cutoffs"][cid].items()}
                for tag, h in history.iterrows():
                    cand = pd.read_parquet(fit / "panel" / f"{tag}.parquet")
                    ev = SC.match_events(cand, refs, float(s.v2["evaluation"]["match_radius_px"]))
                    t = SC.frame_scores(ev, refs, panel.frames, cuts, score_options(s), pool)
                    for policy, g in t.groupby("policy"):
                        m = SC.metrics_for_multiplicity(g, F, np.ones((1, F)), MT.family_eligible(refs, F))
                        rows.append({"fit": f"{arm}-s{seed}", "arm": arm, "seed": seed, "tag": tag, "policy": policy,
                                     "cutoffs_from": cid, "cutoff": cuts[policy], "update": int(h["update"]),
                                     "epoch": float(h["epoch"]), "irap": float(h["val_irap"]),
                                     "ap": float(h["val_ap"]), **{k: float(v[0]) for k, v in m.items()}})
    out = pd.DataFrame(rows)
    s.layout.tables.mkdir(parents=True, exist_ok=True)
    out.to_csv(s.layout.tables / "progression.csv", index=False)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Reference audit
# ---------------------------------------------------------------------------------------------------------------------


def audit_sites(s: Settings, val: SplitData, workers: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Cached A7 candidates of validation and projected lattice reflections of its specimens.

    .. code-block:: python

        sites, reflections = audit_sites(s, val, 64)
    """
    out = s.layout.audit
    path, refl_path = out / "validation_sites.parquet", out / "validation_reflections.parquet"
    if not path.is_file():
        atomic_parquet(EV.validation_sites(s, val.frames, val.references, workers), path)
    if not refl_path.is_file():
        found, missing = EV.specimen_reflections(s, sorted(val.frames["uuid"].unique()), workers)
        write_json(out / "lattice_unavailable.json", missing)
        atomic_parquet(pd.concat([r.assign(uuid=u) for u, r in found.items()], ignore_index=True), refl_path)
    refl = pd.read_parquet(refl_path)
    return pd.read_parquet(path), {u: g.drop(columns="uuid") for u, g in refl.groupby("uuid")}


def audit_model(s: Settings, cid: str, cutoffs: Mapping[str, Mapping[str, float]], val: SplitData, refs: pd.DataFrame,
                sites: pd.DataFrame, reflections: Mapping[str, pd.DataFrame], workers: int) -> None:
    """Evidence, enrichment, diagnosis, z sweep, spacing and cross-angle tables of one model on validation.

    .. code-block:: python

        audit_model(s, "C2-s0", cutoffs, val, refs, sites, reflections, 64)
    """
    out = s.layout.audit / cid
    policy = s.r2["audit"]["policy"]
    cutoff = float(cutoffs[policy]["cutoff"])
    key = json_sha256([sha256_file(prediction_path(s, cid, "validation")), cutoffs, s.r2["audit"],
                       sha256_file(Path(EV.__file__))])
    if (out / "done.json").is_file() and read_json(out / "done.json")["key"] == key:
        return
    out.mkdir(parents=True, exist_ok=True)
    F, b = len(val.families), s.r2["evaluation"]["bootstrap"]
    draws = MT.bootstrap_multiplicity(F, int(b["draws"]), int(b["seed"]))
    ev = load_events(s, cid, "validation", refs)
    t = EV.collect_evidence(s, val, ev, refs, sites, cutoff, reflections, workers)
    t["diagnosis"] = EV.diagnose(t)
    atomic_parquet(t, out / "evidence.parquet")
    near = [float(x) for x in s.r2["audit"]["near_rejected_px"]]
    pd.concat([EV.enrichment(t, k, near, F, draws) for k in ("FP", "TP")]).to_csv(out / "enrichment.csv", index=False)
    EV.visible_sites(t)[1].to_csv(out / "visibility.csv", index=False)
    EV.diagnosis_table(t, F, draws).to_csv(out / "diagnosis.csv", index=False)
    pairs = EV.view_pairs(val.frames)
    EV.persistence(t, pairs, F, draws).to_csv(out / "persistence.csv", index=False)
    sweep = [EV.z_sweep(s, val, ev[ev["logit"] >= float(c["cutoff"])], sites, disk_radii()).assign(policy=p)
             for p, c in cutoffs.items()]
    pd.concat(sweep, ignore_index=True).to_csv(out / "z_sweep.csv", index=False)
    EV.spacing_effect(s, val, ev, refs, cutoff, workers).to_csv(out / "spacing.csv", index=False)
    if not (s.layout.audit / "view_agreement.csv").is_file():
        EV.map_agreement(s, pairs, workers).to_csv(s.layout.audit / "view_agreement.csv", index=False)
    write_json(out / "done.json", {"key": key, "id": cid, "policy": policy, "cutoff": cutoff, "utc": utc(),
                                   "events": t["event"].value_counts().to_dict()})


def audit_stage(s: Settings, workers: int, sample: int | None = None) -> dict[str, Any]:
    """CPU job before training: source verification, A7 parity, strength scale, audit of saved v2 predictions.

    .. code-block:: python

        audit_stage(s, workers=64)["sources"]["problems"]   # 0
    """
    out = s.layout.audit
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"utc": utc(), "code": code_revision(s.layout.project), "round2_sha256": round2_sha256(s)}
    record["sources"] = verify_sources(s, ("train", "validation"), workers, sample)
    record["a7_fixtures"] = a7_fixture_check(s.v2, read_catalog(s.v2))
    bad = [k for k, v in record["a7_fixtures"].items() if isinstance(v, dict) and not v["ok"]]
    if bad:
        raise RuntimeError(f"A7 differs from the legacy fixtures {bad}")
    scale_path = s.layout.root / "strength_scale.json"
    train = load_split(s.v2, s.layout, "train", workers=workers)
    scale = fit_strength_scale(s, train.references)
    del train
    gc.collect()
    if scale_path.is_file() and read_json(scale_path)["scale"] != scale["scale"]:
        raise RuntimeError("strength_scale.json disagrees with the training references")
    write_json(scale_path, scale)
    record["strength_scale"] = scale
    val = load_split(s.v2, s.layout, "validation", workers=workers)
    refs = scored_references(s, val)
    sites, reflections = audit_sites(s, val, workers)
    cap, F = float(s.v2["evaluation"]["fp_per_frame_cap"]), len(val.families)
    record["v2_baseline"] = {}
    for cid in v2_fits(s):
        cuts = SC.operating_cutoffs(load_events(s, cid, "validation", refs), refs, len(val.frames), F, cap)
        record["v2_baseline"][cid] = cuts
        audit_model(s, cid, cuts, val, refs, sites, reflections, workers)
    write_json(out / "audit.json", record)
    return record


# ---------------------------------------------------------------------------------------------------------------------
# After training
# ---------------------------------------------------------------------------------------------------------------------


def evaluate_stage(s: Settings, device: str, workers: int) -> Iterator[str]:
    """Everything after training, as a generator of progress lines (each stage resumes from its saved output).

    .. code-block:: python

        for line in evaluate_stage(s, "cpu", 64):
            print(line)
    """
    ckpts = checkpoints(s)
    val = load_split(s.v2, s.layout, "validation", workers=workers)
    predict_split_all(s, ckpts, "validation", val, device, workers)
    yield "validation predictions"
    if s.layout.lock_path.is_file():
        lock = write_lock(s, ckpts, {k: read_json(s.layout.lock_path)[n] for k, n in (
            ("cutoffs", "cutoffs"), ("ranked", "validation_ranked"), ("filter", "filter"))})
    else:
        lock = write_lock(s, ckpts, select(s, ckpts, val))
    yield "lock"
    score_all(s, "validation", val, ckpts, lock, workers)
    progression(s, val, ckpts, lock, workers)
    yield "validation scores and progression"
    refs = scored_references(s, val)
    sites, reflections = audit_sites(s, val, workers)
    for arm in ("E1", "E2"):
        for cid in by_label(ckpts, arm, "common").values():
            audit_model(s, cid, lock["cutoffs"][cid], val, refs, sites, reflections, workers)
    del val, refs, sites, reflections
    gc.collect()
    yield "reference audit of E1 and E2"
    record = s.layout.audit / "test_sources.json"
    if not record.is_file():
        write_json(record, verify_sources(s, ("test",), workers))
    test = load_split(s.v2, s.layout, "test", workers=workers)
    predict_split_all(s, ckpts[ckpts["id"].isin(lock["test_checkpoints"])], "test", test, device, workers)
    yield "test predictions"
    score_all(s, "test", test, ckpts, lock, workers)
    yield "test scores"
