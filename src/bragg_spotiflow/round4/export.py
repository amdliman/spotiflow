"""The portable numerical handoff: ``round4_summary.json``, long-form tables, metadata, examples and checksums.

No figures and no narrative: every value comes from the locked evaluation record, the screen, the fits and the job
logs. ``screen`` holds every arm on validation after the screen epoch (one seed); ``arms``, ``angles``, ``curves``,
``history`` and the primary comparison hold M0 and the challenger, the only two evaluated on test.

.. code-block:: python

    folder = export(s)                       # reports/<experiment_id>/
    mark_verified(s, folder, recount_record)  # only after the independent recount agrees
"""

from __future__ import annotations

import base64
import io
import json
import math
import shutil
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.round4.accounting import job_records
from bragg_spotiflow.round4.evaluate import statistics_folder
from bragg_spotiflow.round4.examples import build_examples
from bragg_spotiflow.round4.lock import verify_lock
from bragg_spotiflow.round4.runs import maxima_path, score_path
from bragg_spotiflow.round4.settings import Settings, epoch_of, fit_name, receipt, unit_name, utc, write_receipt
from bragg_spotiflow.round4.steps import validation_values

SCHEMA = "spotiflow-round4-v2"
ARM_KEYS = ("weak50", "weak4", "ap", "irap", "pair", "fp", "weakFrozen", "precision", "recall", "mae")
ANGLE_KEYS = ("weak50", "weakFrozen", "fp", "pair", "noPeak", "below")

FIELDS = {
    "weak50": "fraction; weak A8 sites found at 50 FP/frame (FROC, pooled, linear between score blocks); seed mean",
    "weak4": "fraction; the same recomputed within the 4 mrad frames",
    "ap": "fraction; count average precision of the full ranking",
    "irap": "fraction; family-balanced strength-weighted AP",
    "pair": "fraction; close pairs through 5 px with both members found, at the frozen validation cutoff",
    "fp": "false positives per frame at the frozen validation cutoff (count rate)",
    "weakFrozen": "fraction; weak sites found at the frozen validation cutoff",
    "precision": "fraction at the frozen cutoff", "recall": "fraction at the frozen cutoff",
    "mae": "pixels; mean distance of matched detections at the frozen cutoff",
    "params": "deployed model parameters, strength readout included, auxiliary heads excluded",
    "ms": "milliseconds; median batch-1 detector forward and strength readout on the job's GPU, warm-up excluded",
    "noPeak": "fraction of all weak references of the angle without a raw maximum",
    "below": "fraction of all weak references of the angle whose maximum is below the frozen cutoff",
    "train": "detector loss on the supervised levels (four for M0, two for M1-M7), mean of the epoch",
    "val": "the same loss on the fixed validation panel",
    "weak": "validation-panel weak recall at 50 FP/frame", "gpuHours": "allocated GPUs times elapsed hours",
    "cpuHours": "Slurm TotalCPU in hours", "idle": "fraction of 15 s samples with GPU utilization below 5 %",
    "minutes": "elapsed minutes of the allocation",
    "null": "a job field is null while the job is still running or when the scheduler or sampler gave no value"}


def clean(value: Any) -> Any:
    """Plain JSON values; non-finite numbers become ``None``.

    .. code-block:: python

        clean({"a": np.float32(1), "b": float("nan")})     # {'a': 1.0, 'b': None}
    """
    if isinstance(value, Mapping):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def strict_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write strict UTF-8 JSON (no NaN or Infinity) atomically."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(payload), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def _mean(values: list[float]) -> float:
    return float(np.mean(values))


def _keys(s: Settings, arms: list[str]) -> list[tuple[str, int]]:
    return [(a, k) for a in arms for k in s.r4["seeds"]]


def _test_summary(s: Settings, arm: str, seed: int) -> dict[str, Any]:
    return read_json(score_path(s, arm, seed, "test") / "summary.json")


def history_rows(s: Settings, arms: list[str]) -> pd.DataFrame:
    """Every epoch of every fit with all logged terms."""
    parts = [pd.read_csv(s.layout.fits / fit_name(a, k) / "history.csv").assign(id=a, seed=k)
             for a, k in _keys(s, arms)]
    return pd.concat(parts, ignore_index=True)


def latency_rows(s: Settings, session: str = "final") -> dict[str, dict[str, Any]]:
    """Timing and size of the arms of one timing session (``final``: M0 and the challenger)."""
    return {r["arm"]: r for r in read_json(s.layout.evaluation / "latency" / f"{session}.json")["rows"]}


def screen_rows(s: Settings) -> list[dict[str, Any]]:
    """Every screened arm on validation at the screen epoch, with the role the screen gave it.

    .. code-block:: python

        screen_rows(s)[0]     # {'id': 'M0', 'epoch': 2, 'weak50': ..., 'delta': 0.0, 'role': 'reference'}
    """
    selection = read_json(s.layout.selection_path)
    parent = read_json(s.layout.parent_path)
    latency = latency_rows(s, "screen")
    seed = int(s.r4["screen"]["seed"])
    values = {arm: validation_values(s, arm, "screen", [seed]) for arm in [*s.r4["arms"], *s.r4["stage2"]]}
    out = []
    for arm, v in values.items():
        roles = [name for name, chosen in (("reference", "M0"), ("challenger", selection["challenger"]),
                                           ("parent", parent["parent"])) if arm == chosen]
        out.append({"id": arm, "seed": seed, "epoch": epoch_of(s, "screen"), "weak50": v["weak50"][0],
                    "delta": v["weak50"][0] - values["M0"]["weak50"][0], "ap": v["ap"][0],
                    "ms": latency[arm]["batch1_detector_ms"], "params": latency[arm]["parameters"]["deployed"],
                    "role": ", ".join(roles)})
    return out


def summary_payload(s: Settings, lock: Mapping[str, Any], analysis: Mapping[str, Any],
                    previews: list[dict[str, Any]], jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """The version-1 summary object (``verified`` stays false until the recount agrees).

    .. code-block:: python

        summary_payload(s, lock, analysis, previews, jobs)["primary"]
    """
    arms = analysis["arms"]
    values = analysis["values"]
    budget = f"{s.r4['evaluation']['budget']:g}"
    latency = latency_rows(s)
    primary = analysis["contrasts"]["C-M0"]
    rows = []
    for arm in arms:
        row = {"id": arm} | {k: _mean(values[arm][k]) for k in ARM_KEYS}
        row |= {"params": int(latency[arm]["parameters"]["deployed"]), "ms": float(latency[arm]["batch1_detector_ms"])}
        rows.append(row)
    angles = []
    for arm in arms:
        summaries = [_test_summary(s, arm, k) for k in s.r4["seeds"]]
        for angle in s.r4["angles"]:
            a = str(angle)
            op = [r["frozen"][budget]["angles"][a] for r in summaries]
            point = [r["angles"][a]["froc"][budget] for r in summaries]
            angles.append({"id": arm, "angle": int(angle),
                           "weak50": _mean([p["y"] if p["supported"] else float("nan") for p in point]),
                           "weakFrozen": _mean([o["weak_recall"] for o in op]),
                           "fp": _mean([o["fp_per_frame"] for o in op]), "pair": _mean([o["pair"] for o in op]),
                           "noPeak": _mean([o["noPeak"] for o in op]), "below": _mean([o["below"] for o in op])})
    history = history_rows(s, arms)
    history = history[history["epoch"] >= 1]
    curves = []
    for arm, seed in _keys(s, arms):
        c = pd.read_csv(score_path(s, arm, seed, "test") / "curve.csv").dropna()
        c = c.sort_values("x", kind="stable")
        points = c[["x", "y_weak", "y_all", "precision"]].to_numpy().tolist()
        curves.append({"id": arm, "seed": int(seed), "points": points})
    contrast_rows = []
    for name, c in analysis["contrasts"].items():
        contrast_rows.append({"name": name, "delta": c["weak50"]["delta"], "low": c["weak50"]["low"],
                              "high": c["weak50"]["high"], "apDelta": c["ap"]["delta"],
                              "seed0": c["weak50"]["seeds"][0], "seed1": c["weak50"]["seeds"][1]})
    return {
        "schema": SCHEMA, "run": f"{s.r4['experiment_id']}-{lock['content_sha256'][:12]}", "verified": False,
        "lock": lock["content_sha256"], "parent": analysis["parent"], "challenger": analysis["challenger"],
        "protocol": {"screenEpochs": epoch_of(s, "screen"), "confirmEpochs": epoch_of(s, "test"),
                     "horizonEpochs": int(s.r4["schedule"]["epochs"])},
        "screen": screen_rows(s),
        "notes": notes(s, analysis),
        "arms": rows,
        "primary": {"low": primary["weak50"]["low"], "high": primary["weak50"]["high"], "apLow": primary["ap"]["low"],
                    "apHigh": primary["ap"]["high"], "high4": primary["weak4"]["high"],
                    "seeds": primary["weak50"]["seeds"], "draws": primary["weak50"]["draws"],
                    "valid": analysis["joint_valid_draws"]},
        "contrasts": contrast_rows, "angles": angles,
        "history": [{"id": r.id, "seed": int(r.seed), "epoch": int(r.epoch), "train": r.train_detector,
                     "val": r.val_detector, "weak": r.val_weak50, "ap": r.val_ap} for r in history.itertuples()],
        "curves": curves, "checks": checks(s, lock, analysis),
        "jobs": [{k: j.get(k) for k in ("job", "gpuHours", "cpuHours", "idle", "minutes")} for j in jobs]
        or [{"job": "none recorded", "gpuHours": None, "cpuHours": None, "idle": None, "minutes": None}],
        "examples": previews}


def notes(s: Settings, analysis: Mapping[str, Any]) -> list[str]:
    """Limitations, deviations and exceptions recorded with the run."""
    protocol = read_json(s.layout.protocol_path)
    out = [f"Decision (mechanical): {analysis['decision']['decision']}: {analysis['decision']['reason']}.",
           (f"Both models were trained for {epoch_of(s, 'test')} of the {s.r4['schedule']['epochs']}-epoch schedule. "
            f"The challenger is the best of the screen (validation, {epoch_of(s, 'screen')} epochs, seed "
            f"{s.r4['screen']['seed']}); its seed {s.r4['screen']['seed']} continues the screened fit."),
           ("Intervals capture family variation conditional on two fits and the validation selection, not all training "
            "or selection uncertainty. Secondary and subgroup results are exploratory."),
           "A8 is derived from simulated potential maps; nothing here establishes performance on experimental data.",
           "M0 is the verified Round 3 E4 pair at the same epoch.",
           "Detector losses of M0 (four supervised levels) and of M1-M7 (two) are not on the same scale.",
           "Job accounting of the final CPU job is pending until the launcher is run again after it ends."]
    out += list(protocol.get("deviations", []))
    for path in sorted((s.layout.cache / "teacher").glob("s*.json")):
        record, seed = read_json(path), path.stem[1:]
        out.append(f"Consistency targets of seed {seed} are parent predictions on training frames "
                   f"({record['targets']} targets), not independent supervision.")
    return out


def evaluated(s: Settings) -> list[tuple[str, Path]]:
    """Every validation folder of the run: the screened fits and the confirmed ones."""
    return [(split, p) for split in ("screen", "validation")
            for p in sorted((s.layout.evaluation / split).glob("M*-s*"))]


def checks(s: Settings, lock: Mapping[str, Any], analysis: Mapping[str, Any]) -> list[dict[str, str]]:
    """Terse measurement rows: the screen, interventions, gates, auxiliary support, parity and sensitivity."""
    out: list[dict[str, str]] = []

    def add(name: str, value: Any, detail: str) -> None:
        out.append({"name": name, "value": str(value), "detail": detail})

    def number(x: float | None) -> str:
        return "undefined" if x is None or not math.isfinite(x) else f"{x:+.4f}"

    d, alert = analysis["deployment"], analysis["alert_4mrad"]
    add("decision", analysis["decision"]["decision"], analysis["decision"]["reason"])
    add("recommendation", analysis["recommendation"], "needs a supported gain, no 4 mrad alert and both checks below")
    add("4 mrad alert", alert["raised"], f"weak recall change {number(alert['delta'])}, upper {number(alert['high'])}")
    add("threshold transfer", d["transfer"], f"challenger seed-mean test FP/frame {d['fp_mean']:.2f}; seeds outside "
        f"the band: {d['seeds_outside_band']}")
    add("frozen-cutoff comparison", d["frozen_improvement"],
        f"weak recall {d['weak_frozen']:.4f} vs {d['weak_frozen_reference']:.4f} at {d['fp_mean']:.2f} vs "
        f"{d['fp_mean_reference']:.2f} FP/frame; rates within 10 %: {d['rates_matched']}; dominance: {d['dominance']}")
    add("prefix invariance", analysis["prefix_invariance"], "re-matching above the cutoff reproduces the full list")
    m0 = read_json(s.layout.m0_path)
    for p in m0["parity"]:
        add(f"M0 validation parity seed {p['seed']}", "exact" if p["maxima"]["exact"] else p["passed"],
            f"max score difference {p['maxima']['score_difference_max']:.2e}, weak50 difference "
            f"{p['outcomes']['difference']['weak50']:+.2e}")
    for row in screen_rows(s):
        add(f"screen {row['id']}", number(row["delta"]),
            f"validation weak recall at 50 FP/frame minus M0's after {row['epoch']} epochs, one seed "
            f"(weak50 {row['weak50']:.4f}, AP {row['ap']:.4f}){'; ' + row['role'] if row['role'] else ''}")
    for path in sorted((s.layout.evaluation / "controls").glob("*.csv")):
        for row in pd.read_csv(path).itertuples():
            if row.condition != "correct":
                add(f"{row.arm} {row.condition}", number(row.change_weak50),
                    f"screened model, validation panel weak recall change at 50 FP/frame; AP change "
                    f"{number(row.change_ap)}")
    for split, path in evaluated(s):
        name = path.name
        if (path / "gates.parquet").is_file():
            g = pd.read_parquet(path / "gates.parquet")
            means = g[["mean_3x3", "mean_7x7", "mean_dilated"]].mean()
            std = float(g[["spatial_std_3x3", "spatial_std_7x7", "spatial_std_dilated"]].mean().mean())
            flags = ["near-constant in space"] if std < 0.01 else []
            flags += ["collapsed on one expert"] if float(g["largest_weight"].mean()) > 0.9 else []
            add(f"{name} gate use ({split})", " / ".join(f"{v:.3f}" for v in means),
                f"3x3 / 7x7 / dilated; entropy {g['entropy'].mean():.3f}; spatial sd {std:.3f}; "
                f"{', '.join(flags) or 'no flag'}")
        arm, seed = name.rsplit("-s", 1)
        record = receipt(s, unit_name("validate", arm, int(seed), split))["record"]
        if "coverage_confusion" in record:
            matrix = np.asarray(record["coverage_confusion"], np.float64)
            iou = np.diag(matrix) / np.maximum(matrix.sum(0) + matrix.sum(1) - np.diag(matrix), 1)
            add(f"{name} coverage IoU ({split})", " / ".join(f"{v:.3f}" for v in iou),
                "validation classes 0, 1, 2, 3 or more")
    for path in sorted((s.layout.cache / "teacher").glob("s*.json")):
        t = read_json(path)
        error = t["center_error_px"]["mean"]
        add(f"consistency support seed {path.stem[1:]}", t["targets"],
            f"mean center error to A8 {'undefined' if error is None else format(error, '.3f')} px; "
            f"{t['support']['supported_fraction']:.3f} of sites supported")
    excluded = analysis["excluding_inspected_families"]
    add("excluding inspected families", "unavailable" if excluded is None else number(excluded["weak50"]["delta"]),
        "no previously inspected family in test" if excluded is None else
        f"C-M0 weak50, interval {number(excluded['weak50']['low'])} to {number(excluded['weak50']['high'])}")
    split = read_json(s.layout.root / "data_checks.json")["split"]
    add("withheld frames", split["frames"].get("withheld", 0), "counted from the manifest only; kept closed")
    add("lock", lock["content_sha256"][:12], f"{len(lock['content']['checkpoints'])} checkpoints verified")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Tables and metadata
# ---------------------------------------------------------------------------------------------------------------------


def write_tables(s: Settings, lock: Mapping[str, Any], analysis: Mapping[str, Any], folder: Path,
                 jobs: list[dict[str, Any]]) -> None:
    """Long-form CSV tables of every result, with per-frame family-linked counts for recounting."""
    folder.mkdir(parents=True, exist_ok=True)
    everything = lock["content"]["arms"]
    budget = f"{s.r4['evaluation']['budget']:g}"

    def save(table: pd.DataFrame, name: str) -> None:
        table.to_csv(folder / name, index=False)

    fitted = [p.parent for p in sorted(s.layout.fits.glob("*/history.csv"))]
    save(pd.concat([pd.read_csv(p / "history.csv").assign(id=p.name.rsplit("-s", 1)[0], seed=p.name.rsplit("-s", 1)[1])
                    for p in fitted]), "training_history.csv")
    save(pd.DataFrame(screen_rows(s)), "screen.csv")
    save(pd.concat([pd.json_normalize(list(latency_rows(s, session).values())).assign(session=session)
                    for session in ("screen", "final")]), "model_sizes_and_latency.csv")
    selection = read_json(s.layout.selection_path)
    parent = read_json(s.layout.parent_path)
    save(pd.concat([pd.DataFrame(parent["rows"]).assign(stage="parent"),
                    pd.DataFrame(selection["rows"]).assign(stage="challenger"),
                    pd.DataFrame(selection["rows_including_m0"]).assign(stage="preference including M0")]),
         "validation_selection.csv")
    seed_rows, threshold_rows, validation_rows = [], [], []
    for arm, k in _keys(s, everything):
        test = _test_summary(s, arm, k)
        validation = read_json(score_path(s, arm, k, "validation") / "summary.json")
        for mark, op in test["frozen"].items():
            cut = validation["cutoffs"][mark]
            threshold_rows.append({"id": arm, "seed": k, "budget": float(mark), "cutoff": op["cutoff"],
                                   "validation_fp_per_frame": cut["fp_per_frame"],
                                   **{f"test_{m}": v for m, v in op["summary"].items()}})
        for split, record in (("validation", validation), ("test", test)):
            target = seed_rows if split == "test" else validation_rows
            row = {"id": arm, "seed": k, "split": split, "ap": record["ap"], "irap": record["irap"],
                   "frames": record["frames"], "references": record["refs"], "weak_references": record["weak_refs"],
                   "ignored": record["ignored"], "weak50_1px": record["sensitivity_1px"]["weak50"],
                   "ap_1px": record["sensitivity_1px"]["ap"]}
            for mark, point in record["froc"].items():
                row |= {f"weak_at_{mark}": point["y"], f"all_at_{mark}": record["froc_all"][mark]["y"],
                        f"supported_at_{mark}": point["supported"],
                        **{f"{f}_at_{mark}": point[f] for f in ("x_low", "y_low", "threshold_low", "x_high", "y_high",
                                                                "threshold_high")}}
            for angle, part in record["angles"].items():
                row |= {f"ap_{angle}mrad": part["ap"], f"weak50_{angle}mrad": part["froc"][budget]["y"]}
            target.append(row)
    save(pd.DataFrame(validation_rows), "validation_seed_metrics.csv")
    save(pd.DataFrame(seed_rows), "test_seed_metrics.csv")
    save(pd.DataFrame([{"id": a, **{m: _mean(v) for m, v in analysis["values"][a].items()}} for a in everything]),
         "test_arm_means.csv")
    save(pd.DataFrame(threshold_rows), "thresholds_and_realized_budgets.csv")
    save(pd.DataFrame([{"name": n, "metric": m, "first": c["arms"][0], "second": c["arms"][1],
                        "delta": c[m]["delta"], "low": c[m]["low"], "high": c[m]["high"], "seed0": c[m]["seeds"][0],
                        "seed1": c[m]["seeds"][1], "valid_draws": c[m]["valid"], "draws": c[m]["draws"],
                        "role": "primary" if n == "C-M0" else "exploratory"}
                       for n, c in analysis["contrasts"].items() for m in ("weak50", "ap", "weak4") if m in c]),
         "contrasts.csv")
    for part, name in (("curve", "froc_pr_points"), ("pairs", "close_pairs"), ("strata", "subgroups"),
                       ("stages", "loss_stages")):
        save(pd.concat([pd.read_csv(score_path(s, a, k, "test") / f"{part}.csv").assign(id=a, seed=k)
                        for a, k in _keys(s, everything)]), f"{name}.csv")
    for a, k in _keys(s, everything):
        for split in ("validation", "test"):
            frames = pd.read_parquet(score_path(s, a, k, split) / "frames.parquet")
            frames.to_csv(folder / f"frame_counts_{split}_{fit_name(a, k)}.csv.gz", index=False,
                          compression={"method": "gzip", "mtime": 0})
    controls = sorted((s.layout.evaluation / "controls").glob("*.csv"))
    save(pd.concat([pd.read_csv(p) for p in controls]) if controls else pd.DataFrame(), "interventions.csv")
    gates, coverage, teacher = [], [], []
    for split, path in evaluated(s):
        a, k = path.name.rsplit("-s", 1)
        record = receipt(s, unit_name("validate", a, int(k), split))["record"]
        if (path / "gates.parquet").is_file():
            g = pd.read_parquet(path / "gates.parquet")
            stats = g.drop(columns="frame").groupby("alpha_mrad").mean().reset_index()
            gates.append(stats.assign(id=a, seed=int(k), split=split, coverage_class="all"))
            for c, row in record.get("gate_by_coverage", {}).items():
                weights = dict(zip(("mean_3x3", "mean_7x7", "mean_dilated"), row["mean_weights"], strict=True))
                gates.append(pd.DataFrame([{"id": a, "seed": int(k), "split": split, "coverage_class": c,
                                            "pixels": row["pixels"], **weights}]))
        if "coverage_confusion" in record:
            matrix = np.asarray(record["coverage_confusion"], np.int64)
            for c in range(len(matrix)):
                union = matrix[c].sum() + matrix[:, c].sum() - matrix[c, c]
                coverage.append({"id": a, "seed": int(k), "split": split, "class": c, "pixels": int(matrix[c].sum()),
                                 "accuracy": matrix[c, c] / max(1, matrix[c].sum()),
                                 "iou": matrix[c, c] / max(1, union),
                                 **{f"predicted_{j}": int(matrix[c, j]) for j in range(len(matrix))}})
    save(pd.concat(gates) if gates else pd.DataFrame(), "expert_statistics.csv")
    save(pd.DataFrame(coverage), "coverage.csv")
    for split in ("train", "validation"):
        record = read_json(s.layout.cache / "coverage" / f"{split}.json")
        write_json(folder.parent / "metadata" / f"coverage_cache_{split}.json", record)
    for path in sorted((s.layout.cache / "teacher").glob("s*.json")):
        record = read_json(path)
        teacher.append(pd.json_normalize(record))
        write_json(folder.parent / "metadata" / f"teacher_cache_{path.stem}.json", record)
    save(pd.concat(teacher) if teacher else pd.DataFrame(), "teacher_support.csv")
    save(pd.DataFrame(analysis["common_sites"]), "common_sites_summary.csv")
    pd.read_parquet(statistics_folder(s) / "common_sites.parquet").to_csv(
        folder / "common_sites_per_frame.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    save(pd.DataFrame([{"name": n, "metric": m, "valid": c[m]["valid"], "draws": c[m]["draws"]}
                       for n, c in analysis["contrasts"].items() for m in ("weak50", "ap", "weak4") if m in c]),
         "bootstrap_support.csv")
    save(pd.json_normalize(jobs) if jobs else pd.DataFrame(), "resources.csv")
    shards = []
    for a, k in _keys(s, everything):
        for split in ("validation", "test"):
            path = maxima_path(s, a, k, split)
            shards.append({"id": a, "seed": k, "split": split, "kind": "raw maxima", "path": str(path),
                           "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        path = score_path(s, a, k, "test") / "events.parquet"
        shards.append({"id": a, "seed": k, "split": "test", "kind": "matched events", "path": str(path),
                       "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    save(pd.DataFrame(shards), "scratch_shards.csv")


def write_metadata(s: Settings, folder: Path, jobs: list[dict[str, Any]]) -> None:
    """Protocol, decisions, lock, fingerprints, resolved settings, job plan and utilization."""
    folder.mkdir(parents=True, exist_ok=True)
    for source in (s.layout.protocol_path, s.layout.m0_path, s.layout.parent_path, s.layout.selection_path,
                   s.layout.lock_path, s.layout.root / "preflight.json", s.layout.root / "data_checks.json",
                   statistics_folder(s) / "analysis.json"):
        shutil.copyfile(source, folder / source.name)
    write_json(folder / "resolved_settings.json", {"round4": s.r4, "v2": s.v2, "round3": s.r3})
    write_json(folder / "field_dictionary.json", FIELDS)
    write_json(folder / "accounting.json", {"jobs": jobs, "utc": utc()})
    for name in ("jobs.jsonl", "units.jsonl"):
        if (s.layout.logs / name).is_file():
            shutil.copyfile(s.layout.logs / name, folder / name)
    for path in sorted(s.layout.logs.glob("gpu_util_*.csv")):
        shutil.copyfile(path, folder / path.name)
    write_json(folder / "fits.json", {p.parent.name: read_json(p) for p in sorted(s.layout.fits.glob("*/done.json"))})


def seal(folder: Path, archive: bool = True) -> Path | None:
    """``SHA256SUMS`` of every portable file but itself, and a ZIP without the dense captures."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    tmp = folder / "SHA256SUMS.tmp"
    tmp.write_text("".join(f"{sha256_file(p)}  {p.relative_to(folder).as_posix()}\n" for p in files))
    tmp.replace(folder / "SHA256SUMS")
    if not archive:
        return None
    target = folder.with_suffix(".zip")
    part = folder.with_suffix(".zip.tmp")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in [*files, folder / "SHA256SUMS"]:
            relative = path.relative_to(folder)
            if relative.parts[:2] != ("examples", "captures"):
                z.write(path, Path(folder.name) / relative)
    with zipfile.ZipFile(part) as z:
        if z.testzip() is not None:
            raise RuntimeError("the ZIP does not extract cleanly")
    part.replace(target)
    return target


def check_contract(payload: Mapping[str, Any]) -> list[str]:
    """Problems of a summary object against the version-2 contract (empty list = accepted).

    .. code-block:: python

        check_contract(json.loads((folder / "round4_summary.json").read_text()))     # []
    """
    p: list[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            p.append(message)

    def fraction(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= 1.0

    def signed(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and -1.0 <= x <= 1.0

    def positive(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0

    need(payload.get("schema") == SCHEMA, "schema")
    need(isinstance(payload.get("run"), str), "run")
    lock = payload.get("lock", "")
    need(isinstance(lock, str) and len(lock) == 64 and all(c in "0123456789abcdef" for c in lock), "lock")
    need(isinstance(payload.get("notes"), list), "notes")
    for key in ("screen", "arms", "contrasts", "angles", "curves", "history", "jobs", "examples", "checks"):
        need(isinstance(payload.get(key), list) and len(payload[key]) > 0, f"{key} is empty")
    if p:
        return p
    ids = [a["id"] for a in payload["arms"]]
    screened = [r["id"] for r in payload["screen"]]
    need(len(screened) == len(set(screened)) and all(i in {f"M{k}" for k in range(8)} for i in screened),
         "screen ids")
    need(payload.get("parent") in {f"M{k}" for k in range(6)}, "parent")
    need(payload.get("challenger") != "M0" and payload.get("challenger") in screened, "challenger")
    need(ids == ["M0", payload.get("challenger")], "arms are M0 and the challenger")
    for r in payload["screen"]:
        need(fraction(r.get("weak50")) and fraction(r.get("ap")) and signed(r.get("delta")), f"screen {r['id']}")
    if p:
        return p
    arms = {a["id"]: a for a in payload["arms"]}
    for a in payload["arms"]:
        for key in ("weak50", "weak4", "ap", "irap", "pair", "precision", "recall", "weakFrozen"):
            need(fraction(a.get(key)), f"arm {a['id']} {key}")
        for key in ("fp", "mae", "params", "ms"):
            need(positive(a.get(key)), f"arm {a['id']} {key}")
    wanted = sorted((i, a) for i in ids for a in (1, 2, 4))
    need(sorted((r["id"], r["angle"]) for r in payload["angles"]) == wanted, "angle rows")
    for r in payload["angles"]:
        label = f"{r['id']} {r['angle']} mrad"
        need(all(fraction(r.get(k)) for k in ("weak50", "weakFrozen", "pair", "noPeak", "below")), f"{label} values")
        need(positive(r.get("fp")), f"{label} fp")
        if not p:
            need(r["weakFrozen"] + r["noPeak"] + r["below"] < 1.000001, f"{label} stages exceed one")
            if r["angle"] == 4:
                need(abs(r["weak50"] - arms[r["id"]]["weak4"]) < 1e-6, f"{label} differs from weak4")
    pairs = sorted((c["id"], c["seed"]) for c in payload["curves"])
    need(pairs == sorted((i, k) for i in ids for k in (0, 1)), "one curve per arm and seed")
    for c in payload["curves"]:
        points = c["points"]
        x = [q[0] for q in points if len(q) == 4]
        need(len(points) >= 2 and len(x) == len(points) and x == sorted(x) and x[0] >= 0
             and all(fraction(v) for q in points for v in q[1:]), f"curve {c['id']} s{c['seed']}")
    for i in ids:
        for k in (0, 1):
            rows = [h for h in payload["history"] if h["id"] == i and h["seed"] == k]
            need(len(rows) >= 2, f"history {i} s{k}")
    for h in payload["history"]:
        need(h["epoch"] > 0 and all(isinstance(h.get(k), (int, float)) for k in ("train", "val"))
             and fraction(h.get("ap")) and fraction(h.get("weak")), f"history row {h['id']} {h['epoch']}")
    primary = payload["primary"]
    need(all(signed(primary.get(k)) for k in ("low", "high", "apLow", "apHigh", "high4")), "primary bounds")
    need(isinstance(primary.get("draws"), int) and primary["draws"] >= 2000, "primary draws")
    need(isinstance(primary.get("valid"), int) and primary["valid"] >= 0.99 * max(1, primary["draws"]), "valid draws")
    need(len(primary.get("seeds", [])) == 2 and all(signed(v) for v in primary["seeds"]), "primary seeds")
    if not p:
        need(primary["low"] <= primary["high"] and primary["apLow"] <= primary["apHigh"], "bound order")
        difference = arms[payload["challenger"]]["weak50"] - arms["M0"]["weak50"]
        need(abs(difference - float(np.mean(primary["seeds"]))) < 1e-6, "arm difference differs from the seed deltas")
    for c in payload["contrasts"]:
        need(isinstance(c.get("name"), str) and all(signed(c.get(k)) for k in (
            "delta", "low", "high", "apDelta", "seed0", "seed1")), f"contrast {c.get('name')}")
        if not p:
            need(c["low"] <= c["high"], f"contrast {c['name']} bounds")
    for e in payload["examples"]:
        try:
            need(e["image"].startswith("iVBORw0KGgo"), f"{e['label']}: not a PNG")
            need(Image.open(io.BytesIO(base64.b64decode(e["image"]))).size == (256, 256), f"{e['label']}: size")
        except (ValueError, OSError, KeyError):
            p.append(f"{e.get('label')}: image does not decode")
        need(all(len(m) == 3 and -0.5 <= m[0] <= 255.5 and -0.5 <= m[1] <= 255.5 and m[2] in (
            "TP", "FP", "FN", "ignored") for m in e.get("marks", [None])), f"{e.get('label')}: marks")
    labels = [e.get("label") for e in payload["examples"]]
    need(len(labels) == len(set(labels)), "example labels are not unique")
    for j in payload["jobs"]:
        need(isinstance(j.get("job"), str) and all(j.get(k) is None or positive(j[k]) for k in (
            "gpuHours", "cpuHours", "idle", "minutes")), f"job {j.get('job')}")
    for c in payload["checks"]:
        need(all(isinstance(c.get(k), str) for k in ("name", "value", "detail")), f"check {c.get('name')}")
    need(len(json.dumps(payload)) <= 64_000_000, "summary larger than 64 MB")
    return p


def export(s: Settings) -> Path:
    """Build the whole handoff folder from the locked record; returns the folder.

    .. code-block:: python

        export(s)
    """
    lock = verify_lock(s)
    analysis = read_json(statistics_folder(s) / "analysis.json")
    if analysis["lock"] != lock["content_sha256"]:
        raise RuntimeError("the analysis belongs to another lock")
    folder = s.package
    for part in ("metadata", "tables", "examples"):
        shutil.rmtree(folder / part, ignore_errors=True)      # regenerated from the record below
        (folder / part).mkdir(parents=True)
    jobs = job_records(s)
    _, previews = build_examples(s, lock, folder / "examples")
    write_tables(s, lock, analysis, folder / "tables", jobs)
    write_metadata(s, folder / "metadata", jobs)
    payload = summary_payload(s, lock, analysis, previews, jobs)
    strict_json(folder / "round4_summary.json", payload)
    seal(folder, archive=False)
    write_receipt(s, "export", "export", [s.layout.root / "evaluation" / "statistics" / "analysis.json"],
                  {"folder": str(folder), "lock": lock["content_sha256"]})
    return folder


def mark_verified(s: Settings, folder: Path, recount: Mapping[str, Any]) -> dict[str, Any]:
    """Set ``verified`` only if the recount agrees and the contract is met; then checksums and the ZIP.

    .. code-block:: python

        mark_verified(s, folder, recount)["verified"]
    """
    path = folder / "round4_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    problems = check_contract(payload) + list(recount.get("problems", []))
    if payload["primary"]["low"] is None or payload["primary"]["high4"] is None:
        problems.append("a mandatory endpoint is unsupported")
    payload["verified"] = bool(recount.get("passed")) and not problems
    payload["notes"] = [n for n in payload["notes"] if not n.startswith(("Not verified", "Verified:"))]
    passed = "Verified: contract checked and the decision recounted independently."
    failed = "Not verified: " + "; ".join(problems or ["the recount did not agree"])
    payload["notes"].append(passed if payload["verified"] else failed)
    strict_json(path, payload)
    record = {"verified": payload["verified"], "problems": problems, "recount": dict(recount), "utc": utc()}
    write_json(folder / "metadata" / "verification.json", record)
    archive = seal(folder)
    return record | {"folder": str(folder), "zip": str(archive), "summary_bytes": path.stat().st_size}


def refresh_accounting(s: Settings) -> list[dict[str, Any]]:
    """Fill in the accounting that has settled since the export (read-only ``sacct``); checksums and ZIP follow.

    .. code-block:: python

        refresh_accounting(s)
    """
    folder = s.package
    path = folder / "round4_summary.json"
    jobs = job_records(s)
    if not path.is_file() or not jobs:
        return jobs
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["jobs"] = [{k: j.get(k) for k in ("job", "gpuHours", "cpuHours", "idle", "minutes")} for j in jobs]
    if all(j["minutes"] is not None for j in jobs):
        payload["notes"] = [n for n in payload["notes"] if not n.startswith("Job accounting of the final CPU job")]
    strict_json(path, payload)
    write_json(folder / "metadata" / "accounting.json", {"jobs": jobs, "utc": utc()})
    pd.json_normalize(jobs).to_csv(folder / "tables" / "resources.csv", index=False)
    seal(folder)
    return jobs
