"""The data package ``reports/sf-bragg-round6`` and its ZIP: summary, tables, figures, examples and provenance.

Everything comes from saved results under the lock. Paths inside the package are relative; checkpoints, proposals and
per-frame events stay on scratch and are listed in ``tables/scratch_index.csv``. The package is not ``verified`` until
the independent recount and the package checks pass.

.. code-block:: python

    folder = export(s, 6)
    mark_verified(s, folder, recount(s, folder, 6))["verified"]
"""

from __future__ import annotations

import fnmatch
import json
import os
import resource
import shutil
import subprocess
import time
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from bragg_spotiflow.config import code_revision, read_json, sha256_file
from bragg_spotiflow.data import disk_radius_px
from bragg_spotiflow.round4.accounting import utilization
from bragg_spotiflow.round4.export import clean, seal, strict_json
from bragg_spotiflow.round6 import budget as B
from bragg_spotiflow.round6 import figures as F
from bragg_spotiflow.round6 import plan as P
from bragg_spotiflow.round6 import scoring as S
from bragg_spotiflow.round6.examples import build_examples
from bragg_spotiflow.round6.fields import FIELDS
from bragg_spotiflow.round6.grids import coefficients, group_of, project
from bragg_spotiflow.round6.heatmaps import final_gradients, heatmap_study
from bragg_spotiflow.round6.lock import verify_lock
from bragg_spotiflow.round6.predict import checkpoint
from bragg_spotiflow.round6.settings import Settings, fit_name, receipt, utc, write_receipt
from bragg_spotiflow.round6.training import weighted_history
from bragg_spotiflow.train import decode_pool

SCHEMA = "spotiflow-round6-v1"
SYSTEMS = P.SYSTEMS
SPLITS = ("test", "validation")
SPACING = (1.0, 2.0, 3.0, 5.0, 10.0)
# Tables that every scored fit wrote for each split; the large ones are compressed.
SCORED = {"groups": "groups.csv.gz", "pair_stages": "pair_stages.csv", "site_stages": "site_stages.csv",
          "localization": "localization.csv", "brightness": "brightness.csv", "strata": "strata.csv",
          "curve": "curves.csv.gz", "families": "family_counts.csv.gz"}
DIAGNOSTICS = ("targets", "targets_by_stratum", "synthetic", "ideal_synthetic", "ideal_real", "resizing", "heatmaps",
               "gradients", "latency")
METHODS = {
    "MS4": "The Round 5 baseline B0: one U-Net, heatmap losses on the four native outputs (256, 128, 64, 32 pixels).",
    "MS16": "The same network and training with twelve more supervised outputs. A decoder feature map is resized and "
            "passed through the head of its own level, so no parameter is added.",
    "decoding": "Both systems are decoded alike from the 256 heatmap and the flow only: every local maximum, "
                "suppression below 2 px, subpixel shift by the flow. No threshold is applied before ranking.",
    "matching": "Ranked detections claim the nearest free accepted A8 center within 2 px, then at most one free "
                "unresolved center (ignored). The rest are false positives.",
    "primary endpoint": "Fraction of all A8 pairs 2.5 to 4 px apart whose two centers are both recovered by two "
                        "detections, each closer than half the separation, at 50 counted false positives per frame.",
    "interval": "95 % percentile interval of 2,000 draws that resample whole material families. It is conditional "
                "on the trained seeds and does not describe other seeds."}


def _csv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.10g",
                 compression={"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None)


def fits_of(lock: Mapping[str, Any]) -> list[tuple[str, int]]:
    """The locked fits as ``(system, seed)``."""
    return [(n, int(k)) for n, k in lock["content"]["fits"]]


# ---------------------------------------------------------------------------------------------------------------------
# Diagnostics that need the CPU job
# ---------------------------------------------------------------------------------------------------------------------


def diagnostics(s: Settings, lock: Mapping[str, Any], workers: int) -> None:
    """Heatmap statistics of the fixed validation frames and the gradients at the final weights.

    .. code-block:: python

        diagnostics(s, verify_lock(s), 6)
    """
    out, sha = s.layout.diagnostics, lock["content_sha256"]
    done = receipt(s, "diagnostics")
    if done is not None and done["record"]["lock"] == sha:
        return
    with decode_pool(workers) as pool:
        heatmap_study(s, fits_of(lock), pool).to_csv(out / "heatmaps.csv", index=False)
    final = final_gradients(s, lock["content"]["seeds"][:1], int(lock["content"]["epochs"]))
    pd.concat([pd.read_csv(out / "gradients_initial.csv"), final], ignore_index=True).to_csv(
        out / "gradients.csv", index=False)
    write_receipt(s, "diagnostics", "export", [out / "heatmaps.csv", out / "gradients.csv"], {"lock": sha})


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------


def endpoints(s: Settings, lock: Mapping[str, Any]) -> pd.DataFrame:
    """One row per fit, split and scope with the ranked endpoints at 50 counted FP per frame, for 2 px and 1 px.

    .. code-block:: python

        endpoints(s, lock).query("split == 'test' and scope == 'all'")[["system", "seed", "pair_primary"]]
    """
    main, rows = f"{s.r5['evaluation']['budget']:g}", []
    for system, seed in fits_of(lock):
        for split in SPLITS:
            folder = S.result_folder(s, system, seed, split)
            points, summary = read_json(folder / "points.json"), read_json(folder / "summary.json")
            scopes = {k: (v, 2.0) for k, v in points["scopes"].items()}
            for scope, (v, radius) in (scopes | {"all, 1 px": (summary["match_1px"], 1.0)}).items():
                rows.append({"system": system, "seed": seed, "split": split, "scope": scope.split(",")[0],
                             "match_radius_px": radius, "ap": v["ap"],
                             "irap": summary["ranked"]["irap"] if scope == "all" else np.nan, **v["budget"][main]})
    return pd.DataFrame(rows)


def transferred(s: Settings, lock: Mapping[str, Any]) -> pd.DataFrame:
    """Every frozen validation cutoff applied unchanged, pooled and per angle.

    .. code-block:: python

        transferred(s, lock)[["system", "seed", "split", "fp_per_frame", "outside_band"]]
    """
    low, high = s.r5["evaluation"]["fp_band"]
    rows = []
    for system, seed in fits_of(lock):
        for split in SPLITS:
            frozen = read_json(S.result_folder(s, system, seed, split) / "summary.json")["frozen"]
            for mark, op in frozen.items():
                for scope, v in {"all": op["summary"], **op["angles"]}.items():
                    rows.append({"system": system, "seed": seed, "split": split, "scope": scope,
                                 "validation_mark": float(mark), "cutoff": op["cutoff"], "outside_band":
                                 bool(scope == "all" and not low <= v["fp_per_frame"] <= high),
                                 **{k: x for k, x in v.items() if not isinstance(x, (dict, list))}})
    return pd.DataFrame(rows)


def learning_curves(s: Settings, lock: Mapping[str, Any]) -> pd.DataFrame:
    """Raw, weighted and grouped losses per epoch, with the panel metrics on the validation rows.

    .. code-block:: python

        learning_curves(s, lock).query("part == 'val'")[["system", "epoch", "reference"]]
    """
    parts = []
    for system, seed in fits_of(lock):
        folder = s.layout.fits / fit_name(system, seed)
        history = pd.read_csv(folder / "history.csv")
        table = weighted_history(history, coefficients(s.r6, system))
        extra = [c for c in history if c.startswith("val_") and c not in ("val_loss", "val_flow", "val_reference",
                                                                          "val_heatmap", "val_auxiliary")
                 and not c.startswith("val_raw_")]
        panel = history[["epoch", *extra]].rename(columns={c: c.replace("val_", "panel_") for c in extra})
        table = table.merge(panel.assign(part="val"), on=["epoch", "part"], how="left").merge(
            history[["epoch", "lr", "train_seconds_cumulative"]], on="epoch")
        origin = read_json(folder / "done.json").get("archived")
        parts.append(table.assign(system=system, seed=seed, origin="archived Round 5 B0" if origin else "Round 6"))
    return pd.concat(parts, ignore_index=True)


def localization_histogram(s: Settings, lock: Mapping[str, Any], bins: int = 40) -> pd.DataFrame:
    """Cumulative distances up to 2 px on the test sites that both systems of a seed find at 50 FP per frame.

    .. code-block:: python

        localization_histogram(s, lock).query("position == 'after'")["cumulative_fraction"].max()
    """
    edges, rows = np.linspace(0.0, float(s.r5["evaluation"]["match_radius_px"]), bins + 1), []
    for seed in lock["content"]["seeds"]:
        found = {}
        for system in SYSTEMS:
            folder = S.result_folder(s, system, seed, "test")
            d = pd.read_parquet(folder / "distances.parquet")
            cut = read_json(folder / "summary.json")["equal_fp_cutoff"]["threshold"]
            found[system] = d[d["logit"] >= cut].set_index("ref")
        common = found["MS4"].index.intersection(found["MS16"].index)
        for system, d in found.items():
            for when in ("before", "after"):
                value = np.sort(d.loc[common, when].to_numpy())
                count = np.searchsorted(value, edges[1:], side="right")
                rows += [{"system": system, "seed": seed, "position": when, "distance_px": e, "sites": len(common),
                          "cumulative_fraction": c / len(common) if len(common) else np.nan}
                         for e, c in zip(edges[1:], count, strict=True)]
    return pd.DataFrame(rows)


def routing(s: Settings) -> pd.DataFrame:
    """Every supervised output: its source level, group and the loss coefficients of both systems.

    .. code-block:: python

        routing(s).query("kind == 'extra'")["MS16"].sum()
    """
    native = s.r6["grids"]["native"]
    weights = {k: coefficients(s.r6, k) for k in SYSTEMS}
    source = {side: side for side in native} | {side: src for src, v in s.r6["grids"]["extra"].items() for side in v}
    return pd.DataFrame([{"side": side, "source": source[side], "group": group_of(side),
                          "kind": "native" if side in native else "extra",
                          **{k: w.get(side, 0.0) for k, w in weights.items()}}
                         for side in sorted(source, reverse=True)])


def projected(s: Settings) -> pd.DataFrame:
    """Separation of a pair in output pixels on every grid, by the coordinate rule of the targets.

    .. code-block:: python

        projected(s).query("side == 128 and separation_px == 3")["projected_px"]
    """
    rows = []
    for side in routing(s)["side"]:
        for d in SPACING:
            ends = project(np.array([[100.0, 100.0], [100.0, 100.0 + d]]), int(side)).reshape(-1, 2)
            rows.append({"side": int(side), "separation_px": d, "projected_px": float(np.hypot(*(ends[1] - ends[0])))})
    return pd.DataFrame(rows)


def efficiency(s: Settings, lock: Mapping[str, Any], cost: Mapping[str, Any]) -> pd.DataFrame:
    """Training price, memory and size per system. Archived fits keep the training time that Round 5 measured.

    .. code-block:: python

        efficiency(s, lock, timing)[["system", "training_minutes_per_fit"]]
    """
    rows = []
    for system in SYSTEMS:
        seconds, updates, new, sizes, parameters = [], [], 0, [], set()
        for name, seed in fits_of(lock):
            if name != system:
                continue
            folder = s.layout.fits / fit_name(name, seed)
            done, fit = read_json(folder / "done.json"), read_json(folder / "fit.json")
            seconds.append(float(done["train_seconds"]))
            updates.append(int(done["update"]))
            new += done.get("archived") is None
            parameters.add(int(fit["parameters"]))
            sizes.append(checkpoint(s, name, seed, int(lock["content"]["epochs"])).stat().st_size)
        if len(parameters) != 1:
            raise RuntimeError(f"{system} has several sizes: {parameters}")
        rows.append({"system": system, "parameters": parameters.pop(), "fits": len(seconds), "new_fits": new,
                     "training_minutes_per_fit": np.mean(seconds) / 60.0, "training_minutes_all_fits":
                     np.sum(seconds) / 60.0, "seconds_per_epoch": np.mean(seconds) / int(lock["content"]["epochs"]),
                     "update_ms": 1e3 * cost["update_seconds"][system], "update_ms_in_fits": 1e3 * np.sum(seconds)
                     / np.sum(updates), "data_wait_ms": 1e3 * cost["data_wait_seconds"][system],
                     "peak_gpu_gb": cost["peak_allocated_bytes"].get(system, np.nan) / 1e9,
                     "peak_gpu_reserved_gb": cost["peak_reserved_bytes"].get(system, np.nan) / 1e9,
                     "checkpoint_mb": np.mean(sizes) / 1e6})
    return pd.DataFrame(rows)


def jobs(s: Settings) -> dict[str, Any]:
    """The GPU balance and every job of the round; what Slurm cannot tell stays undefined with a reason.

    .. code-block:: python

        jobs(s)["gpu_hours_used"]
    """
    cap = B.cap_seconds(None, float(s.r6["resources"]["gpu_hours_ceiling"]))
    now, out = os.environ.get("SLURM_JOB_ID"), {"ceiling_gpu_hours": cap / 3600, "jobs": [], "reason": None}
    try:
        scheduler = B.Scheduler()
        b, rows = B.balance(s.layout.budget, cap, scheduler), scheduler.accounting()
    except B.BudgetError as err:
        return out | {"gpu_hours_used": None, "gpu_hours_left": None, "reason": str(err)}
    charged = {a["job"]: a for a in b["attempts"]}
    for r in rows:
        gpu = r["name"].startswith(B.JOB_NAME)
        a = charged.get(r["job"], {})
        out["jobs"].append({
            "job": r["job"], "name": r["name"], "state": r["state"] if r["job"] != now else "RUNNING while exported",
            "start": r["start"], "elapsed_hours": r["elapsed"] / 3600, "gpus": r["gpus"],
            "requested_hours": a.get("requested", np.nan) / 3600,
            "gpu_hours": a.get("charged", 0.0) / 3600 if gpu else 0.0, "cpu_thread_hours_allocated": np.nan if gpu else
            int(s.r6["resources"]["cpu_cpus"]) * r["elapsed"] / 3600,
            "gpu_idle_fraction": utilization(s.layout.logs / f"gpu_util_{r['job']}.csv")["idle_fraction"] if gpu
            else np.nan})
    return out | {"gpu_hours_used": b["charged"] / 3600, "gpu_hours_reserved": b["reserved"] / 3600,
                  "gpu_hours_left": b["left"] / 3600}


def unit_costs(s: Settings) -> pd.DataFrame:
    """Projected and measured seconds of every GPU unit from the plan and the unit log.

    .. code-block:: python

        unit_costs(s)[["unit", "projected_seconds", "actual_seconds"]]
    """
    frozen = P.frozen_plan(s)
    started, spent = {}, {}
    for line in (s.layout.logs / "units.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["state"] == "start":
            started[r["unit"]] = r["time"]
        elif r["unit"] in started:
            spent[r["unit"]] = spent.get(r["unit"], 0.0) + r["time"] - started.pop(r["unit"])
    known = {u["receipt"]: u for u in frozen["units"]}
    rows = [{"unit": u["unit"], "projected_seconds": u["seconds"], "actual_seconds": spent.get(name, np.nan)}
            for name, u in known.items()]
    rows += [{"unit": k, "projected_seconds": np.nan, "actual_seconds": v} for k, v in spent.items() if k not in known]
    return pd.DataFrame(rows)


def write_tables(s: Settings, lock: Mapping[str, Any], out: Path, accounting: Mapping[str, Any]) -> None:
    """All tables of the package.

    .. code-block:: python

        write_tables(s, lock, s.package / "tables", jobs(s))
    """
    for name, target in SCORED.items():
        _csv(pd.concat([pd.read_csv(S.result_folder(s, n, k, split) / f"{name}.csv").assign(
            system=n, seed=k, split=split) for n, k in fits_of(lock) for split in SPLITS], ignore_index=True),
            out / target)
    for name in ("effects", "paired_localization", "paired_pairs", "paired_sites", "paired_detections"):
        _csv(pd.read_csv(s.layout.statistics / f"{name}.csv"), out / f"{name}.csv")
    for name in DIAGNOSTICS:
        _csv(pd.read_csv(s.layout.diagnostics / f"{name}.csv"), out / f"{name}.csv")
    cost = read_json(s.layout.root / "timing.json")
    _csv(endpoints(s, lock), out / "endpoints.csv")
    _csv(transferred(s, lock), out / "transferred_cutoffs.csv")
    _csv(learning_curves(s, lock), out / "learning_curves.csv")
    _csv(localization_histogram(s, lock), out / "localization_histogram.csv")
    _csv(routing(s), out / "routing.csv")
    _csv(projected(s), out / "projected_spacing.csv")
    _csv(efficiency(s, lock, cost), out / "efficiency.csv")
    _csv(unit_costs(s), out / "gpu_units.csv")
    _csv(pd.DataFrame(accounting["jobs"], columns=[
        "job", "name", "state", "start", "elapsed_hours", "gpus", "requested_hours", "gpu_hours",
        "cpu_thread_hours_allocated", "gpu_idle_fraction"]), out / "jobs.csv")
    _csv(pd.DataFrame([{"alpha": a, "nominal_disk_diameter_px": 2.0 * disk_radius_px(a)} for a in s.r5["angles"]]),
         out / "disk_calibration.csv")
    checks = []
    for name in ("reuse.json", "reuse_gpu.json"):
        for seed, record in read_json(s.layout.root / name)["seeds"].items():
            checks += [{"device": record["device"], "seed": int(seed), "check": k, "passed": c["passed"],
                        "expected": json.dumps(c["expected"])[:200], "found": json.dumps(c["found"])[:200]}
                       for k, c in record["checks"].items()]
    _csv(pd.DataFrame(checks, columns=["device", "seed", "check", "passed", "expected", "found"]),
         out / "reuse_checks.csv")
    plan = read_json(s.layout.root / "forecast.json")
    _csv(pd.DataFrame(plan["options"]).assign(seeds=lambda d: d["seeds"].map(lambda v: " ".join(map(str, v)))),
         out / "schedule_options.csv")
    index = []
    for system, seed in fits_of(lock):
        paths = {"checkpoint": checkpoint(s, system, seed, int(lock["content"]["epochs"])),
                 **{f"proposals {k}": S.proposals_path(s, system, seed, k) for k in SPLITS},
                 **{f"events {k}": S.result_folder(s, system, seed, k) / "events.parquet" for k in SPLITS}}
        index += [{"system": system, "seed": seed, "kind": k, "path_below_run": str(p.relative_to(s.layout.root)),
                   "bytes": p.stat().st_size, "sha256": sha256_file(p)} for k, p in paths.items()]
    _csv(pd.DataFrame(index), out / "scratch_index.csv")


# ---------------------------------------------------------------------------------------------------------------------
# Summary and metadata
# ---------------------------------------------------------------------------------------------------------------------


def undefined(row: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """A JSON object whose undefined numbers are null and named with one reason.

    .. code-block:: python

        undefined({"low": float("nan")}, "no valid draw")     # {'low': None, 'undefined': {'low': 'no valid draw'}}
    """
    out = clean(row)
    missing = {k: reason for k, v in out.items() if v is None}
    return out | ({"undefined": missing} if missing else {})


def limitations(s: Settings, lock: Mapping[str, Any], accounting: Mapping[str, Any]) -> list[str]:
    """What the result does not show, in plain sentences.

    .. code-block:: python

        limitations(s, lock, jobs(s))[0]
    """
    content = lock["content"]
    out = [
        "The test split was studied in earlier rounds. This is a new comparison on it, not a first look.",
        f"Intervals describe the choice of material families given {len(content['seeds'])} trained seeds.",
        ("A false positive is a detection without an A8 center. It may be a real reflection that A8 leaves out, so "
         "bright false positives say nothing about their physical cause."),
        "The nominal disk diameter comes from the simulated semiangle and sampling. It is used for grouping only.",
        "All patterns are simulated. Performance on experimental data is not measured."]
    if not content["full_schedule"]:
        out.append(f"The schedule was shortened to {content['epochs']} epochs to fit the GPU budget. The result is "
                   "exploratory whatever it shows.")
    if content["archived_ms4_seeds"]:
        out.append(f"MS4 seeds {content['archived_ms4_seeds']} are the Round 5 B0 fits after the reuse checks. Their "
                   "training time was spent in Round 5 and is part of the method comparison, not of this round's GPU "
                   "hours.")
    if accounting["reason"]:
        out.append(f"The job accounting is incomplete: {accounting['reason']}")
    return out


def summary(s: Settings, lock: Mapping[str, Any], folder: Path, accounting: Mapping[str, Any],
            examples: Mapping[str, Any], figures: pd.DataFrame) -> dict[str, Any]:
    """The content of ``round6_summary.json``.

    .. code-block:: python

        summary(s, lock, s.package, jobs(s), examples, figures)["decision"]["verdict"]
    """
    analysis, content = read_json(s.layout.statistics / "analysis.json"), lock["content"]
    effect = pd.read_csv(s.layout.statistics / "effects.csv")
    value = effect[(effect["split"] == "test") & (effect["kind"] == "value")].set_index(["quantity", "system"])
    reason = "no eligible sites, pairs or draws in this scope, or the ranking never reaches the budget"
    estimates = {}
    for key, e in analysis["effects"].items():
        row = {"difference": e["delta"], "low": e["low"], "high": e["high"], "seeds": e["seeds"], "valid_draws":
               e["valid"], "draws": e["draws"]}
        for system in SYSTEMS:
            if (key, system) in value.index:
                v = value.loc[(key, system)]
                row |= {system: v["estimate"], f"{system}_low": v["low"], f"{system}_high": v["high"]}
        estimates[key] = undefined(row, reason)
    gain = analysis["effects"]["pair_primary@50"]
    plan = P.frozen_plan(s)
    spent = efficiency(s, lock, read_json(s.layout.root / "timing.json"))
    peak = max((v.get("host_peak_bytes") or 0 for v in map(read_json, (s.layout.budget / "observed").glob("*.json"))),
               default=0)
    return {
        "schema": SCHEMA, "run": s.r6["experiment_id"], "created_utc": utc(), "verified": False,
        "miniature": bool(s.r6.get("smoke")), "lock_sha256": lock["content_sha256"], "question": (
            "Does supervising twelve more heatmap grids recover more close Bragg pairs at the same false-positive "
            "cost?"), "methods": METHODS,
        "schedule": {"seeds": content["seeds"], "epochs": content["epochs"], "full_schedule": content["full_schedule"],
                     "role": plan["role"], "chosen_by": content["timing_rule"]},
        "baseline_reuse": {"archived_seeds": content["archived_ms4_seeds"], "source": "Round 5 B0",
                           "checks": "tables/reuse_checks.csv"},
        "decision": clean(analysis["decision"]) | {
            "rules": content["rules"], "primary_gain_percentage_points": undefined({
                "mean": 100 * gain["delta"], "low": 100 * gain["low"], "high": 100 * gain["high"]}, reason)},
        "estimates": estimates, "estimate_names": {
            "@50": "at 50 counted FP per frame of all frames",
            "@50_4": "at 50 counted FP per frame of the 4 mrad frames",
            "@recall": f"at the common overall recall {content['common_recall']:.4f} fixed on validation",
            "@cut": "at each model's cutoff frozen on validation"},
        "transferred_cutoff": clean(analysis["transferred_cutoff"]),
        "interval": analysis["interval"], "grids": {"MS4": list(coefficients(s.r6, "MS4")), "MS16": list(coefficients(
            s.r6, "MS16")), "resizing": plan["resizing"], "smoothing": s.r6["grids"]["smoothing"]},
        "efficiency": {"per_system": [undefined(r, "measured on a GPU only") for r in spent.to_dict("records")],
                       "allocation": undefined({k: v for k, v in accounting.items() if k not in ("jobs", "reason")},
                                               accounting["reason"] or "not settled"),
                       "jobs": [undefined(j, "does not apply to this job or is not settled") for j in
                                accounting["jobs"]],
                       "host_memory": undefined({"peak_gb": peak / 1e9 if peak else None},
                                                "the GPU job reported no peak of its memory group"),
                       "cpu_job": {"elapsed_hours_at_export": cpu_job(s)["elapsed_hours"], "cpu_hours_at_export":
                                   cpu_job(s)["cpu_hours"], "note": "measured while the job still runs"}},
        "examples": clean(examples), "limitations": limitations(s, lock, accounting),
        "tables": sorted(p.relative_to(folder).as_posix() for p in (folder / "tables").iterdir()),
        "figures": figures.to_dict("records")}


def cpu_job(s: Settings) -> dict[str, float]:
    """Hours since the CPU job started and the processor time of its processes so far.

    .. code-block:: python

        cpu_job(s)["cpu_hours"]
    """
    used = sum(sum(resource.getrusage(w)[:2]) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    log = s.layout.logs / "cpu_stages.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else []
    starts = [r["time"] for r in rows if r["stage"] == "test labels"]
    return {"elapsed_hours": (time.time() - starts[-1]) / 3600 if starts else 0.0, "cpu_hours": used / 3600}


def write_metadata(s: Settings, lock: Mapping[str, Any], out: Path, accounting: Mapping[str, Any]) -> None:
    """Resolved configuration, lock, protocol, plan, timing, checks and provenance of data, code and models.

    .. code-block:: python

        write_metadata(s, lock, s.package / "metadata", jobs(s))
    """
    out.mkdir(parents=True, exist_ok=True)
    for name in ("protocol.json", "plan.json", "forecast.json", "timing.json", "data_checks.json", "reuse.json",
                 "reuse_gpu.json"):
        shutil.copyfile(s.layout.root / name, out / name)
    shutil.copyfile(s.layout.diagnostics / "resizing.json", out / "resizing.json")
    strict_json(out / "lock.json", lock)
    strict_json(out / "resolved_config.json", {"round6": json.loads(json.dumps(s.r6)), "round5": s.r5, "round4": s.r4,
                                               "round3": s.r3, "v2": {k: v for k, v in s.v2.items() if k != "paths"}})
    strict_json(out / "accounting.json", {**accounting, "cpu_job": cpu_job(s), "utc": utc()})
    models = {}
    for system, seed in fits_of(lock):
        folder = s.layout.fits / fit_name(system, seed)
        fit, done = read_json(folder / "fit.json"), read_json(folder / "done.json")
        models[fit_name(system, seed)] = {
            "initialization": fit["init"], "archived": done.get("archived"), "signature": done["signature"],
            "updates": done["update"], "checkpoint": read_json(checkpoint(
                s, system, seed, int(lock["content"]["epochs"])).with_suffix(".json")),
            "data": fit["data"]}
    # Uncommitted changes are part of what ran.
    changes = subprocess.run(["git", "status", "--porcelain"], cwd=s.layout.project, capture_output=True, text=True)
    strict_json(out / "provenance.json", {
        "code": code_revision(s.layout.project), "uncommitted": changes.stdout.splitlines(), "models": models,
        "test_labels": read_json(s.layout.statistics / "test_labels.json"),
        "commands": {"all": "bash slurm/launch_round6.sh all --gpu-hours 4"}})


# ---------------------------------------------------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------------------------------------------------


def export(s: Settings, workers: int = 4) -> Path:
    """Build the whole package from the locked results; a previous one is replaced.

    .. code-block:: python

        export(s, 6)
    """
    lock = verify_lock(s)
    if read_json(s.layout.statistics / "analysis.json")["lock"] != lock["content_sha256"]:
        raise RuntimeError("the analysis belongs to another lock")
    folder = s.package
    for part in ("metadata", "tables", "figures", "examples"):
        shutil.rmtree(folder / part, ignore_errors=True)          # regenerated below from saved results
    folder.mkdir(parents=True, exist_ok=True)
    accounting = jobs(s)
    write_tables(s, lock, folder / "tables", accounting)
    figures = F.draw_all(folder, float(s.r5["evaluation"]["budget"]), s.r6["rules"])
    shutil.copyfile(s.layout.diagnostics / "target_preview.png", folder / "figures" / "targets_16.png")
    examples = build_examples(s, lock, folder / "examples")
    figures = pd.concat([figures, pd.DataFrame([{
        "file": "figures/targets_16.png", "title": "The sixteen targets of a training frame with the pairs each keeps",
        "sources": "tables/targets.csv"}, *examples.pop("figures")])], ignore_index=True)
    _csv(figures, folder / "tables" / "figures.csv")
    write_metadata(s, lock, folder / "metadata", accounting)
    strict_json(folder / "round6_summary.json", summary(s, lock, folder, accounting, examples, figures))
    write_receipt(s, "export", "export", [], {"folder": str(folder), "lock": lock["content_sha256"]})
    return folder


def describe(path: str, column: str) -> tuple[str, str] | None:
    """Unit and meaning of a table column: the first matching entry of the field dictionary.

    .. code-block:: python

        describe("tables/endpoints.csv", "ap")[0]       # 'fraction'
    """
    for file, pattern, unit, meaning in FIELDS:
        if fnmatch.fnmatchcase(path, file) and fnmatch.fnmatchcase(column, pattern):
            return unit, meaning
    return None


def write_index(folder: Path) -> list[str]:
    """``FIELDS.csv`` and ``inventory.csv``; returns the table columns without a description.

    .. code-block:: python

        write_index(folder)      # []
    """
    rows, missing = [], []
    for path in sorted([*(folder / "tables").glob("*.csv*"), *(folder / "examples").glob("*.csv*")]):
        name = path.relative_to(folder).as_posix()
        for column in pd.read_csv(path, nrows=0).columns:
            found = describe(name, column)
            if found is None:
                missing.append(f"{name}: {column}")
            else:
                rows.append({"file": name, "field": column, "unit": found[0], "meaning": found[1]})
    _csv(pd.DataFrame(rows), folder / "FIELDS.csv")
    files = [p for p in sorted(folder.rglob("*")) if p.is_file() and p.name not in ("inventory.csv", "SHA256SUMS")]
    _csv(pd.DataFrame([{"path": p.relative_to(folder).as_posix(), "bytes": p.stat().st_size} for p in files]),
         folder / "inventory.csv")
    return missing


def nulls(value: Any, path: str = "") -> list[str]:
    """Places in a JSON value that are null without a reason beside them.

    .. code-block:: python

        nulls({"low": None})      # ['/low']
    """
    if isinstance(value, Mapping):
        known = value.get("undefined", {}) if isinstance(value.get("undefined", {}), Mapping) else {}
        return [p for k, v in value.items() for p in ([f"{path}/{k}"] if v is None and k not in known
                                                      else nulls(v, f"{path}/{k}"))]
    if isinstance(value, list):
        return [p for k, v in enumerate(value) for p in ([f"{path}/{k}"] if v is None else nulls(v, f"{path}/{k}"))]
    return []


def check_package(folder: Path) -> list[str]:
    """Problems of the written package: strict JSON, required parts, links, figures and example arrays.

    .. code-block:: python

        check_package(s.package)        # []
    """
    problems: list[str] = []

    def reject(value: str) -> None:
        raise ValueError(f"{value} in JSON")

    for path in [folder / "round6_summary.json", *sorted((folder / "metadata").glob("*.json"))]:
        try:
            json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
        except ValueError as err:
            problems.append(f"{path.name}: {err}")
    payload = json.loads((folder / "round6_summary.json").read_text(encoding="utf-8"))
    needed = ("schema", "run", "lock_sha256", "methods", "schedule", "baseline_reuse", "decision", "estimates",
              "transferred_cutoff", "efficiency", "examples", "limitations", "tables", "figures")
    problems += [f"the summary has no {k}" for k in needed if not payload.get(k)]
    if payload.get("schema") != SCHEMA:
        problems.append("wrong schema")
    problems += [f"null without a reason: {p}" for p in nulls(payload)]
    problems += [f"missing table {t}" for t in payload["tables"] if not (folder / t).is_file()]
    listed = {f["file"] for f in payload["figures"]}
    for f in payload["figures"]:
        for source in f["sources"].split("; "):
            if not (folder / source).is_file() and not (folder / "examples" / source).is_file():
                problems.append(f"{f['file']}: its source {source} is missing")
    present = {p.relative_to(folder).as_posix() for p in (folder / "figures").iterdir()}
    problems += [f"figure list and folder differ: {p}" for p in sorted(listed ^ present)]
    planes, progress = (pd.read_csv(folder / "examples" / f"{n}.csv") for n in ("planes", "progress"))
    images = [*(folder / f for f in listed & present), *(folder / "examples" / p for p in pd.concat(
        [planes["png"], progress["png"].dropna()]))]
    for path in images:
        try:
            with Image.open(path) as image:
                image.load()
                if "examples" in path.parts and (image.size != (256, 256) or image.mode != "L"):
                    problems.append(f"{path.name}: not a 256 x 256 gray image")
        except OSError:
            problems.append(f"{path.name}: does not open")
    for name in planes["arrays"].unique():
        with np.load(folder / "examples" / name) as z:
            system = next((k for k in SYSTEMS if name.endswith(f"_{k}.npz")), None)
            count = sum(k.startswith("logits_" if system else "target_") for k in z.files)
            if count != (4 if system == "MS4" else 16):
                problems.append(f"{name}: {count} maps")
            if not all(np.isfinite(z[k]).all() for k in z.files):
                problems.append(f"{name}: non-finite values")
    return problems


def check_archive(folder: Path) -> list[str]:
    """Problems of the checksums and the ZIP (CRC, and the same files as the folder).

    .. code-block:: python

        check_archive(s.package)        # []
    """
    problems = []
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256_file(folder / name) != digest:
            problems.append(f"checksum of {name}")
    with zipfile.ZipFile(folder.with_suffix(".zip")) as z:
        if z.testzip() is not None:
            problems.append("the ZIP is corrupt")
        inside = {n.split("/", 1)[1] for n in z.namelist()}
    outside = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if inside != outside:
        problems.append(f"the ZIP and the folder differ: {sorted(inside ^ outside)[:5]}")
    return problems


def mark_verified(s: Settings, folder: Path, recounted: Mapping[str, Any]) -> dict[str, Any]:
    """Set ``verified`` only if the recount agrees, every unit exists and the package checks pass; then seal it.

    .. code-block:: python

        mark_verified(s, folder, recount(s, folder))["verified"]
    """
    lock = verify_lock(s)
    problems = list(recounted["problems"]) + check_package(folder)
    needed = [*("data", "targets", "resizing", "reuse", "reuse_gpu", "gradients-initial", "timing", "plan", "latency",
                "lock", "gpu-complete", "analysis", "diagnostics"),
              *(f"{kind}-{fit_name(n, k)}" for n, k in fits_of(lock) for kind in ("fit", "maps")),
              *(f"{kind}-{fit_name(n, k)}-{split}" for n, k in fits_of(lock) for split in SPLITS
                for kind in ("proposals", "scored"))]
    problems += [f"mandatory unit {u} is missing" for u in needed if receipt(s, u) is None]
    problems += [f"field without a description: {m}" for m in write_index(folder)]
    path = folder / "round6_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    record = {"verified": bool(recounted["passed"]) and not problems, "problems": problems, "utc": utc(),
              "recount": dict(recounted)}
    payload["verified"] = record["verified"]
    payload["verification"] = {"passed": record["verified"], "problems": problems, "utc": record["utc"],
                               "comparisons_checked": recounted["checked"], "record": "metadata/verification.json"}
    strict_json(path, payload)
    strict_json(folder / "metadata" / "verification.json", record)
    write_index(folder)
    archive = seal(folder)
    late = check_archive(folder)
    if late:
        raise RuntimeError("the sealed package does not verify: " + "; ".join(late))
    return record | {"folder": str(folder), "zip": str(archive), "zip_bytes": archive.stat().st_size}


__all__: Sequence[str] = ["check_archive", "check_package", "diagnostics", "export", "mark_verified"]
