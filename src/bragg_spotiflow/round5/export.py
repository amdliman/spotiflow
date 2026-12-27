"""The portable data package: ``round5_summary.json``, tidy tables, metadata, examples, inventory and checksums.

No figures beyond the unmarked previews and no narrative. Every value comes from the locked evaluation, the audits,
the fits and the job logs. Undefined numbers are ``null`` with a reason. ``verified`` becomes true only after the
independent recount and the checks of the package itself.

.. code-block:: python

    folder = export(s, workers=8)                    # reports/<experiment_id>/
    mark_verified(s, folder, recount(s, folder))["verified"]
"""

from __future__ import annotations

import fnmatch
import gzip
import json
import shutil
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.prepare import environment_report
from bragg_spotiflow.round4.accounting import job_records
from bragg_spotiflow.round4.export import clean, seal, strict_json
from bragg_spotiflow.round5 import accounting, decisions
from bragg_spotiflow.round5 import scoring as SC
from bragg_spotiflow.round5.evaluate import historical_seeds, scored_files, statistics_folder
from bragg_spotiflow.round5.examples import build_examples
from bragg_spotiflow.round5.fields import FIELDS
from bragg_spotiflow.round5.lock import verify_lock
from bragg_spotiflow.round5.settings import Settings, detector_spec, fit_name, receipt, utc, write_receipt

SCHEMA = "spotiflow-round5-v1"
QUESTIONS = {
    "A": "Do narrower Gaussian targets (0.75 px, or adapted to the spacing) recover more close pairs than 1 px?",
    "B": "Does an extra penalty on bright false positives lower them at equal recall, beyond an equal random penalty?",
    "C2": "Does attention between candidates rank weak sites better than an independent head and than no head?",
    "D": "Do two components that both qualified add up?",
    "TTA": "What does averaging eight views of the frozen baseline change? (descriptive)"}
LIMITATIONS = (
    "All detectors train 4 epochs, half of the brief's plan, to stay within 5 GPU-hours; the penalty acts in two.",
    "Two training seeds; intervals describe families of the test split, not training or selection uncertainty.",
    "A8 labels are derived from simulated potentials; nothing here is evidence for experimental data.",
    "The detectors train on 598 of 665 families, so they are not directly comparable with E4 or M7 of earlier rounds.",
    "The candidate heads were fitted on proposals of 67 families that their detectors never saw.",
    "Two-map protection of the penalty uses training labels only; it is not a property of the test scores.",
    "Subgroups, controls, TTA, the lattice audit and the combination are exploratory.",
    "All eight views cover every scored pixel; positions.csv compares the candidates near the edge of the grid.",
    "Every stack has its own simulation seed; that dataMeas and dataPots share a realization is not recorded.",
    "The accounting of the CPU job is complete only after the launcher's status command ran once it had ended.")


def _csv(table: pd.DataFrame, path: Path) -> None:
    """Write a table; ``.gz`` names are compressed reproducibly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    how: Any = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    table.to_csv(path, index=False, compression=how, float_format="%.10g")


def _all(s: Settings, lock: Mapping[str, Any]) -> list[tuple[str, int, str]]:
    """Every scored ``(system, seed, split)``."""
    return [(n, int(k), "validation") for n, k in decisions.systems(s, "validation") + historical_seeds(s)] + [
        (n, int(k), "test") for n, k in lock["content"]["systems"]]


def _gather(s: Settings, listed: Sequence[tuple[str, int, str]], name: str,
            change: Callable[[pd.DataFrame], pd.DataFrame] = lambda t: t) -> pd.DataFrame:
    """One result table of every system with ``system, seed, split`` in front."""
    parts = []
    for system, seed, split in listed:
        path = SC.result_folder(s, system, seed, split) / name
        if path.is_file():
            table = change(pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path))
            keys = pd.DataFrame({"system": system, "seed": seed, "split": split}, index=table.index)
            parts.append(pd.concat([keys, table], axis=1))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def endpoint_rows(s: Settings, listed: Sequence[tuple[str, int, str]]) -> pd.DataFrame:
    """Ranked, matched-recall and frozen-cutoff endpoints of every system, seed, split and angle scope.

    .. code-block:: python

        endpoint_rows(s, listed).query("split == 'test' and scope == 'all'")[["system", "seed", "ap", "weak_at_50"]]
    """
    main = f"{s.r5['evaluation']['budget']:g}"
    rows = []
    for system, seed, split in listed:
        points = SC.points(s, system, seed, split)
        summary = read_json(SC.result_folder(s, system, seed, split) / "summary.json")
        for scope, p in points["scopes"].items():
            at, matched = p["budget"][main], summary["matched_recall"]["scopes"][scope]
            row = {"system": system, "seed": seed, "split": split, "scope": scope, "frames": p["frames"],
                   "ap": p["ap"], **{f"{k}_at_{main}": v for k, v in at.items() if k != "supported"},
                   f"supported_at_{main}": at["supported"], **{f"{k}_total": v for k, v in p["totals"].items()
                                                              if not k.endswith("fp")},
                   "matched_recall_target": summary["matched_recall"]["target"],
                   **{f"{k}_at_matched_recall": v for k, v in matched.items() if k != "supported"}}
            if scope == "all":
                strict = summary["match_1px"]
                row |= {"irap": summary["ranked"]["irap"], "ap_1px": strict["ap"],
                        f"weak_at_{main}_1px": strict["budget"][main]["weak"],
                        f"pair_primary_at_{main}_1px": strict["budget"][main]["pair_primary"]}
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_rows(s: Settings, listed: Sequence[tuple[str, int, str]]) -> pd.DataFrame:
    """Validation cutoffs, the rates they realize, and whether the main one stays inside the band.

    .. code-block:: python

        threshold_rows(s, listed).query("split == 'test' and fp_mark == 50")["fp_per_frame"]
    """
    low, high = map(float, s.r5["evaluation"]["fp_band"])
    rows = []
    for system, seed, split in listed:
        summary = read_json(SC.result_folder(s, system, seed, split) / "summary.json")
        for mark, op in summary["frozen"].items():
            for scope, values in (("all", op["summary"]), *op["angles"].items()):
                fp = values["fp_per_frame"]
                rows.append({"system": system, "seed": seed, "split": split, "scope": scope, "fp_mark": float(mark),
                             "cutoff": op["cutoff"], **values,
                             "outside_band": bool(not low <= fp <= high) if scope == "all" and float(mark) == float(
                                 s.r5["evaluation"]["budget"]) else None})
    return pd.DataFrame(rows)


def write_tables(s: Settings, lock: Mapping[str, Any], folder: Path, jobs: list[dict[str, Any]]) -> None:
    """All tidy tables; every rate comes with its counts.

    .. code-block:: python

        write_tables(s, verify_lock(s), out / "tables", job_records(s))
    """
    listed, root = _all(s, lock), s.layout

    def save(table: pd.DataFrame, name: str) -> None:
        _csv(table, folder / name)

    def many(paths: Sequence[Path], key: str = "") -> pd.DataFrame:
        parts = [pd.read_csv(p) if not key else pd.read_csv(p).assign(**{key: p.stem}) for p in sorted(paths)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    fits = [pd.read_csv(p).assign(detector=p.parent.name.rsplit("-s", 1)[0], seed=int(p.parent.name.rsplit("-s", 1)[1]))
            for p in sorted(root.fits.glob("*/history.csv"))]
    save(pd.concat(fits, ignore_index=True), "training_history.csv")
    save(many(list(root.heads.glob("*_history.csv"))), "ranker_history.csv")
    save(endpoint_rows(s, listed), "endpoints.csv")
    save(threshold_rows(s, listed), "thresholds.csv")
    save(_gather(s, listed, "points.csv"), "operating_points.csv.gz")
    save(_gather(s, listed, "curve.csv"), "curves.csv.gz")
    save(_gather(s, listed, "families.csv", lambda t: t[t["scope"].astype(str) == "all"]), "family_counts.csv.gz")
    for source, name in (("strata.csv", "subgroups.csv"), ("stages.csv", "loss_stages.csv"),
                         ("pairs.csv", "close_pairs.csv"), ("pairs_fine.csv", "close_pairs_fine.csv.gz"),
                         ("brightness.csv", "brightness.csv"), ("errors.csv", "error_classes.csv.gz"),
                         ("rescoring.csv", "rescoring_changes.csv"), ("subsets.csv", "lattice_subsets.csv"),
                         ("positions.csv", "positions.csv")):
        save(_gather(s, listed, source), name)
    test = [x for x in listed if x[2] == "test"]
    save(_gather(s, test, "frames.parquet", lambda t: t[["frame", "alpha_mrad", "family", "detections", "tp", "fp",
                                                        "ignored", "n_ref", "weak_n", "weak_tp", "pair_n", "pair_both",
                                                        "duplicate", "near_duplicate"]]), "frame_counts.csv.gz")
    for name in ("contrasts.csv", "common_sites.csv", "common_recall_sites.csv", "transitions.csv", "lattice.csv"):
        save(pd.read_csv(statistics_folder(s) / name), name)
    save(pd.read_csv(statistics_folder(s) / "coverage.csv"), "candidate_coverage.csv.gz")
    for path in sorted([*root.audit.glob("*.csv"), *root.stability.glob("*.csv"), *root.measure.glob("*.csv")]):
        # The per-frame coverage of the panel is long; the rest are small summaries.
        prefix = {"stability": "stability_", "measure": "measure_"}.get(path.parent.name, "audit_")
        save(pd.read_csv(path), f"{prefix}{path.stem}.csv" + (".gz" if path.stem == "gate_coverage" else ""))
    save(pd.DataFrame(accounting.forecast(s)["units"]).astype({"receipts": str, "after": str}), "forecast_units.csv")
    units = [json.loads(line) for line in (root.logs / "units.jsonl").read_text().splitlines()]
    save(pd.json_normalize(units), "gpu_units_log.csv")
    save(pd.json_normalize(jobs), "jobs.csv")
    save(pd.DataFrame(scored_files(s, lock)), "scratch_index.csv")


def write_metadata(s: Settings, lock: Mapping[str, Any], folder: Path, jobs: list[dict[str, Any]],
                   examples: Mapping[str, Any]) -> None:
    """Resolved settings, decisions, lock, fingerprints, checkpoint ancestry, forecast, accounting and environment.

    .. code-block:: python

        write_metadata(s, lock, out / "metadata", jobs, examples)
    """
    folder.mkdir(parents=True, exist_ok=True)
    for source in (s.layout.protocol_path, s.layout.lock_path, s.layout.split_path, s.layout.root / "data_checks.json",
                   s.layout.root / "calibration.json", s.layout.measure / "kernels.json",
                   s.layout.stability / "stability.json", s.layout.audit / "gate.json",
                   statistics_folder(s) / "analysis.json", statistics_folder(s) / "test_labels.json",
                   *sorted(s.layout.decisions.glob("*.json")), *sorted(s.layout.heads.glob("R3x-*.json"))):
        name = f"decision_{source.name}" if source.parent == s.layout.decisions else source.name
        shutil.copyfile(source, folder / name)
    write_json(folder / "resolved_config.json", {"round5": s.r5, "v2": s.v2, "round3": s.r3})
    write_json(folder / "environment.json", environment_report(s.v2))
    ancestry = {}
    for path in sorted(s.layout.fits.glob("*/fit.json")):
        fit = read_json(path)
        ancestry[path.parent.name] = {k: fit[k] for k in ("spec", "signature", "init", "updates_per_epoch", "epochs",
                                                          "first_update", "started_from_sha256", "parameters")} | {
            "checkpoints": {p.stem: read_json(p) for p in sorted((path.parent / "epochs").glob("*.json"))},
            "orders": read_json(path.parent / "done.json")["orders"],
            "starts": [json.loads(line) for line in (path.parent / "starts.jsonl").read_text().splitlines()]}
    write_json(folder / "checkpoints.json", ancestry)
    write_json(folder / "receipts.json", {p.stem: read_json(p) for p in sorted(s.layout.stages.glob("*.json"))})
    write_json(folder / "forecast.json", accounting.forecast(s) | {"detector_epochs": accounting.detector_epochs(s)})
    write_json(folder / "accounting.json", {"jobs": jobs, "utc": utc()})
    write_json(folder / "examples.json", dict(examples))
    for name in ("jobs.jsonl", "units.jsonl", "cpu_stages.jsonl"):
        if (s.layout.logs / name).is_file():
            shutil.copyfile(s.layout.logs / name, folder / name)
    for path in sorted(s.layout.logs.glob("gpu_util_*.csv")):
        shutil.copyfile(path, folder / path.name)


# ---------------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------------


def with_reasons(row: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """A JSON row whose undefined numbers are null and named in ``undefined`` with one reason.

    .. code-block:: python

        with_reasons({"weak": float("nan")}, "not reached")     # {'weak': None, 'undefined': {'weak': 'not reached'}}
    """
    out = clean(row)
    missing = {k: reason for k, v in out.items() if v is None}
    return out | ({"undefined": missing} if missing else {})


def modules(s: Settings) -> list[dict[str, Any]]:
    """Every part of the plan, whether it ran, and why not.

    .. code-block:: python

        [m["module"] for m in modules(s) if not m["performed"]]
    """
    width, gate, penalty, combined = (decisions.decision(s, k) for k in ("width", "gate", "penalty", "combination"))
    failed = [f"{k} = {c['value']:.4g} (limit {c['limit']:g})" for k, c in gate["conditions"].items()
              if not c["passed"]]
    rows = [("S0 audits", True, ""), ("B0 seeds 0 and 1", True, ""), ("A1 and A2, seed 0", True, ""),
            ("second seed of the selected width", bool(width["selected"]), width["reason"]),
            ("B1 and Bperm, both seeds", penalty["runs"], "; ".join([str(penalty["reason"]), *failed])),
            ("candidate heads R1, R2, R3 with R3x and R3self", True, ""), ("TTA, both seeds", True, ""),
            ("combination D", bool(combined["kind"]), combined["reason"])]
    old = {f"{n}-s{k}" for n, k in historical_seeds(s)}
    absent = [f"{n}-s{k}" for n in SC.HISTORICAL for k in s.r5["seeds"] if f"{n}-s{k}" not in old]
    rows.append(("historical M0 and M7 on validation", not absent, f"no saved maxima: {', '.join(absent)}"))
    return [{"module": n, "performed": bool(ok), "reason": None if ok else why} for n, ok, why in rows]


def arms(s: Settings, lock: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every detector and head with its variant, parent, epoch, seeds, size and whether it reached test."""
    tested = {(n, int(k)) for n, k in lock["content"]["systems"]}
    out = []
    epochs = int(s.r5["schedule"]["epochs"])
    for path in sorted(s.layout.fits.glob("*/fit.json")):
        fit = read_json(path)
        spec, key = detector_spec(s, fit["name"]), (fit["name"], int(fit["seed"]))
        out.append({"id": fit["name"], "seed": key[1], "kind": "detector", "target_width": spec["width"],
                    "penalty": spec["penalty"], "parent": spec["parent"],
                    "parent_epoch": int(s.r5["schedule"]["branch_epoch"]) if spec["parent"] else None,
                    "checkpoint_epoch": epochs, "parameters": fit["parameters"], "evaluated_on_test": key in tested})
    for path in sorted(s.layout.stages.glob("heads-*.json")):
        detector, seed = path.stem.removeprefix("heads-").rsplit("-s", 1)
        for kind, size in read_json(path)["record"]["parameters"].items():
            key = (f"{detector}.{kind}", int(seed))
            out.append({"id": key[0], "seed": key[1], "kind": "candidate head", "parent": detector,
                        "parent_epoch": epochs, "checkpoint_epoch": int(s.r5["heads"]["epochs"]), "parameters": size,
                        "evaluated_on_test": key in tested})
    return out


def questions(s: Settings, analysis: Mapping[str, Any]) -> dict[str, Any]:
    """One machine-readable decision per question with the contrasts that led to it.

    .. code-block:: python

        questions(s, analysis)["C2"]["verdict"]
    """
    out = {}
    for name, text in QUESTIONS.items():
        verdict = analysis["verdicts"].get(name, {"verdict": "descriptive only", "reason": "no decision was planned"})
        effects = []
        for contrast, values in analysis["contrasts"].items():
            row = next(c for c in analysis["comparisons"] if c["name"] == contrast)
            if row["question"] == name:
                effects += [with_reasons({"contrast": contrast, "role": row["role"], "metric": k, **{
                    f: v[f] for f in ("delta", "low", "high", "seeds", "first", "second", "valid", "draws")}},
                                         "the endpoint is not reached, or its denominator is zero")
                            for k, v in values.items() if k != "weak@50_4"]
                effects.append({"contrast": contrast, "role": "alert", "metric": "weak recall at 4 mrad",
                                **clean(analysis["alerts_4mrad"][contrast])})
        out[name] = {"question": text, "verdict": verdict["verdict"], "reason": verdict.get("reason"),
                     "system": verdict.get("system"), "contrasts": clean(verdict.get("contrasts", {})),
                     "effects": effects, "evidence": ["tables/contrasts.csv", "tables/endpoints.csv",
                                                      "metadata/analysis.json"]}
    return out


def summary(s: Settings, lock: Mapping[str, Any], folder: Path, jobs: list[dict[str, Any]],
            examples: Mapping[str, Any]) -> dict[str, Any]:
    """The entry point of the package; ``verified`` stays false until :func:`mark_verified`.

    .. code-block:: python

        summary(s, lock, folder, jobs, examples)["questions"]["A"]["verdict"]
    """
    analysis = read_json(statistics_folder(s) / "analysis.json") | {"comparisons": lock["content"]["comparisons"]}
    split = read_json(s.layout.root / "data_checks.json")
    main = f"{s.r5['evaluation']['budget']:g}"
    table = endpoint_rows(s, _all(s, lock))
    keep = ["system", "seed", "split", "scope", "frames", "ap", "irap", f"weak_at_{main}", f"all_at_{main}",
            f"pair_primary_at_{main}", f"strong_quarter_at_{main}", f"visible_at_{main}", f"bright_fp_at_{main}",
            "bright_fp_at_matched_recall", "bright_ref_at_matched_recall", "all_total", "weak_total",
            "pair_primary_total", "strong_quarter_total", "bright_ref_total", "visible_total"]
    epochs = int(s.r5["schedule"]["epochs"])
    results = []
    for r in table[table["scope"].isin(["all", "4"])][keep].to_dict("records"):
        if r["scope"] != "all":
            r.pop("irap")
        mode = SC.parse(r["system"])[1]
        results.append(with_reasons(r, "not reached, or zero denominator") | {
            "score": {"": "detector logit", "tta": "mean logit of eight views"}.get(mode, f"head {mode}"),
            "checkpoint_epoch": None if SC.parse(r["system"])[0] in SC.HISTORICAL else epochs,
            "threshold": f"none (ranked, {main} counted FP per frame)", "budget_fp_per_frame": float(main)})
    drift = threshold_rows(s, _all(s, lock))
    drift = drift[(drift["scope"] == "all") & (drift["fp_mark"] == float(main))]
    shown = ["system", "seed", "split", "cutoff", "fp_per_frame", "outside_band", "precision", "recall", "weak_recall",
             "pair"]
    points = [with_reasons(r, "undefined at this cutoff") | {"threshold": "validation cutoff at the budget"}
              for r in drift[shown].to_dict("records")]
    forecast = accounting.forecast(s)
    index = []
    for path in sorted([*(folder / "tables").glob("*.csv*"), *(folder / "examples").glob("*.csv*")]):
        index.append({"path": path.relative_to(folder).as_posix(), "rows": len(pd.read_csv(path)) if path.stat().st_size
                      > 5 else 0, "bytes": path.stat().st_size})
    gate = decisions.decision(s, "gate")
    return clean({
        "schema": SCHEMA, "run": f"{s.r5['experiment_id']}-{lock['content_sha256'][:12]}", "created_utc": utc(),
        "verified": False, "verification": None, "lock_sha256": lock["content_sha256"],
        "conventions": {"fractions": "all shares are fractions of 1", "differences": "first minus second system",
                        "reductions": "1 - first / second, positive = fewer", "scope": "'all' or the angle in mrad",
                        "undefined": "null, with the reason in 'undefined' or 'reason'",
                        "pixels": "native 256 x 256 grid; row 0 is the top row; positions are pixel centers"},
        "questions": questions(s, analysis),
        "decisions": {"gate": {k: gate[k] for k in ("passed", "conditions", "cutoff", "fp_per_frame", "frames")},
                      "penalty": decisions.decision(s, "penalty"), "width": decisions.decision(s, "width"),
                      "recall_target": decisions.decision(s, "recall_target"),
                      "combination": decisions.decision(s, "combination")},
        "protocol": {"schedule": s.r5["schedule"], "seeds": s.r5["seeds"], "evaluation": s.r5["evaluation"],
                     "rules": s.r5["rules"], "penalty": s.r5["penalty"], "notes": read_json(
                         s.layout.protocol_path)["notes"]},
        "train_partition": split["inner_split"], "splits": split["split"],
        "arms": arms(s, lock), "modules": modules(s), "comparisons": lock["content"]["comparisons"],
        "results": results, "operating_points": points,
        "costs": {"jobs": jobs, "detector_epochs": accounting.detector_epochs(s),
                  "gpu_hours_ledger": accounting.used_seconds(s) / 3600.0,
                  **{k: forecast[k] for k in forecast if k.endswith("gpu_hours")}},
        "limitations": LIMITATIONS,
        "examples": dict(examples) | {"index": "examples/index.csv", "planes": "examples/planes.csv"},
        "tables": index, "fields": "FIELDS.csv", "inventory": "inventory.csv"})


# ---------------------------------------------------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------------------------------------------------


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
    """``FIELDS.csv`` and ``inventory.csv``; returns table columns without a description.

    .. code-block:: python

        write_index(folder)      # []
    """
    rows, missing = [], []
    for path in sorted(folder.rglob("*.csv*")):
        name = path.relative_to(folder).as_posix()
        if name.startswith(("tables/", "examples/")) and path.stat().st_size > 1:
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


def export(s: Settings, workers: int = 4) -> Path:
    """Build the whole package from the locked record; the previous one is replaced.

    .. code-block:: python

        export(s)
    """
    lock = verify_lock(s)
    if read_json(statistics_folder(s) / "analysis.json")["lock"] != lock["content_sha256"]:
        raise RuntimeError("the analysis belongs to another lock")
    folder = s.package
    for part in ("metadata", "tables", "examples"):
        shutil.rmtree(folder / part, ignore_errors=True)          # regenerated from the record below
    folder.mkdir(parents=True, exist_ok=True)
    jobs = job_records(s)
    examples = build_examples(s, lock, folder / "examples")
    write_tables(s, lock, folder / "tables", jobs)
    write_metadata(s, lock, folder / "metadata", jobs, examples)
    strict_json(folder / "round5_summary.json", summary(s, lock, folder, jobs, examples))
    write_receipt(s, "export", "export", [], {"folder": str(folder), "lock": lock["content_sha256"]})
    return folder


def check_package(folder: Path) -> list[str]:
    """Problems of the written package: strict JSON, required parts, links, previews, planes and null reasons.

    .. code-block:: python

        check_package(s.package)        # []
    """
    problems: list[str] = []

    def reject(value: str) -> None:
        raise ValueError(f"{value} in JSON")

    payload = json.loads((folder / "round5_summary.json").read_text(encoding="utf-8"), parse_constant=reject)
    needed = ("schema", "run", "lock_sha256", "questions", "decisions", "protocol", "train_partition", "arms",
              "modules", "comparisons", "results", "operating_points", "costs", "limitations", "examples", "tables")
    problems += [f"summary has no {k}" for k in needed if not payload.get(k)]
    if payload.get("schema") != SCHEMA:
        problems.append("wrong schema")
    asked = payload["questions"]
    problems += [f"question {q} has no verdict" for q in QUESTIONS if not asked.get(q, {}).get("verdict")]
    for m in payload["modules"]:
        if not m["performed"] and not m["reason"]:
            problems.append(f"{m['module']} was skipped without a reason")
    for r in payload["results"] + payload["operating_points"]:
        absent = [k for k, v in r.items() if v is None and k not in r.get("undefined", {}) and k != "checkpoint_epoch"]
        if absent:
            problems.append(f"{r['system']}-s{r['seed']}: null without a reason: {absent}")
        problems += [f"{r['system']}-s{r['seed']} {k} = {v} is no fraction" for k, v in r.items()
                     if k in ("ap", "irap", "weak_at_50", "precision", "recall", "pair") and v is not None
                     and not 0 <= v <= 1]
    for t in payload["tables"]:
        if not (folder / t["path"]).is_file():
            problems.append(f"missing table {t['path']}")
    planes = pd.read_csv(folder / "examples" / "planes.csv")
    for name in [*planes["png"].dropna().unique(), *(f"progress/{p}" for p in pd.read_csv(
            folder / "examples" / "progress.csv")["png"])]:
        try:
            with Image.open(folder / "examples" / name) as image:
                image.load()
                if image.size != (256, 256) or image.mode != "L":
                    problems.append(f"{name}: not a 256 x 256 gray image")
        except OSError:
            problems.append(f"{name}: does not open")
    for name, part in planes.groupby("stack"):
        with gzip.open(folder / "examples" / name) as fh:
            size = len(fh.read())
        if size != 4 * 256 * 256 * len(part):
            problems.append(f"{name}: {size} bytes for {len(part)} planes")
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
    """Set ``verified`` only if the recount agrees, all mandatory units exist and the package checks pass; then seal it.

    .. code-block:: python

        mark_verified(s, folder, recount(s, folder))["verified"]
    """
    problems = list(recounted.get("problems", [])) + check_package(folder)
    lock = verify_lock(s)
    problems += [f"mandatory unit {u} is missing" for u in ("measure", "stability", "gate", "targets", "latency",
                                                           "test-complete", "analysis") if receipt(s, u) is None]
    problems += [f"{fit_name(n, k)} was not scored on {split}" for n, k, split in _all(s, lock)
                 if receipt(s, f"scored-{fit_name(n, k)}-{split}") is None]
    problems += [f"field without a description: {m}" for m in write_index(folder)]
    path = folder / "round5_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    record = {"verified": bool(recounted.get("passed")) and not problems, "problems": problems, "utc": utc(),
              "recount": dict(recounted)}
    payload["verified"] = record["verified"]
    payload["verification"] = {"passed": record["verified"], "problems": problems, "utc": record["utc"],
                               "comparisons_checked": recounted.get("comparisons_checked"),
                               "record": "metadata/verification.json"}
    strict_json(path, payload)
    strict_json(folder / "metadata" / "verification.json", record)
    write_index(folder)
    archive = seal(folder)
    late = check_archive(folder)
    if late:
        raise RuntimeError("the sealed package does not verify: " + "; ".join(late))
    return record | {"folder": str(folder), "zip": str(archive), "zip_bytes": archive.stat().st_size}


def refresh_accounting(s: Settings) -> list[dict[str, Any]]:
    """Fill in the accounting that has settled since the export (read-only ``sacct``); checksums and ZIP follow.

    .. code-block:: python

        refresh_accounting(s)
    """
    folder, jobs = s.package, job_records(s)
    path = folder / "round5_summary.json"
    if not path.is_file() or not jobs:
        return jobs
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["costs"]["jobs"] = clean(jobs)
    strict_json(path, payload)
    write_json(folder / "metadata" / "accounting.json", {"jobs": jobs, "utc": utc()})
    _csv(pd.json_normalize(jobs), folder / "tables" / "jobs.csv")
    write_index(folder)
    seal(folder)
    return jobs


__all__ = ["check_archive", "check_package", "export", "mark_verified", "refresh_accounting"]
