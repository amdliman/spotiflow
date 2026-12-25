"""The Round 3 report folder: compact tables, figures, metadata, field dictionary, examples and checksums.

Built completely in ``<run>/export`` and checked there from its own files (:func:`verify_package`); only then copied to
``reports/<experiment_id>``. Files listed in the previous ``SHA256SUMS`` are replaced, any other file in the folder
(a later HTML report, notes) is left alone. No HTML, notebook or PDF is written.

.. code-block:: python

    export(s)["files"]
    verify_package(s.package)        # [] if every checksum and every displayed count agrees
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow import metrics as MT
from bragg_spotiflow.a8.export import package_files, write_checksums
from bragg_spotiflow.config import code_revision, read_json, sha256_file, write_json
from bragg_spotiflow.round3.evaluation import spotiflow_systems, verify_lock
from bragg_spotiflow.round3.fields import METRICS, TABLES, describe
from bragg_spotiflow.round3.frames import load_manifest, split_frames
from bragg_spotiflow.round3.settings import DEFAULT_ROUND3, Settings, round3_sha256, utc

FRAME_COUNTS = ("tp", "fp", "ignored", "weak_tp", "pair_both")

README = """# Spotiflow Round 3: data for the final report

Tables, figures and aligned examples of `{experiment}`. This folder is data, not the report. Brief:
`prompts/Spotiflow_Round_3_A8_and_FCU_Net.md`. Reference labels: A8 only.

- `headline.json`: selection, verdict and the main numbers. Every number also occurs in `tables/`.
- `tables/`: tidy CSV. `FIELDS.csv` explains every table and column with its unit. Names with `__000` are parts.
- `figures/`: PNG drawn from these tables only. `fcunet_input_check.png` shows frames of the acceptance panel.
- `examples/`: one folder per frame, listed in `examples/index.csv`. `frame.json` holds geometry, crystal, display
  windows, thresholds and counts. `*.f32.gz` are exact linear planes (gzip, little-endian float32, 256 x 256, row
  order). `*.png` lie on the same pixel grid; `overlay_*.png` are transparent at 4 x that grid; `heatmaps_*.png` show
  the epochs of `frame.json` from left to right. `spots.csv` lists all detections down to the loosest frozen
  threshold, `a8_sites.csv` all peaks and unresolved sites with strength, z and reason.
- `metadata/`: configuration, plan, lock, FCU-Net acceptance and provenance, timing, software, source digests.
- `SHA256SUMS`: check with `sha256sum -c SHA256SUMS`.

## Reading the numbers

- Thresholds, NMS, scores and arms were chosen on validation and frozen before any test frame was opened. Curves and
  common-rate values on test are descriptive.
- Intervals resample whole crystal families (paired, {draws} draws). They do not cover seeds: with two seeds, look at
  `seed_sensitivity`.
- Detections on unresolved A8 sites count neither as right nor as wrong; their number is always given.
- This test split and its labels were inspected in earlier rounds, so all conclusions are exploratory
  (`without_inspected_families`).
- Both systems see the same measured frames. FCU-Net also receives the vacuum probe of the frame, Spotiflow does not.
- All test and validation materials occur, in other orientations too, in the library that FCU-Net was probably trained
  on. Whether these patterns were used is not published. The result holds for this dataset, not for unseen crystals.
- A missed win criterion does not show that the two systems are equivalent.
- FCU-Net acceptance: three check definitions were corrected before any scoring; see `metadata/fcunet_acceptance.json`.
"""


def _wide_to_rows(record: Mapping[str, Any], pipeline: str, mark: str) -> dict[str, Any]:
    m = record["marks"][mark]
    return {"pipeline": pipeline, "score": record["score"], "nms_px": record["nms_px"], "ap": record["ap"],
            "irap": record["irap"], "candidates_per_frame": record["candidates_per_frame"], "fp_mark": float(mark),
            **{k: m[k] for k in ("threshold", "fp_per_frame", "weak_recall", "recall", "precision", "f1",
                                 "strength_recall")}}


def validation_tables(s: Settings, lock: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """All validated settings, their operating metrics, curves and the two selections.

    .. code-block:: python

        validation_tables(s, lock)["validation_settings"]
    """
    folder = s.layout.root / "evaluation" / "validation"
    chosen = {*lock["content"]["selected"]["spotiflow"], lock["content"]["selected"]["fcunet"]}
    settings, operating, curves = [], [], []
    for path in sorted(folder.glob("*.json")):
        r = read_json(path)
        settings += [_wide_to_rows(r, path.stem, mark) for mark in r["marks"]]
        for radius, key in ((2.0, "operating"), (1.0, "operating_1px")):
            operating.append({"pipeline": path.stem, "matching_px": radius, "ap": r["ap"], "irap": r["irap"]} | {
                k: v for k, v in r[key].items() if k in METRICS or k in ("tp", "fp", "fn", "n_ref", "weak_n",
                                                                        "pair_n")})
        c = pd.read_csv(path.with_suffix(".csv"))
        curves.append(c[["fp_per_frame", "weak_recall", "recall", "precision"]].assign(pipeline=path.stem))
    settings = pd.DataFrame(settings)
    return {"validation_settings": settings.assign(selected=settings["pipeline"].isin(chosen)),
            "validation_operating": pd.DataFrame(operating), "validation_curves": pd.concat(curves),
            "selection_spotiflow": pd.DataFrame(lock["selection_spotiflow"]),
            "selection_fcunet": pd.DataFrame(lock["selection_fcunet"])}


def test_tables(s: Settings, lock: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Metrics with intervals, frozen operating points, curves, loss stages and per-frame counts of test.

    .. code-block:: python

        test_tables(s, lock)["test_metrics"].query("metric == 'weak_recall'")
    """
    folder, names = s.layout.root / "evaluation" / "test", list(lock["content"]["pipelines"])
    frames = split_frames(load_manifest(s), "test")
    metrics, points, curves, stages = [], [], [], []
    wide = pd.DataFrame({k: frames[k] for k in ("frame_id", "alpha_mrad", "thickness_A", "family")}).assign(
        crystal_system=frames["system"])
    for name in names:
        summary = read_json(folder / name / "summary.json")
        with np.load(folder / name / "draws.npz") as z:
            for key in z.files:
                base, radius = (key.removesuffix("_1px"), 1.0) if key.endswith("_1px") else (key, 2.0)
                if base in METRICS or base in ("tp", "fp", "fn", "n_ref", "weak_n", "pair_n", "n_frames"):
                    interval = MT.summary_interval(z[key][1:]) if base in METRICS else {}
                    metrics.append({"pipeline": name, "metric": base, "matching_px": radius, "value": float(z[key][0]),
                                    **{k: interval.get(k) for k in ("low", "high")}})
        points += [{"pipeline": name, "fp_mark": float(k), **v} for k, v in summary["frozen_marks"].items()]
        c = pd.read_csv(folder / name / "curve.csv")
        curves.append(c[["fp_per_frame", "weak_recall", "recall", "precision"]].assign(pipeline=name))
        stages.append(pd.read_csv(folder / name / "stages.csv").assign(pipeline=name))
        t = pd.read_parquet(folder / name / "frames.parquet")
        if not np.array_equal(t["frame_id"].astype(str), wide["frame_id"].astype(str)):
            raise RuntimeError(f"{name}: frame order differs")
        for k in ("n_ref", "weak_n", "pair_n"):
            if k in wide and not np.array_equal(wide[k], t[k]):
                raise RuntimeError(f"{name}: {k} differs between pipelines")
            wide[k] = t[k].astype(np.int64)
        for k in FRAME_COUNTS:
            wide[f"{name}|{k}"] = t[k].astype(np.int64)
    return {"test_metrics": pd.DataFrame(metrics), "test_operating_points": pd.DataFrame(points), "test_curves":
            pd.concat(curves), "test_missed_by_stage": pd.concat(stages), "test_frames": wide}


def comparison_tables(s: Settings) -> dict[str, pd.DataFrame]:
    """Contrasts, strata, exchanged peaks, common rate, seed sensitivity and the reduced test set.

    .. code-block:: python

        comparison_tables(s)["contrasts"]
    """
    folder = s.layout.root / "evaluation" / "test" / "comparison"
    r = read_json(folder / "comparison.json")
    common = [{"rate": label, "pipeline": n, **v} for label in ("at_fcunet_rate", "at_mean_spotiflow_rate")
              for n, v in r["common_rate"][label].items()]
    return {**{n: pd.read_csv(folder / f"{n}.csv") for n in ("contrasts", "strata", "recovered_and_missed")},
            "common_rate": pd.DataFrame(common), "seed_sensitivity": pd.DataFrame(r["seed_sensitivity"]),
            "without_inspected_families": pd.DataFrame(r["without_inspected_families"]["effects"])}


def run_tables(s: Settings) -> dict[str, pd.DataFrame]:
    """Training curves, gradient and diagnosis tables, FCU-Net checks and overlap, timing and compute.

    .. code-block:: python

        run_tables(s)["training_curves"]
    """
    from bragg_spotiflow.round3.plan import ledger_seconds

    root = s.layout.root
    history = pd.concat([pd.read_csv(s.layout.fits / f / "history.csv").assign(fit=f, arm=f[:2], seed=int(f[-1]))
                         for f in spotiflow_systems(s)], ignore_index=True)
    out = {"training_curves": history, "gradients": pd.read_parquet(root / "calibration" / "gradients.parquet"),
           "gradient_regions": pd.read_parquet(root / "calibration" / "gradient_regions.parquet")}
    out |= {f"diagnosis_{n}": pd.read_csv(root / "diagnosis" / f"{n}.csv") for n in ("synthetic", "stages", "pairs")}
    accepted = read_json(s.layout.fcunet / "acceptance.json")
    out["fcunet_checks"] = pd.DataFrame([{"check": k, **{c: json.dumps(v[c]) if isinstance(v[c], dict | list) else v[c]
                                                         for c in ("value", "limit", "passed")}}
                                         for k, v in accepted["checks"].items()])
    out["fcunet_contract_panel"] = pd.read_csv(s.layout.fcunet / "contract_panel.csv")
    overlap = read_json(s.layout.fcunet / "provenance.json")["splits"]
    out["fcunet_overlap"] = pd.DataFrame([{"split": k, "item": n, "value": v} for k, r in overlap.items()
                                          for n, v in r.items()])
    t = read_json(root / "timing.json")
    out["timing"] = pd.DataFrame([{"system": n, "batch": int(b), "device": t["device"], **v} for n, r in t.items()
                                  if isinstance(r, dict) for b, v in r.items() if isinstance(v, dict)])
    names = ["calibration", *(f"train-s{k}" for k in s.r3["seeds"]), "fcunet", "test"]
    compute = [{"stage": n, "gpu_hours": ledger_seconds(s, n) / 3600} for n in names]
    for path in sorted(s.layout.maxima.glob("*.json")):
        r = read_json(path)
        seconds = r["seconds"].get("total") if isinstance(r["seconds"], dict) else r["seconds"]
        compute.append({"stage": "inference", "system": r["system"], "split": r["split"], "frames": r["frames"],
                        "seconds": seconds, "device": r["device"]})
    out["compute"] = pd.DataFrame(compute)
    return out


def write_tables(folder: Path, tables: Mapping[str, pd.DataFrame], max_bytes: int) -> None:
    """One CSV per table, or parts ``<name>__NNN.csv`` when a file would exceed ``max_bytes``.

    .. code-block:: python

        write_tables(package / "tables", {"contrasts": contrasts}, 1_000_000)
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name not in TABLES:
            raise KeyError(f"table {name} is not in the field dictionary")
        # Nine significant digits restore float32 and are far below every uncertainty; counts stay integers.
        text = table.to_csv(index=False, lineterminator="\n", float_format="%.9g")
        parts = -(-len(text) // max_bytes)
        if parts == 1:
            (folder / f"{name}.csv").write_text(text)
            continue
        rows = -(-len(table) // (parts + 1))
        for k, a in enumerate(range(0, len(table), rows)):
            table.iloc[a:a + rows].to_csv(folder / f"{name}__{k:03d}.csv", index=False, lineterminator="\n",
                                          float_format="%.9g")


def headline(s: Settings, lock: Mapping[str, Any], tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """The numbers a report would show first.

    .. code-block:: python

        headline(s, lock, tables)["verdict"]
    """
    r = read_json(s.layout.root / "evaluation" / "test" / "comparison" / "comparison.json")
    metrics = tables["test_metrics"]
    shown = metrics[(metrics["matching_px"] == 2.0) & metrics["metric"].isin(
        ["weak_recall", "recall", "precision", "ap", "irap", "fp_per_frame", "pair_recall", "tp", "fp", "fn"])]
    c = tables["contrasts"]
    return {"experiment": s.r3["experiment_id"], "lock": lock["content_sha256"],
            "selected": lock["content"]["selected"], "verdict": r["verdict"],
            "win_criterion": s.r3["evaluation"]["win"], "contrasts": {
                key: {m["metric"]: {k: m[k] for k in ("a", "b", "difference", "low", "high")} for m in g[
                    g["metric"].isin(["weak_recall", "ap", "fp_per_frame", "pair_recall"])].to_dict("records")}
                for key, g in c[c["matching_px"] == 2.0].groupby("contrast", sort=False)},
            "pipelines": {name: dict(zip(g["metric"], g["value"], strict=True))
                          for name, g in shown.groupby("pipeline", sort=False)},
            "scope": "exploratory; this dataset only; FCU-Net exposure to these materials is likely but not documented"}


def verify_package(package: Path, checksums: bool = True) -> list[str]:
    """Recount the displayed numbers from the per-frame and per-spot tables of the folder; returns all problems.

    .. code-block:: python

        verify_package(Path("reports/sf-bragg-round3"))   # []
    """
    problems = []
    if checksums:
        listed = dict(reversed(line.split("  ", 1)) for line in (package / "SHA256SUMS").read_text().splitlines())
        problems += [f"checksum or file missing: {n}" for n, v in listed.items()
                     if not (package / n).is_file() or sha256_file(package / n) != v]

    def read(name: str) -> pd.DataFrame:
        parts = sorted((package / "tables").glob(f"{name}.csv")) or sorted((package / "tables").glob(f"{name}__*.csv"))
        return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)

    frames, metrics, strata = read("test_frames"), read("test_metrics"), read("strata")
    contrasts, front = read("contrasts"), json.loads((package / "headline.json").read_text())
    value = metrics[metrics["matching_px"] == 2.0].set_index(["pipeline", "metric"])["value"]

    def differ(what: str, x: float, y: float) -> None:
        if not np.isclose(x, y, rtol=1e-7, atol=1e-9, equal_nan=True):
            problems.append(f"{what}: {x} is not {y}")

    for name, shown in front["pipelines"].items():
        t = {k: int(frames[f"{name}|{k}"].sum()) for k in FRAME_COUNTS}
        recount = {"tp": t["tp"], "fp": t["fp"], "fn": int(frames["n_ref"].sum()) - t["tp"], "fp_per_frame":
                   t["fp"] / len(frames), "recall": t["tp"] / max(1, frames["n_ref"].sum()), "precision":
                   t["tp"] / max(1, t["tp"] + t["fp"]), "weak_recall": t["weak_tp"] / max(1, frames["weak_n"].sum()),
                   "pair_recall": t["pair_both"] / max(1, frames["pair_n"].sum())}
        for k, v in recount.items():
            differ(f"{name} {k} (headline and frames)", shown[k], v)
            differ(f"{name} {k} (metrics and frames)", value[(name, k)], v)
    a, b = front["selected"]["spotiflow"], front["selected"]["fcunet"]
    both = contrasts[(contrasts["contrast"] == "primary") & (contrasts["matching_px"] == 2.0)].set_index("metric")
    for k in ("weak_recall", "ap", "fp_per_frame", "pair_recall"):
        differ(f"primary contrast {k}", both.loc[k, "difference"], np.mean([value[(n, k)] for n in a]) - value[(b, k)])
        differ(f"headline contrast {k}", front["contrasts"]["primary"][k]["difference"], both.loc[k, "difference"])
    total = strata[(strata["contrast"] == "primary") & (strata["alpha"] == 0)]
    for group, g in total.groupby("group"):
        differ(f"strata {group}: references", g["references"].sum(), frames["pair_n" if group == "pair_separation_px"
                                                                            else "n_ref"].sum())
        column = "pair_both" if group == "pair_separation_px" else "tp"
        differ(f"strata {group}: found by A", g["found_a"].sum(), np.mean([frames[f"{n}|{column}"].sum() for n in a]))
        if group in ("radius_px", "alpha_mrad", "thickness_A", "system", "n_elements"):
            differ(f"strata {group}: FP of B", g["fp_b"].sum(), frames[f"{b}|fp"].sum())
    index = pd.read_csv(package / "examples" / "index.csv")
    for row in index.to_dict("records"):
        folder = package / "examples" / row["example_id"]
        spots, sites = pd.read_csv(folder / "spots.csv"), pd.read_csv(folder / "a8_sites.csv")
        meta = json.loads((folder / "frame.json").read_text())
        peaks = set(sites.loc[sites["kind"] == "peak", "site_id"])
        own = frames[frames["frame_id"] == row["frame_id"]]
        for c in meta["counts_at_primary_threshold"]:
            t = spots[(spots["pipeline"] == c["pipeline"]) & (
                spots["score"] >= meta["thresholds"][c["pipeline"]]["50"])]
            found = t.loc[t["outcome"] == "TP", "a8_site"]
            got = {"TP": len(found), "FP": int((t["outcome"] == "FP").sum()), "FN": len(peaks - set(found)),
                   "ignored": int((t["outcome"] == "ignored").sum())}
            if any(got[k] != c[k] or got[k] != row[f"{c['pipeline']}:{k}"] for k in got) or found.duplicated().any():
                problems.append(f"{row['example_id']} {c['pipeline']}: counts differ from the spots")
            if len(own) and (own.iloc[0][f"{c['pipeline']}|tp"], own.iloc[0][f"{c['pipeline']}|fp"]) != (
                    got["TP"], got["FP"]):
                problems.append(f"{row['example_id']} {c['pipeline']}: counts differ from test_frames")
    listed = pd.read_csv(package / "FIELDS.csv")
    for path in sorted((package / "tables").glob("*.csv")):
        name = path.stem.split("__")[0]
        missing = set(pd.read_csv(path, nrows=0).columns) - set(listed.loc[listed["table"] == name, "column"])
        if missing:
            problems.append(f"{name}: columns without a description: {sorted(missing)}")
    return problems


def field_table(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per table and column with meaning and unit; the row with an empty column describes the table.

    .. code-block:: python

        field_table(tables).to_csv(package / "FIELDS.csv", index=False)
    """
    rows = []
    for name, table in tables.items():
        rows.append({"table": name, "column": "", "meaning": TABLES[name], "unit": f"{len(table)} rows"})
        for c in table.columns:
            meaning, unit = describe(str(c)) if name != "fcunet_contract_panel" else (
                "see fcunet_checks and metadata/fcunet_acceptance.json: " + str(c).replace("_", " "), "")
            rows.append({"table": name, "column": c, "meaning": meaning, "unit": unit})
    return pd.DataFrame(rows)


def write_metadata(s: Settings, folder: Path) -> None:
    """Configuration, plan, lock, acceptance, provenance, timing, software and source digests.

    .. code-block:: python

        write_metadata(s, package / "metadata")
    """
    folder.mkdir(parents=True)
    root = s.layout.root
    for source, name in ((s.layout.plan_path, "plan.json"), (s.layout.lock_path, "lock.json"),
                         (root / "checks.json", "input_checks.json"), (root / "timing.json", "timing.json"),
                         (root / "strength_scale.json", "strength_scale.json"),
                         (root / "diagnosis" / "diagnosis.json", "diagnosis.json"),
                         (root / "examples" / "examples.json", "examples.json"),
                         (root / "evaluation" / "test" / "comparison" / "comparison.json", "comparison.json"),
                         (s.layout.fcunet / "acceptance.json", "fcunet_acceptance.json"),
                         (s.layout.fcunet / "provenance.json", "fcunet_provenance.json"),
                         (s.layout.test_labels / "labels.json", "test_labels.json")):
        shutil.copy2(source, folder / name)
    write_json(folder / "configuration.json", {"round3": s.r3, "experiment": s.v2})
    reference = read_json(s.layout.fcunet / "reference.json")
    write_json(folder / "fcunet_reference.json", {k: v for k, v in reference.items() if k != "records"})
    names = [DEFAULT_ROUND3, s.layout.project / "configs" / "experiment.yaml", *sorted((s.layout.project / "src").rglob(
        "*.py")), *sorted((s.layout.project / "slurm").glob("*round3*"))]
    bulk = [p for p in (*sorted(s.layout.maxima.glob("*.parquet")), *sorted((root / "examples").glob("*.npz")))]
    write_json(folder / "run.json", {
        "experiment_id": s.r3["experiment_id"], "round3_sha256": round3_sha256(s), "exported_utc": utc(),
        "code": code_revision(s.layout.project), "stages": [read_json(p) for p in sorted((root / "stages").glob(
            "*.json"))], "source_sha256": {str(p.relative_to(s.layout.project)): sha256_file(p) for p in names},
        "bulk_outside_git": {str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                             for p in bulk}})


def export(s: Settings) -> dict[str, Any]:
    """Build, verify and publish the report folder.

    Raises
    ------
    RuntimeError
        If the built folder fails its own recount; nothing is published then.

    .. code-block:: python

        export(s)
    """
    from bragg_spotiflow.round3.figures import make_figures
    from bragg_spotiflow.train import decode_pool

    lock, staging = verify_lock(s), s.layout.root / "export"
    if staging.is_dir():
        shutil.rmtree(staging)                    # an earlier staging copy of this function
    staging.mkdir()
    tables = run_tables(s) | validation_tables(s, lock) | test_tables(s, lock) | comparison_tables(s)
    write_tables(staging / "tables", tables, int(s.r3["resources"]["max_file_bytes"]))
    field_table(tables).to_csv(staging / "FIELDS.csv", index=False)
    write_json(staging / "headline.json", headline(s, lock, tables))
    write_metadata(s, staging / "metadata")
    shutil.copytree(s.layout.root / "examples" / "package", staging / "examples")
    (staging / "README.md").write_text(README.format(experiment=s.r3["experiment_id"], draws=s.r3["evaluation"][
        "bootstrap"]["draws"]))
    with decode_pool(16) as pool:
        figures = make_figures(staging, pool)
    shutil.copy2(s.layout.fcunet / "input_check.png", staging / "figures" / "fcunet_input_check.png")
    write_checksums(staging)
    problems = verify_package(staging)
    if problems:
        raise RuntimeError("the export disagrees with itself: " + "; ".join(problems[:10]))
    old = s.package / "SHA256SUMS"
    if old.is_file():
        for name in (line.split("  ", 1)[1] for line in old.read_text().splitlines()):
            (s.package / name).unlink(missing_ok=True)
    shutil.copytree(staging, s.package, dirs_exist_ok=True)
    names = package_files(staging)
    changed = [n for n in names if sha256_file(s.package / n) != sha256_file(staging / n)]
    if changed:
        raise RuntimeError(f"copy to {s.package} failed for {changed[:3]}")
    return {"path": str(s.package), "files": len(names), "figures": figures, "bytes": sum(
        (staging / n).stat().st_size for n in names), "sha256sums": sha256_file(s.package / "SHA256SUMS")}
