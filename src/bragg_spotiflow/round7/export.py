"""The package ``reports/sf-bragg-round7`` and its ZIP: answers for a reader, a scientific record and their sources.

``summary.md`` starts with one row per question. ``record.md`` holds the identity, data, settings, all main numbers,
costs and limits. Tables, figures, a schema and machine-readable metadata lie beside them. Paths are relative; arrays,
checkpoints and row-level tables stay on scratch and are listed in ``tables/scratch_index.csv.gz``. The package counts
as verified only after the independent recount and its own checks.

.. code-block:: python

    publish(s, 60)
    seal_package(s, {"problems": check_package(s.package)})["zip_sha256"]
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bragg_spotiflow.config import PROJECT_ROOT, read_json, sha256_file
from bragg_spotiflow.round7 import answers as A
from bragg_spotiflow.round7 import budget as B
from bragg_spotiflow.round7.census import ANGLES
from bragg_spotiflow.round7.fields import ROWS, describe, table_of
from bragg_spotiflow.round7.settings import KINDS, Settings, fit_name, main_fits, utc
from bragg_spotiflow.round7.tables import lines, write_csv, write_tables

SCHEMA = "spotiflow-round7-v1"
ROUTES = {"route": "Later comparison", "status": "Status", "loss": "Loss today",
          "recoverable": "Recoverable at most", "plausible": "Plausible benefit",
          "visible": "Loss above the visibility cutoff (%)", "bright": "Bright true sites found today (%)",
          "reason": "Reason"}
METADATA = ("package", "protocol", "configuration", "decisions", "branches", "questions", "accounting")
REQUIRED = ("summary.md", "record.md", "schema.csv", *(f"metadata/{k}.json" for k in METADATA))
WAITING = "Status: the independent recount has not finished. Do not use these numbers yet."
# Where the run needed a decision that the brief leaves open, or does something else.
CHOICES = (
    "The 200 timed updates are divided evenly between the two training sets; the slower price is used.",
    "Views that nearly repeat another view of their parent are kept. The primary comparison is repeated without them.",
    "The bootstrap interval without a family uses the draws that happen to lack this family.",
    "Row-level results are one compressed table per fit and part, with row groups, instead of many shard files.",
    "Conditional schedule checks infer the primary validation panel only.",
    "Head-family arrays are not opened. Their labels and proposals have to be prepared before a ranking comparison.",
    "The layer layout is read from the configuration file of the official model. Its weights are never loaded.",
    "Background places are drawn in a seeded random order among the pixels that qualify.",
    "A place in a lattice gap lies more than 2 px from every node and at most 4 px from its own.",
    "Query ceilings have no additional decoder limit, because no top-K cut is proposed.",
    ("The benefit of new candidates assumes that they are found as often as present ones. Lost weak sites count even "
     "below the visibility cutoff. Their share is shown as a risk."),
    "Plotted curves keep about 400 real cutoffs per list. All tables use every cutoff.")
LIMITS = (
    "All patterns are simulated. Nothing here measures performance on experimental data.",
    "The archive says whether a view is a zone or a free view. The crystal axes that were written are not known.",
    "Orientations of the free views are not claimed to be uniformly random.",
    "A crystal is left out if its stored cell has a changed metric. That does not prove the other cells right.",
    ("817 of the 1,000 archived supercells lack atoms and six structure files hold one corrupted coordinate. These "
    "defects were known before and are limits here, not reasons for exclusion."),
    ("A false positive is a detection without an accepted A8 site. A8 alone cannot identify forbidden reflections or "
    "dynamical scattering."),
    "The input window constants 7.55e-5 and 2.02 come from an earlier round. Clipped pixels are listed per angle.",
    "The score is a ranking score, not a calibrated probability.")


# ---------------------------------------------------------------------------------------------------------------------
# Portable JSON and text
# ---------------------------------------------------------------------------------------------------------------------


def known_roots(s: Settings) -> list[tuple[str, str]]:
    """Absolute folders of this run and the names that replace them in the package, longest first.

    .. code-block:: python

        known_roots(s)[0]
    """
    # The configured paths can differ from the ones in use, which the environment may override.
    places = {str(s.r7["data"]["lattice_audit"]): "<lattice audit>", str(s.layout.lattice): "<lattice audit>",
              str(s.r7["data"]["base"]): "<archive>", str(s.layout.base): "<archive>",
              str(s.layout.root.parent): "<runs>", str(s.a8_root): "<archived labels>", str(PROJECT_ROOT): "<project>",
              sys.prefix: "<environment>", **{str(s.root(k)): f"<{k}>" for k in s.r7["data"]["roots"]},
              str(s.layout.root): "<run>", str(s.package): "<package>"}
    return sorted(places.items(), key=lambda x: -len(x[0]))


def portable(value: Any, roots: Sequence[tuple[str, str]]) -> Any:
    """Plain JSON values without NaN and without absolute paths of this machine.

    .. code-block:: python

        portable({"x": float("nan"), "path": "/scratch/run/a"}, [("/scratch/run", "<run>")])   # {'x': None, ...}
    """
    if isinstance(value, Mapping):
        return {str(k): portable(v, roots) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [portable(v, roots) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if value is None:
        return None
    text = str(value)
    for old, new in roots:
        text = text.replace(old, new)
    return text


def write_strict(path: Path, content: Any) -> None:
    """Strict, readable UTF-8 JSON.

    .. code-block:: python

        write_strict(folder / "metadata" / "package.json", {"schema": SCHEMA})
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, allow_nan=False, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def markdown(rows: Iterable[Mapping[str, Any]], columns: Mapping[str, str]) -> str:
    """A Markdown table; ``columns`` maps keys to headings.

    .. code-block:: python

        markdown([{"a": 1}], {"a": "Value"})
    """
    def cell(value: Any) -> str:
        text = "undefined" if value is None or (isinstance(value, float) and math.isnan(value)) else \
            f"{value:,}" if isinstance(value, (int, np.integer)) and not isinstance(value, bool) else str(value)
        return text.replace("|", "/").replace("\n", " ")

    body = [f"| {' | '.join(cell(r.get(k)) for k in columns)} |" for r in rows]
    return "\n".join([f"| {' | '.join(columns.values())} |", f"|{'---|' * len(columns)}", *body])


# ---------------------------------------------------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------------------------------------------------


def accounting(s: Settings, tables: Mapping[str, pd.DataFrame]) -> tuple[dict[str, Any], pd.DataFrame]:
    """GPU-hours, CPU time, speed, memory and scratch use, and one row per Slurm job of the round.

    What Slurm cannot tell stays undefined with a reason. The job that writes the package is still running.

    .. code-block:: python

        accounting(s, tables)[0]["gpu_hours"]["charged"]
    """
    from bragg_spotiflow.round4.accounting import utilization

    root, cap = s.layout.root, B.cap_seconds(None, float(s.r7["resources"]["gpu_hours_ceiling"]))
    gpu: dict[str, Any] = {"ceiling": cap / 3600, "charged": None, "reserved": None, "left": None, "reason": None}
    jobs: list[dict[str, Any]] = []
    if s.r7.get("smoke"):
        gpu["reason"] = "synthetic run on the CPU, without a Slurm job"
    else:
        try:
            scheduler = B.Scheduler()
            b, rows = B.balance(s.layout.budget, cap, scheduler), scheduler.accounting()
            gpu |= {k: b[k] / 3600 for k in ("charged", "reserved", "left")}
            charged = {a["job"]: a for a in b["attempts"]}
            for r in rows:
                a, on_gpu = charged.get(r["job"], {}), r["name"].startswith(B.GPU_JOB)
                jobs.append({"job": r["job"], "name": r["name"], "state": r["state"] if r["job"] != os.environ.get(
                    "SLURM_JOB_ID") else "running while this was written", "start": r["start"],
                    "elapsed_hours": r["elapsed"] / 3600, "requested_hours": a.get("requested", math.nan) / 3600,
                    "gpu_hours": a.get("charged", 0.0) / 3600, "cpu_core_hours": r["cpu_seconds"] / 3600,
                    "gpu_idle_fraction": utilization(s.layout.logs / f"gpu_util_{r['job']}.csv")["idle_fraction"]
                    if on_gpu else math.nan})
        except B.BudgetError as err:
            gpu["reason"] = str(err)
    timing, steps = read_json(root / "timing.json"), tables["cpu_steps"]
    ends = [r for r in lines(s.layout.accounting / "gpu_units.jsonl") if r["unit"] == "job" and r["state"] == "end"]
    hosts = [r["host"]["peak"] for r in ends if (r.get("host") or {}).get("peak")]
    batch = int(s.v2["train"]["effective_batch"])
    forecast = s.layout.accounting / "forecast_main.json"
    files = [p.stat().st_size for p in root.rglob("*") if p.is_file()]
    arms = timing["arms"].values()

    def largest(key: str) -> float | None:
        values = [a[key] for a in arms if a[key]]
        return max(values) if values else None

    content = {
        "gpu_hours": gpu, "timing": timing,
        "forecast_seconds": read_json(forecast)["expected"] if forecast.is_file() else None,
        "gpu_unit_seconds": float(tables["gpu_units"]["seconds"].sum()),
        "cpu_seconds": {k: float(v.groupby(v["job"].astype(str))["cpu_seconds_so_far"].max().sum())
                        for k, v in steps.groupby("stage")},
        "throughput": {"training_frames_per_second": batch / timing["update_seconds"],
                       "inference_frames_per_second": 1.0 / timing["frame_seconds"]},
        "latency_ms": tables["latency"].to_dict("records"),
        "memory_bytes": {"gpu_allocated_peak": largest("peak_allocated_bytes"),
                         "gpu_reserved_peak": largest("peak_reserved_bytes"),
                         "gpu_job_host_peak_with_file_cache": max(hosts) if hosts else None,
                         "cpu_job_largest_process": int(steps["largest_process_bytes"].max())},
        "scratch": {"bytes": int(sum(files)), "files": len(files)}}
    columns = ["job", "name", "state", "start", "elapsed_hours", "requested_hours", "gpu_hours", "cpu_core_hours",
               "gpu_idle_fraction"]
    return content, pd.DataFrame(jobs, columns=columns)


# ---------------------------------------------------------------------------------------------------------------------
# Schema dictionary
# ---------------------------------------------------------------------------------------------------------------------


def schema_table(root: Path, folder: Path) -> tuple[pd.DataFrame, list[str]]:
    """Every column of every table on scratch and in the package with type, unit and meaning.

    Returns the table and the columns or tables that lack a description.

    .. code-block:: python

        schema_table(s.layout.root, s.package)[1]        # []
    """
    found: dict[tuple[str, str], dict[str, Any]] = {}
    unknown: set[str] = set()

    def add(name: str, columns: Mapping[str, str], where: str, file: str) -> None:
        if name not in ROWS:
            unknown.add(f"table {file}")
        for column, kind in columns.items():
            entry = describe(name, column)
            if entry is None:
                unknown.add(f"{name}: {column}")
                continue
            r = found.setdefault((name, column), {
                "table": name, "one_row_is": ROWS.get(name, ""), "column": column, "type": kind, "unit": entry[0],
                "meaning": entry[1], "in_package": "", "on_scratch": ""})
            r[where] = r[where] or file

    for path in sorted([*(folder / "tables").glob("*.csv.gz")]):
        rel = path.relative_to(folder).as_posix()
        add(table_of(rel), {c: str(t) for c, t in pd.read_csv(path, nrows=200).dtypes.items()}, "in_package", rel)
    for top in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ("cache", "logs", "recount")):
        for path in sorted([*top.rglob("*.parquet"), *top.rglob("*.csv")]):
            rel = path.relative_to(root).as_posix()
            # One pattern stands for the files of all fits and parts.
            pattern = re.sub(r"/[^/]+?-s\d+_", "/<fit>_", rel)
            pattern = re.sub(r"(?<=[/_])(primary|additional|train)(-unmatched)?(?=[_.])", "<part>", pattern)
            pattern = re.sub(r"fits/[^/]+/seed-\d+", "fits/<arm>/seed-<seed>", pattern)
            columns = {f.name: str(f.type) for f in pq.read_schema(path)} if path.suffix == ".parquet" else \
                {c: str(t) for c, t in pd.read_csv(path, nrows=200).dtypes.items()}
            add(table_of(rel), columns, "on_scratch", pattern)
    rows = sorted(found.values(), key=lambda r: r["table"])
    return pd.DataFrame(rows), sorted(unknown)


# ---------------------------------------------------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------------------------------------------------


def costs_text(costs: Mapping[str, Any]) -> list[str]:
    """The costs as short lines.

    .. code-block:: python

        costs_text(accounting(s, tables)[0])[0]
    """
    g, m, t = costs["gpu_hours"], costs["memory_bytes"], costs["throughput"]
    used = f"{g['charged']:.2f} of at most {g['ceiling']:g} GPU-hours are charged" if g["charged"] is not None else \
        f"GPU-hours are not known: {g['reason']}"

    def size(value: float | None) -> str:
        return "not measured" if value is None else f"{value / 1e9:.1f} GB"

    device = "GPU not measured" if m["gpu_allocated_peak"] is None else \
        f"GPU {size(m['gpu_allocated_peak'])} allocated, {size(m['gpu_reserved_peak'])} reserved"
    cpu = ", ".join(f"{k} {v / 3600:.2f} h" for k, v in costs["cpu_seconds"].items())
    delay = "; ".join(f"{r['alpha_mrad']} mrad: network {r['network_ms_median']:.1f} ms, plane to list "
                      f"{r['end_to_end_ms_median']:.1f} ms" for r in costs["latency_ms"])
    return [f"{used}. All timed GPU units took {costs['gpu_unit_seconds'] / 60:.1f} min.",
            f"CPU time of the CPU jobs: {cpu}.",
            (f"Speed: {t['training_frames_per_second']:.0f} training frames and {t['inference_frames_per_second']:.0f} "
            "inferred frames per second. The inference includes the decoder."),
            f"Median delay for one frame on {costs['timing']['device']}: {delay}.",
            (f"Peak memory: {device}; host of the GPU job {size(m['gpu_job_host_peak_with_file_cache'])} with file "
             f"cache; largest CPU process {size(m['cpu_job_largest_process'])}."),
            f"Scratch: {size(costs['scratch']['bytes'])} in {costs['scratch']['files']:,} files."]


def unfavorable(s: Settings, decisions: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Losses, disagreements and unsupported results, so that none is hidden by the main answer.

    .. code-block:: python

        unfavorable(s, decisions, rows)
    """
    p = decisions["primary"]
    out = [f"{x[0].upper()}{x[1:]}." for x in p["trade_offs"]]
    out += [f"Disagreement: {x}." for x in p["disagreements"]]
    out += [f"Safeguard {k}: {v['status']} (lower bound {A.signed(v['low'], 'recall')}, limit "
            f"{A.signed(v['limit'], 'recall')})." for k, v in p["safeguards"].get("each", {}).items()
            if v["status"] != "kept"]
    out += [f"{r['question']} {r['conclusion']}" for r in rows if r["status"] in ("lower", "more")]
    out += [f"Not supported: {r['question']} {r['skipped_reason']}." for r in rows if r["status"] == "not supported"]
    return out or ["None of the declared checks shows a loss, a disagreement or an unsupported value."]


def summary_text(s: Settings, rows: Sequence[Mapping[str, Any]], decisions: Mapping[str, Any],
                 branches: Mapping[str, Any], costs: Mapping[str, Any], figures: pd.DataFrame) -> str:
    """``summary.md``: the answers first, then how to read them, losses, limits, costs and proposals.

    .. code-block:: python

        summary_text(s, rows, decisions, branches, costs, figures).splitlines()[0]
    """
    e, title = s.r5["evaluation"], figures.set_index("file")
    first = rows[0]
    shown = ("figures/differences.png", "figures/recall_curves.png", "figures/site_outcomes.png")
    heading = {"question": "Question", "methods": "Methods", "effect": "Result", "uncertainty": "Uncertainty",
               "based_on": "Based on", "conclusion": "Answer"}
    out = ["# Round 7: do native views at other orientations find more weak Bragg disks?", "", WAITING, "",
           f"**{first['conclusion']}** Weak disks found: {first['effect']} ({first['uncertainty']}).", "",
           "## Answers", "", markdown(rows, heading), "",
           "## How to read the table", "",
           *(f"- **{A.NAMES[k][0].upper()}{A.NAMES[k][1:]}:** {v}" for k, v in A.FULL.items()),
           "- Both trainings use the same crystals, number of updates, learning rates and initial weights.",
           (f"- **Recall** is the share of accepted A8 sites that are found within {e['match_radius_px']:g} px while "
           f"{e['budget']:g} detections per frame are false. Results are means of zone (Z) and free (F) views and of "
            "two seeds unless a row says otherwise. U is the original view."),
           "- **Weak disks** are the weakest quarter of the accepted sites of a frame.",
           (f"- **Intervals** come from {int(e['bootstrap']['draws']):,} draws of whole material families. They do not "
           "describe other training seeds."),
           "- A change in recall is given in percentage points.", "",
           "## Main figures", ""]
    for file in shown:
        out += [f"![{title.loc[file, 'title']}]({file})", "", (f"{title.loc[file, 'title']}. "
                f"{title.loc[file, 'caption']}"), ""]
    out += ["## Losses, disagreements and unsupported results", "",
            *(f"- {x}" for x in unfavorable(s, decisions, rows)), "",
            "## Limits", "", f"- {decisions['statement']}", *(f"- {x}" for x in LIMITS), "",
            "## Proposed, not run", "", f"- {rows[-1 - len(branches['extensions'])]['conclusion']}",
            *(f"- {x['stage']}: {x['decision_reason']} (expected cost {x['incremental_gpu_hours']:.2f} GPU-hours)."
              for x in branches["extensions"] if x["decision"] != "done"), "",
            "## Costs", "", *(f"- {x}" for x in costs_text(costs)), "",
            "## Files", "", "- [Scientific record](record.md): identity, data, settings, all main numbers and figures",
            "- [Meaning and unit of every table column](schema.csv)",
            "- [All questions with raw numbers and evidence](metadata/questions.json)",
            "- [Decision record](metadata/decisions.json) and [later comparisons](metadata/branches.json)",
            "- [Index of the files on scratch](tables/scratch_index.csv.gz)", ""]
    return "\n".join(out)


def effect_rows(effects: pd.DataFrame, names: Mapping[str, str], scopes: Sequence[str], seeds: Sequence[int]
                ) -> list[dict[str, Any]]:
    """Values of both methods and their difference for a list of quantities and scopes.

    .. code-block:: python

        effect_rows(tables["effects"], {"weak@50": "Weak sites"}, ["ZF", "U"], [0, 1])
    """
    t, out = effects[effects["measure"] == "difference"].set_index(["quantity", "scope"]), []
    for quantity, name in names.items():
        unit = "count" if "_fp" in quantity else "recall"
        for scope in scopes:
            if (quantity, scope) not in t.index:
                continue
            e = t.loc[(quantity, scope)]
            both = {a: A.number(float(np.mean([e[f"{k}_seed{x}"] for x in seeds])), unit)
                    for a, k in (("Original", "reference"), ("Mixed", "new"))}
            out.append({"what": name, "scope": scope, **both, "change": A.signed(e["delta"], unit),
                        "interval": f"{A.signed(e['low'], unit)} to {A.signed(e['high'], unit)}",
                        "seeds": ", ".join(A.signed(e[f"effect_seed{x}"], unit) for x in seeds),
                        "draws": f"{int(e['valid']):,} of {int(e['draws']):,}", "families": int(e["families"])})
    return out


EFFECT = {"what": "Quantity", "scope": "Views", "Original": "Repeated original", "Mixed": "Mixed views",
          "change": "Change", "interval": "95 % interval", "seeds": "Seeds 0, 1", "draws": "Valid draws",
          "families": "Families"}


def probe_text(constants: pd.DataFrame) -> str:
    """How the disk radius is defined, and whether it holds for all opened stacks.

    .. code-block:: python

        probe_text(tables["calibration"])
    """
    opened, other = int(constants["stacks"].sum()), int(constants["other_probe_stacks"].sum())
    holds = (f"All {opened:,} opened stacks were simulated with a probe of the training files, so the radii hold for "
             "them.") if not other else (
        f"**{other:,} of {opened:,} opened stacks have a probe that no training file has.** Their radius is unknown, "
        "and their intensity, contrast and membership in the groups visible and bright are not verified.")
    return ("The radius is that of a circle with the area of the median training probe above half of its maximum; the "
            f"smallest and the largest area are those of the single training probes. {holds}")


def data_text(s: Settings, protocol: Mapping[str, Any], t: Mapping[str, pd.DataFrame]) -> list[str]:
    """The part of the record on cohort, integrity, labels and calibration.

    .. code-block:: python

        data_text(s, protocol, tables)
    """
    cohort, x = protocol["cohort"], t["eligibility"]
    exclusion = cohort["exclusion"]
    wide = x[x["system"] == "all"].pivot_table(index=["role", "outcome"], columns="kind", values="views",
                                               aggfunc="sum").reindex(columns=list(KINDS)).fillna(0).astype(int)
    systems = t["crystal_systems"].astype({"parents_used": int, "families_used": int})
    window = t["input_window"].groupby(["kind", "alpha_mrad"], as_index=False).agg(
        planes=("planes", "sum"), clipped_pixels=("clipped_pixels", "sum"), largest_value=("largest_value", "max"))
    window["largest_value"] = window["largest_value"].round(4)
    constants = t["calibration"].round(6)
    near = t["near_duplicates"]
    return [
        "## Data", "",
        (f"A crystal is left out with all its views if `{exclusion['criterion'].split(';')[0]}`, tolerance "
        f"{s.r7['census']['metric_tolerance']:g}. This removes {exclusion['parents']:,} crystals of "
        f"{exclusion['families']:,} families. Largest metric change among the crystals that stay: "
        f"{exclusion['largest_kept_metric_change']:.3g}. Exclusion list SHA-256 `{exclusion['sha256']}`."), "",
        "Views per check. A view counts at the first check that it fails.", "",
        markdown(wide.reset_index().to_dict("records"), {"role": "Role", "outcome": "Outcome", "U": "U", "Z": "Z",
                                                          "F": "F"}), "",
        "Crystals and families per crystal system:", "",
        markdown(systems.to_dict("records"), {
            "role": "Role", "system": "System", "parents_before": "Crystals before", "parents_used": "Crystals used",
            "families_before": "Families before", "families_used": "Families used"}), "",
        "Frames in use:", "", markdown(t["coverage_by_role"].to_dict("records"), {
            "part": "Part", "kind": "Kind", "families": "Families", "parents": "Crystals", "views": "Views",
            "frames": "Frames", "accepted_sites": "Accepted sites", "unresolved_sites": "Unresolved sites"}), "",
        (f"The three stored potential planes of a depth agree within {t['registration']['shift_px_max'].max():.3g} px; "
         "the largest median displacement of strong peaks is "
         f"{t['registration']['displacement_px_max'].max():.3g} px. {int(near['candidate'].sum())} pairs of views are "
         f"near duplicates and {int(near['parallel'].sum())} pairs have parallel requested directions."), "",
        "Input window, all opened planes:", "", markdown(window.to_dict("records"), {
            "kind": "Views", "alpha_mrad": "mrad", "planes": "Planes", "clipped_pixels": "Clipped pixels",
            "largest_value": "Largest value"}), "",
        "Constants from the original training views only:", "", markdown(constants.to_dict("records"), {
            "alpha_mrad": "mrad", "disk_radius_px": "Disk radius (px)", "smallest_area_px": "Smallest area (px)",
            "largest_area_px": "Largest area (px)", "visible_threshold_C": "Visible above C",
            "I_p90": "Bright above I", "I_p99": "Very bright above I", "C_p90": "Bright in contrast above C"}), "",
        probe_text(constants), ""]


def training_text(s: Settings, protocol: Mapping[str, Any], t: Mapping[str, pd.DataFrame]) -> list[str]:
    """The part of the record on model, schedule and fits.

    .. code-block:: python

        training_text(s, protocol, tables)
    """
    schedule, model = protocol["schedule"], protocol["model"]
    optimizer = protocol["science"]["optimizer"]
    shown = [{"arm": A.NAMES[a], **{k: v[k] for k in ("exposures", "unique_frames")},
              "slot": ", ".join(f"{n} {k}" for k, n in v["views_per_slot"].items() if n)}
             for a, v in schedule["arms"].items()]
    h, fits = t["learning_curves"], []
    for a, k in main_fits(s):
        own = h[(h["arm"] == a) & (h["seed"] == k)].sort_values("pass")
        last = own.iloc[-1]
        fits.append({"fit": f"{A.NAMES[a]}, seed {k}", "updates": int(last["update"]),
                     "train": f"{last['train_loss']:.4g}", "val": f"{last['val_loss']:.4g}",
                     "before": f"{own.iloc[0]['val_loss']:.4g}", "minutes": f"{last['train_seconds'] / 60:.1f}"})
    return [
        "## Training", "",
        (f"One network with {model['parameters']:,} parameters, random initial weights, the same for both trainings of "
         f"a seed. AdamW, learning rate {optimizer['lr']:g} to {optimizer['min_lr']:g} (cosine), batch "
         f"{optimizer['effective_batch']}, {optimizer['precision']}. {schedule['slots']:,} frames per pass, "
         f"{schedule['passes']} passes. Schedule SHA-256 `{schedule['schedule_sha256']}`."), "",
        markdown(shown, {"arm": "Training", "exposures": "Frames shown", "unique_frames": "Different frames",
                         "slot": "Views per training slot"}), "",
        markdown(fits, {"fit": "Fit", "updates": "Updates", "train": "Training loss, last pass",
                        "before": "Panel loss before", "val": "Panel loss after", "minutes": "Minutes"}), "",
        "Initial weights: " + ", ".join(f"seed {k} `{v}`" for k, v in model["initial_state_sha256"].items()) + ".", "",
        "Differences from the defaults of the installed Spotiflow package:", "",
        *(f"- {x}" for x in protocol["installed_spotiflow"]["deviations"]), ""]


def results_text(s: Settings, decisions: Mapping[str, Any], t: Mapping[str, pd.DataFrame]) -> list[str]:
    """The part of the record on scores, families, transfer and the decision.

    .. code-block:: python

        results_text(s, decisions, tables)
    """
    seeds, p = s.r7["training"]["seeds"], decisions["primary"]
    names = {"weak@50": "Weak sites", "visible_weak@50": "Visible weak sites", "visible@50": "Visible sites",
             "bright_ref@50": "Bright true sites", "all@50": "All sites", "pair_primary@50": "Close pairs",
             "weak@50_1px": "Weak sites, 1 px", "ap": "Average precision", "bright_fp@recall":
             "Bright FP per frame at equal recall", "brightest_fp@recall": "Very bright FP per frame at equal recall"}
    marks = {f"weak@{m}": f"Weak sites at {m} FP per frame" for m in s.r5["evaluation"]["fp_marks"]}
    weights, balanced = decisions["family_weights"], t["family_balanced"]
    balanced = balanced[balanced["group"] == "weak"].assign(
        Original=lambda d: d["Original"].map(lambda v: A.number(v, "recall")),
        Mixed=lambda d: d["Mixed"].map(lambda v: A.number(v, "recall")),
        difference=lambda d: d["difference"].map(lambda v: A.signed(v, "recall")))
    cut = t["frozen_cutoffs"]
    cut = cut[(cut["part"] == "primary") & cut["scope"].isin(("pooled", *KINDS))].assign(
        fit=lambda d: [f"{A.NAMES.get(a, a)}, seed {k}" for a, k in zip(d["arm"], d["seed"], strict=True)],
        fp_per_frame=lambda d: d["fp_per_frame"].round(2),
        recall=lambda d: d["recall"].map(lambda v: A.number(v, "recall")),
        precision=lambda d: d["precision"].map(lambda v: A.number(v, "recall")))
    more = t["additional_views"]
    more = more[(more["group"] == "weak") & (more["views"] != "primary")].assign(
        fit=lambda d: [f"{A.NAMES.get(a, a)}, seed {k}" for a, k in zip(d["arm"], d["seed"], strict=True)],
        sites=lambda d: d["sites"].astype(int), pooled=lambda d: d["pooled"].map(lambda v: A.number(v, "recall")),
        balanced=lambda d: d["balanced"].map(lambda v: A.number(v, "recall")))
    support, effect = p["support"], p["effect"]
    without = decisions["without_repeated_views"]
    return [
        "## Results", "",
        (f"Recall at {s.r5['evaluation']['budget']:g} counted false positives per frame, interpolated between two real "
        "lists. ZF is the mean of zone and free views."), "",
        markdown(effect_rows(t["effects"], names, ("ZF", "Z", "F", "U"), seeds), EFFECT), "",
        "Weak sites per angle and at other rates:", "",
        markdown(effect_rows(t["effects"], marks, ("ZF", *(f"{k}_{a}" for k in ("ZF", "U") for a in ANGLES)), seeds),
                 EFFECT), "",
        "Weak recall if every family counts the same:", "", markdown(balanced.to_dict("records"), {
            "kind": "Views", "seed": "Seed", "Original": "Repeated original", "Mixed": "Mixed views",
            "difference": "Change", "families": "Families", "families_without_sites": "Families without sites"}), "",
        "Weight of the families: " + "; ".join(
            f"{k} {v['families']} families act like {v['effective_families']:.1f} equal ones, the largest holds "
            f"{100 * v['largest'][0]['share']:.0f} % of the weak sites" for k, v in weights.items()) + ".", "",
        ("Cutoffs frozen at 50 false positives per frame over all primary views (pooled) or on original views (U), "
        "applied unchanged:"), "", markdown(cut.to_dict("records"), {
            "fit": "Fit", "cutoff_from": "Cutoff from", "scope": "Views", "fp_per_frame": "FP per frame",
            "precision": "Precision", "recall": "Recall", "tp": "TP", "fp": "FP", "fn": "FN", "ignored": "Ignored"}),
        "",
        "Weak recall on the other views of the same crystals at the pooled cutoff:", "",
        markdown(more.to_dict("records"), {
            "fit": "Fit", "views": "Views used", "kind": "Kind", "views_used": "Views", "sites": "Weak sites",
            "pooled": "Pooled", "balanced": "Mean over families"}),
        "", "## Decision", "",
        markdown([
            {"field": "Data validity", "value": p["data_validity"]["status"], "why": "; ".join(
                p["data_validity"]["reasons"]) or "no problem found"},
            {"field": "Effect", "value": effect["status"], "why": "; ".join(effect.get("reasons", [])) or
             "all conditions met"},
            {"field": "Support", "value": support["status"], "why": f"{support.get('families')} families, "
             f"{support.get('valid_draws')} of {support.get('draws')} draws defined, range without one family "
             + " to ".join(A.signed(v, "recall") for v in support.get("range", [math.nan, math.nan]))
             + (f"; fragile: another recommendation without {', '.join(alone)}" if (
                 alone := support.get("action_changes_without")) else "; fragile" if support.get("fragile") else
                "; not fragile")},
            {"field": "Safeguards", "value": p["safeguards"]["status"], "why": "; ".join(
                f"{k}: {v['status']}, lower bound {A.signed(v['low'], 'recall')}"
                for k, v in p["safeguards"].get("each", {}).items())},
            {"field": "Trade-offs", "value": len(p["trade_offs"]), "why": "; ".join(p["trade_offs"]) or "none"},
            {"field": "Recommendation", "value": p["recommendation"]["action"], "why": p["recommendation"]["reason"]}],
            {"field": "Field", "value": "Status", "why": "Reason"}), "",
        (f"Declared before the comparison: useful gain {100 * effect['minimum']:g} points in the mean, both seeds "
        "favorable, lower bound above zero; visible and bright true sites may not lose more than "
        f"{100 * s.r7['rules']['safeguard']:g} point (lower bound)."), "",
        f"Without nearly repeated views: {without['note']}.", ""]


def route_rows(branches: Mapping[str, Any]) -> list[dict[str, str]]:
    """Losses, benefits and risks of the later comparisons as text, with one number per seed.

    .. code-block:: python

        route_rows(branches)[0]["plausible"]        # '9.1 and 9.3'
    """
    def both(values: Sequence[float | None], scale: float = 100.0, digits: int = 1) -> str:
        return " and ".join("undefined" if v is None or not math.isfinite(v) else f"{scale * v:.{digits}f}"
                            for v in values)

    rows = []
    for r in branches["routes"]:
        counted, risks = r["route"] in ("bright errors", "subpixel refinement"), r["risks"]
        rows.append({
            "route": r["route"], "status": r["status"], "reason": r["reason"],
            "loss": "; ".join(f"{k}: {both(v, 1.0, 2) if counted else both(v) + ' %'}"
                              for k, v in r["largest_loss"].items()),
            "recoverable": both(r["recoverable"]), "plausible": both(r["plausible_benefit"]),
            "visible": both(risks["visible_share_of_the_loss"]) if "visible_share_of_the_loss" in risks else "-",
            "bright": both(risks["bright_true_recall"])})
    return rows


def record_text(s: Settings, protocol: Mapping[str, Any], decisions: Mapping[str, Any], branches: Mapping[str, Any],
                rows: Sequence[Mapping[str, Any]], costs: Mapping[str, Any], figures: pd.DataFrame,
                t: Mapping[str, pd.DataFrame]) -> str:
    """``record.md``: everything that a later round or a reviewer needs, with pointers to the tables.

    .. code-block:: python

        record_text(s, protocol, decisions, branches, rows, costs, figures, tables)
    """
    r, env = protocol["revision"], protocol["environment"]
    uncommitted = [x for x in str(r["status"]).splitlines() if x]
    identity = [
        ("Experiment", protocol["experiment_id"]), ("Protocol SHA-256", protocol["identity_sha256"]),
        ("Data version", protocol["dataset_version"]), ("Code revision", r["commit"]),
        ("Uncommitted changes", f"{len(uncommitted)} entries, SHA-256 of the difference {r['diff_sha256']}"),
        ("Protocol frozen (UTC)", protocol["created_utc"]), ("Package written (UTC)", utc()),
        ("Seeds", ", ".join(map(str, s.r7["training"]["seeds"])) + " for training, 0 for the bootstrap"),
        ("GPU", costs["timing"]["device"]), ("Python", env["python"]),
        ("Packages", ", ".join(f"{k} {env['versions'][k]}" for k in ("torch", "spotiflow", "numpy", "pandas")))]
    diagnostics = [x for x in rows if x["id"] in ("lost weak sites", "coverage and chance", "background", "lattice",
                                                  "bright errors", "close pairs", "flow", "queries")]
    out = [
        "# Scientific record of Round 7", "", WAITING, "",
        ("Question: on crystal families held out of the detector training, how much weak-site recall is gained by "
         "replacing two repeated views with two native simulations, at the same number of optimizer updates and the "
         "same number of false positives per frame?"), "",
        "## Identity", "", markdown([{"k": k, "v": v} for k, v in identity], {"k": "Field", "v": "Value"}), "",
        ("Units: positions in detector pixels of 0.02 1/angstrom, row then column, beam at (128, 128); intensities as "
        "fractions of the beam; angles in mrad; thickness in angstrom."), "",
        *data_text(s, protocol, t), *training_text(s, protocol, t), *results_text(s, decisions, t),
        "## Diagnostics", "",
        ("Integer counts belong to the longest real list with at most 50 false positives per frame, not to the "
         "interpolated values above."), ""]
    for x in diagnostics:
        links = ", ".join(f"[{Path(e).name.removesuffix('.csv.gz')}]({e})" for e in x["evidence"])
        out += [" ".join((f"**{x['question']}** {x['effect']}. {x['conclusion']} Based on {x['based_on']}.",
                          *x["limitations"], f"Tables: {links}.")), ""]
    out += [
        "## Conditional checks and later comparisons", "",
        markdown(branches["extensions"], {"stage": "Schedule check", "status": "Trigger", "decision": "Decision",
                                          "decision_reason": "Reason"}), "",
        markdown(route_rows(branches), ROUTES), "",
        ("Pairs of numbers belong to seeds 0 and 1. Benefits are points of recall, for bright errors the percentage of "
         "these errors. The plausible benefit decides the status. Among supported comparisons, the one with the "
         "largest recoverable loss in units of its minimum is recommended."), "",
        f"Recommended: {A.next_text(branches)}. {branches['limitation']}", "",
        "## Costs", "", *(f"- {x}" for x in costs_text(costs)), "",
        "## Choices of this implementation", "", *(f"- {x}" for x in CHOICES), "",
        "## Limits", "", f"- {decisions['statement']}", *(f"- {x}" for x in LIMITS), "",
        "## Figures", ""]
    for f in figures.to_dict("records"):
        source = ", ".join(f"[{Path(x).name.removesuffix('.csv.gz')}]({x})" for x in f["sources"].split("; "))
        out += [f"![{f['title']}]({f['file']})", "", f"**{f['title']}.** {f['caption']} Source: {source}.", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------------------------------------


def _figures_task(job: tuple[Path, float, dict[str, float], dict[str, float]]) -> pd.DataFrame:
    from bragg_spotiflow.round7.figures import draw_all

    return draw_all(*job)


def _examples_task(job: tuple[Settings, Path]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    from bragg_spotiflow.round7.examples import build_examples

    return build_examples(*job)


def own_files(folder: Path) -> list[str]:
    """Files that the package itself wrote, from its checksum list.

    .. code-block:: python

        own_files(s.package)
    """
    return list(checksums(folder))


def checksums(folder: Path) -> dict[str, str]:
    """The checksum list of a package as file -> SHA-256, empty without a list.

    .. code-block:: python

        checksums(s.package)["summary.md"]
    """
    path = folder / "SHA256SUMS"
    return dict(x.split("  ", 1)[::-1] for x in path.read_text().splitlines()) if path.is_file() else {}


def write_sums(folder: Path, files: Iterable[str]) -> None:
    """``SHA256SUMS`` over the given files.

    .. code-block:: python

        write_sums(folder, own_files(folder))
    """
    (folder / "SHA256SUMS").write_text("".join(f"{sha256_file(folder / f)}  {f}\n" for f in sorted(files)))


def install(build: Path, target: Path) -> None:
    """Put a finished build in place of the previous package. Files that somebody added to the old one are carried over.

    Raises
    ------
    RuntimeError
        If the target exists and is not a package of this experiment.

    .. code-block:: python

        install(Path("reports/x.building"), Path("reports/x"))
    """
    old = target.with_name(f"{target.name}.old")
    if old.exists() and target.exists():                        # an earlier call stopped after the second rename
        shutil.rmtree(old)
    elif old.exists():                                          # an earlier call stopped between the two renames
        old.rename(target)
    if target.exists():
        marker = target / "metadata" / "package.json"
        same = marker.is_file() and read_json(marker)["experiment_id"] == read_json(
            build / "metadata" / "package.json")["experiment_id"]
        if not same:
            raise RuntimeError(f"{target} exists and is not a package of this experiment; nothing was replaced")
        own = {*own_files(target), "SHA256SUMS"}
        for path in target.rglob("*"):
            rel = path.relative_to(target).as_posix()
            if path.is_file() and rel not in own and not (build / rel).exists():
                (build / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, build / rel)
        target.rename(old)
    build.rename(target)
    shutil.rmtree(old, ignore_errors=True)


def publish(s: Settings, workers: int) -> dict[str, Any]:
    """Build the package from the saved results and install it; it stays marked as unverified.

    .. code-block:: python

        publish(s, 60)["questions"]
    """
    root, roots = s.layout.root, known_roots(s)
    protocol, decisions, branches = (read_json(root / f"{k}.json") for k in ("protocol", "decisions", "branches"))
    target = s.package
    target.parent.mkdir(parents=True, exist_ok=True)
    build = target.with_name(f"{target.name}.building")
    shutil.rmtree(build, ignore_errors=True)
    tables = dict(write_tables(s, build))
    costs, tables["jobs"] = accounting(s, tables)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2 if workers > 1 else 1, mp_context=context) as pool:
        drawn = pool.submit(_figures_task, (build, float(s.r5["evaluation"]["budget"]), dict(s.r7["rules"]),
                                            decisions["recall_targets"]))
        shown = pool.submit(_examples_task, (s, build))
        figures, (cases, more) = drawn.result(), shown.result()
    figures = pd.concat([figures, cases], ignore_index=True)
    tables |= more | {"figures": figures}
    for name in ("jobs", "figures", *more):
        write_csv(tables[name], build / "tables" / f"{name}.csv.gz")
    rows = A.build(tables, decisions, branches, s.r7)
    program = Path(sys.argv[0])
    configuration = {"round7": s.r7, "round5_evaluation": s.r5["evaluation"], "a8_rule": s.rule,
                     "command": [f"{program.parent.name}/{program.name}", *sys.argv[1:]]}
    package = {"schema": SCHEMA, "experiment_id": s.r7["experiment_id"], "created_utc": utc(),
               "protocol_sha256": protocol["identity_sha256"], "fits": [fit_name(a, k) for a, k in main_fits(s)],
               "synthetic": bool(s.r7.get("smoke"))}
    for name, content in {"package": package, "protocol": protocol, "configuration": configuration,
                          "decisions": decisions, "branches": branches, "questions": rows, "accounting": costs}.items():
        write_strict(build / "metadata" / f"{name}.json", portable(content, roots))
    texts = {"summary.md": summary_text(s, rows, decisions, branches, costs, figures),
             "record.md": record_text(s, protocol, decisions, branches, rows, costs, figures, tables)}
    for name, text in texts.items():
        (build / name).write_text(portable(text, roots), encoding="utf-8")
    schema, unknown = schema_table(root, build)
    write_csv(schema, build / "schema.csv")
    write_csv(schema, root / "schema.csv")
    write_sums(build, [p.relative_to(build).as_posix() for p in build.rglob("*") if p.is_file()])
    install(build, target)
    return {"questions": len(rows), "tables": len(tables), "figures": len(figures), "undocumented": unknown}


# ---------------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------------


ABSOLUTE = re.compile(r"(?<![\w.>~-])/(?:pscratch|global|tmp|home|users|opt|usr|var|mnt|scratch|dvs_ro)/", re.I)
MAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def check_package(folder: Path) -> list[str]:
    """Problems of an installed package: files, strict JSON, links, figures and their sources, schema, foreign paths.

    .. code-block:: python

        check_package(s.package)        # []
    """
    import gzip

    from PIL import Image

    own, sums = own_files(folder), checksums(folder)
    problems = [f"{f} is missing" for f in (*REQUIRED, *own) if not (folder / f).is_file()]
    if problems:
        return sorted(set(problems))

    def reject(value: str) -> None:
        raise ValueError(f"{value} in JSON")

    for f in own:
        path = folder / f
        if sha256_file(path) != sums[f]:
            problems.append(f"{f} differs from its checksum")
        if path.suffix == ".png":
            try:
                with Image.open(path) as image:
                    image.load()
            except OSError:
                problems.append(f"{f} does not open")
            continue
        raw = path.read_bytes()
        text = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8")
        problems += [f"{f} holds an absolute path or address: {m.group(0)}" for m in (ABSOLUTE.search(text),
                                                                                     MAIL.search(text)) if m]
        if path.suffix == ".json":
            try:
                json.loads(text, parse_constant=reject)
            except ValueError as err:
                problems.append(f"{f}: {err}")
        if path.suffix == ".md":
            links = re.findall(r"\]\(([^)]+)\)", text)
            problems += [f"{f} links to {x}, which is not in the package" for x in links if x not in own]
    figures = pd.read_csv(folder / "tables" / "figures.csv.gz")
    images = {f for f in own if f.endswith(".png")}
    problems += [f"figure list and folder differ: {f}" for f in sorted(images ^ set(figures["file"]))]
    problems += [f"{r.file}: its source {x} is missing" for r in figures.itertuples() for x in r.sources.split("; ")
                 if x not in own]
    schema = pd.read_csv(folder / "schema.csv", keep_default_na=False)
    known = set(zip(schema["table"], schema["column"], strict=True))
    for f in own:
        if f.startswith("tables/"):
            problems += [f"{f}: column {c} has no description" for c in pd.read_csv(folder / f, nrows=0).columns
                         if (table_of(f), c) not in known]
    questions = read_json(folder / "metadata" / "questions.json")
    problems += [f"question {q['id']}: {k} is empty" for q in questions
                 for k in ("question", "methods", "effect", "uncertainty", "based_on", "status", "conclusion")
                 if not q[k]]
    problems += [f"question {q['id']}: {x} is missing" for q in questions for x in q["evidence"] if x not in own]
    return problems


def check_archive(folder: Path) -> list[str]:
    """Problems of the ZIP: damage, absolute or unexpected names, content that differs from the checksum list.

    .. code-block:: python

        check_archive(s.package)        # []
    """
    import hashlib

    problems, expected = [], checksums(folder)
    with zipfile.ZipFile(folder.with_suffix(".zip")) as z:
        if z.testzip() is not None:
            problems.append("the ZIP is damaged")
        inside = {n.removeprefix(f"{folder.name}/"): n for n in z.namelist()}
        if set(inside) != {*expected, "SHA256SUMS"} or any(n.startswith(("/", "..")) for n in inside):
            problems.append("the ZIP does not hold exactly the files of the package")
        else:
            problems += [f"{k} differs inside the ZIP" for k, v in expected.items()
                         if hashlib.sha256(z.read(inside[k])).hexdigest() != v]
    return problems


def seal_package(s: Settings, result: Mapping[str, Any]) -> dict[str, Any]:
    """Write the outcome of all checks into the package, renew the checksums and pack the ZIP.

    .. code-block:: python

        seal_package(s, {"verified": True, "problems": []})["zip_bytes"]
    """
    folder, good = s.package, bool(result["verified"])
    status = "Status: verified. An independent recount from the saved detections agrees with every number compared." \
        if good else f"Status: NOT VERIFIED, {len(result['problems'])} problems. See metadata/verification.json."
    for name in ("summary.md", "record.md"):
        path = folder / name
        path.write_text(re.sub(r"^Status: .*$", status, path.read_text(encoding="utf-8"), count=1, flags=re.MULTILINE),
                        encoding="utf-8")
    write_strict(folder / "metadata" / "verification.json", portable(dict(result) | {"utc": utc()}, known_roots(s)))
    files = sorted({*own_files(folder), "metadata/verification.json"})
    write_sums(folder, files)
    archive = folder.with_suffix(".zip")
    partial = archive.with_name(f"{archive.name}.tmp")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as z:
        for f in (*files, "SHA256SUMS"):
            z.write(folder / f, f"{folder.name}/{f}")
    partial.replace(archive)
    late = check_archive(folder)
    return {"verified": good and not late, "problems": [*result["problems"], *late], "package": str(folder),
            "zip": str(archive), "zip_sha256": sha256_file(archive), "zip_bytes": archive.stat().st_size,
            "files": len(files) + 1}


__all__ = ["CHOICES", "LIMITS", "accounting", "check_archive", "check_package", "install", "known_roots", "markdown",
           "own_files", "portable", "publish", "schema_table", "seal_package", "write_strict"]
