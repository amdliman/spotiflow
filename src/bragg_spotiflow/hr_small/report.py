"""One Markdown report with its tables, figures, checksums and run manifest, written from saved results only.

.. code-block:: python

    write_report(load_study())["file"]
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import code_revision, read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import agreement as A
from bragg_spotiflow.hr_small import candidates as C
from bragg_spotiflow.hr_small import figures as G
from bragg_spotiflow.hr_small import normalization as N
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small import rules as U
from bragg_spotiflow.hr_small import training as T
from bragg_spotiflow.hr_small import unmatched as M
from bragg_spotiflow.hr_small.evaluate import CELLS, VISIBILITY, lists_of, names_of
from bragg_spotiflow.hr_small.misses import REASONS
from bragg_spotiflow.hr_small.predict import sampled_layer
from bragg_spotiflow.hr_small.settings import (
    BASE,
    CHALLENGERS,
    CONTRASTS,
    KINDS,
    ONE_SEED,
    RAW,
    SEEN,
    SYSTEMS,
    HRStudy,
    finished,
    receipt,
    write_receipt,
)
from bragg_spotiflow.rotated.report import agreement, grid, number, pct, points_of, signed
from bragg_spotiflow.rotated.scorecard import paths
from bragg_spotiflow.round7.budget import BudgetError, Scheduler, events, gpu_count
from bragg_spotiflow.round7.settings import fit_name

MOVED = 0.01                             # change of the panel recall that is worth a flag
EVALUATED = ("scorecard", "flow_scorecard", "flow_gains", "effects", "flow", "points", "counts", "radius_counts",
             "paired_errors", "missed", "center_errors", "rescues", "pair_rescues", "film", "contributions", "cells",
             "residuals")
SEEN_AS = {"visible": "visible", "below_cutoff": "below the visibility threshold", "undefined": "visibility undefined"}
PREFLIGHT = "reports/sf-bragg-hr-small-preflight.md"


# ---------------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------------


def learning_summary(learning: pd.DataFrame) -> pd.DataFrame:
    """Panel recall at the end of every fit with its last two changes, and what they say about the training.

    ``unstable``: the last two changes have opposite signs and both exceed one point. ``still improving``: the last
    one, or both together, gain more than a point. ``deteriorating``: they lose that much. Nothing is chosen from it.

    .. code-block:: python

        learning_summary(learning)[["system", "final", "state"]]
    """
    rows = []
    for system, own in learning.groupby("system", sort=False):
        v = own.sort_values("pass")["val_all50"].to_numpy(np.float64)
        before, last = (float(v[-1 - k] - v[-2 - k]) if len(v) > k + 1 else math.nan for k in (1, 0))
        both = before + last
        state = "undefined" if not math.isfinite(both) else \
            "unstable" if before * last < 0 and min(abs(before), abs(last)) > MOVED else \
            "still improving" if max(last, both) > MOVED else "deteriorating" if min(last, both) < -MOVED else "steady"
        rows.append({"system": system, "passes": int(own["pass"].max()), "final": float(v[-1]), "best": float(
            np.nanmax(v)), "change_before_last": before, "change_last": last, "state": state})
    return pd.DataFrame(rows)


def cost_table(s: HRStudy, latency: pd.DataFrame) -> pd.DataFrame:
    """Parameters, training time and memory of every system, and its time per frame.

    .. code-block:: python

        cost_table(s, latency)[["system", "parameters", "gpu_hours", "peak_gpu_gb"]]
    """
    protocol, plan, rows = read_json(s.layout.root / "protocol.json"), P.chosen(s), []
    for system in SYSTEMS:
        done = read_json(s.layout.fit_dir(system, s.seed) / "done.json")
        seen = pd.read_csv(s.layout.fit_dir(system, s.seed) / "history.csv")
        parts = protocol["initial"][system]["components"]
        row = {"system": system, "parameters": sum(r["parameters"] for r in parts),
               "parameters_deployed": sum(r["parameters"] for r in parts if r["deployed"]),
               "updates": done["update"], "gpu_hours": done["train_seconds"] / 3600,
               "seconds_per_update": done["train_seconds"] / done["update"],
               "planned_seconds_per_update": plan["cost"]["update"][system],
               "peak_gpu_gb": float(seen["gpu_peak_bytes"].max()) / 1e9 if "gpu_peak_bytes" in seen else math.nan}
        for r in latency[latency["system"] == system].to_dict("records"):
            row |= {f"{k}_batch{int(r['batch'])}": float(r[k]) for k in (
                "network_median_ms", "network_p90_ms", "with_decoding_median_ms", "with_decoding_p90_ms",
                "network_frames_per_second")}
            row[f"inference_peak_gb_batch{int(r['batch'])}"] = float(r["peak_bytes"] or math.nan) / 1e9
        rows.append(row)
    return pd.DataFrame(rows)


def export_tables(s: HRStudy, folder: Path) -> dict[str, pd.DataFrame]:
    """Copy the published tables into the package with all digits: small ones as CSV, large ones as Parquet.

    .. code-block:: python

        export_tables(s, package / "tables")["scorecard"]
    """
    folder.mkdir(parents=True, exist_ok=True)
    out = {k: pd.read_parquet(s.layout.scored / f"{k}.parquet") for k in EVALUATED}
    out["curves"] = pd.concat([pd.read_parquet(paths(s, k, s.seed)["curves"]) for k in lists_of()], ignore_index=True)
    out["learning"] = pd.concat([pd.read_csv(s.layout.fit_dir(k, s.seed) / "history.csv").assign(system=k)
                                 for k in SYSTEMS], ignore_index=True)
    out["learning_summary"] = learning_summary(out["learning"])
    out["latency"] = pd.read_parquet(s.layout.accounting / "latency.parquet")
    out["cost"] = cost_table(s, out["latency"])
    out["batch_agreement"] = A.table(A.require(s))
    out["schedules"] = pd.DataFrame(P.table(P.chosen(s)["options"]))
    initial = read_json(s.layout.root / "protocol.json")["initial"]
    out["parameters"] = pd.DataFrame([{"system": k, **r} for k in SYSTEMS for r in initial[k]["components"]])
    out["film_changes"] = pd.concat([pd.read_parquet(
        s.layout.proposals / f"{fit_name(k, s.seed)}_film_changes.parquet").assign(system=k) for k in SYSTEMS],
        ignore_index=True)
    out |= training_tables(s) | {name: pd.read_parquet(M.paths(s)[k]) for name, k in (
        ("unmatched", "records"), ("unmatched_summary", "summary"), ("unmatched_examples", "examples"))}
    for k, t in out.items():
        t.to_parquet(folder / f"{k}.parquet", index=False) if len(t) > 5000 else t.to_csv(folder / f"{k}.csv",
                                                                                         index=False)
    return out


def training_tables(s: HRStudy) -> dict[str, pd.DataFrame]:
    """What the fits logged: the diagnostics of the inspected updates, the comparison of the normalization statistics,
    the target coverage and the costs that the GPU measured before the first fit.

    .. code-block:: python

        training_tables(s)["normalization"][["system", "statistics", "val_all50"]]
    """
    traces, compared = [], []
    for k in SYSTEMS:
        t = pd.read_parquet(s.layout.fit_dir(k, s.seed) / "trace.parquet")
        traces.append(t[t["weights_backbone"].notna()].assign(system=k))
        r = read_json(N.paths(s, k)[1])
        compared += [{"system": k, "panel_batch": r["batch"], **x} for x in r["panel"]]
        compared.append({"system": k, "panel_batch": r["batch"], "statistics": "change", **r["change"]})
    measured = []
    for r in P.measurements(s, read_json(s.layout.root / "timing.json")):
        flat = {f"{x}_{n}_passes": v for x in ("system_h", "study_h") for n, v in r[x].items()}
        measured.append({k: v for k, v in r.items() if k not in ("system_h", "study_h")} | flat)
    return {"diagnostics": pd.concat(traces, ignore_index=True), "normalization": pd.DataFrame(compared),
            "target_coverage": pd.read_parquet(s.layout.manifest / "target_coverage.parquet"),
            "measured": pd.DataFrame(measured)}


def run_record(s: HRStudy) -> dict[str, Any] | None:
    """``run.json`` of a run with a fixed number of epochs (:mod:`.epochs`); ``None`` for the study itself.

    .. code-block:: python

        run_record(s)["run"]["run_id"]        # 'sf-bragg-hr-small-5ep-s0-v1'
    """
    path = s.layout.root / "run.json"
    return read_json(path) if path.is_file() else None


def frames_shown(s: HRStudy, passes: int) -> tuple[int, int]:
    """Training frames shown to every system in all passes, and how many of them are different.

    The prepared schedule counts them up to its own largest number of passes. A run with more has counted its own.

    .. code-block:: python

        frames_shown(s, 50)        # (801600, 160173)
    """
    run = run_record(s)
    if run is None:
        seen = finished(s, "schedule")["record"]["seen"][str(passes)]
        return seen["frames_shown"], seen["distinct_frames"]
    last = run["shown"][-1]
    if last["epoch"] * run["run"]["passes_per_epoch"] != passes:
        raise RuntimeError(f"run.json counts the frames of {last['epoch']} epochs, not of {passes} passes")
    return last["frames"], last["different"]


def run_jobs(s: HRStudy) -> dict[str, Any]:
    """Every GPU job of a run with one job per model: the time that it saw itself, and what Slurm charged.

    A job that ended before Python started is known from the GPU samples of its batch script. ``charged_gpu_hours`` is
    ``None`` if Slurm does not answer or does not know every job.

    .. code-block:: python

        run_jobs(s)["charged_gpu_hours"]        # 76.4
    """
    jobs: dict[str, dict[str, Any]] = {p.stem.removeprefix("gpu_util_"): {"system": None, "observed_seconds": None}
                                       for p in sorted(s.layout.logs.glob("gpu_util_*.csv"))}
    first: dict[str, float] = {}
    for line in (s.layout.accounting / "gpu_units.jsonl").read_text().splitlines():
        row = json.loads(line)
        job, start = str(row["job"]), first.setdefault(str(row["job"]), row["time"])
        own = jobs.setdefault(job, {"system": None})
        own |= {"system": row.get("system") or own["system"], "observed_seconds": row["time"] - start}
    for job, start in first.items():                      # a killed job wrote no last line, but its memory samples
        samples = s.layout.logs / f"memory_{job}.csv"
        if samples.is_file():
            last = float(samples.read_text().splitlines()[-1].split(",")[0])
            jobs[job]["observed_seconds"] = max(jobs[job]["observed_seconds"], last - start)
    ids = [k for k in jobs if k.isdigit()]
    try:
        text = Scheduler().run("sacct", "-X", "-n", "-P", "-j", ",".join(ids), "-o",
                               "JobID,JobName%60,State,ElapsedRaw,AllocTRES") if ids else ""
    except BudgetError:
        text = ""
    for line in text.splitlines():
        job, name, state, elapsed, tres = line.split("|")
        jobs[job] |= {"name": name, "state": state, "charged_seconds": int(elapsed) * gpu_count(tres)}
    known = bool(jobs) and all("charged_seconds" in r for r in jobs.values())
    return {"attempts": [{"job": k, **r} for k, r in jobs.items()],
            "observed_gpu_hours": sum(r["observed_seconds"] or 0.0 for r in jobs.values()) / 3600,
            "charged_gpu_hours": sum(r["charged_seconds"] for r in jobs.values()) / 3600 if known else None}


def gpu_record(s: HRStudy) -> dict[str, Any]:
    """Every GPU attempt of the ledger with its request and the time that the job saw itself, and the CPU jobs.

    The final charge of Slurm appears some minutes after a job; ``status`` of the launcher always shows it.

    .. code-block:: python

        gpu_record(s)["attempts"]
    """
    folder, rows, cpu = s.layout.budget, {}, []
    for e in events(folder):
        if e["event"] == "intent":
            rows[e["token"]] = {"token": e["token"], "requested_seconds": e["seconds"], "job": None}
        elif e["event"] == "submitted":
            rows[e["token"]]["job"] = e["job"]
        elif e["event"] == "cpu":
            cpu.append({"kind": e["kind"], "job": e["job"]})
    for token, r in rows.items():
        path = folder / "observed" / f"{token}.json"
        seen = read_json(path) if path.is_file() else None
        r |= {"job": r["job"] or (seen or {}).get("job"),
              "observed_seconds": seen["last"] - seen["start"] if seen else None}
    return {"attempts": list(rows.values()), "cpu_jobs": cpu,
            "observed_gpu_hours": sum(r["observed_seconds"] or 0.0 for r in rows.values()) / 3600}


def warnings_of(s: HRStudy, tables: Mapping[str, pd.DataFrame], d: Mapping[str, Any], names: Mapping[str, str]
                ) -> list[str]:
    """Signs of trouble that limit a conclusion: short or unfinished training, missing support, unusual lists.

    .. code-block:: python

        warnings_of(s, tables, decisions, names)        # []
    """
    out, plan = [], P.chosen(s)
    if plan["limited_evidence"]:
        out.append(f"{plan['passes']} passes were affordable, fewer than the target of {plan['target_passes']}: "
                   "limited training evidence, valid for this training horizon only")
    batch, physical = int(s.v2["train"]["effective_batch"]), int(plan["policy"]["batch"])
    if physical < batch:
        out.append(("**" if physical <= 2 else "") + f"Batch normalization saw {physical} image"
                   + ("s" if physical > 1 else "") + " at a time during the training of all three systems, although "
                   f"one update used {batch}" + ("**" if physical <= 2 else "") + ". New statistics after the training "
                   "correct the running averages, not the noise that small batches put into the gradients")
    out.append("the learning rate falls along a cosine, so a flat end of a learning curve does not show convergence")
    for r in tables["learning_summary"].to_dict("records"):
        if r["state"] not in ("steady", "undefined"):
            out.append(f"{names[r['system']]} was {r['state']} at the end: its panel recall changed by "
                       f"{points_of(r['change_before_last'])} and {points_of(r['change_last'])} points in the last two "
                       "passes, so conclusions hold for this training horizon only")
    for name, v in d["comparisons"].items():
        if v["verdict"] == "unresolved":
            out.append(f"{name} is unresolved: a required value or interval has too little support")
    outside = tables["counts"][tables["counts"]["scope"].isin(KINDS) & ~tables["counts"]["rate_in_band"]
                               & tables["counts"]["system"].isin(SYSTEMS)]
    for r in outside.to_dict("records"):
        out.append(f"the real list of {names[r['system']]} in view {r['scope']} has {r['fp_per_frame']:.1f} false "
                   "positives per frame, not 45 to 55")
    for system in SYSTEMS:
        lists = finished(s, f"scored-{fit_name(system, s.seed)}")["record"]["lists"]
        empty = lists[system]["frames_without_detections"]
        if empty:
            out.append(f"{names[system]} has {empty} frames without any candidate")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Example frames
# ---------------------------------------------------------------------------------------------------------------------


def draw_examples(s: HRStudy, folder: Path, names: Mapping[str, str]) -> list[str]:
    """Outcomes, heatmaps and displacements on the preselected frames, and the one sampling diagnostic.

    The frames were chosen by a stable key before any training, one per view and angle, and the frame with the most
    sites. Their maps were saved by the GPU job.

    .. code-block:: python

        draw_examples(s, package / "figures", names)
    """
    panel = pd.read_parquet(s.layout.manifest / "examples.parquet").sort_values(["kind", "alpha_mrad", "frame"])
    raw, cutoffs = np.load(s.layout.fcunet / "meas.npy", mmap_mode="r"), finished(s, "choices")["record"]["cutoffs"]
    sites = pd.read_parquet(s.layout.references / "primary_sites.parquet", columns=["frame", "row", "col"])
    crowded = int(panel.sort_values(["peaks", "frame"], ascending=[False, True])["frame"].iloc[0])
    keep = panel["frame"].tolist()
    ev, found, both, maps = {}, {}, {}, {}
    for k in SYSTEMS:
        p, name = paths(s, k, s.seed), fit_name(k, s.seed)
        ev[k] = pd.read_parquet(p["events"], columns=["frame", "row", "col", "logit", "status"])
        found[k] = pd.read_parquet(p["sites"], columns=["found"])["found"].to_numpy(bool)
        table = pd.read_parquet(p["proposals"], filters=[("frame", "in", keep)])
        both[k] = table[table["suppressor_2"] < 0]
        with np.load(s.layout.proposals / f"{name}_examples.npz") as z:
            maps[k] = {n: z[n] for n in z.files}
    written = []
    for r in panel.to_dict("records"):
        i, a = int(r["frame"]), int(r["alpha_mrad"])
        here, plane = (sites["frame"] == i).to_numpy(), np.asarray(raw[i], np.float64)
        text = (f"{'zone' if r['kind'] == 'Z' else 'free'} view, {a} mrad, {int(r['thickness_A'])} Å, "
                f"{int(r['peaks'])} sites{' (most crowded frame)' if i == crowded else ''}")
        tag = f"{r['kind']}_{a}mrad_{i}"
        lists, moved = [], []
        for k in SYSTEMS:
            cut = cutoffs[fit_name(k, s.seed)][r["kind"]]
            own = ev[k][(ev[k]["frame"] == i) & (ev[k]["logit"] >= cut)]
            lists.append((names[k], own, sites[here & ~found[k]]))
            moved.append((names[k], both[k][(both[k]["frame"] == i) & (both[k]["score"] >= cut)]))
        at = {k: int(np.flatnonzero(maps[k]["frames"] == i)[0]) for k in SYSTEMS}
        G.outcomes(folder / f"outcomes_{tag}.png", plane, f"{text}: outcomes at the real cutoffs", lists)
        G.heatmaps(folder / f"heatmaps_{tag}.png", text, {k: [maps[k][f"level_{n}"][at[k]] for n in range(4)]
                                                         for k in SYSTEMS}, names)
        G.displacements(folder / f"flow_{tag}.png", plane, text, moved, sites[here])
        written += [f"{x}_{tag}.png" for x in ("outcomes", "heatmaps", "flow")]
        if i == crowded:
            m = maps["hrvmamba_s"]
            j, pixel = at["hrvmamba_s"], m["pixel"][at["hrvmamba_s"]].tolist()
            G.sampling(folder / "sampling.png", plane,
                       f"{text}, output pixel {tuple(pixel)}\nlayer {sampled_layer(s)}", pixel,
                       m["points"][j], m["weights"][j])
            written.append("sampling.png")
    return written


def draw_unmatched(s: HRStudy, folder: Path, summary: pd.DataFrame, names: Mapping[str, str]) -> list[str]:
    """The trend of the bright false positives with thickness, and the chosen examples with everything around them.

    .. code-block:: python

        draw_unmatched(s, package / "figures", tables["unmatched_summary"], names)
    """
    written = []
    if (summary["population"] == "bright_fp").any():
        G.unmatched_trend(folder / "unmatched_trend.png", summary, names)
        written.append("unmatched_trend.png")
    chosen = pd.read_parquet(M.paths(s)["examples"])
    if chosen.empty:
        return written
    raw, items = np.load(s.layout.fcunet / "meas.npy", mmap_mode="r"), []
    frames, sites, unresolved = (pd.read_parquet(s.layout.references / f"primary_{k}.parquet") for k in (
        "frames", "sites", "unresolved"))
    cutoffs = finished(s, "choices")["record"]["cutoffs"]
    lists = {k: M.retained(s, k, cutoffs[fit_name(k, s.seed)], frames["kind"].to_numpy()) for k in SYSTEMS}
    weak = pd.read_parquet(C.path(s), filters=[("child_uuid", "in", frames["child_uuid"].iloc[chosen[
        "frame"]].tolist()), ("z", "<", float(s.rule["unresolved_z"]))])
    for r in chosen.to_dict("records"):
        i, f = int(r["frame"]), frames.iloc[int(r["frame"])]
        here = weak[(weak["child_uuid"] == f["child_uuid"]) & (weak["depth_index"] == f["depth_index"])
                    & weak[f"eligible_{int(f['alpha_mrad'])}mrad"]]
        items.append({"title": f"{r['case'].replace(', ', ',' + chr(10), 1)}\n{names[r['system']]}, {f['kind']}, "
                               f"{int(f['alpha_mrad'])} mrad, {int(f['thickness_A'])} Å",
                      "plane": np.asarray(raw[i], np.float64), "row": r["row"], "col": r["col"],
                      "lists": {k: v[v["frame"] == i] for k, v in lists.items()}, "sites": sites[sites["frame"] == i],
                      "unresolved": unresolved[unresolved["frame"] == i], "weak": here})
    G.unmatched_examples(folder / "unmatched_examples.png", items, names)
    return [*written, "unmatched_examples.png"]


# ---------------------------------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------------------------------


def decision_text(d: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """The recommendation in plain words.

    .. code-block:: python

        decision_text(decisions, names)
    """
    c = d["selection"]
    if not c["replace_unet"]:
        text = (f"**Keep the {names[BASE]}.** No challenger has a gain of two points over it with a lower bound above "
                "zero and all four guards kept.")
        for k in c["promising"]:
            text += (f" {names[k]} is promising but inconclusive: it has the gain and keeps the recall guards, but its "
                     "effect on bright false positives is uncertain.")
    elif c["recommendation"]:
        text = f"**Prefer {names[c['recommendation']]}.** " + (
            f"Only this challenger has the gain and all four guards against the {names[BASE]}."
            if len(c["qualified"]) == 1 else "Both challengers have the gain and all four guards against the "
            f"{names[BASE]}, and this one has a useful gain over the other.")
    else:
        text = (f"**{' and '.join(names[k] for k in c['viable'])} are both viable.** Both have a useful gain over the "
                f"{names[BASE]}, and neither has one over the other.")
        text += f" For deployment {names[c['deployment']]} is preferred: it is faster at batch 1 with decoding." if \
            c["deployment"] else " Their times per frame do not decide between them."
    new, reference = CONTRASTS[-1]
    direct = d["comparisons"][f"{new} - {reference}"]
    text += (f" Direct comparison of the challengers, {names[new]} against {names[reference]}: {direct['verdict']}, "
             f"{signed(direct['primary'])} points.")
    if c["better"] and len(c["qualified"]) < 2:
        text += f" {names[c['better']]} has a useful gain over the other challenger" + (
            ", which does not replace the missing one over the U-Net." if c["better"] not in c["qualified"] else ".")
    leader = c["numerical_leader"]
    if leader:
        text += f" The highest measured recall belongs to {names[leader]}" + (
            "." if leader in c["viable"] else ", which did not pass the rule.")
    return text + " This recommendation is exploratory."


def scorecard_text(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    """The main table, one row per system.

    .. code-block:: python

        scorecard_text(tables)
    """
    rows = [[r["name"], *(pct(r[k]) for k in ("recall", "weak_recall", "visible_recall")), number(r["bright_fp"], 2),
             *(pct(r[k]) for k in ("precision", "recall_at_cutoff", "f1", "strength_recall")),
             number(r["count_ap"], 3), number(r["ir_ap"], 3)] for r in tables["scorecard"].to_dict("records")]
    return [grid(["System", "Recall @50", "Weak @50", "Visible @50", "Bright FP/frame @50", "Precision (cutoff)",
                  "Recall (cutoff)", "F1 (cutoff)", "Strength recall @50", "Count AP", "IR-AP"], rows), "",
            ("*@50*: at 50 counted false positives per frame. *Cutoff*: the real list with the best recall at no more "
             "than 50. AP and IR-AP cover the whole list. Recall, precision and F1 in percent; positions after the "
             "flow, matched within 2 px, mean of zone and free views. All final results use the final weights with "
             "batch statistics estimated again on training frames."), ""]


def cost_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Parameters, training cost, memory and time per frame.

    .. code-block:: python

        cost_text(tables, names)
    """
    cost = tables["cost"]
    sizes = sorted(int(c.removeprefix("network_median_ms_batch")) for c in cost if c.startswith("network_median_ms_b"))
    rows = [[names[r["system"]], f"{r['parameters'] / 1e6:.2f} / {r['parameters_deployed'] / 1e6:.2f}",
             number(r["gpu_hours"], 2), number(r["seconds_per_update"], 3), number(r["peak_gpu_gb"]),
             *(x for n in sizes for x in (
                 f"{number(r[f'network_median_ms_batch{n}'])} ({number(r[f'network_p90_ms_batch{n}'])})",
                 f"{number(r[f'with_decoding_median_ms_batch{n}'])} ({number(r[f'with_decoding_p90_ms_batch{n}'])})")),
             number(r[f"network_frames_per_second_batch{sizes[-1]}"], 0)] for r in cost.to_dict("records")]
    head = ["System", "Parameters, M: training / deployed", "Training, GPU-h", "s/update", "Peak training memory, GB"]
    head += [x for n in sizes for x in (f"Network, batch {n}: ms/frame", f"with decoding, batch {n}")]
    return ["## Cost", "", grid([*head, f"Frames/s, network, batch {sizes[-1]}"], rows), "",
            ("Times are medians with the 90th percentile in brackets, from the measured pattern in memory to the maps "
             "or the ranked list, on the same frames for all systems. *With decoding*: every frame of a batch is "
             "decoded, one after the other on one core."), ""]


def agreement_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """The final check of batched against single-frame prediction with its values, limits and outcome.

    .. code-block:: python

        agreement_text(tables, names)
    """
    t = tables["batch_agreement"]
    one, rows = t.iloc[0], [[names[r["system"]], *(f"{r[k]:.2e}" for k in (
        "logit_rms", "flow_rms", "logit_max", "flow_max")), pct(r["same_maxima"], 2), "passed" if r["passed"] else
        "**failed**"] for r in t.to_dict("records")]
    return ["### Prediction in batches", "",
            (f"The final models with their new statistics on {int(one['frames'])} fixed validation frames: "
             f"{one['comparison']}. The root mean square differences decide, with limits of "
             f"{one['logit_rms_limit']:g} for the logits and {one['flow_rms_limit']:g} for the flow; the other columns "
             "only describe. Without this check no result is selected, frozen or reported:"), "",
            grid(["System", "Logits, RMS", "Flow, RMS", "Logits, largest", "Flow, largest", "Same maxima, %",
                  "Check"], rows), ""]


def contrast_text(s: HRStudy, d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]
                  ) -> list[str]:
    """The three direct comparisons with their guards, the joint intervals, the stricter radii and the errors at equal
    recall.

    .. code-block:: python

        contrast_text(s, decisions, tables, names)
    """
    rows, extra, checks = [], [], []
    e = tables["effects"][tables["effects"]["scope"] == "ZF"].set_index(["new", "reference", "quantity"])
    tight = []
    for new, reference in CONTRASTS:
        k = f"{new} - {reference}"
        v, j = d["comparisons"][k], d["joint_intervals"][k]
        g = v["guards"]
        title, former = f"{names[new]} − {names[reference]}", g["bright_fp"]["point_test"]
        bright = "{delta:+.2f} [{low:+.2f}, {high:+.2f}]".format(**g["bright_fp"])
        rows.append([title, signed(v["primary"]), signed(j), *(signed(g[x]) for x in U.RECALLS), bright, v["verdict"]])
        checks.append([title, *(g[x]["state"] for x in U.GUARDS), "n/a" if former is None else
                       "no increase" if former else "increase"])
        tight.append([title, *(signed(e.loc[(new, reference, q)]) for q in (
            "all@50", "all@50_1px", "all@50_0.5px", "pair_primary@50", "pair_primary@50_1px"))])
        extra.append("- " + reading(v, names[new], names[reference]) + agreement(tables["effects"], new, reference)
                     + (" The direction holds with the joint interval." if j["direction_holds"] else
                        " With the joint interval zero is not excluded." if j["pointwise_excludes_zero"] else ""))
    r, card = s.cfg["rules"], tables["scorecard"].set_index("system")
    equal = [[names[k], number(card.loc[k, "fp_at_recall"]), number(card.loc[k, "bright_fp_at_recall"], 2)]
             for k in SYSTEMS]
    return ["## Direct comparisons", "",
            grid(["Comparison", "Recall @50, points [95%]", "joint 95%", "Visible recall", "Bright true sites",
                  "Weak recall", "Bright FP/frame", "Reading"], rows), "", *extra, "",
            (f"Intervals resample whole material families, {s.cfg['evaluation']['bootstrap']['draws']:,} draws. A "
             f"useful gain needs at least {100 * r['gain']:g} points with a lower bound above zero and four guards: "
             f"lower bounds of visible, bright true-site and weak-site recall of at least −{100 * r['guard']:g} point, "
             "and an upper bound of the change in bright false positives of at most zero. The joint intervals cover "
             "the three comparisons together; they are a sensitivity check and decide nothing."), "",
            "State of the guards:", "",
            grid(["Comparison", "Visible", "Bright true sites", "Weak", "Bright FP", "Former point test of bright FP"],
                 checks), "",
            ("*Not shown*: a loss of more than one point cannot be excluded, but none is shown. *Loss shown*: the "
             "whole interval lies below zero as well. *Uncertain*: the interval of the bright false positives holds "
             "both a decrease and an increase. The former test asked only for the sign of the estimate; it is shown "
             "for comparison and decides nothing."), "",
            "The same comparisons with tighter matching, each at 50 false positives per frame of its own radius:", "",
            grid(["Comparison", "within 2 px", "within 1 px", "within 0.5 px", "Close pairs, 2 px",
                  "Close pairs, 1 px"], tight), "",
            f"At equal recall, that of the new {names[BASE]} at 50 false positives per frame in each view:", "",
            grid(["System", "FP/frame", "Bright FP/frame"], equal), ""]


def reading(v: Mapping[str, Any], new: str, reference: str) -> str:
    """One comparison in plain words with its numbers.

    .. code-block:: python

        reading(verdict, "HRFormer-Small", "Spotiflow U-Net")
    """
    text = f"{new} against {reference}: **{v['verdict']}** ({U.MEANING[v['verdict']]}), {signed(v['primary'])} points"
    for key, words in (("shown_harm", "shown harm"), ("not_shown", "loss not excluded"),
                       ("uncertain_guards", "uncertain"), ("unresolved_guards", "without support")):
        if v[key]:
            text += f"; {words}: " + ", ".join(U.GUARDS[k] for k in v[key])
    if v.get("worsened"):
        text += "; worse beside the rule: " + ", ".join(v["worsened"])
    return text + "."


def gains_text(d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Which sites carry the differences: recall by visibility, contributions, and the ignored detections.

    .. code-block:: python

        gains_text(decisions, tables, names)
    """
    e, p = tables["effects"], tables["points"]
    e = e[e["scope"] == "ZF"].set_index(["new", "reference", "quantity"])
    p = p[(p["point"] == "50") & (p["radius_px"] == 2.0)].set_index(["system", "scope", "group"])
    rows, short = [], [f"{names[a]} − {names[b]}" for a, b in CONTRASTS]
    for end, title in (("", ""), ("_weak", ", weakest quarter")):
        for k in VISIBILITY:
            own = [p.loc[(BASE, view, f"{k}{end}")] for view in KINDS]
            few = " (few)" if any(r["sparse"] for r in own) else ""
            of = {x: e.loc[(new, reference, f"{k}{end}@50")] for new, reference in CONTRASTS for x in (new,)}
            values = {BASE: e.loc[(*CONTRASTS[0], f"{k}{end}@50")]["value_reference"], **{
                x: r["value_new"] for x, r in of.items()}}
            rows.append([f"{SEEN_AS[k]}{title}{few}", " / ".join(f"{int(r['total']):,}" for r in own),
                         *(pct(values[x]) for x in SYSTEMS),
                         *(signed(e.loc[(a, b, f"{k}{end}@50")]) for a, b in CONTRASTS)])
    c = tables["contributions"]
    c = c[c["scope"] == "ZF"].set_index(["new", "reference", "group"])
    parts = []
    for k in VISIBILITY:
        parts.append([SEEN_AS[k], *(x for a, b in CONTRASTS for x in (
            signed(c.loc[(a, b, k)], 2), points_of(c.loc[(a, b, f"{k}_weak"), "delta"], 2)))])
    parts.append(["**sum = difference**", *(x for a, b in CONTRASTS for x in (
        points_of(sum(d["contributions"][f"{a} - {b}"].values()), 2), points_of(sum(
            c.loc[(a, b, f"{k}_weak"), "delta"] for k in VISIBILITY), 2)))])
    n, ignored = tables["counts"].set_index(["system", "scope"]), []
    for x in SYSTEMS:
        new, reference = next(q for q in CONTRASTS if x in q)
        side = "value_new" if x == new else "value_reference"
        ignored.append([names[x], " / ".join(number(n.loc[(x, view), "ignored_per_frame"]) for view in KINDS),
                        *(pct(e.loc[(new, reference, q)][side]) for q in ("all@50", "all@50_charged"))])
    turned, lines = [], []
    for (a, b), title in zip(CONTRASTS, short, strict=True):
        r = d["ignored_as_false"][f"{a} - {b}"]
        said = "**reversed**" if r["reversed"] else "same direction"
        lines.append([title, signed(r["usual"]), signed(r["charged"]) if r["supported"] else "n/a",
                      (said if r["supported"] else "no support")
                      + (", the condition on the gain changes" if r["gain_changes"] else "")])
        turned += [title] if r["reversed"] else []
    return ["## Where the differences come from", "",
            ("Accepted sites by the contrast of their disk in the measured pattern, at the same operating point as the "
             "main result (50 counted false positives per frame over all sites). Recall in percent, differences in "
             "points with 95% intervals:"), "",
            grid(["Accepted sites", "Number, Z / F", *(names[x] for x in SYSTEMS), *short], rows), "",
            ("*(few)* marks groups that are too small for a statement. *Undefined* means that the disk or its rim is "
             "not completely valid, mostly at the beam mask and the border; it does not mean invisible."), "",
            ("What each group adds to the whole difference: the change of its hits over **all** accepted sites of a "
             "view, mean of both views, in points; beside it the part of the weakest quarter:"), "",
            grid(["Accepted sites", *(x for t in short for x in (t, "of which weakest quarter"))], parts), "",
            ("Detections at unresolved sites are ignored: they are neither hits nor errors. As a check, each of them "
             "is charged as a false positive; the hits, their order and the sites stay, and the operating point is "
             "found again at 50:"), "",
            grid(["System", "Ignored/frame at the cutoff, Z / F", "Recall @50", "Recall @50, ignored charged"],
                 ignored), "",
            grid(["Comparison", "Usual, points [95%]", "Ignored charged", "Result"], lines), "",
            (f"The direction of {' and '.join(turned)} is reversed by the ignored detections." if turned else
             "No comparison changes its direction."), ""]


def flow_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """What moving the candidates changes at three radii, within and between the systems.

    .. code-block:: python

        flow_text(tables, names)
    """
    card, rows = tables["flow_scorecard"].set_index(["system", "quantity"]), []
    for k in SYSTEMS:
        for end, radius in (("", "2 px"), ("_1px", "1 px"), ("_0.5px", "0.5 px")):
            fixed, equal = card.loc[(k, f"recall_at_cutoff{end}")], card.loc[(k, f"recall{end}")]
            rows.append([names[k], radius, pct(fixed["raw"]), pct(fixed["refined"]), signed(fixed),
                         f"{pct(equal['raw'])} → {pct(equal['refined'])}", signed(equal)])
    gain = tables["flow_gains"]
    between = [[f"{names[r['new']]} − {names[r['reference']]}", f"{r['radius_px']:g} px", signed(r)] for r in
               gain[gain["point"] == "cutoff"].to_dict("records")]
    p = tables["paired_errors"]
    p, flow, lines = p[p["scope"].isin(KINDS)], tables["flow"][tables["flow"]["scope"].isin(KINDS)], []
    for r in p.to_dict("records"):
        own = flow[(flow["system"] == r["system"]) & (flow["scope"] == r["scope"])
                   & (flow["radius_px"] == r["radius_px"])].iloc[0]
        fallback = sum(own[x] for x in own.index if x.startswith("fallback_"))
        lines.append([names[r["system"]], r["scope"], f"{r['radius_px']:g} px", f"{int(own['gained']):,}",
                      f"{int(own['lost']):,}", f"{int(own['retained']):,}", f"{int(own['switched']):,}",
                      f"{int(fallback):,}",
                      f"{int(own['pairs_raw']):,} → {int(own['pairs_refined']):,} of {int(own['pairs']):,}",
                      f"{r['matches']:,}", *(f"{number(r[f'raw_{x}_px'], 3)} → {number(r[f'refined_{x}_px'], 3)}"
                                             for x in ("mean", "rmse", "median", "p90"))])
    q, shifts = tables["residuals"], []
    q = q[(q["matches"] == "same") & q["scope"].isin(KINDS)].set_index(["system", "scope", "position"])
    for k in SYSTEMS:
        for view in KINDS:
            old, new = (q.loc[(k, view, x)] for x in ("raw", "refined"))
            shifts.append([names[k], view, f"{int(new['count']):,}", *(
                f"{old[f'{axis}_{x}_px']:{f}} → {new[f'{axis}_{x}_px']:{f}}" if new["count"] else "n/a"
                for axis in ("row", "col") for x, f in (("mean", "+.3f"), ("median", "+.3f"), ("sd", ".3f")))])
    return ["## What the flow changes", "",
            ("The flow moves candidates and changes nothing else. At a fixed cutoff both columns hold the same "
             "candidates, so the change is the effect of moving them. At 50 false positives per frame the two lists "
             "may end at different scores. All three systems were trained with the flow loss, so the value of that "
             "loss for training cannot be read here."), "",
            grid(["System", "Within", "Raw, cutoff", "Refined, cutoff", "Change, points [95%]", "Raw → refined @50",
                  "Change @50, points [95%]"], rows), "",
            "Gain of the flow compared between systems, at the fixed cutoffs, in points:", "",
            grid(["Comparison", "Within", "Difference of the gains [95%]"], between), "",
            ("Sites and positions at the fixed cutoffs. Position errors cover only candidates that find the same site "
             "before and after:"), "",
            grid(["System", "View", "Within", "Sites gained", "lost", "retained", "Moved to another site",
                  "Kept raw position",
                  "Close pairs (2.5 to 4 px) resolved", "Same matches", "Mean error, px", "RMS", "Median",
                  "90th percentile"], lines), "",
            ("Signed errors, candidate minus site, of the same matches within 2 px (raw → refined). A mean away from "
             "zero is a common shift of the grid or of the decoding, not scatter:"), "",
            grid(["System", "View", "Matches", "Row: mean, px", "median", "standard deviation", "Column: mean, px",
                  "median", "standard deviation"], shifts), ""]


def cells_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Every view and angle at the common cutoff of its view, and at the same rate of false positives.

    .. code-block:: python

        cells_text(tables, names)
    """
    t, rows = tables["cells"].set_index(["scope", "system"]), []
    for x in CELLS:
        for k in SYSTEMS:
            r = t.loc[(x, k)]
            rows.append([x.replace("_", " ") + " mrad", names[k], pct(r["recall"]), number(r["fp_per_frame"]),
                         number(r["bright_fp_per_frame"], 2), pct(r["recall_at_50"]) + (
                             " (few)" if r["sparse"] and r["supported"] else ""), number(r["bright_fp_at_50"], 2)])
    return ["## Views and angles", "",
            ("One cutoff per view is used for all its angles, so an angle can have far more or fewer false positives "
             "than 50. Left: the real list at that cutoff. Right: every cell at 50 false positives per frame of its "
             "own, *n/a* where the list ends before; *(few)* marks too few sites or families:"), "",
            grid(["View and angle", "System", "Recall, cutoff", "FP/frame", "Bright FP/frame", "Recall @50 in the cell",
                  "Bright FP/frame @50 in the cell"], rows), "",
            ("`tables/points` holds all groups of sites (strength quarters and top tenth, crowding, thickness, crystal "
             "system, pairs by separation) with their numbers of sites and families; `sparse` marks groups that are "
             "too small for a statement. `tables/counts` holds all integer counts."), ""]


def misses_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Sites rescued and lost against the U-Net, and the reasons of all misses.

    .. code-block:: python

        misses_text(tables, names)
    """
    r, p, rows = tables["rescues"], tables["pair_rescues"], []
    p = p[p["scope"].isin(KINDS) & (p["group"] == "pair_primary")]
    for k in CHALLENGERS:
        own, near = r[r["system"] == k], p[p["system"] == k]
        rows.append([names[k], *(f"{int(v):,}" for v in (own["rescues"].sum(), own["losses"].sum(),
                                                         near["rescues"].sum(), near["losses"].sum()))])
    m = tables["missed"][tables["missed"]["scope"].isin(KINDS)]
    lines = [[names[x["system"]], x["scope"], f"{x['sites']:,}", f"{x['tp_raw']:,}", f"{x['missed']:,}",
              *(f"{x[k]:,}" for k in REASONS), f"+{x['gained']:,} / −{x['lost']:,}", f"{x['tp_refined']:,}"]
             for x in m.to_dict("records")]
    return ["## Rescued and missed sites", "", f"At the real cutoffs, against the new {names[BASE]}:", "",
            grid(["System", "Sites rescued", "Sites lost", "Close pairs rescued", "Close pairs lost"], rows), "",
            ("Why the raw list of each system misses a site within 2 px (first reason that holds), and what the flow "
             "then changes:"), "",
            grid(["System", "View", "Sites", "Found, raw", "Missed, raw", "no maximum", "all suppressed",
                  "below the cutoff", "candidate went to another site", "Flow gains / loses", "Found, refined"], lines),
            ""]


def training_text(s: HRStudy, tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Schedule, hardware policy and the end of the learning curves.

    .. code-block:: python

        training_text(s, tables, names)
    """
    plan, run, (frames, distinct) = P.chosen(s), run_record(s), frames_shown(s, P.chosen(s)["passes"])
    rows = [[names[r["system"]], pct(r["final"]), pct(r["best"]), points_of(r["change_before_last"]),
             points_of(r["change_last"]), r["state"]] for r in tables["learning_summary"].to_dict("records")]
    policy, t, w = plan["policy"], tables["diagnostics"], s.cfg["training"]["warmup"]
    marks = sorted({*(u for u in s.cfg["training"]["inspected"]["updates"] if u < plan["updates_per_system"]),
                    plan["updates_per_system"] - 1})
    looks = [[names[r["system"]], f"{int(r['update']):,}", f"{r['lr']:.2e}", number(r["loss"], 4), number(
        r["heatmap"], 4), number(r["flow"], 4), f"{r['gradient_backbone']:.2e}", number(r["weights_backbone"], 2),
        pct(r["background_weight_11"], 2), pct(r["logit_near"], 2)]
        for k in SYSTEMS for r in t[(t["system"] == k) & t["update"].isin(marks)].to_dict("records")]
    n = tables["normalization"].set_index(["system", "statistics"])
    versions = [[names[k], *(pct(n.loc[(k, v), "val_all50"]) for v in ("of the training", "recalibrated")),
                 points_of(n.loc[(k, "change"), "val_all50"]) if np.isfinite(n.loc[(k, "change"), "val_all50"]) else
                 "n/a", *(points_of(n.loc[(k, "change"), f"val_all50_{x}"]) if np.isfinite(
                     n.loc[(k, "change"), f"val_all50_{x}"]) else "n/a" for x in CELLS)] for k in SYSTEMS]
    cover = tables["target_coverage"].groupby("side")[["valid", "covered"]].sum().sort_index(ascending=False)
    costs = [[names[r["system"]], r["precision"].upper(), str(r["batch"]), number(r["seconds_per_update"], 3),
              number(r["training_peak_gb"]), *(number(r[f"system_h_{x}_passes"], 2) for x in P.REPORTED)]
             for r in tables["measured"].to_dict("records")]
    for name, own in tables["measured"].groupby("precision", sort=False):
        costs.append([f"**whole study, {name.upper()}**", "", "", "", "", *(
            f"**{number(own[f'study_h_{x}_passes'].iloc[0], 2)}**" for x in P.REPORTED)])
    inspected = finished(s, "normalization")["record"]
    return ["## Training", "",
            (f"Every system had {plan['passes']} passes with {plan['updates_per_system']:,} updates of "
             f"{s.v2['train']['effective_batch']} frames, "
             f"{frames:,} frames in the same order, {distinct:,} of them distinct. Chosen before the first fit"
             f"{'' if run else ' from times measured in the GPU job'}: {plan['reason']}. All systems used "
             f"{policy['precision'].upper()} and {policy['batch']} images at a time"
             + (", with blocks recomputed in the backward pass" if policy["save_memory"] else "") + "."), "",
            (f"The learning rate rose from {w['start']:g} to {s.v2['train']['lr']:g} over the first "
             f"{T.warm_updates(s, plan['updates_per_system']):,} updates and then fell along a cosine to "
             f"{s.v2['train']['min_lr']:g} at the last one. A flat end of the curves below is what such a schedule "
             "produces; it does not show convergence. The throwaway updates of the timing had the learning rates of "
             "the first updates of this schedule."), "",
            ("Measured before the first fit. The hours of a system are its fit, new statistics and predictions; those "
             "of the whole study add setup, checks, margin and reserves. The limit is "
             f"{float(s.cfg['resources']['gpu_hours_ceiling']):g} h:") if run is None else
            ("Measured by the parent study before the first fit "
             f"({read_json(s.layout.root / 'timing.json')['source']}), with its own batch and for its own numbers of "
             "passes; its GPU limit did not hold for this run. This run was planned with "
             + ", ".join(f"{plan['cost']['update'][k]:.3f} s ({names[k]})" for k in SYSTEMS)
             + f" per update and {plan['needed'] / 3600:.1f} GPU-hours in total:"), "",
            grid(["System", "Precision", "Images at a time", f"s per update of {s.v2['train']['effective_batch']}",
                  "Peak memory, GB", *(f"{x} passes, h" for x in P.REPORTED)], costs), "",
            "Learning curves, **with the running statistics of the training** (not the final results):", "",
            grid(["System", "Panel recall at the end", "best pass", "change before last, points", "last change",
                  "State"], rows), "",
            ("The panel is a small fixed set of validation frames. It only describes the training: the final weights "
             "are used, whatever the curve says."), "",
            "Diagnostics at some updates (all of them in `tables/diagnostics`):", "",
            grid(["System", "Update", "Learning rate", "Loss", "Heatmaps", "Flow", "Gradient of the backbone",
                  "Weights of the backbone", "Background with weight 11, %", "Logits near the threshold, %"], looks),
            "",
            ("*Background* are valid pixels with a target below 0.01; the loss gives them the weight 11 as soon as the "
             f"logit reaches 0.01. *Near* counts valid pixels within {s.cfg['training']['inspected']['near']:g} of "
             f"that threshold. On {inspected['frames']} fixed training frames, targets above "
             f"{inspected['covered_above']:g} cover " + ", ".join(
                 f"{pct(r['covered'] / r['valid'], 2)}% of the valid pixels at {side} x {side}"
                 for side, r in cover.iterrows()) + "."), "",
            "### Statistics of batch normalization", "",
            (f"Training kept its own running averages. For all final results they were estimated again from "
             f"{inspected['frames']} training frames, {inspected['per_cell']} of every view and angle, in batches of "
             f"{int(tables['normalization']['panel_batch'].iloc[0])}, with the final weights unchanged. Recall on the "
             "small validation panel at 50 false positives per frame with both versions, and the change by view and "
             "angle in points. The new statistics were fixed as the final version beforehand; this table selects "
             "nothing:"), "",
            grid(["System", "Statistics of the training", "Estimated again", "Change, points", *(
                x.replace("_", " ") + " mrad" for x in CELLS)], versions), "",
            ("The 23.4% of the earlier rotated study belongs to a U-Net that was trained further from older weights. "
             "It is historical context and no baseline here."), ""]


def film_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """The angle diagnostic.

    .. code-block:: python

        film_text(tables, names)
    """
    t, moved, rows = tables["film"], tables["film_changes"].groupby("system"), []
    t = t[t["scope"].isin(KINDS)].groupby(["system", "exchanged"])[["recall_at_cutoff", "fp_per_frame_at_cutoff",
                                                                   "recall_at_budget"]].mean()
    for k in SYSTEMS:
        a, b, c = t.loc[(k, False)], t.loc[(k, True)], moved.get_group(k)
        rows.append([names[k], number(c["logit_rms"].mean(), 3), number(c["flow_degrees_mean"].mean(), 2),
                     f"{pct(a['recall_at_cutoff'])} → {pct(b['recall_at_cutoff'])}",
                     f"{number(a['fp_per_frame_at_cutoff'])} → {number(b['fp_per_frame_at_cutoff'])}",
                     f"{pct(a['recall_at_budget'])} → {pct(b['recall_at_budget'])}"])
    return ["## Use of the angle input", "",
            (f"{tables['film_changes']['frame'].nunique()} fixed frames were predicted again with an exchanged angle "
             "(1 → 2, 2 → 4, 4 → 1 mrad) in the FiLM layers only; images, masks and labels stayed the same. This "
             "changed no weights and no cutoffs."), "",
            grid(["System", "Change of the logits, RMS", "Change of the flow direction, degrees",
                  "Recall at the cutoff", "FP/frame at the cutoff", "Recall @50"], rows), ""]


def unmatched_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """What lies at the bright false positives, and which patterns are worth a look.

    .. code-block:: python

        unmatched_text(tables, names)
    """
    t = tables["unmatched_summary"]
    t = t.set_index(["population", "system", "by", "value", "feature"]).sort_index()

    def row(system: str, feature: str, by: str = "all", value: str = "all", population: str = "bright_fp") -> Any:
        key = (population, system, by, value, feature)
        return t.loc[key] if key in t.index else None

    def share(r: Any) -> str:
        return "n/a" if r is None or not r["comparable"] else pct(r["share"], 0)

    def beside(r: Any) -> str:
        """The share of the detections that have a local control, to be read beside it."""
        return "n/a" if r is None else pct(r["share_supported"], 0)

    def rate(r: Any) -> str:
        return "0" if r is None else number(r["per_frame"], 2)

    kinds, peers, trend, place = [], [], [], []
    for k in SYSTEMS:
        whole = row(k, "class_absent")
        ignored = row(k, "class_absent", population="bright_ignored")
        kinds.append([names[k], "0" if whole is None else f"{int(whole['detections']):,}", rate(whole), rate(ignored),
                      *(share(row(k, f"class_{c}")) for c in M.CLASSES), share(row(k, "above_visibility")),
                      beside(row(k, "on_disk")) + ("" if whole is None else
                                                   f" ({pct(row(k, 'on_disk')['control'], 0)})")])
        others = [(f"model_{x}", names[x]) for x in SYSTEMS if x != k]
        for feature, title in (*others, ("every_model", "both other systems"), ("any_angle", "any other angle"),
                               ("every_angle", "every other angle")):
            r, control = row(k, feature), row(k, feature, population="bright_found")
            peers.append([names[k], title, *(["0", "0 / 0", "0"] if r is None else [
                f"{int(r['comparable']):,}", f"{int(r['partners_1']):,} / {int(r['partners_2']):,}",
                f"{int(r['supported']):,}"]), beside(r), "n/a" if r is None else pct(r["control"], 0), beside(control)])
        for by, target in (("thickness_band", trend), ("alpha_mrad", trend), ("beam_px", place), ("edge_px", place)):
            text = {"thickness_band": "{}", "alpha_mrad": "{} mrad", "beam_px": "{} px from the beam mask",
                    "edge_px": "{} px from the edge"}[by]
            values = [v for v in dict.fromkeys(tables["unmatched_summary"].query("by == @by")["value"])]
            for v in sorted(values, key=lambda x: float(x.replace("-", " ").split()[0])):
                target.append([names[k], text.format(v), rate(row(k, "class_absent", by, v)), *(
                    share(row(k, f, by, v)) for f in ("class_absent", "above_visibility", "every_model",
                                                      "any_angle"))])
    head = ["per frame", "no candidate, %", "contrast above the visibility threshold, %", "in both other systems, %",
            "at another angle, %"]
    return ["## Bright detections without a site", "",
            ("An inspection after the decision; no label, cutoff, score or recommendation depends on it. It covers the "
             "false positives of the real refined lists whose intensity at the original maximum reaches the 90th "
             "percentile of the training frames. What lies within 2 px in the A8 table, in percent:"), "",
            grid(["System", "Bright FP", "per frame", "Bright ignored, per frame", "accepted site, already claimed",
                  "unresolved site, already used", "candidate below 3", "only masked candidates", "no candidate",
                  "Disk contrast above the visibility threshold",
                  "On the disk of an accepted site, more than 2 px from its center (local control)"], kinds), "",
            ("Is there a listed detection within 1 px elsewhere? The *local control* is the same share at eight "
             "positions 6 px away and grows with the density of the lists. *Both* and *every* count the positions "
             "where all partners hold a detection, *any* those where at least one does, always at the same positions, "
             "valid for all partners. Agreement and control cover the same detections, those with a control. *Found "
             "sites* is the share for bright found sites of the same frames. Other angles are compared only for the "
             "same view and depth, where the label grids agree and the position is valid at both angles; the other "
             "cases are counted in `tables/unmatched_summary` (`excluded`) and named in `tables/unmatched`:"), "",
            grid(["System", "Compared with", "Possible comparisons", "with 1 / 2 partners", "with a local control",
                  "Agreement, %", "Local control, %", "Found sites, %"], peers), "",
            "By thickness and angle, over the eligible frames of each row:", "",
            grid(["System", "Group", *head], trend), "",
            "By distance, over all frames:", "", grid(["System", "Group", *head], place), "",
            "How to read this:", "",
            ("- *Detector error* is the likely reading where a detection occurs in one system and at one angle only, "
             "at about the local control, without contrast of a disk, or close to the mask or the edge. On the disk "
             "of an accepted site it is a misplaced center, also if the disk has contrast."),
            ("- *A missed or misplaced reference* deserves a look where a candidate below 3 or an unresolved site lies "
             "within 2 px, or where all systems and angles agree far above the local control and the disk has "
             "contrast."),
            ("- *A scattering effect* that the kinematic reference does not hold is possible where such a detection "
             "lies on no known disk, has disk contrast and no candidate, and becomes more frequent with thickness."),
            ("- A rate above the *local control* ties an agreement to its position. It cannot show by itself what "
             "causes the feature."),
            ("- These are clues. The three systems share data and labels and can share an error, the angles share the "
             "specimen, and thicker specimens change the background as well. None of it proves dynamical diffraction "
             "or makes a new label."), ""]


def provenance_text(m: Mapping[str, Any]) -> list[str]:
    """Identifiers of the run; everything is in ``run_manifest.json``.

    .. code-block:: python

        provenance_text(manifest)
    """
    jobs, code = ", ".join(str(a["job"]) for a in m["gpu"]["attempts"]) or "none recorded", f"code `{m['revision']}`"
    run, seen = m.get("run"), f"{m['gpu']['observed_gpu_hours']:.2f} GPU-hours as seen by the jobs"
    if m["uncommitted"]:
        where = ("`source.zip` of the run folder, their digests in its `protocol.json`" if run is None else
                 "`code` of the run folder, their digests in its `run.json`")
        code += f" with {len(m['uncommitted'])} uncommitted changes (the exact sources are in {where})"
    if run is None:
        origin = f"Experiment `{m['experiment_id']}`, protocol `{m['protocol'][:16]}`, {code}"
        cost = f"{seen}; the launcher's `status` shows the final charge"
    else:
        parent, charged = m["parent"], m["gpu"]["charged_gpu_hours"]
        origin = (f"Run `{m['run_id']}`, {code}. Data, numerical checks and protocol `{m['protocol'][:16]}` come from "
                  f"its parent study `{parent['experiment_id']}`, code `{parent['revision']}`")
        cost = f"{seen}, " + (f"{charged:.2f} charged by Slurm" if charged is not None else
                              "the charge of Slurm was not available")
    return ["## Provenance", "",
            (f"{origin}. GPU jobs: {jobs}, {cost}. DCNv4 adds gradients atomically on the GPU, so a repeated training "
             "may differ in the last digits."), "",
            ("An independent recount from the saved candidates agreed with every table, interval and decision. "
             "`run_manifest.json` holds environment, data and stream digests, schedule, timing, calibration, cutoffs, "
             "checkpoint hashes and the support of the resamples; `checksums.sha256` covers this package. "
             f"Adaptations of the published networks: `{PREFLIGHT}`."), ""]


def compose(s: HRStudy, d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], figures: Sequence[str],
            flags: Sequence[str], manifest: Mapping[str, Any]) -> str:
    """The text of the report.

    .. code-block:: python

        compose(s, decisions, tables, ["recall_curves.png"], [], manifest)
    """
    names, frames = names_of(s, lists_of()), P.counts(s)["frames"]
    caption = {"recall_curves.png": "Recall against false positives", "differences.png": "Direct comparisons",
               "flow.png": "Recall before and after the flow", "by_angle.png": "Views and angles",
               "learning_curves.png": "Training losses and panel recall, statistics of the training",
               "unmatched_trend.png": "Bright false positives against the thickness", "unmatched_examples.png":
               "One bright false positive for each case that occurs, chosen by a fixed key",
               "sampling.png": "Sampling positions of one DCNv4 layer: a diagnostic, not evidence of a physical cause"}
    batch = int(P.chosen(s)["policy"]["batch"])
    small = [(f"> **All three systems were trained with only {batch} image{'s' if batch > 1 else ''} at a time in "
              "batch normalization.** See the limits below."), ""] if batch <= 2 else []
    kinds = {"outcomes": "Outcomes", "heatmaps": "Predicted heatmaps", "flow": "Positions before and after the flow"}
    return "\n".join([
        "# HRFormer-Small and HRVMamba-Small against the Spotiflow U-Net", "",
        (f"> **One training run per system, and validation families that earlier rounds already used.** {ONE_SEED} "
         f"{SEEN}"), "", *small,
        "## Result", "", decision_text(d, names), "",
        (f"{d['families']} material families, {frames:,} rotated zone and free patterns at 1, 2 and 4 mrad. The three "
         "systems share the four heatmap heads, the flow head, the angle input, data, frame order and loss; only the "
         "network between image and heads differs."), "",
        *scorecard_text(tables), *contrast_text(s, d, tables, names), *gains_text(d, tables, names),
        *flow_text(tables, names), *cells_text(tables, names), *misses_text(tables, names),
        *unmatched_text(tables, names), *cost_text(tables, names), *agreement_text(tables, names),
        *training_text(s, tables, names),
        *film_text(tables, names),
        "## Limits", "", *(f"- {x[0].upper()}{x[1:]}." for x in flags),
        ("- A bright false positive is a bright detection without a site under the chosen A8 rule. That does not prove "
         "a forbidden reflection."),
        "- The intervals describe the choice of families for these weights, not repeated trainings.", "",
        *provenance_text(manifest), "## Figures", "",
        *(f"![{caption.get(f) or kinds[f.split('_')[0]]}](figures/{f})\n" for f in figures)])


def run_manifest(s: HRStudy, d: Mapping[str, Any]) -> dict[str, Any]:
    """Everything that identifies the run, for the machine-readable part of the package.

    .. code-block:: python

        run_manifest(s, decisions)["cutoffs"]
    """
    protocol, plan = read_json(s.layout.root / "protocol.json"), P.chosen(s)
    choices, frozen = finished(s, "choices")["record"], finished(s, "frozen")["record"]
    run, own = run_record(s), {}
    revision = (run or protocol)["revision"]                              # the sources that the fits ran from
    if run is not None:
        parent = protocol["revision"]
        own = {"run_id": s.layout.root.name, "run": {k: run[k] for k in ("run", "created_utc", "shown", "order_sha256",
                                                                         "sources")},
               "evaluated_with": code_revision(s.layout.project), "parent": {
                   "experiment_id": protocol["experiment_id"], "folder": run["prepared_by"], "protocol": protocol[
                       "identity_sha256"], "revision": parent["commit"], "uncommitted": parent["status"].splitlines(),
                   "gpu": gpu_record(s)}}
    fits = {k: read_json(s.layout.fit_dir(k, s.seed) / "done.json") for k in SYSTEMS}
    recount = finished(s, "recount")["record"]
    return own | {
        "experiment_id": s.cfg["experiment_id"], "protocol": protocol["identity_sha256"],
        "revision": revision["commit"], "uncommitted": revision["status"].splitlines(),
        "identity": protocol["identity"], "environment": protocol["environment"], "operators": protocol["operators"],
        "random_streams": protocol["random_streams"], "cohort": protocol["cohort"]["parts"],
        "schedule": {k: plan[k] for k in ("passes", "updates_per_system", "policy", "evidence", "cost", "reason",
                                          "ledger")},
        "timing_source": read_json(s.layout.root / "timing.json")["source"],
        "gpu": gpu_record(s) if run is None else run_jobs(s),
        "normalization": {k: finished(s, N.unit(s, k))["record"] for k in SYSTEMS},
        "batch_agreement": A.require(s), "unmatched": finished(s, "unmatched")["record"],
        "streams": fits[BASE]["streams"], "fits": frozen["fits"], "numerics": fits[BASE]["numerics"],
        "checks": {k: v for k, v in finished(s, "checks")["record"].items() if k in ("passed", "strict", "tolerances",
                                                                                     "not_deterministic", "device")},
        "calibration": read_json(s.layout.root / "calibration" / "calibration.json")["angles"],
        "cutoffs": choices["cutoffs"], "recall_targets": choices["targets"],
        "draw_support": {k: {"valid": v["primary"]["valid"], "draws": v["primary"]["draws"]}
                         for k, v in d["comparisons"].items()},
        "recount": {k: recount[k] for k in ("problems", "lists", "tables", "rows", "tolerance")},
        "frozen_files": frozen["files"], "test_access": frozen["test_access"]}


def write_report(s: HRStudy) -> dict[str, Any]:
    """Write the package: ``report.md``, ``decisions.json``, ``run_manifest.json``, ``tables``, ``figures`` and
    checksums.

    .. code-block:: python

        write_report(s)["figures"]
    """
    A.require(s)
    done = receipt(s, "report")
    if done is not None and all((s.package / k).is_file() and sha256_file(s.package / k) == v
                                for k, v in done["record"]["files"].items()):
        return done["record"]
    finished(s, "frozen")
    d, names, part = read_json(s.layout.root / "decisions.json"), names_of(s, lists_of()), s.package.with_name(
        s.package.name + ".part")
    # The file is sorted by name; the report keeps the order of the plan.
    d["comparisons"] = {f"{a} - {b}": d["comparisons"][f"{a} - {b}"] for a, b in CONTRASTS}
    shutil.rmtree(part, ignore_errors=True)
    tables, folder = export_tables(s, part / "tables"), part / "figures"
    budget, own = float(s.cfg["evaluation"]["budget"]), {k: v for k, v in names.items() if k in SYSTEMS}
    G.recall_curves(folder / "recall_curves.png", tables["curves"], tables["counts"], budget, own)
    G.differences(folder / "differences.png", d["comparisons"], s.cfg["rules"], own)
    G.flow_effects(folder / "flow.png", tables["flow_scorecard"], own)
    points = tables["points"]
    G.by_angle(folder / "by_angle.png", points[(points["radius_px"] == 2.0) & points["system"].isin(SYSTEMS)], budget,
               own)
    G.learning_curves(folder / "learning_curves.png", tables["learning"], own)
    figures = ["recall_curves.png", "differences.png", "flow.png", "by_angle.png", "learning_curves.png",
               *draw_unmatched(s, folder, tables["unmatched_summary"], own), *draw_examples(s, folder, own)]
    manifest = run_manifest(s, d)
    (part / "report.md").write_text(compose(s, d, tables, figures, warnings_of(s, tables, d, own), manifest))
    write_json(part / "decisions.json", d)
    write_json(part / "run_manifest.json", manifest)
    files = {str(p.relative_to(part)): sha256_file(p) for p in sorted(part.rglob("*")) if p.is_file()}
    (part / "checksums.sha256").write_text("".join(f"{v}  {k}\n" for k, v in files.items()))
    files["checksums.sha256"] = sha256_file(part / "checksums.sha256")
    shutil.rmtree(s.package, ignore_errors=True)                   # only ever holds what this function wrote
    part.rename(s.package)
    record = {"file": str(s.package / "report.md"), "figures": figures, "files": files}
    write_receipt(s, "report", "hr-export", [], record, after=["recount", "decisions", "frozen", "unmatched"])
    return record


__all__ = ["RAW", "compose", "cost_table", "decision_text", "draw_examples", "draw_unmatched", "export_tables",
           "frames_shown", "gains_text", "gpu_record", "learning_summary", "reading", "run_jobs", "run_manifest",
           "run_record", "training_tables",
           "unmatched_text", "warnings_of", "write_report"]
