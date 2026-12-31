"""One Markdown report with its tables, figures, checksums and run manifest, written from saved results only.

.. code-block:: python

    write_report(load_study())["file"]
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bragg_spotiflow.config import read_json, sha256_file, write_json
from bragg_spotiflow.hr_small import figures as G
from bragg_spotiflow.hr_small import plan as P
from bragg_spotiflow.hr_small.evaluate import lists_of, names_of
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
from bragg_spotiflow.rotated.report import agreement, grid, number, pct, points_of, sentence, signed
from bragg_spotiflow.rotated.scorecard import paths
from bragg_spotiflow.round7.budget import events
from bragg_spotiflow.round7.settings import fit_name

MOVED = 0.01                             # change of the panel recall that is worth a flag
EVALUATED = ("scorecard", "flow_scorecard", "flow_gains", "effects", "flow", "points", "counts", "radius_counts",
             "paired_errors", "missed", "center_errors", "rescues", "pair_rescues", "film")
CELLS = tuple(f"{k}_{a}" for k in KINDS for a in (1, 2, 4))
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
    out["schedules"] = pd.DataFrame(P.table(P.chosen(s)["options"]))
    initial = read_json(s.layout.root / "protocol.json")["initial"]
    out["parameters"] = pd.DataFrame([{"system": k, **r} for k in SYSTEMS for r in initial[k]["components"]])
    out["film_changes"] = pd.concat([pd.read_parquet(
        s.layout.proposals / f"{fit_name(k, s.seed)}_film_changes.parquet").assign(system=k) for k in SYSTEMS],
        ignore_index=True)
    for k, t in out.items():
        t.to_parquet(folder / f"{k}.parquet", index=False) if len(t) > 5000 else t.to_csv(folder / f"{k}.csv",
                                                                                         index=False)
    return out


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
    batch = int(s.v2["train"]["effective_batch"])
    if plan["policy"]["batch"] < batch:
        out.append(f"Batch normalization saw {plan['policy']['batch']} images at a time in all three systems, although "
                   f"one update used {batch}; results may differ with larger physical batches")
    for r in tables["learning_summary"].to_dict("records"):
        if r["state"] != "steady":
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
        text = f"**Keep the {names[BASE]}.** No challenger meets all four conditions of a useful gain over it."
    elif c["recommendation"]:
        text = f"**Prefer {names[c['recommendation']]}.** " + c["reason"].replace(
            c["recommendation"], names[c["recommendation"]]).capitalize() + "."
    else:
        text = (f"**{' and '.join(names[k] for k in c['viable'])} are both viable.** Both have a useful gain over the "
                f"{names[BASE]}, and neither has one over the other.")
        text += f" For deployment {names[c['deployment']]} is preferred: it is faster at batch 1 with decoding." if \
            c["deployment"] else " Their times per frame do not decide between them."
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
             "flow, matched within 2 px, mean of zone and free views."), ""]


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


def contrast_text(s: HRStudy, d: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]
                  ) -> list[str]:
    """The three direct comparisons with their guardrails, the joint intervals and the errors at equal recall.

    .. code-block:: python

        contrast_text(s, decisions, tables, names)
    """
    rows, extra = [], []
    for new, reference in CONTRASTS:
        k = f"{new} - {reference}"
        v, j = d["comparisons"][k], d["joint_intervals"][k]
        g = v["guards"]
        bright = "{delta:+.2f} [{low:+.2f}, {high:+.2f}]".format(**g["bright_fp"])
        rows.append([f"{names[new]} − {names[reference]}", signed(v["primary"]), signed(j), signed(g["visible"]),
                     signed(g["bright_ref"]), bright, v["verdict"]])
        extra.append("- " + sentence(v, names[new], names[reference]) + agreement(tables["effects"], new, reference)
                     + (" The direction holds with the joint interval." if j["direction_holds"] else
                        " With the joint interval zero is not excluded." if j["pointwise_excludes_zero"] else ""))
    r, card = s.cfg["rules"], tables["scorecard"].set_index("system")
    equal = [[names[k], number(card.loc[k, "fp_at_recall"]), number(card.loc[k, "bright_fp_at_recall"], 2)]
             for k in SYSTEMS]
    return ["## Direct comparisons", "",
            grid(["Comparison", "Recall @50, points [95%]", "joint 95%", "Visible recall", "Bright true sites",
                  "Bright FP/frame", "Reading"], rows), "", *extra, "",
            (f"Intervals resample whole material families, {s.cfg['evaluation']['bootstrap']['draws']:,} draws. A "
             f"useful gain needs at least {100 * r['gain']:g} points with a lower bound above zero, lower bounds of "
             f"visible and bright true-site recall of at least −{100 * r['guard']:g} point, and no more bright false "
             "positives. The joint intervals cover the three comparisons together; they are a sensitivity check and "
             "decide nothing."), "",
            f"At equal recall, that of the new {names[BASE]} at 50 false positives per frame in each view:", "",
            grid(["System", "FP/frame", "Bright FP/frame"], equal), ""]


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
                      f"{int(own['lost']):,}", f"{int(own['switched']):,}", f"{int(fallback):,}",
                      f"{int(own['pairs_raw']):,} → {int(own['pairs_refined']):,} of {int(own['pairs']):,}",
                      f"{r['matches']:,}", *(f"{number(r[f'raw_{x}_px'], 3)} → {number(r[f'refined_{x}_px'], 3)}"
                                             for x in ("mean", "rmse", "median", "p90"))])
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
            grid(["System", "View", "Within", "Sites gained", "lost", "Moved to another site", "Kept raw position",
                  "Close pairs (2.5 to 4 px) resolved", "Same matches", "Mean error, px", "RMS", "Median",
                  "90th percentile"], lines), ""]


def cells_text(tables: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> list[str]:
    """Recall in the six cells of view and angle.

    .. code-block:: python

        cells_text(tables, names)
    """
    p, real = tables["points"], tables["counts"].set_index(["system", "scope"])
    p = p[(p["point"] == "50") & (p["group"] == "all") & (p["radius_px"] == 2.0)].set_index(["system", "scope"])
    rows = [[names[k], *(f"{pct(p.loc[(k, x), 'value'])} / {pct(real.loc[(k, x), 'recall'])} "
                         f"({number(real.loc[(k, x), 'fp_per_frame'], 0)})" for x in CELLS)] for k in SYSTEMS]
    return ["## Views and angles", "",
            ("Recall in percent at 50 false positives per frame within the cell / at the real cutoff of the view, with "
             "the false positives per frame there in brackets:"), "",
            grid(["System", *(x.replace("_", " ") + " mrad" for x in CELLS)], rows), "",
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
    plan = P.chosen(s)
    seen = finished(s, "schedule")["record"]["seen"][str(plan["passes"])]
    rows = [[names[r["system"]], pct(r["final"]), pct(r["best"]), points_of(r["change_before_last"]),
             points_of(r["change_last"]), r["state"]] for r in tables["learning_summary"].to_dict("records")]
    policy = plan["policy"]
    return ["## Training", "",
            (f"Every system had {plan['passes']} passes with {plan['updates_per_system']:,} updates of "
             f"{s.v2['train']['effective_batch']} frames, "
             f"{seen['frames_shown']:,} frames in the same order, {seen['distinct_frames']:,} of them distinct. "
             f"Chosen before the first fit from times measured in the GPU job: {plan['reason']}. All systems used "
             f"{policy['precision'].upper()} and {policy['batch']} images at a time"
             + (", with blocks recomputed in the backward pass" if policy["save_memory"] else "") + "."), "",
            grid(["System", "Panel recall at the end", "best pass", "change before last, points", "last change",
                  "State"], rows), "",
            ("The panel is a small fixed set of validation frames. It only describes the training: the final weights "
             "are used, whatever the curve says."), ""]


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


def provenance_text(m: Mapping[str, Any]) -> list[str]:
    """Identifiers of the run; everything is in ``run_manifest.json``.

    .. code-block:: python

        provenance_text(manifest)
    """
    jobs, code = ", ".join(str(a["job"]) for a in m["gpu"]["attempts"]) or "none recorded", f"code `{m['revision']}`"
    if m["uncommitted"]:
        code += (f" with {len(m['uncommitted'])} uncommitted changes (the exact sources are in `source.zip` of the run "
                 "folder, their digests in its `protocol.json`)")
    return ["## Provenance", "",
            (f"Experiment `{m['experiment_id']}`, protocol `{m['protocol'][:16]}`, {code}. GPU jobs: "
             f"{jobs}, {m['gpu']['observed_gpu_hours']:.2f} GPU-hours as seen by the jobs; the launcher's `status` "
             "shows the final charge. DCNv4 adds gradients atomically on the GPU, so a repeated training may differ in "
             "the last digits."), "",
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
               "learning_curves.png": "Training losses and panel recall", "sampling.png": "Sampling positions of one "
               "DCNv4 layer: a diagnostic, not evidence of a physical cause"}
    kinds = {"outcomes": "Outcomes", "heatmaps": "Predicted heatmaps", "flow": "Positions before and after the flow"}
    return "\n".join([
        "# HRFormer-Small and HRVMamba-Small against the Spotiflow U-Net", "",
        (f"> **One training run per system, and validation families that earlier rounds already used.** {ONE_SEED} "
         f"{SEEN}"), "",
        "## Result", "", decision_text(d, names), "",
        (f"{d['families']} material families, {frames:,} rotated zone and free patterns at 1, 2 and 4 mrad. The three "
         "systems share the four heatmap heads, the flow head, the angle input, data, frame order and loss; only the "
         "network between image and heads differs."), "",
        *scorecard_text(tables), *contrast_text(s, d, tables, names), *flow_text(tables, names),
        *cells_text(tables, names), *misses_text(tables, names), *cost_text(tables, names),
        *training_text(s, tables, names), *film_text(tables, names),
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
    revision = protocol["revision"]
    fits = {k: read_json(s.layout.fit_dir(k, s.seed) / "done.json") for k in SYSTEMS}
    recount = finished(s, "recount")["record"]
    return {
        "experiment_id": s.cfg["experiment_id"], "protocol": protocol["identity_sha256"],
        "revision": revision["commit"], "uncommitted": revision["status"].splitlines(),
        "identity": protocol["identity"], "environment": protocol["environment"], "operators": protocol["operators"],
        "random_streams": protocol["random_streams"], "cohort": protocol["cohort"]["parts"],
        "schedule": {k: plan[k] for k in ("passes", "updates_per_system", "policy", "evidence", "cost", "reason",
                                          "ledger")},
        "timing_source": read_json(s.layout.root / "timing.json")["source"], "gpu": gpu_record(s),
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
               *draw_examples(s, folder, own)]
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
    write_receipt(s, "report", "hr-export", [], record, after=["recount", "decisions", "frozen"])
    return record


__all__ = ["RAW", "compose", "cost_table", "decision_text", "draw_examples", "export_tables", "gpu_record",
           "learning_summary", "run_manifest", "warnings_of", "write_report"]
